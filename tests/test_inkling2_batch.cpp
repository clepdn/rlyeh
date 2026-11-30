#include "test.hpp"

#include "../src/models/inkling2/inkling2_cpu_workers.hpp"
#include "../src/models/inkling2/inkling2_runtime_device.hpp"

#include "strata/engine/expert_frequency.hpp"
#include "strata/models/inkling2/inkling2_runtime.hpp"

#include "strata/kernels/ggml_q5_k.hpp"
#include "strata/kernels/ggml_q8_0.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <iostream>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strata::inkling2;

constexpr int kEmb = kMoeHidden;                  // 2304
constexpr int kIntermediate = kMoeIntermediate;   // 1152
constexpr int kExperts = kMoeExperts;             // 128
constexpr int kHeads = kAttentionHeads;           // 24
constexpr int kKvHeads = kAttentionKvHeads;       // 8
constexpr int kHeadSize = kAttentionHeadSize;     // 128
constexpr int kRel = kAttentionRelative;          // 16
constexpr int kTaps = kMoeConvTaps;               // 4
constexpr int kPhysical = 24;
constexpr int kRank = 64;
constexpr std::uint32_t kVocab = 8;
constexpr int kSequences = 4;
constexpr std::uint32_t kContext = 64;
constexpr std::uint32_t kChunk = 8;

// f16 and bf16 bit patterns of the fixed magnitudes below.
constexpr std::uint16_t kF16TwoToMinus8 = 0x1C00U;   // 0.00390625
constexpr std::uint16_t kF16TwoToMinus11 = 0x1000U;  // 0.00048828125
constexpr std::uint16_t kBf16TwoToMinus8 = 0x3B80U;  // 0.00390625

int physical_block(int pass) {
    constexpr int start = 6, core = 12, loops = 3;
    if (pass < start) return pass;
    const int in_core = pass - start;
    if (in_core < core * loops) return start + in_core % core;
    return pass - core * (loops - 1);
}

// All 24 physical blocks share one copy of every matrix. That is what keeps this
// test at ~1 GB of device memory instead of the model's 15 GB: a forward does not
// care that two blocks hold the same bits, and both sides of an equivalence
// comparison use the same weights.
class SyntheticModel {
public:
    void build_sources() {
        std::uint32_t seed = 0x5eed1234U;
        q8_q_ = q8_matrix(kHeads * kHeadSize, kEmb, seed, 100);
        q8_k_ = q8_matrix(kKvHeads * kHeadSize, kEmb, seed, 100);
        q8_v_ = q8_matrix(kKvHeads * kHeadSize, kEmb, seed, 100);
        q8_rel_ = q8_matrix(kRel * kHeads, kEmb, seed, 20);
        q8_gate_ = q8_matrix(kHeads * kHeadSize, kEmb, seed, 100);
        q8_out_ = q8_matrix(kEmb, kHeads * kHeadSize, seed, 100);
        q8_emb_ = q8_matrix(kVocab, kEmb, seed, 100);
        q8_head_ = q8_matrix(kVocab, kEmb, seed, 100);
        router_ = f32(kExperts * kEmb, 0.02F, seed);
        selection_ = f32(kExperts, 0.002F, seed);
        norm_a_ = positive(kEmb, seed);
        norm_b_ = positive(kEmb, seed);
        norm_c_ = positive(kEmb, seed);
        ffn_norm_ = positive(kEmb, seed);
        emb_norm_ = positive(kEmb, seed);
        out_norm_ = positive(kEmb, seed);
        out_query_ = positive(kEmb, seed);
        ffn_query_ = positive(kEmb, seed);
        loop_query_ = f32(kEmb * kPhysical, 0.05F, seed);
        loop_kv_query_ = f32(kEmb * kPhysical, 0.05F, seed);
        attn_query1_ = positive(kEmb, seed);
        attn_query3_ = f32(kEmb * 3, 0.05F, seed);
        ffn_conv_ = f32(kEmb * kTaps, 0.5F, seed);
        post_conv_ = f32(kEmb * kTaps, 0.5F, seed);
        k_conv_ = f32(kKvHeads * kHeadSize * kTaps, 0.5F, seed);
        v_conv_ = k_conv_;
        q_clip_ = f32(kHeadSize * kHeads, 0.0F, seed);
        for (auto& value : q_clip_) value = 22.627416998F;
        rel_clip_ = f32(kRel * kHeads, 0.0F, seed);
        for (auto& value : rel_clip_) value = 8.0F;
        rel_bias_ = f32(kRel * kAttentionExtent, 0.002F, seed);
        sink_ = bf16(kHeads * kEmb, seed);
        k_dynamic_ = bf16(kTaps * kKvHeads * kEmb, seed);
        v_dynamic_ = k_dynamic_;
        ctl_down_ = f32(2 * kEmb * kRank, 0.02F, seed);
        ctl_gain_ = positive(kRank * kEmb, seed);
        ctl_forget_ = positive(kRank * kEmb, seed);
        expert_gate_up_ = q5_k_matrix(2 * kIntermediate, kEmb, kExperts, seed);
        expert_down_ = q8_matrix(kEmb, kIntermediate, seed, 100, kExperts);
    }

    // Every routed expert record as uploaded: one shared copy of the gate/up
    // and down matrices stands in for all 24 blocks.
    [[nodiscard]] std::uint64_t expert_bytes() const noexcept {
        return expert_gate_up_.size() + expert_down_.size();
    }

    [[nodiscard]] std::uint64_t upload_bytes() const noexcept {
        return q8_q_.size() + q8_k_.size() + q8_v_.size() + q8_rel_.size() + q8_gate_.size() +
               q8_out_.size() + q8_emb_.size() + q8_head_.size() +
               router_.size() * 4 + selection_.size() * 4 +
               (norm_a_.size() + norm_b_.size() + norm_c_.size() + ffn_norm_.size() +
                emb_norm_.size() + out_norm_.size() + out_query_.size() + ffn_query_.size() +
                loop_query_.size() + loop_kv_query_.size() + attn_query1_.size() +
                attn_query3_.size() + ffn_conv_.size() + post_conv_.size() + k_conv_.size() +
                v_conv_.size() + q_clip_.size() + rel_clip_.size() + rel_bias_.size() +
                ctl_down_.size() + ctl_gain_.size() + ctl_forget_.size()) * 4 +
               (sink_.size() + k_dynamic_.size() + v_dynamic_.size()) * 2 +
               expert_gate_up_.size() + expert_down_.size();
    }

    // `mapped_experts` uploads the expert matrices into mapped pinned memory, so
    // the CPU expert workers can read them through host pointers: that is what
    // the hybrid decode path needs.
    void upload(RuntimeDevice& device, RuntimeWeights& w, std::string& error,
                bool mapped_experts = false) {
        auto q = [&](const std::vector<std::byte>& bytes) { return up(device, bytes, error); };
        auto f = [&](const std::vector<float>& values) {
            return static_cast<const float*>(up(device, values, error));
        };
        auto b = [&](const std::vector<std::uint16_t>& values) {
            return static_cast<const std::uint16_t*>(up(device, values, error));
        };
        // One upload per source; every physical block points at the same copy.
        const void* q_q = q(q8_q_);
        const void* q_k = q(q8_k_);
        const void* q_v = q(q8_v_);
        const void* q_rel = q(q8_rel_);
        const void* q_gate = q(q8_gate_);
        const void* q_out = q(q8_out_);
        w.embedding = q(q8_emb_);
        w.output = q(q8_head_);
        w.embedding_norm = f(emb_norm_);
        w.output_norm = f(out_norm_);
        w.output_query = f(out_query_);
        w.loop_query = f(loop_query_);
        w.loop_kv_query = f(loop_kv_query_);
        const float* norm_a = f(norm_a_);
        const float* norm_b = f(norm_b_);
        const float* norm_c = f(norm_c_);
        const float* ffn_norm = f(ffn_norm_);
        const float* ffn_query = f(ffn_query_);
        const float* ffn_conv = f(ffn_conv_);
        const float* post_conv = f(post_conv_);
        const float* k_conv = f(k_conv_);
        const float* v_conv = f(v_conv_);
        const float* q_clip = f(q_clip_);
        const float* rel_clip = f(rel_clip_);
        const float* rel_bias = f(rel_bias_);
        const float* attn_query1 = f(attn_query1_);
        const float* attn_query3 = f(attn_query3_);
        const float* gate = f(router_);
        const float* bias = f(selection_);
        const float* ctl_down = f(ctl_down_);
        const float* ctl_gain = f(ctl_gain_);
        const float* ctl_forget = f(ctl_forget_);
        const std::uint16_t* sink = b(sink_);
        const std::uint16_t* k_dynamic = b(k_dynamic_);
        const std::uint16_t* v_dynamic = b(v_dynamic_);
        const auto* expert_gate_up = static_cast<const std::byte*>(up(device, expert_gate_up_, error, mapped_experts));
        const auto* expert_down = static_cast<const std::byte*>(up(device, expert_down_, error, mapped_experts));
        if (!error.empty()) return;
        w.core_begin = 6;
        w.core_end = 18;
        w.core_loops = 3;
        w.residual_block_size = 6;
        w.vocab = static_cast<int>(kVocab);
        w.eps = 1.0e-6F;
        w.softcap = 30.0F;
        w.beta = 4.0F;
        w.linear_beta = 4.0F;
        for (int visit = 0; visit < kAttentionVisits; ++visit) w.physical[visit] = physical_block(visit);
        for (int p = 0; p < kPhysical; ++p) {
            auto& layer = w.layer[p];
            // Same rule as the loader: the first logical pass of the block
            // decides whether its weights are a sliding-window set.
            const int pass = p < 18 ? p : p + 24;
            layer.sliding = (pass + 1) % 6 != 0;
            auto& a = layer.attention;
            a.q_norm = norm_a;
            a.k_norm = layer.sliding ? norm_a : norm_b;
            a.v_norm = layer.sliding ? norm_a : norm_c;
            a.q = q_q;
            a.k = q_k;
            a.v = q_v;
            a.rel = q_rel;
            a.gate = q_gate;
            a.output = q_out;
            a.sink = sink;
            // validate_weights() requires the dynamic taps to be null on a
            // sliding-window visit and present on a full one.
            a.k_dynamic = layer.sliding ? nullptr : k_dynamic;
            a.v_dynamic = layer.sliding ? nullptr : v_dynamic;
            a.k_conv = k_conv;
            a.v_conv = v_conv;
            a.post_conv = post_conv;
            a.q_clip = q_clip;
            a.rel_clip = rel_clip;
            a.rel_bias = rel_bias;
            // Block 0 has no attention residual query, exactly like the loader.
            layer.attn_query = p == 0 ? nullptr : (layer.sliding ? attn_query1 : attn_query3);
            layer.router = {gate, bias, 1.0F};
            layer.ffn_query = ffn_query;
            layer.ffn_norm = ffn_norm;
            layer.ffn_conv = ffn_conv;
            layer.experts.format = MoeExpertFormat::Q5K_Q8_0;
            layer.experts.gate_up = expert_gate_up;
            layer.experts.down = expert_down;
            layer.gate_up_bytes = static_cast<std::size_t>(2 * kIntermediate * (kEmb / 256)) *
                                  strata::kGgmlQ5_KBlockBytes;
            layer.down_bytes = static_cast<std::size_t>(kEmb) * (kIntermediate / 32) *
                               strata::kGgmlQ8_0BlockBytes;
            if (p >= w.core_begin && p < w.core_end) {
                const ControllerWeights c{ctl_down, ctl_gain, ctl_forget};
                for (auto& control : layer.control) control = c;
            }
        }
    }

private:
    // `mapped` follows the loader: only the two expert matrices are uploaded
    // mapped, and a mapped tensor is an expert record (`expert`), which is what
    // makes the all-VRAM device stream it into VRAM instead of pinning it.
    template <class T>
    static const void* up(RuntimeDevice& device, const std::vector<T>& source, std::string& error,
                          bool mapped = false) {
        const void* pointer = device.save_weight(source.data(), source.size() * sizeof(T), mapped, error, mapped);
        return pointer;
    }

    static std::vector<std::byte> q8_matrix(int rows, int columns, std::uint32_t& seed, int spread,
                                            int records = 1) {
        const std::size_t blocks = static_cast<std::size_t>(columns) / 32;
        std::vector<std::byte> out(static_cast<std::size_t>(rows) * blocks * 34U * static_cast<std::size_t>(records));
        for (std::size_t b = 0; b < out.size(); b += 34) {
            // Little-endian binary16 of 2^-8.
            out[b] = static_cast<std::byte>(kF16TwoToMinus8 & 0xffU);
            out[b + 1] = static_cast<std::byte>(kF16TwoToMinus8 >> 8U);
            for (int i = 0; i < 32; ++i) {
                const auto value = static_cast<int>(seed_step(seed) % static_cast<unsigned>(2 * spread + 1)) - spread;
                out[b + 2 + static_cast<std::size_t>(i)] =
                    static_cast<std::byte>(static_cast<std::int8_t>(value));
            }
        }
        return out;
    }

    static std::vector<std::byte> q5_k_matrix(int rows, int columns, int records, std::uint32_t& seed) {
        const std::size_t blocks = static_cast<std::size_t>(columns) / 256;
        std::vector<std::byte> out(static_cast<std::size_t>(records) * static_cast<std::size_t>(rows) * blocks * 176U);
        for (std::size_t b = 0; b < out.size(); b += 176) {
            out[b] = static_cast<std::byte>(kF16TwoToMinus11 & 0xffU);
            out[b + 1] = static_cast<std::byte>(kF16TwoToMinus11 >> 8U);
            out[b + 2] = std::byte{0};  // dmin = 0, so the quantized mins are inert
            out[b + 3] = std::byte{0};
            // Six-bit scales: groups 0..3 read low six bits of bytes 0..3 and
            // groups 4..7 borrow the high two bits; 1 everywhere means scale 1,
            // min 0 (dmin is zero anyway).
            for (std::size_t i = 0; i < 8; ++i) out[b + 4 + i] = std::byte{1};
            for (std::size_t i = 8; i < 12; ++i) out[b + 4 + i] = std::byte{0};
            for (std::size_t i = 0; i < 32; ++i) {
                out[b + 16 + i] = static_cast<std::byte>(seed_step(seed) & 0xffU);        // qh
            }
            for (std::size_t i = 0; i < 128; ++i) {
                out[b + 48 + i] = static_cast<std::byte>(seed_step(seed) & 0xffU);        // qs
            }
        }
        return out;
    }

    static std::vector<float> f32(std::size_t count, float scale, std::uint32_t& seed) {
        std::vector<float> out(count);
        for (auto& value : out) {
            const auto unit = static_cast<float>(seed_step(seed) % 2001U) / 1000.0F - 1.0F;  // [-1, 1]
            value = unit * scale;
        }
        return out;
    }

    static std::vector<float> positive(std::size_t count, std::uint32_t& seed) {
        std::vector<float> out(count);
        for (auto& value : out) value = 0.5F + static_cast<float>(seed_step(seed) % 1000U) / 1000.0F;
        return out;
    }

    static std::vector<std::uint16_t> bf16(std::size_t count, std::uint32_t&) {
        return std::vector<std::uint16_t>(count, kBf16TwoToMinus8);
    }

    static std::uint32_t seed_step(std::uint32_t& state) {
        state = state * 1664525U + 1013904223U;
        return state >> 8U;
    }

    std::vector<std::byte> q8_q_, q8_k_, q8_v_, q8_rel_, q8_gate_, q8_out_, q8_emb_, q8_head_;
    std::vector<float> router_, selection_, norm_a_, norm_b_, norm_c_, ffn_norm_, emb_norm_,
        out_norm_, out_query_, ffn_query_, loop_query_, loop_kv_query_, attn_query1_,
        attn_query3_, ffn_conv_, post_conv_, k_conv_, v_conv_, q_clip_, rel_clip_, rel_bias_,
        ctl_down_, ctl_gain_, ctl_forget_;
    std::vector<std::uint16_t> sink_, k_dynamic_, v_dynamic_;
    std::vector<std::byte> expert_gate_up_, expert_down_;
};

RuntimeOptions device_options(std::uint32_t sequences) {
    RuntimeOptions options{};
    options.device = 0;
    options.context = kContext;
    options.chunk = kChunk;
    options.sequences = sequences;
    options.expert_cache_gib = 0.0;
    options.cpu_threads = 0;
    options.snapshot_gib = 0.0;
    options.preload_experts = false;
    options.profile = false;
    return options;
}

void reset_slot(RuntimeDevice& device, int slot) {
    std::string error;
    if (!device.reset(slot, error)) throw std::runtime_error(error);
}

bool bits_equal(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::uint32_t argmax(std::span<const float> values) {
    return static_cast<std::uint32_t>(std::max_element(values.begin(), values.end()) - values.begin());
}

// Consumes tokens at the sequence's own position, one chunk at a time, and
// returns the logits of the last chunk.
std::vector<float> append_chunked(RuntimeDevice& device, const RuntimeWeights& w, int sequence,
                                  std::span<const std::uint32_t> tokens, std::string& error) {
    std::vector<float> final_logits;
    while (!tokens.empty()) {
        const auto n = std::min<std::size_t>(tokens.size(), kChunk);
        const bool last = n == tokens.size();
        std::vector<float> logits(last ? kVocab : 0U, 0.0F);
        const auto out = last ? std::span<float>(logits) : std::span<float>{};
        if (!device.forward_sequence(w, sequence, device.position(sequence), tokens.first(n), out, {}, error)) {
            throw std::runtime_error(error);
        }
        if (last) final_logits = std::move(logits);
        tokens = tokens.subspan(n);
    }
    return final_logits;
}

}  // namespace

// The step-3 and step-4 gate: a batched decode step must produce, for every row,
// the bits that appending that token to that sequence alone produces. Rows travel
// through the attention row form, the grouped expert projection and the
// per-sequence FFN conv history, so an addressing slip anywhere shows up here.
TEST_CASE("Inkling 2 device: a batched decode step is bit-identical to each sequence alone") {
    if (RuntimeDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    SyntheticModel model;
    model.build_sources();

    RuntimeDevice batched;
    RuntimeWeights batched_weights{};
    std::string error;
    auto batched_options = device_options(kSequences);
    REQUIRE(batched.initialize(batched_options, model.upload_bytes(), 0, error));
    model.upload(batched, batched_weights, error);
    REQUIRE(error.empty());
    std::array<std::size_t, 2> slots{};
    REQUIRE(batched.configure_experts(batched_weights, batched_options, slots, error));
    REQUIRE(batched.sequences() == kSequences);

    RuntimeDevice single;
    RuntimeWeights single_weights{};
    auto single_options = device_options(1);
    REQUIRE(single.initialize(single_options, model.upload_bytes(), 0, error));
    model.upload(single, single_weights, error);
    REQUIRE(error.empty());
    REQUIRE(single.configure_experts(single_weights, single_options, slots, error));

    constexpr int sequences = 3;
    const std::array<std::vector<std::uint32_t>, sequences> prompts{{
        {1, 2, 3, 4, 5, 6, 7, 1, 2, 3},
        {3, 1},
        {2, 0, 3, 3, 1, 0, 2, 1, 3, 0, 2, 3, 1},
    }};

    // Prefill every sequence on its own slot, then replay each prompt alone.
    std::array<std::vector<float>, sequences> fresh{};
    for (int s = 0; s < sequences; ++s) {
        reset_slot(batched, s);
        fresh[static_cast<std::size_t>(s)] =
            append_chunked(batched, batched_weights, s, prompts[static_cast<std::size_t>(s)], error);
        REQUIRE(fresh[static_cast<std::size_t>(s)].size() == kVocab);
        REQUIRE(batched.position(s) == static_cast<int>(prompts[static_cast<std::size_t>(s)].size()));
        reset_slot(single, 0);
        const auto alone = append_chunked(single, single_weights, 0, prompts[static_cast<std::size_t>(s)], error);
        REQUIRE(bits_equal(fresh[static_cast<std::size_t>(s)], alone));
    }

    // Teacher forcing: the batched run picks each step's tokens, and the
    // one-sequence device replays exactly those tokens.
    constexpr int steps = 4;
    std::array<std::vector<std::uint32_t>, sequences> taken{};
    std::vector<std::array<std::vector<float>, sequences>> step_logits;
    auto current = fresh;
    for (int step = 0; step < steps; ++step) {
        std::vector<int> rows;
        std::vector<int> positions;
        std::vector<std::uint32_t> ids;
        for (int s = 0; s < sequences; ++s) {
            const int row = (s + step) % sequences;
            rows.push_back(row);
            positions.push_back(batched.position(row));
            ids.push_back(argmax(current[static_cast<std::size_t>(row)]));
        }
        std::vector<float> logits(rows.size() * kVocab, 0.0F);
        REQUIRE(batched.forward_batch(batched_weights, positions, rows, ids, logits, error));
        std::array<std::vector<float>, sequences> row_logits{};
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto row = static_cast<std::size_t>(rows[i]);
            row_logits[row].assign(logits.begin() + static_cast<std::ptrdiff_t>(i * kVocab),
                                   logits.begin() + static_cast<std::ptrdiff_t>((i + 1) * kVocab));
            taken[row].push_back(ids[i]);
        }
        step_logits.push_back(row_logits);
        current = std::move(row_logits);
    }

    for (int s = 0; s < sequences; ++s) {
        const auto index = static_cast<std::size_t>(s);
        reset_slot(single, 0);
        const auto prefill = append_chunked(single, single_weights, 0, prompts[index], error);
        REQUIRE(bits_equal(prefill, fresh[index]));
        for (int step = 0; step < steps; ++step) {
            std::vector<float> logits(kVocab, 0.0F);
            const std::uint32_t token = taken[index][static_cast<std::size_t>(step)];
            REQUIRE(single.forward_sequence(single_weights, 0, single.position(0),
                                            std::span<const std::uint32_t>(&token, 1), logits, {}, error));
            REQUIRE(bits_equal(step_logits[static_cast<std::size_t>(step)][index], logits));
        }
        REQUIRE(batched.position(s) == static_cast<int>(prompts[index].size()) + steps);
    }

    // A one-row step of a secondary sequence must equal the contiguous path on
    // that sequence: the row form has to agree for sequence != 0 as well.
    {
        reset_slot(batched, 1);
        const auto prefill = append_chunked(batched, batched_weights, 1, prompts[0], error);
        const int row = 1;
        const int position = batched.position(1);
        const std::uint32_t token = argmax(prefill);
        std::vector<float> row_logits(kVocab, 0.0F);
        REQUIRE(batched.forward_batch(batched_weights, std::span<const int>(&position, 1),
                                      std::span<const int>(&row, 1),
                                      std::span<const std::uint32_t>(&token, 1), row_logits, error));
        reset_slot(single, 0);
        append_chunked(single, single_weights, 0, prompts[0], error);
        std::vector<float> single_logits(kVocab, 0.0F);
        REQUIRE(single.forward_sequence(single_weights, 0, single.position(0),
                                        std::span<const std::uint32_t>(&token, 1), single_logits, {}, error));
        REQUIRE(bits_equal(row_logits, single_logits));
    }

    // Refusals: a repeated sequence, a stale position and a short logits buffer
    // are rejected instead of corrupting a sequence.
    {
        const int row = 0;
        const int position = batched.position(0);
        const std::uint32_t token = 1;
        std::vector<float> logits(2 * kVocab, 0.0F);
        const int twice[2] = {0, 0};
        const int same[2] = {position, position};
        const std::uint32_t pair[2] = {token, token};
        REQUIRE(!batched.forward_batch(batched_weights, std::span<const int>(same, 2),
                                       std::span<const int>(twice, 2),
                                       std::span<const std::uint32_t>(pair, 2), logits, error));
        const int stale = 0;
        REQUIRE(!batched.forward_batch(batched_weights, std::span<const int>(&stale, 1),
                                       std::span<const int>(&row, 1),
                                       std::span<const std::uint32_t>(&token, 1),
                                       std::span<float>(logits).first(kVocab - 1), error));
        std::vector<float> one(kVocab, 0.0F);
        REQUIRE(!batched.forward_batch(batched_weights, std::span<const int>(&stale, 1),
                                       std::span<const int>(&row, 1),
                                       std::span<const std::uint32_t>(&token, 1), one, error));
    }
}

// The same gate on the real checkpoint, where the weights, the expert formats
// and the loop structure are the shipping ones. Three slots hold the same
// prompt; two of them advance in one batched step while the third appends the
// token alone, and all three must produce the same bits.
TEST_CASE("Inkling 2 runtime: a batched decode step matches a single append on the real checkpoint") {
    const char* model = std::getenv("STRATA_INKLING2_GGUF");
    if (model == nullptr || *model == '\0') SKIP("set STRATA_INKLING2_GGUF to run the Inkling 2 real-checkpoint batching check");
    if (Inkling2Runtime::device_count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    RuntimeOptions options{};
    options.context = 64;
    options.chunk = 8;
    options.sequences = 3;
    // The batched step never uses the CPU expert workers (they serve one-token
    // forwards), so the comparison does not need them either.
    options.cpu_threads = 0;
    options.snapshot_gib = 0.0;
    Inkling2Runtime runtime;
    const auto loaded = runtime.initialize(model, options);
    REQUIRE(loaded.ok());
    REQUIRE(runtime.slots() == 3);

    const std::vector<std::uint32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    for (int slot = 0; slot < 3; ++slot) {
        REQUIRE(runtime.reset(slot).ok());
        REQUIRE(runtime.append(slot, prompt).ok());
    }
    // Three sequences that consumed the same prompt hold the same state.
    const std::vector<float> prefill(runtime.logits(0).begin(), runtime.logits(0).end());
    REQUIRE(!prefill.empty());
    REQUIRE(bits_equal(prefill, runtime.logits(1)));
    REQUIRE(bits_equal(prefill, runtime.logits(2)));

    const auto token = argmax(prefill);
    const int rows[2] = {0, 1};
    const std::uint32_t tokens[2] = {token, token};
    REQUIRE(runtime.decode_batch(rows, tokens).ok());
    REQUIRE(runtime.append(2, std::span<const std::uint32_t>(&token, 1)).ok());
    REQUIRE(bits_equal(runtime.logits(0), runtime.logits(2)));
    REQUIRE(bits_equal(runtime.logits(1), runtime.logits(2)));
    REQUIRE(runtime.position(0) == prompt.size() + 1);
    REQUIRE(runtime.position(1) == prompt.size() + 1);
    REQUIRE(runtime.position(2) == prompt.size() + 1);
}

// The hybrid decode path has to batch as well: the CPU expert workers serve the
// whole step's routes, and every row must still carry the bits the GPU
// projection path produces for that row.
TEST_CASE("Inkling 2 device: a batched hybrid step is bit-identical to the GPU projection path") {
    if (RuntimeDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    SyntheticModel model;
    model.build_sources();
    std::string error;

    // Reference: the experts in VRAM, no CPU workers.
    RuntimeDevice plain;
    RuntimeWeights plain_weights{};
    auto plain_options = device_options(2);
    REQUIRE(plain.initialize(plain_options, model.upload_bytes(), 0, error));
    model.upload(plain, plain_weights, error);
    REQUIRE(error.empty());
    std::array<std::size_t, 2> slots{};
    REQUIRE(plain.configure_experts(plain_weights, plain_options, slots, error));

    // Hybrid: the same weights in mapped pinned memory, so every route is a CPU
    // route (the expert arena is empty) and the workers compute all of them.
    RuntimeDevice hybrid;
    RuntimeWeights hybrid_weights{};
    auto hybrid_options = device_options(2);
    REQUIRE(hybrid.initialize(hybrid_options, model.upload_bytes(), 0, error));
    model.upload(hybrid, hybrid_weights, error, /*mapped_experts=*/true);
    REQUIRE(error.empty());
    REQUIRE(hybrid.configure_experts(hybrid_weights, hybrid_options, slots, error));
    const std::vector<MoeExpertFormat> formats(kPhysical, MoeExpertFormat::Q5K_Q8_0);
    CpuExpertWorkers workers;
    REQUIRE(workers.start(8, hybrid.mailbox(), hybrid.mapped_experts(), formats, hybrid_weights.beta,
                          hybrid_weights.linear_beta, error));
    hybrid.set_hybrid(true);

    const std::vector<std::uint32_t> prompt{1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4};
    std::vector<std::vector<float>> prefill(4);
    for (int half = 0; half < 2; ++half) {
        RuntimeDevice& device = half == 0 ? plain : hybrid;
        const RuntimeWeights& weights = half == 0 ? plain_weights : hybrid_weights;
        for (int slot = 0; slot < 2; ++slot) {
            reset_slot(device, slot);
            prefill[static_cast<std::size_t>(half * 2 + slot)] = append_chunked(device, weights, slot, prompt, error);
        }
    }
    // The prefill ran on the GPU path in both runtimes, so the state is the same
    // before the batched step and only the step's projection path differs.
    REQUIRE(bits_equal(prefill[0], prefill[2]));
    REQUIRE(bits_equal(prefill[1], prefill[3]));

    const std::uint32_t token = argmax(prefill[0]);
    const int rows[2] = {0, 1};
    const std::uint32_t tokens[2] = {token, token};
    std::vector<int> positions;
    std::vector<int> sequence_rows;
    for (const int row : rows) {
        sequence_rows.push_back(row);
        positions.push_back(plain.position(row));
    }
    std::vector<float> plain_logits(2 * kVocab, 0.0F);
    REQUIRE(plain.forward_batch(plain_weights, positions, sequence_rows, tokens, plain_logits, error));

    std::vector<int> hybrid_positions;
    for (const int row : rows) hybrid_positions.push_back(hybrid.position(row));
    std::vector<float> hybrid_logits(2 * kVocab, 0.0F);
    workers.resume();
    const bool hybrid_ok = hybrid.forward_batch(hybrid_weights, hybrid_positions, sequence_rows, tokens,
                                                hybrid_logits, error);
    workers.pause();
    REQUIRE(hybrid_ok);
    // Both rows of both runs: the CPU-projected rows carry the GPU's bits.
    for (int row = 0; row < 2; ++row) {
        const auto from = static_cast<std::size_t>(row * kVocab);
        REQUIRE(bits_equal(std::span<const float>(plain_logits).subspan(from, kVocab),
                           std::span<const float>(hybrid_logits).subspan(from, kVocab)));
    }
    REQUIRE(workers.stats().routes > 0U);
}

// The batching claim in one number: aggregate tokens per second is rows / step
// cost. Prints the step cost for 1, 2 and 4 rows with the CPU expert workers
// serving the misses, which is what a multi-slot server runs.
TEST_CASE("Inkling 2 device: batched step cost with the CPU expert workers") {
    if (RuntimeDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    SyntheticModel model;
    model.build_sources();
    std::string error;
    RuntimeDevice device;
    RuntimeWeights weights{};
    auto options = device_options(kSequences);
    REQUIRE(device.initialize(options, model.upload_bytes(), 0, error));
    model.upload(device, weights, error, /*mapped_experts=*/true);
    REQUIRE(error.empty());
    std::array<std::size_t, 2> slots{};
    REQUIRE(device.configure_experts(weights, options, slots, error));
    const std::vector<MoeExpertFormat> formats(kPhysical, MoeExpertFormat::Q5K_Q8_0);
    CpuExpertWorkers workers;
    REQUIRE(workers.start(8, device.mailbox(), device.mapped_experts(), formats, weights.beta,
                          weights.linear_beta, error));
    device.set_hybrid(true);

    const std::vector<std::uint32_t> prompt{1, 2, 3, 4};
    for (int slot = 0; slot < kSequences; ++slot) {
        reset_slot(device, slot);
        append_chunked(device, weights, slot, prompt, error);
    }
    constexpr int kTimedSteps = 8;
    for (const int rows : {1, 2, 4}) {
        std::vector<int> sequence_rows;
        std::vector<int> positions;
        std::vector<std::uint32_t> tokens;
        for (int i = 0; i < rows; ++i) {
            sequence_rows.push_back(i);
            positions.push_back(device.position(i));
            tokens.push_back(1U);
        }
        std::vector<float> logits(static_cast<std::size_t>(rows * kVocab), 0.0F);
        // One warm-up step, then the timed ones (the worker handshake warms up).
        workers.resume();
        REQUIRE(device.forward_batch(weights, positions, sequence_rows, tokens, logits, error));
        const auto started = std::chrono::steady_clock::now();
        for (int step = 0; step < kTimedSteps; ++step) {
            for (std::size_t i = 0; i < positions.size(); ++i) {
                positions[i] = device.position(static_cast<int>(i));
            }
            REQUIRE(device.forward_batch(weights, positions, sequence_rows, tokens, logits, error));
        }
        workers.pause();
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        const double per_step_ms = seconds * 1000.0 / kTimedSteps;
        std::cout << "batched step rows=" << rows << ": " << per_step_ms << " ms/step, "
                  << (static_cast<double>(rows) / (per_step_ms / 1000.0)) << " tok/s aggregate, "
                  << (1.0 / (per_step_ms / 1000.0)) << " tok/s per request\n";
        for (const float value : logits) REQUIRE(std::isfinite(value));
    }
}

// The workspace is VRAM the expert arena cannot use, so it is pinned here: the
// footprint of a (span 0, N slots) configuration has to be the sum of the buffers
// that configuration actually uses. The FFN post-conv history is the one that got
// this wrong once (a stride that already counted the visits reserved 48x it), and
// that quarter of a GiB came straight out of the arena.
TEST_CASE("Inkling 2 device: the workspace reserves what the configuration uses") {
    if (RuntimeDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    constexpr std::uint32_t kFootprintChunk = 512;
    constexpr std::uint32_t kFootprintContext = 2048;
    constexpr std::uint32_t kFootprintSequences = 4;
    RuntimeOptions options{};
    options.device = 0;
    options.context = kFootprintContext;
    options.chunk = kFootprintChunk;
    options.sequences = kFootprintSequences;
    options.expert_cache_gib = 0.0;
    options.cpu_threads = 0;
    options.preload_experts = false;
    RuntimeDevice device;
    std::string error;
    // No weights: admission is decided before any tensor is uploaded.
    REQUIRE(device.initialize(options, 0, 0, error));
    const auto profile = device.profile();
    REQUIRE(profile.prefill_chunk_tokens == kFootprintChunk);
    const std::uint64_t page = profile.prefill_chunk_tokens;
    const std::uint64_t rows = page;                    // span 0: rows == page
    const std::uint64_t elements = rows * kEmb;
    const std::uint64_t visits = kAttentionVisits;
    const std::uint64_t sequences = kFootprintSequences;
    const std::uint64_t routes = rows * kMoeTop;
    const std::uint64_t expected =
        rows * 4U +                                     // ids
        elements * 4U * 4U +                            // current, other, bank_first, bank_last
        elements * 3U * 4U +                            // blocks[3]
        page * kEmb * 3U * 4U +                         // attn_inputs (chunk-sized)
        page * 3U * 64U * 4U +                          // rank
        static_cast<std::uint64_t>(kAttentionDecodeRows) * 200058U * 4U +  // logits staging
        visits * sequences * (kTaps - 1) * kEmb * 4U +  // FFN post-conv history, one stride per visit
        rows * kExperts * 4U +                          // router logits
        visits * routes * 4U +                          // route log
        routes * 4U +                                   // moe weights
        routes * kIntermediate * 4U +                   // moe situ
        routes * kEmb * 4U +                            // moe down
        static_cast<std::uint64_t>(kAttentionDecodeRows) * 4U +  // row -> sequence map
        static_cast<std::uint64_t>(kPhysical) * kExperts * 24U + // expert table (2 ptr + 2 float)
        routes * 24U +                                  // selected experts
        static_cast<std::uint64_t>(kPhysical) * kExperts +       // residency bytes
        4U +                                            // mailbox sequence
        kExperts * 24U +                                // MoE groups
        (1U + kMoeMaxRoutes) * 4U +                     // CPU route staging
        4U;                                             // CPU status word
    const auto actual = profile.workspace_bytes;
    std::cout << "workspace footprint at " << sequences << " slots, span 0: accounted "
              << actual << " B, expected " << expected << " B\n";
    // The hand-written sum above omits a few small buffers (route_list and
    // others; measured on SM75: accounted 118693068 B vs 117157996 B, 1.5 MB
    // apart). The regression this guards against was 0.24 GiB, so a 4 MiB
    // tolerance still catches any buffer reserved for an unused configuration.
    REQUIRE(actual >= expected);
    REQUIRE(actual - expected < 4ULL * 1024ULL * 1024ULL);
    // And the history really is per visit, not per visit squared.
    REQUIRE(actual < expected + visits * sequences * (kTaps - 1) * kEmb * 4U);
}

// Expert placement must not change a single bit. The same synthetic model runs
// twice: once with the mapped pinned copy and an empty arena (the layout every
// earlier build used, and the only one an 8 GiB card can hold) and once with the
// whole record set streamed into VRAM (what a 22 GB card gets, automatically).
// The logits have to match, and the all-VRAM device has to pin nothing, report
// every expert resident and have nothing to promote.
TEST_CASE("Inkling 2 device: all-VRAM expert placement is bit-identical and pins nothing") {
    if (RuntimeDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    SyntheticModel model;
    model.build_sources();
    const std::vector<std::uint32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9};
    std::vector<float> pinned_logits;
    {
        // Reference: the mapped pinned copy, no arena, so every route is read
        // over PCIe the way a card too small for the record set reads it.
        RuntimeDevice device;
        RuntimeWeights weights{};
        std::string error;
        auto options = device_options(1);
        options.vram_experts = VramExpertMode::Off;
        REQUIRE(device.initialize(options, model.upload_bytes(), model.expert_bytes(), error));
        REQUIRE(!device.vram_experts());
        model.upload(device, weights, error, /*mapped_experts=*/true);
        REQUIRE(error.empty());
        std::array<std::size_t, 2> slots{};
        REQUIRE(device.configure_experts(weights, options, slots, error));
        if (slots[0] + slots[1] != 0) {
            throw std::runtime_error("pinned layout got an arena of " + std::to_string(slots[0]) +
                                     " + " + std::to_string(slots[1]) + " slots with expert_cache_gib " +
                                     std::to_string(options.expert_cache_gib));
        }
        REQUIRE(device.profile().pinned_expert_bytes == model.expert_bytes());
        REQUIRE(device.profile().vram_expert_bytes == 0);
        reset_slot(device, 0);
        pinned_logits = append_chunked(device, weights, 0, prompt, error);
        REQUIRE(pinned_logits.size() == kVocab);
    }
    {
        // All-VRAM: the records are streamed into their final VRAM address at
        // load, in bounded chunks, and are the only copy from then on. The
        // page-sized chunk (8) splits the 9-token prompt into a grouped prefill
        // chunk and a single-token step, so both route resolutions read the
        // table's device pointers.
        RuntimeDevice device;
        RuntimeWeights weights{};
        std::string error;
        auto options = device_options(1);
        options.vram_experts = VramExpertMode::On;
        REQUIRE(device.initialize(options, model.upload_bytes(), model.expert_bytes(), error));
        REQUIRE(device.vram_experts());
        model.upload(device, weights, error, /*mapped_experts=*/true);
        REQUIRE(error.empty());
        std::array<std::size_t, 2> slots{};
        REQUIRE(device.configure_experts(weights, options, slots, error));
        // The record set is the resident copy: no slot is left to promote into.
        if (slots[0] + slots[1] != 0) {
            throw std::runtime_error("all-VRAM layout got an arena of " + std::to_string(slots[0]) +
                                     " + " + std::to_string(slots[1]) + " slots");
        }
        const auto profile = device.profile();
        REQUIRE(profile.pinned_expert_bytes == 0);
        REQUIRE(profile.vram_expert_bytes == model.expert_bytes());
        REQUIRE(profile.expert_cache_bytes == model.expert_bytes());
        for (int p = 0; p < kPhysical; ++p) {
            for (int e = 0; e < kExperts; ++e) REQUIRE(device.vram_resident(p, e));
        }
        // Nothing can be promoted: a plan over the resident set is refused
        // rather than copying a record onto its own slot.
        const strata::ExpertPromotion promotion{0, 0U, 1U, 0U, -1, 0U};
        REQUIRE(!device.promote(weights, std::span<const strata::ExpertPromotion>(&promotion, 1), error));
        REQUIRE(error.find("already in VRAM") != std::string::npos);
        error.clear();
        reset_slot(device, 0);
        const auto vram_logits = append_chunked(device, weights, 0, prompt, error);
        REQUIRE(bits_equal(pinned_logits, vram_logits));
    }
}
