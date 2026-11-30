#include "strata/models/inkling2/inkling2_runtime.hpp"

#include "inkling2_cpu_workers.hpp"
#include "inkling2_runtime_device.hpp"
#include "strata/models/inkling2/inkling2_prefill_span.hpp"
#include "strata/models/inkling2/inkling2_sparse.hpp"
#include "strata/engine/expert_frequency.hpp"
#include "strata/models/inkling2/inkling2_checkpoint.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string_view>
#include <utility>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace strata::inkling2 {
namespace {

ValidationResult failure(std::string message) {
    ValidationResult result;
    result.errors.push_back(std::move(message));
    return result;
}

class ReadOnlyMap {
public:
    ReadOnlyMap() = default;
    ReadOnlyMap(const ReadOnlyMap&) = delete;
    ReadOnlyMap& operator=(const ReadOnlyMap&) = delete;
    ~ReadOnlyMap() { if (data_) munmap(const_cast<std::byte*>(data_), size_); }

    bool open(const std::string& path, std::uint64_t expected, std::string& error) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            error = "open " + path + ": " + std::strerror(errno);
            return false;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 0 ||
            static_cast<std::uint64_t>(st.st_size) != expected) {
            close(fd);
            error = "Inkling 2: could not verify size of " + path;
            return false;
        }
        size_ = static_cast<std::size_t>(expected);
        void* ptr = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        const int map_errno = errno;
        close(fd);
        if (ptr == MAP_FAILED) {
            error = "mmap " + path + ": " + std::strerror(map_errno);
            return false;
        }
        data_ = static_cast<const std::byte*>(ptr);
        return true;
    }
    const std::byte* at(std::uint64_t offset) const noexcept { return data_ + offset; }

private:
    const std::byte* data_{};
    std::size_t size_{};
};

bool supports_cuda_profile(const Inkling2Config& c) {
    // S4/S5 specialize for these dimensions, visits and attention constants.
    // The S1 reader deliberately accepts shape-reduced GGUF fixtures and
    // other internally consistent layouts; reject them before any CUDA work.
    if (c.logical_block_count != kAttentionVisits || c.embedding_length != kAttentionEmbedding ||
        c.shortconv_l_cache != kMoeConvTaps || c.expert_count != kMoeExperts ||
        c.expert_used_count != kMoeTop || c.expert_feed_forward_length != kMoeIntermediate ||
        c.key_length != kAttentionHeadSize || c.value_length != kAttentionHeadSize ||
        c.key_length_swa != kAttentionHeadSize || c.value_length_swa != kAttentionHeadSize ||
        c.num_loops != 3 || c.loop_core_start != 6 || c.loop_core_end != 18 || c.loop_gate_rank != 64 ||
        c.attn_res_block_size != 6 || c.attention_relative_length != kAttentionRelative ||
        c.sliding_window != kAttentionExtent || c.attention_relative_extent != kAttentionExtent ||
        c.vocab_size_unpadded > 200058U || c.final_logit_softcapping <= 0.0 ||
        static_cast<float>(c.rms_norm_eps) != 1.0e-6F ||
        static_cast<float>(c.attention_qk_clip) != 22.627416998F ||
        static_cast<float>(c.attention_relative_clip) != 8.0F ||
        static_cast<float>(c.attention_log_scale_alpha) != 0.1F || c.attention_log_scale_floor != 8192U) return false;
    for (int v = 0; v < kAttentionVisits; ++v) {
        if (c.head_count[v] != kAttentionHeads || c.head_count_kv[v] != kAttentionKvHeads ||
            c.sliding_window_pattern[v] != ((v + 1) % 6 != 0)) return false;
    }
    return true;
}

enum class WeightTier { Device, Embedding, Expert };

// Use the same placement classification for admission and upload. The GGUF
// reader has already rejected missing or unexpected tensors.
WeightTier weight_tier(std::string_view name) {
    if (name == "token_embd.weight") return WeightTier::Embedding;
    if (name.ends_with(".ffn_gate_up_exps.weight") || name.ends_with(".ffn_down_exps.weight"))
        return WeightTier::Expert;
    return WeightTier::Device;
}

std::uint64_t spine_bytes(const Inkling2Checkpoint& checkpoint) {
    std::uint64_t bytes = 0;
    for (const auto& tensor : checkpoint.tensors) {
        if (weight_tier(tensor.name) == WeightTier::Device) bytes += tensor.bytes;
    }
    return bytes;
}

// Every routed expert record, as stored: the number the all-VRAM admission
// compares against the card (docs/models/inkling2.md).
std::uint64_t expert_bytes(const Inkling2Checkpoint& checkpoint) {
    std::uint64_t bytes = 0;
    for (const auto& tensor : checkpoint.tensors) {
        if (weight_tier(tensor.name) == WeightTier::Expert) bytes += tensor.bytes;
    }
    return bytes;
}

// Bind validated roles once. The embeddings are mapped pinned host memory and
// the scales and routers live on the GPU; the expert records are mapped pinned
// memory too unless the device admitted all-VRAM mode, in which case save_weight
// streams them into VRAM and keeps no host copy.
bool load_weights(RuntimeDevice& device, const Inkling2Checkpoint& checkpoint,
                  const ReadOnlyMap& map, RuntimeWeights& weights, std::string& error) {
    const auto& c = checkpoint.config;
    auto save = [&](std::string_view name) -> const void* {
        if (!error.empty()) return nullptr;
        const auto* tensor = checkpoint.find(name);
        if (!tensor) {
            error = "Inkling 2: missing validated tensor " + std::string(name);
            return nullptr;
        }
        const auto tier = weight_tier(name);
        const auto* ptr = device.save_weight(map.at(tensor->absolute_offset), tensor->bytes,
                                             tier != WeightTier::Device, error, tier == WeightTier::Expert);
        if (!ptr) error = tensor->name + ": " + error;
        return ptr;
    };
    auto f32 = [&](std::string_view name) { return static_cast<const float*>(save(name)); };
    // Decode reads one embedding row per token: keep the table (~0.5 GB) in
    // mapped pinned RAM and give the VRAM to the expert cache.
    weights.embedding = save("token_embd.weight");
    weights.output = save("output.weight");
    weights.embedding_norm = f32("token_embd_norm.weight");
    weights.output_norm = f32("output_norm.weight");
    weights.output_query = f32("output_res_query.weight");
    weights.loop_query = f32("loop_res_query.weight");
    weights.loop_kv_query = f32("loop_kv_res_query.weight");
    weights.core_begin = static_cast<int>(c.loop_core_start);
    weights.core_end = static_cast<int>(c.loop_core_end);
    weights.core_loops = static_cast<int>(c.num_loops);
    weights.residual_block_size = static_cast<int>(c.attn_res_block_size);
    weights.vocab = static_cast<int>(c.vocab_size_unpadded);
    weights.eps = static_cast<float>(c.rms_norm_eps);
    weights.softcap = static_cast<float>(c.final_logit_softcapping);
    weights.beta = static_cast<float>(c.situ_beta);
    weights.linear_beta = static_cast<float>(c.situ_linear_beta);
    for (std::uint32_t v = 0; v < c.logical_block_count; ++v) {
        weights.physical[v] = static_cast<int>(c.physical_block(v).value());
    }
    for (std::uint32_t p = 0; p < c.block_count && error.empty(); ++p) {
        auto& w = weights.layer[p];
        const auto prefix = "blk." + std::to_string(p) + ".";
        auto gpu = [&](const char* n) { return save(prefix + n); };
        auto f = [&](const char* n) { return f32(prefix + n); };
        auto bf = [&](const char* n) { return static_cast<const std::uint16_t*>(gpu(n)); };
        auto& a = w.attention;
        w.sliding = c.sliding_window_pattern[c.first_logical_pass(p).value()];
        if (w.sliding) {
            a.q_norm = a.k_norm = a.v_norm = f("attn_norm.weight");
        } else {
            a.q_norm = f("attn_q_inp_norm.weight");
            a.k_norm = f("attn_k_inp_norm.weight");
            a.v_norm = f("attn_v_inp_norm.weight");
            a.k_dynamic = bf("attn_k_conv_proj.weight");
            a.v_dynamic = bf("attn_v_conv_proj.weight");
        }
        a.q = gpu("attn_q.weight");
        a.k = gpu("attn_k.weight");
        a.v = gpu("attn_v.weight");
        a.rel = gpu("attn_rel.weight");
        a.gate = gpu("attn_gate.weight");
        a.output = gpu("attn_output.weight");
        a.sink = bf("attn_sink_proj.weight");
        a.k_conv = f("attn_k_conv.weight");
        a.v_conv = f("attn_v_conv.weight");
        a.post_conv = f("attn_post_conv.weight");
        a.q_clip = f("attn_q_clip.weight");
        a.rel_clip = f("attn_rel_clip.weight");
        a.rel_bias = f("attn_rel_bias.weight");
        if (p != 0) w.attn_query = f("attn_res_query.weight");
        w.ffn_query = f("ffn_res_query.weight");
        w.ffn_norm = f("ffn_norm.weight");
        w.ffn_conv = f("ffn_post_conv.weight");
        w.router = {f("ffn_gate_inp.weight"), f("exp_probs_b.bias"),
                    static_cast<float>(c.expert_weights_scale)};
        w.experts.gate_up = save(prefix + "ffn_gate_up_exps.weight");
        w.experts.down = save(prefix + "ffn_down_exps.weight");
        if (const auto* t = checkpoint.find(prefix + "ffn_gate_up_exps.weight")) w.gate_up_bytes = t->bytes / c.expert_count;
        if (const auto* t = checkpoint.find(prefix + "ffn_down_exps.weight")) w.down_bytes = t->bytes / c.expert_count;
        if (c.expert_quant[p] == Inkling2ExpertQuant::Nvfp4) {
            w.experts.format = MoeExpertFormat::Nvfp4;
            w.experts.gate_up_scales = f("ffn_gate_up_exps.scale");
            w.experts.down_scales = f("ffn_down_exps.scale");
        } else {
            w.experts.format = MoeExpertFormat::Q5K_Q8_0;
        }
        if (p >= c.loop_core_start && p < c.loop_core_end) {
            constexpr const char* branch[] = {"loop_attn", "loop_k", "loop_v", "loop_mlp"};
            for (std::size_t j = 0; j < w.control.size(); ++j) {
                const std::string base = prefix + branch[j];
                w.control[j] = {f32(base + "_down.weight"), f32(base + "_gain.weight"),
                                f32(base + "_forget.weight")};
            }
        }
    }
    return error.empty();
}

// Operator overrides of the expert-cache options (docs/models/inkling2.md).
bool apply_environment(RuntimeOptions& o, std::string& error) {
    auto number = [&](const char* name, double& value, double lo, double hi, bool integral = false) {
        const char* text = std::getenv(name);
        if (text && *text) {
            char* end{};
            value = std::strtod(text, &end);
            if (end == text || *end != '\0') value = -std::numeric_limits<double>::infinity();
        }
        if (!(value >= lo && value <= hi) || (integral && std::trunc(value) != value)) {
            error = std::string(name) + (integral ? " must be an integer in [" : " must be a number in [") +
                    std::to_string(lo) + ", " + std::to_string(hi) + "]";
            return false;
        }
        return true;
    };
    auto flag = [&](const char* name, bool& value) {
        double v = value ? 1.0 : 0.0;
        if (!number(name, v, 0.0, 1.0, true)) return false;
        value = v != 0.0;
        return true;
    };
    auto count = [&](const char* name, std::uint32_t& value, double hi) {
        double v = value;
        if (!number(name, v, 0.0, hi, true)) return false;
        value = static_cast<std::uint32_t>(v);
        return true;
    };
    // A string, not a number: the guidance is `0`, `adaptive` or `fixed:<w>`.
    auto loopcd = [&] {
        const char* text = std::getenv("STRATA_INKLING2_LOOPCD");
        if (text == nullptr) return true;
        auto spec = parse_loopcd_spec(text);
        if (!spec.ok()) {
            error = "STRATA_INKLING2_LOOPCD: " + spec.errors.front();
            return false;
        }
        o.loopcd = spec.value;
        return true;
    };
    return number("STRATA_INKLING2_VRAM_HEADROOM_GIB", o.vram_headroom_gib, 0.0, 64.0) &&
           number("STRATA_INKLING2_EXPERT_CACHE_GIB", o.expert_cache_gib, -1.0, 1024.0) &&
           count("STRATA_INKLING2_PROMOTE_DECODE", o.decode_promotions, 4096) &&
           count("STRATA_INKLING2_PROMOTE_PREFILL", o.prefill_promotions, 4096) &&
           number("STRATA_INKLING2_CACHE_DECAY", o.cache_decay, 1e-6, 1.0) &&
           count("STRATA_INKLING2_CPU_THREADS", o.cpu_threads, 64) &&
           number("STRATA_INKLING2_SNAPSHOT_GIB", o.snapshot_gib, 0.0, 64.0) &&
           [&] {
               const char* text = std::getenv("STRATA_INKLING2_VRAM_EXPERTS");
               if (!text || !*text) return true;
               if (parse_vram_expert_mode(text, o.vram_experts)) return true;
               error = std::string("STRATA_INKLING2_VRAM_EXPERTS must be auto, on or off, not '") +
                       text + "'";
               return false;
           }() &&
           flag("STRATA_INKLING2_GROUPED_PREFILL", o.grouped_prefill) &&
           flag("STRATA_INKLING2_PRELOAD", o.preload_experts) &&
           flag("STRATA_INKLING2_TC_EXPERTS", o.tensor_core_experts) &&
           number("STRATA_INKLING2_STAGING_GIB", o.staging_gib, 0.0, 64.0) &&
           count("STRATA_INKLING2_LEND_TAILS", o.lend_page_tails, 4294967295.0) &&
           count("STRATA_INKLING2_STAGE_SYNC", o.stage_sync, 1) &&
           flag("STRATA_INKLING2_PROFILE", o.profile) &&
           count("STRATA_INKLING2_PREFILL_SPAN", o.prefill_span, 65535) &&
           count("STRATA_INKLING2_SPARSE_TOPK", o.sparse_top_pages, kSparseMaxTopPages) &&
           flag("STRATA_INKLING2_KV4", o.kv4) &&
           flag("STRATA_INKLING2_SPARSE", o.sparse) && loopcd() &&
           flag("STRATA_INKLING2_SPEC", o.speculation) &&
           flag("STRATA_INKLING2_SPEC_EXACT", o.spec_exact);
}

std::vector<ExpertLayerSpec> expert_layers(const RuntimeWeights& w) {
    std::vector<ExpertLayerSpec> layers(w.layer.size());
    for (std::size_t p = 0; p < layers.size(); ++p) {
        std::uint32_t passes = 0;
        for (const int phys : w.physical) passes += phys == static_cast<int>(p);
        layers[p] = {static_cast<std::uint32_t>(kMoeExperts), static_cast<std::uint32_t>(kMoeTop),
                     w.layer[p].experts.format == MoeExpertFormat::Nvfp4 ? 0U : 1U, passes};
    }
    return layers;
}

}  // namespace

struct Inkling2Runtime::State {
    // Declared after `device`: the workers are joined before the device
    // frees the mailbox and records they read.
    RuntimeDevice device;
    CpuExpertWorkers workers;
    RuntimeWeights weights{};
    RuntimeOptions options;
    PrefillSpanPlan plan;
    ExpertFrequencyCache cache;
    std::vector<ExpertPromotion> promotions;
    std::uint64_t expert_uses{};
    std::uint64_t expert_vram_uses{};
    std::vector<double> token_weight;
    double residency_ms{};
    // The arena slots a prefill page borrows as its staging ring, and whether it
    // holds the borrow now. The cache hands over the highest-indexed slots of
    // each record class for the page and takes them back -- empty, still scored --
    // for decode, so decode sees the arena it would have with staging off.
    std::array<std::size_t, 2> staged_slots{};
    bool staged_now{};
    std::vector<ExpertSlotRelease> released;
    bool begin_staging(std::string& error) {
        auto& s = *this;
        if (s.staged_now || s.staged_slots[0] + s.staged_slots[1] == 0) return true;
        // A promotion copy in flight may be writing a slot the ring is about to
        // take: land it and let its activation happen before the slots change
        // hands, or the activation would resurrect a resident in the ring.
        bool idle{};
        if (!s.device.wait_promotions(error) || !s.device.promotions_idle(idle, error)) return false;
        if (!idle) {
            error = "Inkling 2: expert copies still in flight before a staging page";
            return false;
        }
        s.released.clear();
        const std::array<std::size_t, 2> counts{s.staged_slots[0], s.staged_slots[1]};
        s.cache.reserve_slots(counts, s.released);
        if (!s.device.drop_slots(s.released, error) || !s.device.begin_staging(error)) return false;
        s.staged_now = true;
        return true;
    }
    // Hand the borrow back. `refill` plans a promotion wave into the slots that
    // were just released: they come back empty, and a decode step promotes only
    // eight records per token, so without this a prompt would leave the arena it
    // lent out half empty for dozens of tokens. The copies go on the device's
    // copy stream, so they land under the first decode steps.
    bool end_staging(bool refill, std::string& error) {
        if (!staged_now) return true;
        staged_now = false;
        device.end_staging();
        cache.release_slots();
        if (!refill || released.empty()) return true;
        // Land the last page's promotions first: promote() refuses to start while
        // copies are in flight, and the refill is worth the few milliseconds.
        bool idle{};
        if (!device.wait_promotions(error) || !device.promotions_idle(idle, error) || !idle) return true;
        promotions.clear();
        cache.plan(released.size(), promotions);
        released.clear();
        if (!device.promote(weights, promotions, error)) return false;
        // Land them before the caller's first decode step: a decode step only
        // promotes eight records per token, so a prompt that walked away with the
        // arena warm would lose the first dozens of tokens to mapped reads (the
        // CPU workers in the hybrid path). Two hundred milliseconds of prompt
        // latency buys that back.
        if (!device.wait_promotions(error) || !device.promotions_idle(idle, error)) return false;
        return true;
    }
    void end_staging() noexcept {
        if (!staged_now) return;
        staged_now = false;
        device.end_staging();
        cache.release_slots();
    }
    // Count the chunk's routed uses, then plan the next promotions if the
    // previous batch has landed. Residency only changes between forwards.
    // `budget` is how many expert records this step may plan to promote.
    bool update_residency(std::uint32_t budget, std::string& error) {
        auto& s = *this;
        int tokens = 0;
        const auto routes = s.device.last_routes(tokens);
        if (tokens == 0) return true;
        // Decay first, then weigh token t of the chunk as if it had been
        // observed in order: decay^(tokens - 1 - t).
        s.cache.end_tokens(static_cast<std::uint32_t>(tokens));
        token_weight.resize(static_cast<std::size_t>(tokens));
        double weight = 1.0;
        for (int t = tokens - 1; t >= 0; --t, weight *= s.options.cache_decay) token_weight[static_cast<std::size_t>(t)] = weight;
        for (int v = 0; v < kAttentionVisits; ++v) {
            const int p = s.weights.physical[v];
            for (int i = 0; i < tokens * kMoeTop; ++i) {
                const int e = routes[static_cast<std::size_t>(v * tokens * kMoeTop + i)];
                s.cache.observe(p, static_cast<std::uint32_t>(e), token_weight[static_cast<std::size_t>(i / kMoeTop)]);
                ++s.expert_uses;
                s.expert_vram_uses += s.device.vram_resident(p, e) ? 1U : 0U;
            }
        }
        // All-VRAM: the uses above are the whole residency story. Nothing can
        // be promoted, and the cache has no capacity to plan into.
        if (s.vram_experts) return true;
        bool idle{};
        if (!s.device.promotions_idle(idle, error)) return false;
        if (!idle) return true;
        s.promotions.clear();
        s.cache.plan(budget, s.promotions);
        return s.device.promote(s.weights, s.promotions, error);
    }

    // The DSpark drafter (speculation only): owns its weights, its context K/V
    // and the verify step's scratch.
    std::unique_ptr<MtpDevice> drafter;
    // Per slot (RuntimeOptions::sequences): [slots][vocab] logits, the position
    // each slot has consumed, and whether a slot's logits row belongs to it. A
    // reset or a restore makes that slot's logits stale and logits(slot) hides
    // them. batch_logits stages one decode_batch step's rows before they are
    // scattered into `logits`.
    std::vector<float> logits;
    bool vram_experts{};  // the whole record set lives in VRAM (no cache, no workers)
    std::vector<float> batch_logits;
    // LoopCD: the reference logits and guidance weight of each slot's last
    // forward, so first_loop_logits(slot) answers without a second device call.
    std::vector<float> loopcd_logits;
    std::vector<float> loopcd_weights;
    std::vector<std::uint32_t> slot_position;
    std::vector<char> slot_logits_valid;
    std::size_t tap_rows{};
    // Rows the last forward wrote to the tap buffer (a page, a verify's width).
    std::size_t last_tap_rows{};
    bool failed{};
};

Inkling2Runtime::Inkling2Runtime() = default;
Inkling2Runtime::~Inkling2Runtime() = default;
int Inkling2Runtime::device_count() noexcept { return RuntimeDevice::count(); }

ValidationResult Inkling2Runtime::initialize(const std::string& gguf, const RuntimeOptions& options) {
    if (state_) return failure("Inkling 2 runtime is already initialized");
    if (options.device < 0 || options.device >= device_count()) {
        return failure("Inkling 2 requires an available CUDA device (SM75 or newer)");
    }
    if (options.context == 0 || options.chunk == 0 || options.chunk > kMoeMaxBatch) {
        return failure("Inkling 2: invalid context or prefill chunk capacity");
    }
    if (options.sequences == 0 || options.sequences > static_cast<std::uint32_t>(kAttentionMaxSequences)) {
        return failure("Inkling 2: sequences must be between 1 and " +
                       std::to_string(kAttentionMaxSequences));
    }
    const auto checkpoint = open_inkling2_checkpoint(gguf);
    if (!checkpoint.ok()) return {checkpoint.errors};
    const auto& c = checkpoint.value.config;
    if (!supports_cuda_profile(c)) return failure("Inkling 2 GGUF does not match the Mini CUDA profile");
    if (options.context > c.context_length) {
        return failure("Inkling 2 context exceeds the checkpoint limit of " + std::to_string(c.context_length));
    }
    auto state = std::make_unique<State>();
    state->options = options;
    state->options.chunk = std::min(options.chunk, options.context);
    // Each step records its name in `stage`, and a failure that set no message
    // of its own is reported *as* its stage. The name deliberately does not go
    // into `error` while the step runs: several steps treat a non-empty `error`
    // as "a previous call already failed" (load_weights skips every save once it
    // is set), so seeding it made the step that reads it fail by construction.
    std::string error;
    std::string stage = "environment";
    auto step = [&stage](const char* name) { stage = name; };
    auto fail = [&error, &stage]() {
        if (error.empty()) error = "Inkling 2 initialize: " + stage;
        return failure(std::move(error));
    };
    if (!apply_environment(state->options, error)) return fail();
    // A staged prefill page amortizes the records it copies over the page, so a
    // page is what staging wants: with staging on and no page asked for, use
    // 4,096 tokens (the page every measurement in
    // docs/models/inkling2-moe-tensor-core.md used), clamped to a whole number of
    // chunks inside the context. Asked-for spans are left alone, including one
    // pinned to the chunk ("no page"); speculation keeps its own shape.
    if (state->options.prefill_span == 0 && state->options.staging_gib > 0.0 && state->options.chunk > 1 &&
        state->options.context >= 2048 && !state->options.speculation) {
        const auto chunk = state->options.chunk;
        auto page = std::min<std::uint32_t>(4096U, state->options.context);
        page -= page % chunk;
        if (page > chunk) state->options.prefill_span = page;
    }
    // The visit-major page must be whole chunks; see
    // docs/models/inkling2-prefill-span.md. Checked against the requested chunk
    // first, so a bad shape fails before any VRAM is allocated.
    const auto requested = plan_prefill_span({state->options.chunk, state->options.prefill_span,
                                              state->options.context});
    if (!requested.ok()) return {requested.errors};
    std::array<std::size_t, 2> slots{};
    ReadOnlyMap map;
    // Speculation comes first: its refusals, its drafter file, and the device
    // bytes the drafter will take. The drafter is created after the spine and
    // before the expert arena, so those bytes have to be out of the arena's and
    // out of all-VRAM mode's budget *before* the device admits a page -- and the
    // load itself has to wait for the target head the drafter borrows.
    if (state->options.speculation) {
        if (state->options.prefill_span != 0) {
            return failure("Inkling 2: speculation needs the chunked prefill path; unset "
                           "STRATA_INKLING2_PREFILL_SPAN or turn --speculative off");
        }
        // Staging is on by default; speculation simply turns the default off.
        // Only a staging budget the caller asked for by name is a conflict.
        if (state->options.staging_gib > 0.0) {
            const char* asked = std::getenv("STRATA_INKLING2_STAGING_GIB");
            if (!asked || !*asked) state->options.staging_gib = 0.0;
        }
        if (state->options.staging_gib > 0.0) {
            return failure("Inkling 2: speculation needs the chunked prefill path, so there is no "
                           "staged page to loan it; unset STRATA_INKLING2_STAGING_GIB or turn --speculative off");
        }
        if (state->options.sparse) {
            return failure("Inkling 2: speculative decoding cannot use the sparse full-attention paging "
                           "(STRATA_INKLING2_SPARSE): a verify's rows must read the pages a one-token "
                           "forward reads, which paging does not guarantee; turn one off");
        }
        if (state->options.loopcd.enabled()) {
            return failure("Inkling 2: speculative decoding cannot carry LoopCD guidance (--loopcd): "
                           "the guidance reweights the logits a draft is accepted against, so the "
                           "verify would not compare like with like; turn one off");
        }
        const char* env = std::getenv("STRATA_INKLING2_MTP");
        if (state->options.mtp_path.empty() && env != nullptr && *env != '\0') state->options.mtp_path = env;
        if (state->options.mtp_path.empty()) {
            return failure("Inkling 2: speculation needs the drafter file (STRATA_INKLING2_MTP)");
        }
        state->options.reserved_bytes = mtp_device_bytes_estimate(state->options.context);
    }
    step("open the checkpoint");
    if (!map.open(gguf, checkpoint.value.file_size, error)) return fail();
    step("allocate the device buffers");
    if (!state->device.initialize(state->options, spine_bytes(checkpoint.value),
                                  expert_bytes(checkpoint.value), error)) return fail();
    step("load the weights");
    if (!load_weights(state->device, checkpoint.value, map, state->weights, error)) return fail();
    if (state->options.speculation) {
        auto drafter_file = load_mtp_checkpoint(state->options.mtp_path);
        if (!drafter_file.ok()) return {drafter_file.errors};
        state->drafter = std::make_unique<MtpDevice>();
        std::string drafter_error;
        if (!state->drafter->initialize(drafter_file.value, state->weights.output, state->weights.vocab,
                                        static_cast<int>(state->options.context), state->device.stream(),
                                        drafter_error)) {
            return failure("Inkling 2 drafter: " + drafter_error);
        }
        // The arena and all-VRAM were sized against the estimate; a drafter that
        // outgrew it has taken bytes the placement counted as free.
        if (state->drafter->vram_bytes() > state->options.reserved_bytes) {
            return failure("Inkling 2 drafter: " +
                           std::to_string(state->drafter->vram_bytes() >> 20) +
                           " MiB of device memory, more than the " +
                           std::to_string(state->options.reserved_bytes >> 20) +
                           " MiB reserved for it before the expert placement was decided");
        }
    }

    // The expert arena is whatever VRAM is left once everything the runtime
    // must keep is allocated, so the drafter above has to exist before the arena
    // is sized: its weights come out of the arena, not out of the reserve.
    step("configure the expert arena");
    if (!state->device.configure_experts(state->weights, state->options, slots, error)) return fail();

    // The VRAM budget may have shrunk the chunk, so the page is re-derived from
    // the chunk the device actually admitted. Halving keeps a whole number of
    // chunks whole; a span that no longer divides is clamped down rather than
    // silently dropped off a chunk boundary.
    if (state->options.prefill_span != 0) {
        auto page = static_cast<std::uint32_t>(state->options.chunk);
        auto span_tokens = state->options.prefill_span;
        if (span_tokens % page != 0) span_tokens -= span_tokens % page;
        if (span_tokens <= page) span_tokens = 0;
        const auto admitted = plan_prefill_span({page, span_tokens, state->options.context});
        if (!admitted.ok()) return {admitted.errors};
        state->options.prefill_span = span_tokens;
        state->plan = admitted.value;
    } else {
        state->plan = requested.value;
    }
    // The whole record set in VRAM needs no cache, no promotion and no CPU
    // workers: every expert is resident from the first forward, and a record
    // address is a device pointer the host cannot read.
    state->vram_experts = state->device.vram_experts();
    if (state->vram_experts) state->options.cpu_threads = 0;
    state->staged_slots = state->device.staged_slots();
    const auto layers = expert_layers(state->weights);
    step("configure the residency plan");
    if (auto configured = state->cache.configure(layers, slots, {state->options.cache_decay, 1.0, 0.5});
        !configured.ok()) {
        if (configured.errors.empty()) configured.errors.emplace_back("Inkling 2 initialize: " + stage);
        return configured;
    }
    if (!state->vram_experts && state->options.preload_experts && slots[0] + slots[1] > 0) {
        // Startup prior: a looped layer is read once per pass, so fill the
        // arena with whole layers in order of passes per token. The tiny
        // weight lets the first real uses override it.
        for (std::size_t p = 0; p < layers.size(); ++p) {
            for (std::uint32_t e = 0; e < layers[p].experts; ++e) {
                state->cache.observe(static_cast<int>(p), e, 1e-6 * layers[p].passes_per_token);
            }
        }
        state->promotions.clear();
        state->cache.plan(slots[0] + slots[1], state->promotions);
        bool idle{};
        if (!state->device.promote(state->weights, state->promotions, error) ||
            !state->device.wait_promotions(error) || !state->device.promotions_idle(idle, error)) {
            return fail();
        }
        state->cache.clear_stats();
    }
    if (state->options.cpu_threads > 0) {
        std::vector<MoeExpertFormat> formats;
        for (const auto& l : state->weights.layer) formats.push_back(l.experts.format);
        if (!state->workers.start(static_cast<int>(state->options.cpu_threads), state->device.mailbox(),
                                  state->device.mapped_experts(), formats, state->weights.beta,
                                  state->weights.linear_beta, error)) return fail();
        state->device.set_hybrid(true);
    }
    state->options.sequences = std::max<std::uint32_t>(1U, state->options.sequences);
    const auto slots_count = static_cast<std::size_t>(state->options.sequences);
    state->logits.assign(slots_count * c.vocab_size_unpadded, 0.0F);
    if (state->options.loopcd.enabled()) {
        state->loopcd_logits.assign(slots_count * c.vocab_size_unpadded, 0.0F);
        state->loopcd_weights.assign(slots_count, 0.0F);
    }
    state->batch_logits.assign(static_cast<std::size_t>(kAttentionDecodeRows) * c.vocab_size_unpadded, 0.0F);
    state->slot_position.assign(slots_count, 0U);
    state->slot_logits_valid.assign(slots_count, 0);
    // The tap buffer of a speculation runtime holds one row per position of the
    // page (or chunk) the device admitted.
    state->tap_rows = state->options.speculation ? static_cast<std::size_t>(state->plan.page()) : 0U;
    state_ = std::move(state);
    return {};
}

ValidationResult Inkling2Runtime::reset() {
    if (!state_) return failure("Inkling 2 runtime is not initialized");
    std::string error;
    if (!state_->device.reset(error)) {
        state_->failed = true;
        return failure(std::move(error));
    }
    state_->failed = false;
    std::fill(state_->slot_position.begin(), state_->slot_position.end(), 0U);
    std::fill(state_->slot_logits_valid.begin(), state_->slot_logits_valid.end(), 0);
    return {};
}

int Inkling2Runtime::slots() const noexcept {
    return state_ ? static_cast<int>(state_->options.sequences) : 0;
}

ValidationResult Inkling2Runtime::reset(int slot) {
    if (!state_) return failure("Inkling 2 runtime is not initialized");
    auto& s = *state_;
    if (slot < 0 || slot >= slots()) return failure("Inkling 2: slot index out of range");
    std::string error;
    if (!s.device.reset(slot, error)) {
        s.failed = true;
        return failure(std::move(error));
    }
    s.slot_position[static_cast<std::size_t>(slot)] = 0U;
    s.slot_logits_valid[static_cast<std::size_t>(slot)] = 0;
    return {};
}

ValidationResult Inkling2Runtime::append(std::span<const std::uint32_t> tokens,
                                         const ResidualTrace& trace) {
    return append(0, tokens, trace);
}

ValidationResult Inkling2Runtime::append(int slot, std::span<const std::uint32_t> tokens,
                                         const ResidualTrace& trace) {
    if (!state_) return failure("Inkling 2 runtime is not initialized");
    auto& s = *state_;
    if (slot < 0 || slot >= slots()) return failure("Inkling 2: slot index out of range");
    if (s.failed) return failure("Inkling 2: reset required after CUDA execution error");
    auto& position = s.slot_position[static_cast<std::size_t>(slot)];
    if (tokens.empty() || tokens.size() > s.options.context - position) {
        return failure("Inkling 2: append is empty or exceeds context capacity");
    }
    for (const auto id : tokens) {
        if (id >= static_cast<std::uint32_t>(s.weights.vocab)) {
            return failure("Inkling 2: invalid token ID " + std::to_string(id));
        }
    }
    // Fail closed if execution (or the optional trace callback) stops partway
    // through a visit: histories have advanced and cannot be rolled back.
    s.failed = true;
    struct Resume {
        CpuExpertWorkers& w;
        explicit Resume(CpuExpertWorkers& workers) : w(workers) { if (w.running()) w.resume(); }
        ~Resume() { if (w.running()) w.pause(); }
    };
    const auto vocab = static_cast<std::size_t>(s.weights.vocab);
    auto slot_logits = [&] {
        return std::span<float>(s.logits.data() + static_cast<std::size_t>(slot) * vocab, vocab);
    };
    // A prompt borrows the arena's top slots for its staging ring for the whole
    // call; anything else (a decode token) gives them back first, so decode
    // always runs against the full arena.
    std::string stage_error;
    struct StagingPage {
        State& s;
        ~StagingPage() { s.end_staging(); }
    } staging{s};
    if (tokens.size() > 1) {
        if (!s.begin_staging(stage_error)) return failure(std::move(stage_error));
    } else {
        s.end_staging();
    }
    while (!tokens.empty()) {
        // The visit-major page is the chunk when no span was asked for, so this
        // is the runtime's chunked path unless STRATA_INKLING2_PREFILL_SPAN set
        // a page.
        const auto page = static_cast<std::size_t>(s.plan.page());
        const auto n = std::min(tokens.size(), page);
        const auto logits = n == tokens.size() ? slot_logits() : std::span<float>{};
        std::string error;
        const bool visit_major = s.plan.visit_major() && n > 1;
        // A one-token step and a short chunk (a speculative verify) both hand
        // their non-resident expert routes to the CPU workers, so both need them
        // awake; a wider prefill chunk does not.
        if (s.workers.running() && n <= static_cast<std::size_t>(kAttentionDecodeRows)) {
            Resume resume(s.workers);
            if (!s.device.forward_sequence(s.weights, slot, static_cast<int>(position), tokens.first(n), logits,
                                           trace, error)) {
                return failure(std::move(error));
            }
        } else if (visit_major && slot == 0) {
            // One page: every visit runs over all n tokens before the next. Only
            // the primary sequence takes this path -- forward_span is the
            // contiguous single-sequence forward, and every other slot keeps the
            // chunked per-sequence path (its logits are identical either way).
            if (!s.device.forward_span(s.weights, static_cast<int>(position), tokens.first(n), logits, trace, error)) {
                return failure(std::move(error));
            }
        } else if (!s.device.forward_sequence(s.weights, slot, static_cast<int>(position), tokens.first(n),
                                              logits, trace, error)) {
            return failure(std::move(error));
        }
        const auto residency_start = std::chrono::steady_clock::now();
        // One token is a decode step; a wider chunk pays for prefill promotions.
        if (!s.update_residency(n == 1 ? s.options.decode_promotions : s.options.prefill_promotions, error)) {
            return failure(std::move(error));
        }
        s.residency_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - residency_start).count();
        position += static_cast<std::uint32_t>(n);
        s.last_tap_rows = n;
        s.slot_logits_valid[static_cast<std::size_t>(slot)] = !logits.empty();
        if (!logits.empty() && s.options.loopcd.enabled()) {
            const auto reference = s.device.first_loop_logits(1);
            if (reference.size() == vocab) {
                std::copy(reference.begin(), reference.end(),
                          s.loopcd_logits.begin() + static_cast<std::ptrdiff_t>(slot) * static_cast<std::ptrdiff_t>(vocab));
                s.loopcd_weights[static_cast<std::size_t>(slot)] = s.device.loopcd_weights(1).front();
            }
        }
        tokens = tokens.subspan(n);
    }
    // The prompt is done with the arena's top slots: give them back and refill
    // them before decode.
    if (!s.end_staging(true, stage_error)) return failure(std::move(stage_error));
    s.failed = false;
    return {};
}

ValidationResult Inkling2Runtime::decode_batch(std::span<const int> slot_rows, std::span<const std::uint32_t> tokens) {
    if (!state_) return failure("Inkling 2 runtime is not initialized");
    auto& s = *state_;
    if (s.failed) return failure("Inkling 2: reset required after CUDA execution error");
    if (slot_rows.empty() || slot_rows.size() != tokens.size()) {
        return failure("Inkling 2: a batched decode step needs one token per slot");
    }
    if (slot_rows.size() > static_cast<std::size_t>(kAttentionDecodeRows)) {
        return failure("Inkling 2: a batched decode step takes at most " +
                       std::to_string(kAttentionDecodeRows) + " slots");
    }
    std::vector<int> positions(slot_rows.size());
    for (std::size_t i = 0; i < slot_rows.size(); ++i) {
        if (slot_rows[i] < 0 || slot_rows[i] >= slots()) {
            return failure("Inkling 2: slot index out of range");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (slot_rows[j] == slot_rows[i]) return failure("Inkling 2: a batched decode step names a slot twice");
        }
        if (tokens[i] >= static_cast<std::uint32_t>(s.weights.vocab)) {
            return failure("Inkling 2: invalid token ID " + std::to_string(tokens[i]));
        }
        positions[i] = static_cast<int>(s.slot_position[static_cast<std::size_t>(slot_rows[i])]);
    }
    // A decode step runs against the whole arena: a prefill page's staging
    // borrow ends here if it was still held.
    s.end_staging();
    const auto vocab = static_cast<std::size_t>(s.weights.vocab);
    const auto rows = std::span<float>(s.batch_logits).first(slot_rows.size() * vocab);
    std::string error;
    s.failed = true;
    // A decode step is the hybrid path for any row count now (the workers serve
    // rows * kMoeTop routes per visit), so they have to be running for it,
    // exactly as append() arranges.
    struct Resume {
        CpuExpertWorkers& w;
        explicit Resume(CpuExpertWorkers& workers) : w(workers) { if (w.running()) w.resume(); }
        ~Resume() { if (w.running()) w.pause(); }
    };
    if (s.workers.running()) {
        Resume resume(s.workers);
        if (!s.device.forward_batch(s.weights, positions, slot_rows, tokens, rows, error)) {
            return failure(std::move(error));
        }
    } else if (!s.device.forward_batch(s.weights, positions, slot_rows, tokens, rows, error)) {
        return failure(std::move(error));
    }
    const auto residency_start = std::chrono::steady_clock::now();
    // A batched step is a decode step, whatever its row count: promote at the
    // decode budget, not the prefill one.
    if (!s.update_residency(s.options.decode_promotions, error)) return failure(std::move(error));
    s.residency_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - residency_start).count();
    for (std::size_t i = 0; i < slot_rows.size(); ++i) {
        const auto slot = static_cast<std::size_t>(slot_rows[i]);
        std::copy_n(rows.data() + i * vocab, vocab, s.logits.data() + slot * vocab);
        if (s.options.loopcd.enabled()) {
            const auto reference = s.device.first_loop_logits(static_cast<int>(slot_rows.size()));
            if (reference.size() == slot_rows.size() * vocab) {
                std::copy_n(reference.begin() + static_cast<std::ptrdiff_t>(i) * static_cast<std::ptrdiff_t>(vocab),
                            vocab, s.loopcd_logits.begin() + static_cast<std::ptrdiff_t>(slot) * static_cast<std::ptrdiff_t>(vocab));
                s.loopcd_weights[slot] = s.device.loopcd_weights(static_cast<int>(slot_rows.size()))[i];
            }
        }
        s.slot_position[slot] += 1U;
        s.slot_logits_valid[slot] = 1;
    }
    s.failed = false;
    return {};
}

ValidationResult Inkling2Runtime::verify(std::span<const std::uint32_t> tokens,
                                         std::span<float> logits) {
    return verify(0, tokens, logits);
}

ValidationResult Inkling2Runtime::verify(int slot, std::span<const std::uint32_t> tokens,
                                         std::span<float> logits) {
    if (!state_) return failure("Inkling 2 runtime is not initialized");
    auto& s = *state_;
    if (slot < 0 || slot >= slots()) return failure("Inkling 2: slot index out of range");
    if (s.failed) return failure("Inkling 2: reset required after CUDA execution error");
    auto& position = s.slot_position[static_cast<std::size_t>(slot)];
    const auto vocab = static_cast<std::size_t>(s.weights.vocab);
    if (tokens.size() < 2 || tokens.size() > static_cast<std::size_t>(kAttentionDecodeRows) ||
        logits.size() != tokens.size() * vocab) {
        return failure("Inkling 2: verify takes 2 to " + std::to_string(kAttentionDecodeRows) +
                       " tokens and one vocabulary row per token");
    }
    if (tokens.size() > s.options.context - position) {
        return failure("Inkling 2: verify exceeds context capacity");
    }
    for (const auto id : tokens) {
        if (id >= static_cast<std::uint32_t>(s.weights.vocab)) {
            return failure("Inkling 2: invalid token ID " + std::to_string(id));
        }
    }
    struct Resume {
        CpuExpertWorkers& w;
        explicit Resume(CpuExpertWorkers& workers) : w(workers) { if (w.running()) w.resume(); }
        ~Resume() { if (w.running()) w.pause(); }
    };
    s.failed = true;
    std::string error;
    const bool ok = s.workers.running()
        ? [&] {
              Resume resume(s.workers);
              return s.device.forward_verify(s.weights, slot, static_cast<int>(position), tokens, logits, error);
          }()
        : s.device.forward_verify(s.weights, slot, static_cast<int>(position), tokens, logits, error);
    if (!ok) return failure(std::move(error));
    // A verify is a decode step whatever its row count: promote at the decode
    // budget, exactly as a one-token append does.
    const auto residency_start = std::chrono::steady_clock::now();
    if (!s.update_residency(s.options.decode_promotions, error)) return failure(std::move(error));
    s.residency_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - residency_start).count();
    position += static_cast<std::uint32_t>(tokens.size());
    s.last_tap_rows = tokens.size();
    std::copy_n(logits.data() + (tokens.size() - 1) * vocab, vocab,
                s.logits.data() + static_cast<std::size_t>(slot) * vocab);
    s.slot_logits_valid[static_cast<std::size_t>(slot)] = 1;
    s.failed = false;
    return {};
}

ValidationResult Inkling2Runtime::rewind(std::uint32_t position, std::span<const float> logits) {
    return rewind(0, position, logits);
}

ValidationResult Inkling2Runtime::rewind(int slot, std::uint32_t position,
                                         std::span<const float> logits) {
    if (!state_) return failure("Inkling 2 runtime is not initialized");
    auto& s = *state_;
    if (slot < 0 || slot >= slots()) return failure("Inkling 2: slot index out of range");
    if (s.failed) return failure("Inkling 2: reset required after CUDA execution error");
    const auto vocab = static_cast<std::size_t>(s.weights.vocab);
    if (logits.size() != vocab) return failure("Inkling 2: rewind takes one vocabulary row of logits");
    std::string error;
    if (!s.device.rewind(slot, static_cast<int>(position), error)) return failure(std::move(error));
    s.slot_position[static_cast<std::size_t>(slot)] = position;
    std::copy_n(logits.data(), vocab, s.logits.data() + static_cast<std::size_t>(slot) * vocab);
    s.slot_logits_valid[static_cast<std::size_t>(slot)] = 1;
    return {};
}

std::uint64_t Inkling2Runtime::sequence_state_bytes() const noexcept {
    return sequence_state_bytes(0);
}

std::uint64_t Inkling2Runtime::sequence_state_bytes(int slot) const noexcept {
    if (!state_ || state_->failed || slot < 0 || slot >= slots()) return 0U;
    return state_->device.sequence_state_bytes(slot, static_cast<int>(state_->slot_position[static_cast<std::size_t>(slot)]));
}

ValidationResult Inkling2Runtime::save_sequence(std::span<std::byte> out) const {
    return save_sequence(0, out);
}

ValidationResult Inkling2Runtime::save_sequence(int slot, std::span<std::byte> out) const {
    if (!state_) return failure("Inkling 2 runtime is not initialized");
    if (state_->failed) return failure("Inkling 2: reset required after CUDA execution error");
    if (slot < 0 || slot >= slots()) return failure("Inkling 2: slot index out of range");
    std::string error;
    // const_cast: the device copy only reads the sequence, but save_sequence has
    // to synchronize the runtime's stream, which is not a const operation on it.
    if (!const_cast<State&>(*state_).device.save_sequence(out, slot, error)) {
        return failure(std::move(error));
    }
    return {};
}

ValidationResult Inkling2Runtime::restore_sequence(std::span<const std::byte> in,
                                                   std::uint32_t position) {
    return restore_sequence(0, in, position);
}

ValidationResult Inkling2Runtime::restore_sequence(int slot, std::span<const std::byte> in,
                                                   std::uint32_t position) {
    if (!state_) return failure("Inkling 2 runtime is not initialized");
    auto& s = *state_;
    if (slot < 0 || slot >= slots()) return failure("Inkling 2: slot index out of range");
    if (position > s.options.context) {
        return failure("Inkling 2: snapshot position exceeds the context capacity");
    }
    s.failed = true;
    std::string error;
    if (!s.device.restore_sequence(in, static_cast<int>(position), slot, error)) {
        return failure(std::move(error));
    }
    s.slot_position[static_cast<std::size_t>(slot)] = position;
    // The logits describe the position the sequence had before the restore, not
    // this state.
    s.slot_logits_valid[static_cast<std::size_t>(slot)] = 0;
    s.failed = false;
    return {};
}

MtpDevice* Inkling2Runtime::drafter() noexcept { return state_ ? state_->drafter.get() : nullptr; }

const std::uint16_t* Inkling2Runtime::taps() const noexcept {
    return state_ ? state_->device.taps() : nullptr;
}

std::size_t Inkling2Runtime::tap_rows() const noexcept {
    // The tap buffer's row count is the device's page row count, which is what
    // TapRows reports: one row per position of the last forward's chunk.
    return state_ ? state_->tap_rows : 0U;
}

std::size_t Inkling2Runtime::tap_stride() const noexcept {
    return state_ ? state_->tap_rows * static_cast<std::size_t>(kMtpHidden) : 0U;
}

std::size_t Inkling2Runtime::tap_last_rows() const noexcept {
    return state_ ? state_->last_tap_rows : 0U;
}

ValidationResult Inkling2Runtime::embed_anchor(std::uint32_t token, std::uint16_t* out) {
    if (!state_) return failure("Inkling 2 runtime is not initialized");
    if (state_->failed) return failure("Inkling 2: reset required after CUDA execution error");
    std::string error;
    if (!state_->device.embed_token(state_->weights, token, out, error)) return failure(std::move(error));
    return {};
}

std::uint64_t Inkling2Runtime::cartridge_bytes(std::uint32_t tokens, bool rings) const noexcept {
    if (!state_ || tokens == 0U) return 0U;
    return state_->device.cartridge_bytes(static_cast<int>(tokens), rings);
}

ValidationResult Inkling2Runtime::save_cartridge(std::span<std::byte> out, std::uint32_t prefix,
                                                 std::uint32_t tokens, bool rings) const {
    if (!state_) return failure("Inkling 2 runtime is not initialized");
    if (state_->failed) return failure("Inkling 2: reset required after CUDA execution error");
    std::string error;
    // const_cast: the device copy only reads the sequence, but it synchronizes
    // the runtime's stream, which is not a const operation on it.
    if (!const_cast<State&>(*state_).device.save_cartridge(
            out, 0, static_cast<int>(prefix), static_cast<int>(tokens), rings, error)) {
        return failure(std::move(error));
    }
    return {};
}

ValidationResult Inkling2Runtime::mount_cartridge(int slot, std::span<const std::byte> in,
                                                  std::uint32_t tokens, std::uint32_t at) {
    if (!state_) return failure("Inkling 2 runtime is not initialized");
    auto& s = *state_;
    if (slot < 0 || slot >= slots()) return failure("Inkling 2: slot index out of range");
    if (s.failed) return failure("Inkling 2: reset required after CUDA execution error");
    if (tokens == 0U ||
        static_cast<std::uint64_t>(at) + tokens > static_cast<std::uint64_t>(s.options.context)) {
        return failure("Inkling 2: a cartridge span does not fit the context");
    }
    if (s.slot_position[static_cast<std::size_t>(slot)] != at) {
        return failure("Inkling 2: a cartridge mounts at the slot's current position");
    }
    // The buffer's size says whether the cartridge carries its sliding window
    // and conv histories; anything else is refused rather than guessed at.
    const auto with_rings = cartridge_bytes(tokens, true);
    const auto rows_only = cartridge_bytes(tokens, false);
    bool rings{};
    if (in.size() == with_rings) {
        rings = true;
    } else if (in.size() == rows_only) {
        rings = false;
    } else {
        return failure("Inkling 2: a cartridge buffer does not match its span "
                       "(" + std::to_string(in.size()) + " bytes for " + std::to_string(tokens) + " tokens)");
    }
    s.failed = true;
    std::string error;
    if (!s.device.mount_cartridge(in, slot, static_cast<int>(tokens), static_cast<int>(at), rings, error)) {
        return failure(std::move(error));
    }
    s.slot_position[static_cast<std::size_t>(slot)] = at + tokens;
    // A mount computes no logits.
    s.slot_logits_valid[static_cast<std::size_t>(slot)] = 0;
    s.failed = false;
    return {};
}

std::span<const float> Inkling2Runtime::logits() const noexcept { return logits(0); }

std::span<const float> Inkling2Runtime::logits(int slot) const noexcept {
    if (!state_ || state_->failed || slot < 0 || slot >= slots()) return {};
    const auto index = static_cast<std::size_t>(slot);
    if (state_->slot_position[index] == 0 || state_->slot_logits_valid[index] == 0) return {};
    const auto vocab = static_cast<std::size_t>(state_->weights.vocab);
    return std::span<const float>(state_->logits.data() + index * vocab, vocab);
}

std::span<const float> Inkling2Runtime::first_loop_logits(int slot) const noexcept {
    if (!state_ || state_->failed || slot < 0 || slot >= slots()) return {};
    const auto index = static_cast<std::size_t>(slot);
    if (!state_->options.loopcd.enabled() || state_->loopcd_logits.empty() ||
        state_->slot_position[index] == 0 || state_->slot_logits_valid[index] == 0) return {};
    const auto vocab = static_cast<std::size_t>(state_->weights.vocab);
    return std::span<const float>(state_->loopcd_logits.data() + index * vocab, vocab);
}

double Inkling2Runtime::loopcd_weight(int slot) const noexcept {
    if (!state_ || slot < 0 || slot >= slots()) return 0.0;
    const auto index = static_cast<std::size_t>(slot);
    if (!state_->options.loopcd.enabled() || state_->loopcd_weights.empty()) return 0.0;
    return state_->loopcd_weights[index];
}

const LoopcdSpec& Inkling2Runtime::loopcd() const noexcept {
    static const LoopcdSpec off{};
    return state_ ? state_->options.loopcd : off;
}

std::uint32_t Inkling2Runtime::position() const noexcept { return position(0); }

std::uint32_t Inkling2Runtime::position(int slot) const noexcept {
    if (!state_ || slot < 0 || slot >= slots()) return 0;
    return state_->slot_position[static_cast<std::size_t>(slot)];
}
RuntimeOptions Inkling2Runtime::options() const noexcept {
    return state_ ? state_->options : RuntimeOptions{};
}

RuntimeProfile Inkling2Runtime::profile() const noexcept {
    if (!state_) return {};
    auto p = state_->device.profile();
    p.expert_uses = state_->expert_uses;
    p.expert_vram_uses = state_->expert_vram_uses;
    const auto cpu = state_->workers.stats();
    p.cpu_routes = cpu.routes;
    p.cpu_ms = cpu.busy_ms;
    p.residency_ms = state_->residency_ms;
    p.prefill_page_tokens = static_cast<std::uint32_t>(state_->plan.page());
    if (state_->drafter) p.drafter_bytes = state_->drafter->vram_bytes();
    return p;
}
void Inkling2Runtime::clear_timings() noexcept {
    if (!state_) return;
    state_->device.clear_timings();
    state_->expert_uses = state_->expert_vram_uses = 0;
    state_->workers.clear_stats();
    state_->residency_ms = 0.0;
}
std::span<const std::int32_t> Inkling2Runtime::last_routes(int& tokens) const noexcept {
    tokens = 0;
    return state_ && state_->options.record_routes && !state_->failed
               ? state_->device.last_routes(tokens) : std::span<const std::int32_t>{};
}

}  // namespace strata::inkling2
