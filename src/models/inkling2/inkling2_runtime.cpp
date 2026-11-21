#include "strata/models/inkling2/inkling2_runtime.hpp"

#include "inkling2_runtime_device.hpp"
#include "strata/models/inkling2/inkling2_checkpoint.hpp"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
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

// Bind validated checkpoint roles once. Only the two expert matrices per
// block are mapped pinned host memory; scales and routers are on the GPU.
bool load_weights(RuntimeDevice& device, const Inkling2Checkpoint& checkpoint,
                  const ReadOnlyMap& map, RuntimeWeights& weights, std::string& error) {
    const auto& c = checkpoint.config;
    auto save = [&](std::string_view name, bool host = false) -> const void* {
        if (!error.empty()) return nullptr;
        const auto* tensor = checkpoint.find(name);
        if (!tensor) {
            error = "Inkling 2: missing validated tensor " + std::string(name);
            return nullptr;
        }
        const auto* ptr = device.save_weight(map.at(tensor->absolute_offset), tensor->bytes, host, error);
        if (!ptr) error = tensor->name + ": " + error;
        return ptr;
    };
    auto f32 = [&](std::string_view name) { return static_cast<const float*>(save(name)); };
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
        w.experts.gate_up = save(prefix + "ffn_gate_up_exps.weight", true);
        w.experts.down = save(prefix + "ffn_down_exps.weight", true);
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

}  // namespace

struct Inkling2Runtime::State {
    RuntimeDevice device;
    RuntimeWeights weights{};
    RuntimeOptions options;
    std::vector<float> logits;
    std::uint32_t position{};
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
    std::string error;
    ReadOnlyMap map;
    if (!map.open(gguf, checkpoint.value.file_size, error) ||
        !state->device.initialize(state->options, error) ||
        !load_weights(state->device, checkpoint.value, map, state->weights, error)) {
        return failure(std::move(error));
    }
    state->logits.resize(c.vocab_size_unpadded);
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
    state_->position = 0;
    state_->failed = false;
    return {};
}

ValidationResult Inkling2Runtime::append(std::span<const std::uint32_t> tokens,
                                         const ResidualTrace& trace) {
    if (!state_) return failure("Inkling 2 runtime is not initialized");
    auto& s = *state_;
    if (s.failed) return failure("Inkling 2: reset required after CUDA execution error");
    if (tokens.empty() || tokens.size() > s.options.context - s.position) {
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
    while (!tokens.empty()) {
        const auto n = std::min(tokens.size(), static_cast<std::size_t>(s.options.chunk));
        const auto logits = n == tokens.size() ? std::span<float>(s.logits) : std::span<float>{};
        std::string error;
        if (!s.device.forward(s.weights, static_cast<int>(s.position), tokens.first(n), logits, trace, error)) {
            return failure(std::move(error));
        }
        s.position += static_cast<std::uint32_t>(n);
        tokens = tokens.subspan(n);
    }
    s.failed = false;
    return {};
}

std::span<const float> Inkling2Runtime::logits() const noexcept {
    if (!state_ || state_->failed || state_->position == 0) return {};
    return state_->logits;
}

std::uint32_t Inkling2Runtime::position() const noexcept { return state_ ? state_->position : 0; }
RuntimeProfile Inkling2Runtime::profile() const noexcept { return state_ ? state_->device.profile() : RuntimeProfile{}; }
void Inkling2Runtime::clear_timings() noexcept { if (state_) state_->device.clear_timings(); }
std::span<const std::int32_t> Inkling2Runtime::last_routes(int& tokens) const noexcept {
    tokens = 0;
    return state_ ? state_->device.last_routes(tokens) : std::span<const std::int32_t>{};
}

}  // namespace strata::inkling2
