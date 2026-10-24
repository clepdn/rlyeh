#include "../common/executor_support.hpp"
#include "strata/engine/runtime_support.hpp"
#include "strata/models/qwen4exp/qwen4exp_device.hpp"
#include "strata/models/qwen4exp/qwen4exp_runtime.hpp"

#include <cstdlib>

namespace strata {
namespace {

std::uint64_t env_bytes_gib(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') return 0;
    return static_cast<std::uint64_t>(std::strtod(value, nullptr) * static_cast<double>(1ULL << 30U));
}
std::uint32_t env_u32(const char* name, std::uint32_t fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') return fallback;
    return static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10));
}

class Qwen4ExpExecutor final : public ModelExecutor {
public:
    ValidationResult initialize(const std::string& model_directory, const RuntimeConfig& config,
                                const PlacementPlan*) override {
        Qwen4ExpRuntimeConfig concrete;
        // One GPU. An explicit --devices must name exactly one; without it
        // the first visible CUDA device is used (the shared resolver asks the
        // generic backend, which this model does not use).
        if (config.devices.size() > 1U) {
            ValidationResult r;
            r.errors.emplace_back("Qwen4-Exp runs on exactly one GPU; pass --devices <id>");
            return r;
        }
        if (!config.devices.empty()) {
            concrete.device = config.devices.front();
        } else if (qwen4exp::dev::device_count() > 0) {
            concrete.device = 0;
        } else {
            ValidationResult r;
            r.errors.emplace_back("Qwen4-Exp requires a CUDA device and none is visible");
            return r;
        }
        concrete.maximum_context_tokens = config.maximum_context_tokens;
        concrete.prefill_pass_tokens = config.prefill_page_tokens;
        concrete.sampling_temperature = config.sampling.temperature;
        concrete.sampling_seed = config.sampling.seed;
        concrete.verbose = config.verbose;
        concrete.load_progress = config.load_progress;
        concrete.incremental_continuation = config.enable_incremental_kv_continuation;
        // Tier sizes are host-specific; they are environment knobs rather than
        // new shared CLI flags.
        concrete.host_expert_cache_bytes = env_bytes_gib("STRATA_QWEN4EXP_HOST_CACHE_GIB");
        if (const auto headroom = env_bytes_gib("STRATA_QWEN4EXP_VRAM_HEADROOM_GIB"); headroom != 0)
            concrete.vram_headroom_bytes = headroom;
        concrete.io_threads = env_u32("STRATA_QWEN4EXP_IO_THREADS", concrete.io_threads);
        concrete.prefill_chunk_tokens = env_u32("STRATA_QWEN4EXP_CHUNK_TOKENS", concrete.prefill_chunk_tokens);
        default_reasoning_effort_ = config.reasoning_effort;
        return runtime_.initialize(model_directory, concrete);
    }

    GenerationResult generate_chat_stream(std::span<const ChatMessage> messages, const GenerationOptions& options,
                                          const TokenStreamCallback& on_token) override {
        GenerationResult result;
        const auto& effort = options.reasoning_effort.empty() ? default_reasoning_effort_ : options.reasoning_effort;
        auto concrete = runtime_.generate_chat_stream(messages, options.maximum_new_tokens, options.sampling,
                                                      options.stop, effort, on_token);
        result.metrics.reused_prompt_tokens = concrete.metrics.reused_prompt_tokens;
        result.metrics.incremental_kv_continuation = concrete.metrics.reused_prompt_tokens > 0;
        detail::copy_common_generation(result, concrete);
        return result;
    }

private:
    Qwen4ExpRuntime runtime_;
    std::string default_reasoning_effort_;
};

const ModelRegistrar registrar{{
    RuntimeModel::Qwen4Exp, "Qwen3.8-Flash-Next (Qwen4-Exp)", "qwen4exp", PlacementModel::Qwen4Exp,
    // verbose: the runtime's per-turn line reports expert-tier hits, which is
    // the number that explains its speed.
    true, true, false, false,
    // The prompt ends inside an opened <think> block.
    ReasoningFormat{"<think>", "</think>", true, "low,medium,xhigh"},
    [] { return std::unique_ptr<ModelExecutor>(new Qwen4ExpExecutor()); }}};

}  // namespace
}  // namespace strata
