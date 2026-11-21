#include "../common/executor_support.hpp"
#include "strata/engine/runtime_support.hpp"
#include "strata/models/flint/flint_device.hpp"
#include "strata/models/flint/flint_runtime.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata {
namespace {

constexpr double kBytesPerGiB = 1024.0 * 1024.0 * 1024.0;
// The first byte count that does not fit a uint64_t, exactly. Do not derive
// this from UINT64_MAX: static_cast<double>(UINT64_MAX) rounds up to 2^64, so
// dividing that by kBytesPerGiB admits 2^34 GiB, whose byte count is 2^64 and
// whose cast to uint64_t is undefined.
constexpr double kUint64ExclusiveBytes = 0x1p64;

enum class EnvBudgetState : std::uint8_t { Absent, Parsed, Invalid };

// Host cache and VRAM headroom are host-specific sizes, so they stay
// environment knobs rather than new shared CLI flags. Parsing is deliberately
// strict: `strtoull` would wrap "-1" into a huge cache and truncate "2garbage"
// to 2, and a wrapped cache budget either overcommits pinned memory or is
// silently clamped later, which hides the typo rather than reporting it.
[[nodiscard]] EnvBudgetState env_gib_bytes(const char* name,
                                           std::uint64_t& bytes,
                                           std::string& error) {
    const char* text = std::getenv(name);
    if (text == nullptr) return EnvBudgetState::Absent;
    const char* end_of_text = text + std::strlen(text);
    if (text == end_of_text) {
        error = std::string(name) + " is empty; omit it for the default";
        return EnvBudgetState::Invalid;
    }
    double gib = 0.0;
    const auto parsed =
        std::from_chars(text, end_of_text, gib, std::chars_format::general);
    if (parsed.ec != std::errc{} || parsed.ptr != end_of_text ||
        !std::isfinite(gib) || gib < 0.0) {
        error = std::string(name) + " is not a non-negative decimal number: " +
                text;
        return EnvBudgetState::Invalid;
    }
    // Compare the byte count itself against the exact exclusive upper bound.
    // Doubles near 2^64 are spaced 4096 bytes apart, so any GiB value whose
    // product rounds up to 2^64 is rejected, and every product below the bound
    // fits uint64_t; the cast below truncates fractional bytes.
    const double byte_count = gib * kBytesPerGiB;
    if (!(byte_count < kUint64ExclusiveBytes)) {
        error = std::string(name) + " is too large: " + text;
        return EnvBudgetState::Invalid;
    }
    // A positive budget below one byte truncates to zero. That is not the
    // explicit zero budget (omit the variable for the automatic cache), so
    // reject it instead of silently turning it into an empty or absent one.
    if (gib > 0.0 && byte_count < 1.0) {
        error = std::string(name) + " is below one byte: " + text;
        return EnvBudgetState::Invalid;
    }
    bytes = static_cast<std::uint64_t>(byte_count);
    return EnvBudgetState::Parsed;
}

class FlintExecutor final : public ModelExecutor {
public:
    ValidationResult initialize(const std::string& model_directory,
                                const RuntimeConfig& config,
                                const PlacementPlan*) override {
        FlintRuntimeConfig concrete;
        // One GPU. An explicit --devices must name exactly one; without it the
        // first visible device is used (the shared resolver asks the generic
        // backend, which this model does not use).
        if (config.devices.size() > 1U) {
            ValidationResult result;
            result.errors.emplace_back(
                "Flint runs on exactly one GPU; pass --devices <id>");
            return result;
        }
        if (!config.devices.empty()) {
            concrete.device = config.devices.front();
        } else if (flint::dev::device_count() > 0) {
            concrete.device = 0;
        } else {
            ValidationResult result;
            result.errors.emplace_back(
                "Flint requires a CUDA device and none is visible");
            return result;
        }

        std::string error;
        std::uint64_t host_cache_bytes = 0U;
        const auto host_cache =
            env_gib_bytes("STRATA_FLINT_HOST_CACHE_GIB", host_cache_bytes, error);
        if (host_cache == EnvBudgetState::Invalid) {
            ValidationResult result;
            result.errors.emplace_back(std::move(error));
            return result;
        }
        if (host_cache == EnvBudgetState::Parsed) {
            if (host_cache_bytes == 0U) {
                ValidationResult result;
                result.errors.emplace_back(
                    "STRATA_FLINT_HOST_CACHE_GIB=0 is an explicit empty expert "
                    "cache; omit the variable for the automatic host cache");
                return result;
            }
            concrete.host_expert_cache_bytes = host_cache_bytes;
        }

        std::uint64_t headroom_bytes = concrete.vram_headroom_bytes;
        const auto headroom = env_gib_bytes("STRATA_FLINT_VRAM_HEADROOM_GIB",
                                            headroom_bytes, error);
        if (headroom == EnvBudgetState::Invalid) {
            ValidationResult result;
            result.errors.emplace_back(std::move(error));
            return result;
        }
        concrete.vram_headroom_bytes = headroom_bytes;

        concrete.maximum_context_tokens = config.maximum_context_tokens;
        concrete.sampling_temperature = config.sampling.temperature;
        concrete.sampling_seed = config.sampling.seed;
        concrete.verbose = config.verbose;
        concrete.load_progress = config.load_progress;
        concrete.incremental_continuation =
            config.enable_incremental_kv_continuation;
        default_reasoning_effort_ = config.reasoning_effort;
        return runtime_.initialize(model_directory, concrete);
    }

    GenerationResult generate_chat_stream(
        std::span<const ChatMessage> messages, const GenerationOptions& options,
        const TokenStreamCallback& on_token) override {
        GenerationResult result;
        const auto& effort = options.reasoning_effort.empty()
                                ? default_reasoning_effort_
                                : options.reasoning_effort;
        auto concrete = runtime_.generate_chat_stream(
            messages, options.tools, options.maximum_new_tokens, options.sampling,
            options.stop, effort, on_token);
        result.metrics.reused_prompt_tokens = concrete.metrics.reused_prompt_tokens;
        result.metrics.incremental_kv_continuation =
            concrete.metrics.reused_prompt_tokens > 0U;
        detail::copy_common_generation(result, concrete);
        return result;
    }

private:
    FlintRuntime runtime_;
    std::string default_reasoning_effort_;
};

const ModelRegistrar registrar{{
    RuntimeModel::Flint, "Flint", "flint", PlacementModel::Flint,
    // verbose: the runtime's per-turn line reports VRAM/RAM/SSD expert hits and
    // substitutions, which is how a real offload run is told from a resident
    // one.
    true, true, false, false,
    // The template emits <think> only when a message carries
    // reasoning_content; it has no budget switch and no opening tag.
    ReasoningFormat{"<think>", "</think>", false, ""},
    [] { return std::unique_ptr<ModelExecutor>(new FlintExecutor()); },
    ToolCallFormat::TaggedArguments}};

}  // namespace
}  // namespace strata
