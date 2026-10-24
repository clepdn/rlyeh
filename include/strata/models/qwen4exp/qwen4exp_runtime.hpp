#pragma once

// Qwen4-Exp (Qwen3.8-Flash-Next) runtime: tiered expert offload.
//
// Placement on one GPU:
//   VRAM : the dense spine (MXFP8 projections, BF16 hyper-connection mixers,
//          routers, lm_head), recurrent/conv/KV state, activations, and an
//          LRU cache of routed experts.
//   RAM  : a pinned LRU cache of routed experts (raw checkpoint bytes, CSF
//          scales still compressed), plus every expert's CSF exception list.
//   NVMe : the checkpoint itself. Experts that miss both caches are read with
//          O_DIRECT; PLE n-gram rows and embedding rows are read on demand,
//          the n-gram rows from a packed copy (one read per row) when present.
//
// All model arithmetic runs on the GPU (qwen4exp_device.hpp). The host only
// moves bytes and makes cache decisions from device-computed routing. Sampling
// is Strata's shared host sampler over the device-computed logits, exactly as
// every other Strata runtime does it.

#include "strata/engine/chat_protocol.hpp"
#include "strata/engine/sampling.hpp"
#include "strata/platform/result.hpp"
#include "strata/platform/types.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace strata {

struct Qwen4ExpRuntimeConfig {
    int device{0};
    std::uint32_t maximum_context_tokens{8192U};
    // Pinned host RAM for the expert cache. 0 = half of physical memory,
    // bounded below by what one layer can touch.
    std::uint64_t host_expert_cache_bytes{};
    // VRAM left unallocated after weights, state, workspace and expert slots.
    std::uint64_t vram_headroom_bytes{160ULL << 20U};
    // Prompt tokens processed layer-major in one pass (each pass loads every
    // routed expert it touches once per layer). 0 = 2048.
    std::uint32_t prefill_pass_tokens{};
    // Sub-chunk for the attention/recurrent half of a layer inside a pass.
    std::uint32_t prefill_chunk_tokens{64U};
    std::uint32_t io_threads{8U};
    // Directory holding a packed n-gram (engram) table written by
    // scripts/pack_qwen4exp_engrams.py (manifest.json + ple_rows.bin). Empty:
    // $STRATA_QWEN4EXP_ENGRAMS, else /mnt/engrams/qwen4exp-ple when present;
    // "off" reads the rows from the checkpoint.
    std::string engram_directory;
    double sampling_temperature{};
    std::uint64_t sampling_seed{33'377'335U};
    bool verbose{};
    bool load_progress{};
    // Reuse the recurrent/KV state when a new prompt extends the fed sequence.
    bool incremental_continuation{true};
};

struct Qwen4ExpRunMetrics {
    std::uint64_t prompt_tokens{};
    std::uint64_t prefill_tokens{};
    std::uint64_t reused_prompt_tokens{};
    std::uint64_t decode_tokens{};
    double prefill_seconds{};
    double decode_seconds{};
    // expert residency
    std::uint64_t expert_requests{};
    std::uint64_t vram_hits{};
    std::uint64_t resident_hits{};
    std::uint64_t ram_hits{};
    std::uint64_t ssd_reads{};
    std::uint64_t ssd_bytes{};
    double ssd_seconds{};
    double routing_wait_seconds{};
    double resolve_seconds{};
    double ple_seconds{};  // host time fetching n-gram (engram) rows
    std::uint64_t substitutions{};  // routed experts replaced by a resident one (approximate mode only)
    std::uint64_t pred_hits{}, pred_total{};
    std::uint64_t pred_rank_hits[16]{}, pred_rank_total[16]{};
    std::uint64_t prefetch_uploads{}, prefetch_reads{}, prefetch_hits{}, ram_prefetch_waits{};
    // device time by category (profiling only): 0 dense layer half, 1 router +
    // shared expert + hc, 2 expert uploads/decode, 3 routed experts, 4 head
    double gpu_ms[5]{};
};

struct Qwen4ExpGenerationResult {
    std::string text;
    std::vector<std::uint32_t> prompt_token_ids;
    std::vector<std::uint32_t> generated_token_ids;
    std::vector<TokenLogprob> logprobs;
    Qwen4ExpRunMetrics metrics;
    std::vector<std::string> errors;
    bool stopped{};

    [[nodiscard]] bool ok() const noexcept { return errors.empty(); }
};

class Qwen4ExpRuntime {
public:
    Qwen4ExpRuntime();
    ~Qwen4ExpRuntime();
    Qwen4ExpRuntime(const Qwen4ExpRuntime&) = delete;
    Qwen4ExpRuntime& operator=(const Qwen4ExpRuntime&) = delete;

    [[nodiscard]] ValidationResult initialize(const std::string& model_directory,
                                              const Qwen4ExpRuntimeConfig& config);

    [[nodiscard]] Qwen4ExpGenerationResult generate_chat_stream(
        std::span<const ChatMessage> messages, std::uint32_t maximum_new_tokens,
        const SamplingOptions& sampling, std::span<const std::string> stop,
        const std::string& reasoning_effort, const TokenStreamCallback& on_token);

    // Raw-token interface for tests and benchmarks: feeds `tokens` after any
    // reusable cached prefix and returns the final-position logits.
    [[nodiscard]] ParseResult<std::vector<float>> forward_tokens(
        std::span<const std::uint32_t> tokens, Qwen4ExpRunMetrics* metrics = nullptr);
    [[nodiscard]] ParseResult<std::vector<std::uint32_t>> tokenize(const std::string& text) const;
    [[nodiscard]] std::string detokenize(std::span<const std::uint32_t> tokens) const;
    void reset_sequence();

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

[[nodiscard]] std::string render_qwen4exp_chat_prompt(
    std::span<const ChatMessage> messages, const std::string& reasoning_effort,
    bool enable_thinking);

}  // namespace strata
