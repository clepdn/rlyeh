#pragma once

// Flint runtime: a 49-layer BF16 mixture-of-experts transformer on one GPU.
//
// Placement:
//   VRAM : the dense spine (embedding, attention, norms, routers, shared and
//          dense MLPs, lm_head), the BF16 K/V caches, one-token activations,
//          and a partitioned routed-expert cache: a resident quota per MoE
//          layer (not capped at top-k, so on a large arena a layer's whole
//          selected set is resident and the stable top experts survive across
//          tokens) plus a global streaming LRU for the selected ranks that do
//          not fit it.
//   RAM  : a bounded pinned LRU cache of routed-expert records (gate/up/down
//          projections: 1.7 MiB per record in NVFP4, 6 MiB in BF16). VRAM
//          quota and RAM are exclusive tiers: promoting a resident to VRAM
//          releases its RAM slot, and evicting a resident demotes it to RAM by
//          D2H copy, so the two capacities add up. Streaming slots are
//          transient and do not count as residency.
//   NVMe : the checkpoint itself. A record that misses both caches is read
//          from its shard with O_DIRECT (buffered when the filesystem refuses
//          it) into the RAM tier, then uploaded to a VRAM slot.
//
// The host only moves bytes and makes routing/residency decisions. Every
// arithmetic operation runs in the device seam (flint_device.hpp); there is no
// host fallback. Prompt prefill is layer-major: the new prompt is split into
// chunks of up to STRATA_FLINT_PREFILL_CHUNK tokens (default 256) and every
// layer runs once over all rows of a chunk with the batched device ops. In a
// MoE layer the chunk's routes are grouped by expert and each needed expert is
// fetched/uploaded once, run over its rows, and scattered back, so the expert
// bytes move once per chunk instead of once per token. Only the final prompt
// row computes lm_head. Decode keeps the one-token path unchanged.
//
// Expert substitution (STRATA_FLINT_SUBSTITUTE=off|ssd|vram) is an explicitly
// approximate decode-only mode: see flint_routing.hpp. It is off by default
// and prompt prefill always routes exactly.
//
// Sampling is Strata's shared host sampler over the device-computed logits,
// exactly as every other Strata runtime does it.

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

struct FlintRuntimeConfig {
    int device{0};
    std::uint32_t maximum_context_tokens{2048U};
    // Pinned host RAM for the routed-expert cache, allocated in bounded
    // chunks after the VRAM arena. Tiers are exclusive, so RAM never holds
    // more than the experts the VRAM resident quota cannot; budgets beyond
    // that are not pinned. 0 selects the automatic bound: MemAvailable minus
    // 3 GiB, never below the 2*top-k working set; it stops early if pinning
    // fails. A non-zero value is exact: it is rejected when below the working
    // set and the load fails clearly when the memory cannot be pinned.
    std::uint64_t host_expert_cache_bytes{};
    // VRAM left unallocated after the spine, state, workspace and expert
    // slots. The expert arena uses all remaining free VRAM minus this value;
    // 512 MiB by default, and values down to 256 MiB are meaningful.
    std::uint64_t vram_headroom_bytes{512ULL << 20U};
    // Reserved for session defaults; generate_chat_stream uses the
    // SamplingOptions it is given. Kept so the executor's config shape stays
    // uniform with the other runtimes.
    double sampling_temperature{};
    std::uint64_t sampling_seed{33'377'335U};
    // Worker threads used to read a layer's missing expert records in
    // parallel from NVMe. 1..64.
    std::uint32_t io_threads{6U};
    bool verbose{};
    bool load_progress{};
    // Reuse the K/V state when a new prompt strictly extends the fed
    // sequence.
    bool incremental_continuation{true};
};

struct FlintRunMetrics {
    std::uint64_t prompt_tokens{};
    std::uint64_t prefill_tokens{};
    std::uint64_t reused_prompt_tokens{};
    std::uint64_t decode_tokens{};
    double prefill_seconds{};
    double decode_seconds{};
    // Routed-expert residency. One request is one selected expert of one MoE
    // layer for one token.
    std::uint64_t expert_requests{};
    std::uint64_t vram_hits{};
    std::uint64_t ram_hits{};
    std::uint64_t ssd_reads{};
    std::uint64_t ssd_bytes{};
    // Routed experts replaced by an already-resident one (approximate decode
    // mode only).
    std::uint64_t substitutions{};
};

struct FlintGenerationResult {
    std::string text;
    std::vector<std::uint32_t> prompt_token_ids;
    std::vector<std::uint32_t> generated_token_ids;
    std::vector<TokenLogprob> logprobs;
    FlintRunMetrics metrics;
    std::vector<std::string> errors;
    bool stopped{};

    [[nodiscard]] bool ok() const noexcept { return errors.empty(); }
};

class FlintRuntime {
public:
    FlintRuntime();
    ~FlintRuntime();
    FlintRuntime(const FlintRuntime&) = delete;
    FlintRuntime& operator=(const FlintRuntime&) = delete;

    [[nodiscard]] ValidationResult initialize(const std::string& model_directory,
                                              const FlintRuntimeConfig& config);

    [[nodiscard]] FlintGenerationResult generate_chat_stream(
        std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
        std::uint32_t maximum_new_tokens, const SamplingOptions& sampling,
        std::span<const std::string> stop, const std::string& reasoning_effort,
        const TokenStreamCallback& on_token);

    // Feeds `tokens` after a reusable cached prefix (when
    // incremental_continuation is on and the cached sequence is a strict
    // prefix) and returns the final-position logits. A non-continuable call
    // resets the sequence first.
    [[nodiscard]] ParseResult<std::vector<float>> forward_tokens(
        std::span<const std::uint32_t> tokens, FlintRunMetrics* metrics = nullptr);
    [[nodiscard]] ParseResult<std::vector<std::uint32_t>> tokenize(const std::string& text) const;
    [[nodiscard]] std::string detokenize(std::span<const std::uint32_t> tokens) const;
    void reset_sequence();

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

// KV ring capacity for a sliding layer under chunked prefill. A chunk appends
// all of its rows before computing any of them, so the ring must still hold
// the window the chunk's first row attends to plus the chunk's own rows:
// `window + chunk_tokens - 1`. Plain attention() keeps working with the larger
// ring because a query reads at most `window` consecutive rows.
[[nodiscard]] constexpr int flint_sliding_capacity(int window, int chunk_tokens) {
    return window + chunk_tokens - 1;
}

// Reproduces the checkpoint's chat_template.jinja byte for byte. `tools` is the
// request's function list: each is rendered into the template's tool preamble,
// and assistant turns render their reasoning, content and calls exactly as the
// template does. Flint's template has no thinking switch and no reasoning
// budget, so both arguments are ignored (they exist for the shared executor
// surface). Assistant content and reasoning are rendered verbatim, which keeps
// a prior assistant turn's tokens identical to the ones the runtime generated,
// so the next prompt can reuse the cached prefix.
[[nodiscard]] std::string render_flint_chat_prompt(
    std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
    const std::string& reasoning_effort, bool enable_thinking);

}  // namespace strata
