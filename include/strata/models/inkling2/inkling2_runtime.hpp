#pragma once

#include "strata/models/inkling2/inkling2_mtp.hpp"
#include "strata/platform/result.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>

namespace strata::inkling2 {

struct RuntimeOptions {
    int device{0};
    std::uint32_t context{2048};
    std::uint32_t chunk{1024};  // maximum prefill tokens per forward; may shrink to fit VRAM
    // Independent sequences this runtime holds. Each owns its KV rings,
    // short-conv histories and position, and one batched decode step advances one
    // token of up to eight of them at once (see Inkling2Runtime::decode_batch).
    // 1 is the single-sequence runtime every earlier path used.
    std::uint32_t sequences{1};
    // Visit-major prompt prefill page, in tokens: a whole number of chunks, or
    // 0 to keep the chunked path. Every visit then runs over the whole page
    // before the next visit starts, so one expert record read from host RAM
    // serves `prefill_span` tokens instead of `chunk`. Only the residual
    // streams cross a visit; attention and the loop scratch stay chunk-sized.
    // The tile is the chunk, so both paths produce identical logits
    // (docs/models/inkling2-prefill-span.md). The page is admitted against the
    // VRAM budget with its fixed buffers, and the chunk used as its tile is the
    // one the budget left.
    std::uint32_t prefill_span{0};    bool profile{};
    // Keep the routed expert ids of the last forward chunk (last_routes()).
    bool record_routes{};
    // VRAM expert cache. Experts not resident are read from mapped pinned
    // RAM. Residency follows a decayed per-expert use count and changes only
    // between forwards, by budgeted asynchronous copies; it never changes
    // which experts a token uses or the bits they produce.
    double vram_headroom_gib{0.5};       // VRAM left free after the cache
    double expert_cache_gib{-1.0};       // < 0: all free VRAM; 0: no cache
    std::uint32_t decode_promotions{8};  // promotions planned per decode forward
    std::uint32_t prefill_promotions{96};// ... per prefill chunk
    double cache_decay{0.99};            // per-token score decay
    // Hybrid decode: CPU threads computing the non-resident routes of
    // one-token forwards (bit-identical to the GPU); 0 reads them over PCIe.
    std::uint32_t cpu_threads{8};
    // Multi-token forwards group routes by expert so each expert is read
    // once per visit (same bits as the per-route projection).
    bool grouped_prefill{true};
    // Fill the VRAM cache at load, whole layers by passes per token.
    bool preload_experts{true};
    // Host budget for one prompt-boundary snapshot of the sequence state, which
    // costs the consumed rows of the eight full-attention visits (32 KiB per
    // token) plus the 40 sliding rings (~320 MiB with a 1024-token prefill
    // chunk): ~2 GiB at a 50k-token prompt. 0 disables snapshots; a state larger
    // than the budget is not kept, and the request then only reuses the live
    // sequence by exact extension.
    double snapshot_gib{2.0};
    // Speculative decoding: propose a block of tokens with the checkpoint's
    // DSpark drafter (mtp.safetensors, STRATA_INKLING2_MTP) and verify it with
    // one multi-token forward (docs/models/inkling2-mtp.md). Requires greedy
    // sampling and one sequence. Reserves the verify step's logits rows.
    bool speculation{};
    // Verify a draft block with one plain append per candidate instead of one
    // multi-token forward. That is bit-identical to plain decode by construction
    // (it *is* the plain path) and costs a forward per candidate, so it does not
    // pay for itself: it exists to hold the accept/rewind machinery to a
    // token-identical stream, and to measure what the drafter proposed. The tiled
    // verify is the fast, empirically-identical mode
    // (STRATA_INKLING2_SPEC_EXACT=1 turns this on).
    bool spec_exact{};
    // The drafter file (STRATA_INKLING2_MTP); required when speculation is on.
    std::string mtp_path;
    // Keep the eight full-attention visits' KV as four-bit Walsh-Hadamard
    // rotated groups (inkling2_attention.hpp: initialize's kv4 flag) instead of
    // exact FP16, in every sequence and in prompt-boundary snapshots too.
    // Default off: exact FP16 KV.
    bool kv4{false};
};

struct RuntimeProfile {
    double total_ms{};
    double attention_ms{};
    double moe_ms{};          // includes mapped expert reads over PCIe
    double projection_ms{};   // subset of MoE; includes mapped expert reads
    double gather_ms{};       // subset of projection: waiting for and gathering CPU routes
    double pre_attention_ms{};// stream mixes and loop controllers before attention
    double pre_moe_ms{};      // residual update, FFN mix and norm before the router
    std::uint64_t vram_bytes{};
    std::uint64_t spine_bytes{};           // native non-expert VRAM weights
    std::uint64_t attention_bytes{};       // exact FP16 KV (all 48 visits), short-conv history and attention scratch
    std::uint64_t full_kv_bytes{};         // of which: full-attention visit caches (K+V)
    std::uint64_t workspace_bytes{};      // temporary activations and sequence metadata, including short-conv
    std::uint64_t free_vram_bytes{};      // device-wide free memory after allocating the arena, at load
    std::uint32_t prefill_chunk_tokens{}; // selected maximum prefill chunk
    // Visit-major page in tokens (0: the chunked path); always a whole number
    // of the admitted chunk (docs/models/inkling2-prefill-span.md).
    std::uint32_t prefill_page_tokens{};
    std::uint64_t pinned_expert_bytes{};
    std::uint64_t pinned_other_bytes{};   // embedding table in mapped pinned RAM
    // The DSpark drafter's own VRAM (weights, fold, context rings, scratch).
    // It is allocated before the arena and so comes out of it.
    std::uint64_t drafter_bytes{};
    std::uint64_t expert_cache_bytes{};   // VRAM arena (included in vram_bytes)
    std::uint64_t expert_cache_slots{};
    std::uint64_t expert_uses{};          // routed (visit, token, rank) uses
    std::uint64_t expert_vram_uses{};     // ... served from the VRAM cache
    std::uint64_t promotions{};
    std::uint64_t promoted_bytes{};
    std::uint64_t cpu_routes{};           // routes computed by the CPU workers
    double cpu_ms{};                      // their request-to-reply time
    double residency_ms{};                // host time planning residency between forwards
    double launch_ms{};                   // host time enqueueing forwards (before the final wait)
};

// Optional, synchronous host checkpoint of [tokens, hidden] for one tile of
// the forward. Visit is -1 for embedding and final norm. `position` is the
// absolute position of the tile's first row, so a visit-major page reports one
// call per tile. Data is borrowed only during the callback.
enum class ResidualStage { Embedding, Attention, Ffn, OutputNorm };
using ResidualTrace = std::function<void(ResidualStage, int visit, int position,
                                         std::span<const float>)>;

// One sequence on one GPU. Not thread safe; calls may move between threads
// once the previous call completes. The runtime does not own a tokenizer.
class Inkling2Runtime {
public:
    Inkling2Runtime();
    ~Inkling2Runtime();
    Inkling2Runtime(const Inkling2Runtime&) = delete;
    Inkling2Runtime& operator=(const Inkling2Runtime&) = delete;

    [[nodiscard]] static int device_count() noexcept;
    [[nodiscard]] ValidationResult initialize(const std::string& gguf, const RuntimeOptions& options);
    [[nodiscard]] ValidationResult reset();
    // Append prompt chunks or individual decode tokens. Computes logits only
    // at the final position, over the unpadded vocabulary. `logits()` is valid
    // until the next mutation. CUDA execution errors require reset; input
    // validation does not advance the sequence or invalidate previous logits.
    [[nodiscard]] ValidationResult append(std::span<const std::uint32_t> tokens,
                                          const ResidualTrace& trace = {});
    // Host copy of the state of the live sequence (attention rings, short-conv
    // histories, FFN post-conv history) at position(). A later
    // restore_sequence() puts the sequence back exactly there, so a request can
    // restart from the end of an earlier request's prompt instead of prefilling
    // it again. sequence_state_bytes() is fixed by initialize().
    [[nodiscard]] std::uint64_t sequence_state_bytes() const noexcept;
    [[nodiscard]] ValidationResult save_sequence(std::span<std::byte> out) const;
    // `position` must be the position the state was saved at; logits are
    // invalid afterwards until the next append.
    [[nodiscard]] ValidationResult restore_sequence(std::span<const std::byte> in,
                                                    std::uint32_t position);

    [[nodiscard]] std::span<const float> logits() const noexcept;
    [[nodiscard]] std::uint32_t position() const noexcept;

    // --- Speculative verify -----------------------------------------------
    // One forward of 2 to 8 candidate tokens at the sequence's current position
    // that reports the logits of every row: row t at logits[t * vocabulary],
    // `tokens * vocabulary` floats. The logits of the last row become the
    // sequence's logits, as with append(). A row keeps the arithmetic (and so
    // the bits) of a one-token forward: the projections take the same matvec
    // path, the MoE hands its non-resident routes to the same CPU workers, and
    // only the attention tile differs.
    [[nodiscard]] ValidationResult verify(std::span<const std::uint32_t> tokens,
                                          std::span<float> logits);
    [[nodiscard]] ValidationResult verify(int slot, std::span<const std::uint32_t> tokens,
                                          std::span<float> logits);
    // Undo the positions a verify consumed but the accepted prefix does not keep:
    // the sequence goes back to `position` (<= where it stands), which must be a
    // position it has consumed, and `logits` (one vocabulary row) becomes the
    // sequence's logits for it. Everything a sequence carries across tokens is
    // position-addressed, so nothing else is undone.
    [[nodiscard]] ValidationResult rewind(std::uint32_t position, std::span<const float> logits);
    [[nodiscard]] ValidationResult rewind(int slot, std::uint32_t position,
                                          std::span<const float> logits);

    // --- Slots: several independent sequences on one device -----------------
    // A runtime initialized with RuntimeOptions::sequences > 1 holds that many
    // sequences. Slot 0 is the sequence every method above drives, so a
    // one-slot runtime behaves exactly as it always has. The per-slot calls
    // mirror the single-sequence ones; decode_batch advances one token of up to
    // kAttentionDecodeRows slots in a single device step and stays bit-identical
    // per row to appending that token to the slot alone, which is what
    // continuous batching runs on.
    [[nodiscard]] int slots() const noexcept;
    // Drop one slot's KV rings, short-conv histories and position; the other
    // slots keep everything.
    [[nodiscard]] ValidationResult reset(int slot);
    [[nodiscard]] ValidationResult append(int slot, std::span<const std::uint32_t> tokens,
                                          const ResidualTrace& trace = {});
    // tokens[i] is the next token of slots[i]; every slot must be distinct and
    // at a position it has room for. logits(slot) is valid for each row after
    // the step.
    [[nodiscard]] ValidationResult decode_batch(std::span<const int> slots,
                                                std::span<const std::uint32_t> tokens);
    [[nodiscard]] std::span<const float> logits(int slot) const noexcept;
    [[nodiscard]] std::uint32_t position(int slot) const noexcept;
    [[nodiscard]] std::uint64_t sequence_state_bytes(int slot) const noexcept;
    [[nodiscard]] ValidationResult save_sequence(int slot, std::span<std::byte> out) const;
    [[nodiscard]] ValidationResult restore_sequence(int slot, std::span<const std::byte> in,
                                                    std::uint32_t position);

    // --- Speculation, see docs/models/inkling2-mtp.md ----------------------
    // The DSpark drafter this runtime loaded (null unless speculation is on).
    [[nodiscard]] MtpDevice* drafter() noexcept;
    // Device BF16 [5][rows][hidden] taps of the last forward, slot-major:
    // tap t of row r at taps[t * tap_stride() + r * hidden]. The taps of a
    // forward's rows are valid until the next forward.
    [[nodiscard]] const std::uint16_t* taps() const noexcept;
    // The rows of one tap slot, i.e. the page the buffer was sized for.
    [[nodiscard]] std::size_t tap_rows() const noexcept;
    // The distance between two tap slots in elements (tap_rows() * hidden).
    // It is a property of the buffer, not of the forward: a one-token append
    // writes row 0 of every slot and the next slot still sits tap_stride()
    // further on, so this is the stride the drafter is given.
    [[nodiscard]] std::size_t tap_stride() const noexcept;
    // The rows the last forward wrote into each slot (1 to tap_rows()). Its
    // rows are 0..tap_last_rows()-1 of the slot, so the tap row of the last
    // committed position is tap_last_rows() - 1.
    [[nodiscard]] std::size_t tap_last_rows() const noexcept;
    // The embedding stage of one token, BF16 [hidden]: the anchor of a draft
    // block, which no forward has consumed yet.
    [[nodiscard]] ValidationResult embed_anchor(std::uint32_t token, std::uint16_t* out);

    // The options this runtime actually runs with, after the environment
    // overrides (STRATA_INKLING2_*) and after page admission shrank the chunk.
    [[nodiscard]] RuntimeOptions options() const noexcept;
    [[nodiscard]] RuntimeProfile profile() const noexcept;
    void clear_timings() noexcept;
    // With RuntimeOptions::record_routes: the expert ids chosen by the last
    // forward chunk, [visit][token][rank] for 48 visits, `tokens` per visit.
    [[nodiscard]] std::span<const std::int32_t> last_routes(int& tokens) const noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace strata::inkling2
