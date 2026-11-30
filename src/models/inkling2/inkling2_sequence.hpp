#pragma once

// Cross-request sequence continuation for the Inkling 2 executor, and the one
// request's prefill/decode loop that drives it.
//
// One Inkling2Runtime owns exactly one sequence: reset() drops every visit's KV
// ring, short-conv history and loop-controller state, and append() consumes
// tokens at the current position. Nothing rewinds. Two properties of this
// model decide how much of the state the previous request left behind can be
// reused:
//
//   * KV costs 2 (K,V) * 8 kv heads * 128 values * 2 bytes = 4 KiB per token
//     per visit over 48 visits: 192 KiB of FP16 KV per token of context, so
//     1.5 GiB for an 8k-token conversation. Keeping whole sequence snapshots
//     (the way GLM-5.3's prefix ring does) is not affordable next to the expert
//     arena this model spends its VRAM on.
//   * the sliding-window visits -- two of every three -- keep a 1024-slot ring,
//     so even the runtime could not be handed a mid-conversation rewind point.
//
// The sound rule is therefore the Laguna/Gemma-4 one rather than GLM's
// snapshot-and-restore: reuse only when the whole live sequence is an exact
// token prefix of this request's prompt, then prefill the suffix. That is the
// coding-agent shape -- a client that appends a turn to the conversation it
// just sent, with the rendered template unchanged before the new turn.
//
// SequenceLedger is the bookkeeping alone and generate_sequence is the loop
// that keeps it honest with the runtime. Both are host code with no CUDA in
// them, so tests/test_inkling2_prefix.cpp exercises them against a fake
// runtime instead of a GPU.

#include "strata/engine/chat_protocol.hpp"
#include "strata/models/inkling2/inkling2_attention.hpp"
#include "strata/models/inkling2/inkling2_mtp.hpp"
#include "strata/models/inkling2/inkling2_runtime.hpp"
#include "strata/models/inkling2/inkling2_cartridge.hpp"
#include "strata/engine/model_executor.hpp"
#include "strata/engine/runtime_support.hpp"
#include "strata/engine/sampling.hpp"
#include "strata/platform/result.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <new>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace strata::inkling2 {

// The tokens one live runtime sequence has consumed, in order. `live()` false
// means the runtime's state no longer corresponds to `consumed()` (a fresh
// runtime, a failed append, or a caller that reset it), and the next request
// must prefill in full.
class SequenceLedger {
public:
    // Tokens this request must prefill: 0 when nothing may be reused (the
    // caller then resets), otherwise the length of the prompt past the live
    // prefix. Only a strict extension of the whole live sequence counts; a
    // prompt that equals it exactly returns 0, because prefilling zero tokens
    // would leave the runtime with no logits for the request's last position.
    [[nodiscard]] std::size_t prefill_offset(
        std::span<const std::uint32_t> prompt) const noexcept {
        if (!live_) return 0U;
        return incremental_kv_prefix_tokens(consumed_, prompt);
    }

    [[nodiscard]] bool live() const noexcept { return live_; }
    [[nodiscard]] std::span<const std::uint32_t> consumed() const noexcept {
        return consumed_;
    }

    // The runtime has consumed `prompt` and nothing else.
    void restart(std::span<const std::uint32_t> prompt) {
        consumed_.assign(prompt.begin(), prompt.end());
        live_ = true;
    }
    // The runtime has consumed one more token.
    void extend(std::uint32_t token) { consumed_.push_back(token); }
    // The runtime's state no longer matches what this ledger recorded.
    void invalidate() noexcept {
        live_ = false;
        consumed_.clear();
    }

private:
    std::vector<std::uint32_t> consumed_;
    bool live_{};
};

// The tokens the drafter's context K/V already holds, in order.
//
// The drafter's context rows are a pure function of the token prefix (each row is
// that position's taps through the layer's context projection), so the drafter can
// continue a request exactly when this covers the state the runtime starts from.
// The runtime's own state can be reused in two ways -- the live sequence by exact
// extension (SequenceLedger) and the end of the last prompt by snapshot restore --
// and both hand the drafter a prefix whose rows were written by an earlier
// request. Nothing can rebuild a missing row (the taps are gone), so the two
// reuse paths are only taken when this ledger shows the drafter's ring matches;
// otherwise the request prefills from zero, which is slower and correct.
class DrafterLedger {
public:
    // The drafter's context holds exactly `prefix` when this is true.
    [[nodiscard]] bool covers(std::span<const std::uint32_t> prefix) const noexcept {
        return live_ && tokens_.size() >= prefix.size() &&
               std::equal(prefix.begin(), prefix.end(), tokens_.begin());
    }
    void restart(std::span<const std::uint32_t> tokens) {
        tokens_.assign(tokens.begin(), tokens.end());
        live_ = true;
    }
    void invalidate() noexcept {
        live_ = false;
        tokens_.clear();
    }
    [[nodiscard]] bool live() const noexcept { return live_; }
    [[nodiscard]] std::size_t size() const noexcept { return tokens_.size(); }

private:
    std::vector<std::uint32_t> tokens_;
    bool live_{};
};

// At most one host snapshot of the state at the end of the last request's
// prompt.
//
// Extension-alone reuse (SequenceLedger) requires the next prompt to reproduce
// the generated tokens as well, which a client rarely does: it replays its own
// history, drops or normalizes the reasoning, re-renders tool-call arguments
// with sorted keys, and re-tokenizes the text. The end of the request's prompt is
// the one boundary the client cannot rewrite, so the state there is worth
// keeping: when the next prompt starts with that prompt but not with everything
// the sequence consumed, the snapshot is restored and only the client's version
// of the suffix is prefilled.
//
// One snapshot, capped by bytes: at the shipping 2048-token context the state of
// a sequence is a few hundred MiB, so two are a rounding error in host RAM but a
// whole extra generation is not.
class PromptSnapshot {
public:
    // `maximum_bytes` 0 disables capture; a state larger than it is not kept.
    explicit PromptSnapshot(std::size_t maximum_bytes = 0U)
        : maximum_bytes_(maximum_bytes) {}

    [[nodiscard]] bool live() const noexcept { return live_; }
    [[nodiscard]] std::span<const std::uint32_t> prompt() const noexcept { return prompt_; }
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return bytes_; }

    // The tokens `prompt` must extend for the snapshot to be usable, and the
    // number of them.
    [[nodiscard]] std::size_t reusable(std::span<const std::uint32_t> prompt) const noexcept {
        return live_ ? incremental_kv_prefix_tokens(prompt_, prompt) : 0U;
    }

    void clear() noexcept {
        live_ = false;
        prompt_.clear();
        bytes_.clear();
    }

    // Capture the sequence's state as it stands right after `prompt` was
    // consumed. Failure (a runtime without snapshot support, or a state over the
    // budget) leaves the snapshot empty rather than half-written; the caller
    // keeps working with extension-alone reuse.
    template <class Runtime>
    void capture(Runtime& runtime, std::span<const std::uint32_t> prompt) {
        clear();
        if (maximum_bytes_ == 0U) return;
        const auto bytes = static_cast<std::size_t>(runtime.sequence_state_bytes());
        if (bytes == 0U || bytes > maximum_bytes_) return;
        try {
            bytes_.resize(bytes);
        } catch (const std::bad_alloc&) {
            return;
        }
        if (!runtime.save_sequence(bytes_).ok()) {
            clear();
            return;
        }
        prompt_.assign(prompt.begin(), prompt.end());
        live_ = true;
    }

    // As capture(), for one slot of a multi-sequence runtime (the continuous
    // batching path). Every slot keeps its own snapshot, so a client that
    // replays its own history still restarts from the end of its prompt after
    // another request used the device in between.
    template <class Runtime>
    void capture_slot(Runtime& runtime, int slot, std::span<const std::uint32_t> prompt) {
        clear();
        if (maximum_bytes_ == 0U) return;
        const auto bytes = static_cast<std::size_t>(runtime.sequence_state_bytes(slot));
        if (bytes == 0U || bytes > maximum_bytes_) return;
        try {
            bytes_.resize(bytes);
        } catch (const std::bad_alloc&) {
            return;
        }
        if (!runtime.save_sequence(slot, bytes_).ok()) {
            clear();
            return;
        }
        prompt_.assign(prompt.begin(), prompt.end());
        live_ = true;
    }

    // As restore(), for one slot of a multi-sequence runtime.
    template <class Runtime>
    bool restore_slot(Runtime& runtime, int slot) {
        if (!live_) return false;
        const auto position = static_cast<std::uint32_t>(prompt_.size());
        if (!runtime.restore_sequence(slot, bytes_, position).ok()) {
            clear();
            return false;
        }
        return true;
    }

    // Put the runtime back at the end of the snapshotted prompt. A runtime that
    // refuses leaves the snapshot cleared, so the caller must fall back to a
    // full prefill rather than trust an unknown state.
    template <class Runtime>
    bool restore(Runtime& runtime) {
        if (!live_) return false;
        const auto position = static_cast<std::uint32_t>(prompt_.size());
        if (!runtime.restore_sequence(bytes_, position).ok()) {
            clear();
            return false;
        }
        return true;
    }

private:
    std::size_t maximum_bytes_{};
    std::vector<std::byte> bytes_;
    std::vector<std::uint32_t> prompt_;
    bool live_{};
};

// The chat protocol's view of a token stream, so the loop below needs no
// tokenizer object: which tokens end a turn, which ones the text stream
// suppresses without tools, and how a token decodes.
struct SequencePresentation {
    // `<|message_model|>`, `<|content_text|>`, `<|content_thinking|>` and
    // `<|end_message|>`; -1 when the checkpoint lacks the piece.
    std::int32_t model_tag{-1};
    std::int32_t text_tag{-1};
    std::int32_t thinking_tag{-1};
    std::int32_t end_tag{-1};
    // A tool request needs every frame, so nothing is suppressed.
    bool keep_frames{};
    // EOS and EOT: the token ends the turn and is not consumed by the runtime.
    std::vector<std::uint32_t> end_turn_tokens;
    // Unpadded vocabulary: the logits' own width.
    std::uint32_t vocabulary{};
    std::function<ParseResult<std::string>(std::uint32_t)> decode;
};

// Prefill `prompt` (or only its suffix) and decode up to
// options.maximum_new_tokens tokens, appending each generated token to the
// runtime and to `ledger`. `runtime` is duck-typed on Inkling2Runtime's
// reset()/append()/mount_cartridge()/logits(); the logits must belong to the
// last consumed position.
//
// `cartridges`, when given and non-empty, plans the part of the prompt that is
// still to be prefilled into plain runs and mounts; see
// docs/models/inkling2-cartridges.md. It only ever replaces tokens that would
// otherwise be prefilled, so an exact reuse still wins.
template <class Runtime>
[[nodiscard]] ValidationResult prefill_with_cartridges(
    Runtime& runtime, CartridgePrefiller* cartridges, std::span<const std::uint32_t> prompt,
    std::size_t from, std::uint64_t& mounted_tokens,
    std::vector<CartridgeSegment>* applied = nullptr,
    std::span<const CartridgeSpan> harvest = {}) {
    if (cartridges != nullptr) {
        return cartridges->prefill(runtime, prompt, from, &mounted_tokens, applied, harvest);
    }
    return runtime.append(prompt.subspan(from));
}

template <class Runtime>
[[nodiscard]] GenerationResult generate_sequence(
    Runtime& runtime, SequenceLedger& ledger, PromptSnapshot& snapshot,
    std::span<const std::uint32_t> prompt, const GenerationOptions& options,
    const SequencePresentation& presentation, bool continuation_enabled,
    const TokenStreamCallback& on_token, CartridgePrefiller* cartridges = nullptr,
    std::span<const CartridgeSpan> harvest = {}) {
    using Clock = std::chrono::steady_clock;
    GenerationResult result;
    result.prompt_token_ids.assign(prompt.begin(), prompt.end());
    result.metrics.prompt_tokens = prompt.size();
    if (options.maximum_new_tokens == 0) return result;

    const auto prefill_started = Clock::now();
    // Fast path: the live sequence already holds an exact prefix of this prompt.
    auto reused = continuation_enabled ? ledger.prefill_offset(prompt) : 0U;
    // Cartridges only ever cover tokens that would otherwise be prefilled, so
    // every exact reuse still wins over them.
    std::uint64_t mounted = 0U;
    ValidationResult checked;
    if (reused >= prompt.size()) reused = 0U;  // nothing left to consume: prefill in full
    if (reused != 0U) {
        checked = prefill_with_cartridges(runtime, cartridges, prompt, reused, mounted, nullptr, harvest);
    } else {
        // Second chance: restart from the end of the previous request's prompt,
        // which is the boundary the client cannot rewrite, and prefill the
        // client's own version of everything after it.
        if (continuation_enabled) reused = snapshot.reusable(prompt);
        if (reused >= prompt.size()) reused = 0U;
        if (reused != 0U && snapshot.restore(runtime)) {
            checked = prefill_with_cartridges(runtime, cartridges, prompt, reused, mounted, nullptr, harvest);
        } else {
            reused = 0U;
            snapshot.clear();
            checked = runtime.reset();
            if (checked.ok()) checked = prefill_with_cartridges(runtime, cartridges, prompt, 0, mounted, nullptr, harvest);
        }
    }
    if (!checked.ok()) {
        // A failed append (or a refused reset) leaves the runtime's state
        // unknown, so the next request may neither extend it nor restart from
        // the snapshot.
        ledger.invalidate();
        snapshot.clear();
        result.errors = std::move(checked.errors);
        return result;
    }
    ledger.restart(prompt);
    result.metrics.prefill_tokens = prompt.size() - reused - mounted;
    result.metrics.reused_prompt_tokens = reused;
    result.metrics.cartridge_tokens = mounted;
    result.metrics.incremental_kv_continuation = reused != 0U;
    result.metrics.prefill_seconds =
        std::chrono::duration<double>(Clock::now() - prefill_started).count();
    // The end of this request's prompt is the boundary worth keeping.
    snapshot.capture(runtime, prompt);

    const auto decode_started = Clock::now();
    StopSequenceBuffer output(options.stop);
    std::mt19937_64 random(options.sampling.seed);
    std::vector<std::uint32_t> counts(presentation.vocabulary);
    bool thinking = false;
    for (std::uint32_t i = 0; i < options.maximum_new_tokens; ++i) {
        auto sampled = sample_logits(runtime.logits(), options.sampling,
                                     {counts, result.generated_token_ids}, random);
        if (!sampled.ok()) {
            result.errors = std::move(sampled.errors);
            break;
        }
        const auto token = sampled.token;
        if (std::find(presentation.end_turn_tokens.begin(),
                      presentation.end_turn_tokens.end(), token) !=
            presentation.end_turn_tokens.end()) {
            result.stopped = true;
            break;
        }
        ++counts[token];
        result.generated_token_ids.push_back(token);
        if (options.sampling.return_logprobs) {
            result.logprobs.push_back(std::move(sampled));
        }

        // The tool protocol needs the model header (before the function name)
        // and end_message to find each invocation. With no tools, keep the
        // existing plain-text + reasoning stream.
        const auto id = static_cast<std::int32_t>(token);
        if (presentation.keep_frames ||
            (id != presentation.model_tag && id != presentation.text_tag &&
             (id != presentation.end_tag || thinking))) {
            auto piece = presentation.decode(token);
            if (!piece.ok()) {
                result.errors = std::move(piece.errors);
                break;
            }
            output.append(token, piece.value, on_token);
        }
        if (id == presentation.thinking_tag) thinking = true;
        if (id == presentation.end_tag) thinking = false;
        if (output.stopped() || output.cancelled() ||
            i + 1 == options.maximum_new_tokens) {
            break;
        }
        checked = runtime.append(std::span(&token, 1));
        if (!checked.ok()) {
            ledger.invalidate();
            result.errors = std::move(checked.errors);
            break;
        }
        ledger.extend(token);
    }
    output.finish(on_token);
    result.stopped = result.stopped || output.stopped() || output.cancelled();
    result.text = output.text();
    result.metrics.decode_tokens = result.generated_token_ids.size();
    result.metrics.decode_seconds =
        std::chrono::duration<double>(Clock::now() - decode_started).count();
    return result;
}


// How long a draft block has to be, from measured rates rather than a fixed
// guess: a block's rate is (anchor + landed drafts) over (draft + verify), a
// plain append's is one token over (append), and the width follows the ratio.
// 0 drafts means "append one token at a time" -- the plain path -- so a prompt
// the drafter cannot help with costs at most the width's exploration, and a
// drafter that stops paying is retried after kProbeTokens plain appends (a new
// prompt, or a new phase of the same one, can land drafts where the last did
// not). The exploration is one block when the first one is clearly worse than
// plain (kSevere), two when it is marginal (kBackOff).
//
// The rate a block must beat is the *fastest plain step that followed a plain
// step*: an append that follows a block is charged the block's arena churn, and
// counting such steps as the baseline is how the plan used to keep running
// blocks that lost 30% (docs/models/inkling2-mtp.md, "Round 5").
// See docs/models/inkling2-mtp.md ("Verify and accept").
struct SpeculationPlan {
    static constexpr int kMaximum = 7;         // drafts() of the block geometry
    static constexpr int kCalibration = 8;     // plain appends before the first block
    static constexpr int kProbeTokens = 128;   // plain appends before retrying
    static constexpr double kBackOff = 0.97;   // a block this much worse is waste
    static constexpr double kSevere = 0.85;    // ... and this much worse is no cold start
    static constexpr double kGrow = 1.10;      // a full block this much better grows

    int width{0};                 // drafts per block; 0 = plain appends only
    double acceptance{0.0};       // landed drafts per proposal, an EMA
    double plain_ms{0.0};         // one-token append, an EMA
    int probes{0};
    int threshold{kCalibration};
    int bad{0};                   // consecutive blocks below kBackOff
    // STRATA_INKLING2_SPEC_WIDTH pins the width instead of adapting it: 0 forbids
    // blocks, 1..kMaximum forces that many. It exists to measure the cost and the
    // acceptance of a width directly, without the plan's own feedback deciding
    // which widths get sampled.
    int fixed{-1};

    [[nodiscard]] int drafts(int position, std::uint32_t remaining) const noexcept {
        int count = fixed >= 0 ? fixed : width;
        // Keep every candidate row inside one attention split band: a row's
        // one-token partition changes where its span crosses a multiple of 8192.
        const int room = 8192 - (position % 8192);
        count = std::min(count, std::max(0, room - 1));
        count = std::min(count, static_cast<int>(remaining) - 1);
        return std::clamp(count, 0, kMaximum);
    }

    // One block: what it proposed and landed, and what the two halves cost.
    void observe_block(int proposed, int landed, double draft_ms, double verify_ms,
                       double plain_step_ms) noexcept {
        if (fixed >= 0) return;
        if (plain_step_ms > 0.0) {
            plain_ms = plain_ms > 0.0 ? 0.7 * plain_ms + 0.3 * plain_step_ms : plain_step_ms;
        }
        if (proposed <= 0) return;
        acceptance = 0.7 * acceptance + 0.3 * static_cast<double>(landed) / static_cast<double>(proposed);
        const double spent = draft_ms + verify_ms;
        if (spent <= 0.0 || plain_ms <= 0.0) return;
        const double block_rate = static_cast<double>(1 + landed) / spent;
        const double plain_rate = 1.0 / plain_ms;
        // One block is a sample of two or three tokens, and its cost carries a
        // cold-start term (the drafter's weights and the folded bias are cold in
        // L2 on the first block of a turn): a block that lands every draft can
        // still measure 0.97x the plain rate. Backing off on that single sample
        // cost the whole gain on the tool-style prompt, where the drafter landed
        // 15 of 17 drafts and the plan dropped to plain appends for 128 tokens.
        // Two consecutive bad blocks are a rate, so that is what backs off.
        if (width > 0 && block_rate < kBackOff * plain_rate) {
            ++bad;
            // Two marginal blocks are a rate; one that loses a third of a token's
            // cost is not a cold-start sample and waiting for a second doubles the
            // exploration waste on a turn that never gets a good block (prose-10k:
            // two blocks at 0.46x plain cost 6% of a 96-token turn).
            if (bad >= 2 || block_rate < kSevere * plain_rate) {
                width = width > 2 ? width - 2 : 0;
                bad = 0;
                if (width == 0) {
                    probes = 0;
                    threshold = kProbeTokens;
                }
            }
        } else {
            bad = 0;
        }
        if (width > 0 && block_rate > kGrow * plain_rate && landed == proposed && width < kMaximum) {
            ++width;
        }
    }

    // A plain append happened: it is the baseline the blocks are measured
    // against, and enough of them in a row retry a drafter that stopped paying.
    //
    // Only a step that followed a *plain* step is a baseline. The append right
    // after a block is slower than decode -- the block's expert reads churned the
    // arena -- so counting it let a block that loses 30% look like a win: on a
    // code prompt at 10k the plan ran 25 such blocks and the turn came out at
    // 0.77x plain decode (docs/models/inkling2-mtp.md, "Round 5"). The baseline is
    // the *fastest* clean step, because the first appends of a turn are cold
    // (weights and experts still streaming in) and a mean of them would be just as
    // optimistic in the block's favour. A baseline that is a little too fast only
    // makes the plan give up on a marginal block, which is the safe direction.
    void observe_plain(double step_ms, bool clean) noexcept {
        if (fixed >= 0) return;
        if (step_ms > 0.0 && clean) {
            plain_ms = plain_ms > 0.0 ? std::min(plain_ms, step_ms) : step_ms;
        }
        if (width == 0 && ++probes >= threshold) {
            width = 2;
            probes = 0;
            threshold = kProbeTokens;
        }
    }
};

// Greedy generation with the DSpark drafter: every block proposes up to seven
// drafts, one multi-token target forward verifies them, the longest matching
// prefix plus the target's own next token is emitted, and the sequence rewinds
// to the accepted prefix. Every emitted token is the target's own greedy choice
// at its position (docs/models/inkling2-mtp.md, "Verify and accept").
[[nodiscard]] inline GenerationResult generate_sequence_speculative(
    Inkling2Runtime& runtime, SequenceLedger& ledger, PromptSnapshot& snapshot,
    DrafterLedger& drafter_ledger, std::span<const std::uint32_t> prompt,
    const GenerationOptions& options, const SequencePresentation& presentation,
    bool continuation_enabled, const TokenStreamCallback& on_token) {
    using Clock = std::chrono::steady_clock;
    GenerationResult result;
    result.prompt_token_ids.assign(prompt.begin(), prompt.end());
    result.metrics.prompt_tokens = prompt.size();
    MtpDevice* drafter = runtime.drafter();
    if (options.maximum_new_tokens == 0 || drafter == nullptr) return result;
    constexpr std::size_t hidden = kMtpHidden;
    // Every token the runtime has consumed, so the ledger can be restarted from
    // it whatever the turn does (a verified draft can carry an end-of-turn token
    // past the point the emission stops at).
    std::vector<std::uint32_t> consumed(prompt.begin(), prompt.end());
    std::string error;

    // --- prefill, one page at a time, projecting each page's taps ------------
    const auto prefill_started = Clock::now();
    auto reused = continuation_enabled ? ledger.prefill_offset(prompt) : 0U;
    // A reused runtime state is only useful to the drafter if its context ring
    // already holds that prefix's rows: the rows come from the taps of a forward
    // that is over, so neither the live sequence nor a snapshot can rebuild one.
    // A snapshot restore with a cold drafter is the case an agent client hits
    // (its replay rewrites the prompt tail), and a full prefill is the correct
    // answer there -- a stale ring proposes garbage.
    if (reused != 0U && !drafter_ledger.covers(prompt.first(reused))) {
        ledger.invalidate();
        snapshot.clear();
        reused = 0U;
    }
    ValidationResult checked;
    if (reused == 0U && continuation_enabled) {
        reused = snapshot.reusable(prompt);
        if (reused != 0U && !drafter_ledger.covers(prompt.first(reused))) reused = 0U;
        if (reused != 0U && !snapshot.restore(runtime)) reused = 0U;
    }
    if (reused == 0U) {
        snapshot.clear();
        checked = runtime.reset();
        if (!checked.ok()) {
            ledger.invalidate();
            drafter_ledger.invalidate();
            result.errors = std::move(checked.errors);
            return result;
        }
        if (!drafter->reset(error)) {
            drafter_ledger.invalidate();
            result.errors.push_back(error);
            return result;
        }
    }
    std::size_t position = reused;
    const auto page = std::max<std::size_t>(1U, static_cast<std::size_t>(runtime.options().chunk));
    while (position < prompt.size()) {
        const auto count = std::min(page, prompt.size() - position);
        checked = runtime.append(prompt.subspan(position, count));
        if (!checked.ok()) {
            ledger.invalidate();
            drafter_ledger.invalidate();
            snapshot.clear();
            result.errors = std::move(checked.errors);
            return result;
        }
        if (!drafter->write_context(static_cast<int>(position), static_cast<int>(count), runtime.taps(),
                                    runtime.tap_stride(), error)) {
            result.errors.push_back(error);
            ledger.invalidate();
            drafter_ledger.invalidate();
            return result;
        }
        position += count;
    }
    result.metrics.prefill_tokens = prompt.size() - reused;
    result.metrics.reused_prompt_tokens = reused;
    result.metrics.incremental_kv_continuation = reused != 0U;
    result.metrics.prefill_seconds = std::chrono::duration<double>(Clock::now() - prefill_started).count();
    snapshot.capture(runtime, prompt);

    // --- decode -------------------------------------------------------------
    const auto decode_started = Clock::now();
    StopSequenceBuffer output(options.stop);
    const auto vocab = static_cast<std::size_t>(runtime.logits().size());
    if (vocab == 0) {
        result.errors.emplace_back("Inkling 2: the prompt left no logits");
        ledger.invalidate();
        drafter_ledger.invalidate();
        return result;
    }
    std::vector<float> rows(static_cast<std::size_t>(kAttentionDecodeRows) * vocab, 0.0F);
    std::vector<std::uint32_t> candidates(kAttentionDecodeRows, 0U);
    std::vector<std::uint16_t> anchor(hidden, 0);
    std::vector<float> f_rnn(hidden, 0.0F);
    SpeculationPlan plan;
    if (const char* fixed = std::getenv("STRATA_INKLING2_SPEC_WIDTH"); fixed != nullptr && *fixed != '\0') {
        char* end{};
        const long value = std::strtol(fixed, &end, 10);
        if (end != fixed && *end == '\0' && value >= 0 && value <= SpeculationPlan::kMaximum) {
            plan.fixed = static_cast<int>(value);
        }
    }
    // The tap row of the last committed position and the stride of the forward
    // that produced the taps.
    // The last forward's row count is what the tap stride encodes: the last
    // committed position is its final row.
    // The tap stride is the buffer's slot pitch (tap_rows() * hidden) and does
    // not change; the row of the last committed position does, and it is the
    // last row the previous forward wrote.
    const std::size_t tap_stride = runtime.tap_stride();
    std::size_t last_row = runtime.tap_last_rows() > 0 ? runtime.tap_last_rows() - 1 : 0;
    bool thinking = false;
    bool finished = false;
    std::uint64_t blocks = 0;
    std::uint64_t landed_total = 0;
    double draft_total_ms = 0.0;
    double verify_total_ms = 0.0;
    std::uint64_t proposed_total = 0;
    std::uint32_t step = 0;

    const auto argmax = [&](std::span<const float> row) {
        auto best = std::uint32_t{0};
        for (std::uint32_t i = 1; i < row.size(); ++i) {
            if (row[i] > row[best]) best = i;
        }
        return best;
    };
    // STRATA_INKLING2_SPEC_DEBUG also prints, per step, the greedy token and the
    // top-1 and top-2 logits: a run that differs from plain decode shows its
    // first divergence there, and with what magnitude.
    const bool debug_spec = [] {
        const char* value = std::getenv("STRATA_INKLING2_SPEC_DEBUG");
        return value != nullptr && *value != '\0';
    }();
    Clock::time_point step_started{};
    const auto trace_step = [&](std::uint32_t index, std::uint32_t token, std::span<const float> row) {
        if (!debug_spec) return;
        float top = -INFINITY, second = -INFINITY;
        for (const float value : row) {
            if (value > top) {
                second = top;
                top = value;
            } else if (value > second) {
                second = value;
            }
        }
        const double since =
            std::chrono::duration<double, std::milli>(Clock::now() - step_started).count();
        std::fprintf(stderr, "[spec] step %u token %u top %.9g second %.9g elapsed_ms %.3f\n", index, token,
                     static_cast<double>(top), static_cast<double>(second), since);
    };
    const auto mark_step = [&] { step_started = Clock::now(); };
    // Emits one token; false when the turn ends (a stop token, a stop string,
    // cancellation or the token budget). Mirrors the one-token path.
    const auto emit = [&](std::uint32_t token, bool last) {
        if (std::find(presentation.end_turn_tokens.begin(), presentation.end_turn_tokens.end(), token) !=
            presentation.end_turn_tokens.end()) {
            result.stopped = true;
            return false;
        }
        result.generated_token_ids.push_back(token);
        const auto id = static_cast<std::int32_t>(token);
        if (presentation.keep_frames ||
            (id != presentation.model_tag && id != presentation.text_tag &&
             (id != presentation.end_tag || thinking))) {
            auto piece = presentation.decode(token);
            if (!piece.ok()) {
                result.errors = std::move(piece.errors);
                return false;
            }
            output.append(token, piece.value, on_token);
        }
        if (id == presentation.thinking_tag) thinking = true;
        if (id == presentation.end_tag) thinking = false;
        return !(output.stopped() || output.cancelled() || last);
    };

    const auto context_limit = static_cast<std::uint32_t>(runtime.options().context);
    // Whether the previous token came from a plain append. The plan only takes a
    // baseline from such a step: one that follows a block is charged the block's
    // own arena churn (SpeculationPlan::observe_plain).
    bool previous_plain = true;
    while (step < options.maximum_new_tokens && !finished) {
        if (runtime.position() >= context_limit) break;
        mark_step();
        const auto anchor_logits = runtime.logits();
        if (anchor_logits.size() != vocab) {
            result.errors.emplace_back("Inkling 2: no logits for the next token");
            break;
        }
        // The token this step produces. After a block it is the row the rewind
        // published, i.e. the target's own choice at the accepted prefix; the
        // first step takes it from the prompt's last logits. It is consumed by
        // whatever follows: the verify of the next block, or a plain append when
        // there is no room for one.
        const auto best = argmax(anchor_logits);
        trace_step(step, best, anchor_logits);
        if (!emit(best, step + 1 == options.maximum_new_tokens)) {
            ++step;
            break;
        }
        ++step;
        if (runtime.position() >= context_limit) break;
        const auto start_position = runtime.position();
        const auto remaining = options.maximum_new_tokens - step;
        // STRATA_INKLING2_SPEC_ZERO drives the same loop with no blocks at all:
        // it separates "the drafter's presence" from "a block ran" when a run
        // diverges from plain decode.
        const bool force_plain = [] {
            const char* value = std::getenv("STRATA_INKLING2_SPEC_ZERO");
            return value != nullptr && *value != '\0' && *value != '0';
        }();
        const int drafts = !force_plain && remaining >= 1 &&
                                   start_position + kAttentionDecodeRows <= context_limit
                               ? plan.drafts(static_cast<int>(start_position), remaining + 1)
                               : 0;
        if (drafts == 0) {
            const auto plain_started = Clock::now();
            checked = runtime.append(std::span<const std::uint32_t>(&best, 1));
            if (!checked.ok()) {
                result.errors = std::move(checked.errors);
                break;
            }
            // The baseline a block is measured against, and the probe counter for
            // a drafter that stopped paying (docs/models/inkling2-mtp.md).
            plan.observe_plain(std::chrono::duration<double, std::milli>(Clock::now() - plain_started).count(),
                               previous_plain);
            previous_plain = true;
            consumed.push_back(best);
            // A plain append is still a consumed position: the drafter's context
            // needs that row, or a block after a run of plain appends (which is
            // what a probe is) would read a stale ring.
            if (!drafter->write_context(static_cast<int>(start_position), 1, runtime.taps(), tap_stride,
                                        error)) {
                result.errors.push_back(error);
                break;
            }
            last_row = 0;
            continue;
        }
        checked = runtime.embed_anchor(best, anchor.data());
        if (!checked.ok()) {
            result.errors = std::move(checked.errors);
            break;
        }
        const auto draft_started = Clock::now();
        if (!drafter->compute_f_rnn(runtime.taps() + last_row * hidden, tap_stride, f_rnn.data(), error)) {
            result.errors.push_back(error);
            break;
        }
        candidates[0] = best;
        // The drafter writes exactly `drafts` tokens; the buffer is the geometry's
        // width so a shorter block can never write past a smaller allocation (it
        // did: a two-draft block wrote seven, straight into the host heap).
        std::vector<std::uint32_t> proposed(static_cast<std::size_t>(kAttentionDecodeRows), 0U);
        if (!drafter->draft_block(static_cast<int>(start_position), best, anchor.data(), f_rnn.data(),
                                  drafts, proposed.data(), nullptr, error)) {
            result.errors.push_back(error);
            break;
        }
        for (int i = 0; i < drafts; ++i) {
            candidates[static_cast<std::size_t>(i) + 1] = proposed[static_cast<std::size_t>(i)];
        }
        const auto verify_rows = static_cast<std::size_t>(drafts) + 1;
        const double draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - draft_started).count();
        const auto verify_started = Clock::now();
        const bool exact = runtime.options().spec_exact;
        std::vector<float> pending;
        std::size_t keep = 0;
        if (exact) {
            // The exact verify: consume the candidates one at a time with the
            // ordinary append, so every position is computed by the same forward
            // a plain decode runs. That is bit-identical by construction (it *is*
            // the plain path) and costs one forward per candidate, so it exists to
            // hold the accept/rewind machinery to a token-identical stream and to
            // measure the block's proposals - not to be faster.
            pending.assign(vocab, 0.0F);
            for (int i = 0; i <= drafts; ++i) {
                checked = runtime.append(std::span(candidates).subspan(static_cast<std::size_t>(i), 1));
                if (!checked.ok()) break;
                // The logits after consuming candidate i are the ones that predict
                // position p + i + 1.
                std::copy(runtime.logits().begin(), runtime.logits().end(), pending.begin());
                // One row per append: the drafter's context is written from the
                // tap row that append just produced.
                if (!drafter->write_context(static_cast<int>(start_position) + i, 1, runtime.taps(),
                                            tap_stride, error)) {
                    result.errors.push_back(error);
                    break;
                }
                if (i < drafts) {
                    if (argmax(pending) == candidates[static_cast<std::size_t>(i) + 1]) {
                        ++keep;
                    } else {
                        break;
                    }
                }
            }
            if (!checked.ok()) {
                result.errors = std::move(checked.errors);
                break;
            }
            // `pending` is the logits at the kept position: the loop stopped either
            // after the last candidate or at the first mismatch, and both leave the
            // sequence exactly one position past the kept prefix.
            checked = runtime.rewind(static_cast<std::uint32_t>(start_position + keep + 1), pending);
        } else {
            checked = runtime.verify(std::span(candidates).first(verify_rows),
                                     std::span(rows).first(verify_rows * vocab));
            if (!checked.ok()) {
                result.errors = std::move(checked.errors);
                break;
            }
            while (keep < static_cast<std::size_t>(drafts) &&
                   argmax(std::span(rows).subspan(keep * vocab, vocab)) == candidates[keep + 1]) {
                ++keep;
            }
            checked = runtime.rewind(static_cast<std::uint32_t>(start_position + keep + 1),
                                     std::span(rows).subspan(keep * vocab, vocab));
        }
        const double verify_ms = std::chrono::duration<double, std::milli>(Clock::now() - verify_started).count();
        if (!checked.ok()) {
            result.errors = std::move(checked.errors);
            break;
        }
        // STRATA_INKLING2_SPEC_DEBUG: what a block proposed against what the
        // target chose at those positions, for the first few blocks of a turn.
        // The two rows are the acceptance measurement's own evidence.
        if (const char* debug = std::getenv("STRATA_INKLING2_SPEC_DEBUG");
            debug != nullptr && *debug != '\0' && blocks < 3) {
            std::fprintf(stderr, "[spec] block %llu at %u width %zu anchor %u: drafts",
                         static_cast<unsigned long long>(blocks), start_position,
                         static_cast<std::size_t>(drafts), best);
            for (int i = 0; i < drafts; ++i) std::fprintf(stderr, " %u", candidates[static_cast<std::size_t>(i) + 1]);
            if (!exact) {
                std::fprintf(stderr, " | target");
                for (int i = 0; i < drafts; ++i) {
                    std::fprintf(stderr, " %u",
                                 argmax(std::span(rows).subspan(static_cast<std::size_t>(i) * vocab, vocab)));
                }
            }
            std::fprintf(stderr, " | kept %zu draft_ms %.3f verify_ms %.3f\n", keep, draft_ms, verify_ms);
        }
        consumed.push_back(best);
        for (std::size_t i = 0; i < keep; ++i) consumed.push_back(candidates[i + 1]);
        // The exact path wrote each consumed row's context as it went (one tap row
        // per append); the tiled verify has the whole block's rows in one buffer.
        if (!exact &&
            !drafter->write_context(static_cast<int>(start_position), static_cast<int>(keep) + 1, runtime.taps(),
                                    tap_stride, error)) {
            result.errors.push_back(error);
            break;
        }
        last_row = exact ? 0 : keep;
        previous_plain = false;
        blocks += 1;
        landed_total += keep;
        draft_total_ms += draft_ms;
        verify_total_ms += verify_ms;
        proposed_total += static_cast<std::uint64_t>(drafts);
        plan.observe_block(drafts, static_cast<int>(keep), draft_ms, verify_ms, 0.0);
        bool keep_going = true;
        for (std::size_t i = 0; i < keep && keep_going; ++i) {
            keep_going = emit(candidates[i + 1], step + 1 == options.maximum_new_tokens);
            ++step;
        }
        if (!keep_going) {
            finished = true;
            break;
        }
    }
    output.finish(on_token);
    result.stopped = result.stopped || output.stopped() || output.cancelled();
    result.text = output.text();
    result.metrics.decode_tokens = result.generated_token_ids.size();
    result.metrics.decode_seconds = std::chrono::duration<double>(Clock::now() - decode_started).count();
    if (debug_spec) {
        std::fprintf(stderr,
                     "[spec] summary blocks %llu drafts %llu kept %llu draft_ms %.1f verify_ms %.1f "
                     "plain_ms_ema %.2f width %d\n",
                     static_cast<unsigned long long>(blocks), static_cast<unsigned long long>(proposed_total),
                     static_cast<unsigned long long>(landed_total), draft_total_ms, verify_total_ms, plan.plain_ms,
                     plan.width);
    }
    result.metrics.verify_blocks = blocks;
    result.metrics.accepted_per_block =
        blocks > 0 ? static_cast<double>(landed_total) / static_cast<double>(blocks) : 0.0;
    // The runtime may hold more (a verified draft past an end-of-turn token) or
    // fewer positions than the emission used: the ledger follows the runtime.
    if (result.errors.empty()) {
        ledger.restart(consumed);
        // The drafter's ring holds the rows of exactly these tokens (each row is
        // written when its position is consumed), so the next request may reuse a
        // prefix of them -- and only a prefix.
        drafter_ledger.restart(consumed);
    } else {
        ledger.invalidate();
        drafter_ledger.invalidate();
        snapshot.clear();
    }
    return result;
}

}  // namespace strata::inkling2
