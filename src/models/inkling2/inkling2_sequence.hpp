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
#include "strata/models/inkling2/inkling2_cartridge.hpp"
#include "strata/engine/model_executor.hpp"
#include "strata/engine/runtime_support.hpp"
#include "strata/engine/sampling.hpp"
#include "strata/platform/result.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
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

}  // namespace strata::inkling2
