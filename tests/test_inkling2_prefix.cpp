#include "test.hpp"

#include "../src/models/inkling2/inkling2_sequence.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace strata::inkling2;
using strata::GenerationOptions;
using strata::greedy_sampling;
using strata::ParseResult;
using strata::TokenStreamCallback;
using strata::ValidationResult;

constexpr std::uint32_t kVocabulary = 64U;

// Stands in for Inkling2Runtime: it records what a real sequence would have
// consumed and makes its logits a deterministic function of exactly that, which
// is the property prefix reuse depends on ("the state is what the consumed
// prefix produced"). reset() is the only way to lose history, as in the real
// runtime.
class FakeRuntime {
public:
    [[nodiscard]] ValidationResult reset() {
        consumed_.clear();
        ++resets_;
        return {};
    }

    [[nodiscard]] ValidationResult append(std::span<const std::uint32_t> tokens) {
        if (fail_next_append_) {
            fail_next_append_ = false;
            ValidationResult failed;
            failed.errors.emplace_back("simulated CUDA execution error");
            return failed;
        }
        if (tokens.empty()) {
            ValidationResult failed;
            failed.errors.emplace_back("empty append");
            return failed;
        }
        appends_.emplace_back(tokens.begin(), tokens.end());
        consumed_.insert(consumed_.end(), tokens.begin(), tokens.end());
        recompute_logits();
        return {};
    }

    [[nodiscard]] std::span<const float> logits() const noexcept { return logits_; }

    // Prompt-boundary snapshot support: the fake's whole state is its consumed
    // token vector, so a snapshot is a copy of it.
    [[nodiscard]] std::uint64_t sequence_state_bytes() const noexcept { return sizeof(std::uint32_t); }
    strata::ValidationResult save_sequence(std::span<std::byte> out) {
        strata::ValidationResult result;
        if (out.size() != sizeof(std::uint32_t)) {
            result.errors.emplace_back("wrong snapshot size");
            return result;
        }
        ++saves_;
        return result;
    }
    strata::ValidationResult restore_sequence(std::span<const std::byte> in,
                                              std::uint32_t position) {
        strata::ValidationResult result;
        if (in.size() != sizeof(std::uint32_t) || position > consumed_.size()) {
            result.errors.emplace_back("bad restore");
            return result;
        }
        if (fail_next_restore_) {
            fail_next_restore_ = false;
            result.errors.emplace_back("simulated restore failure");
            return result;
        }
        consumed_.resize(position);
        recompute_logits();
        ++restores_;
        return result;
    }

    // Test controls and observations.
    void fail_next_append() noexcept { fail_next_append_ = true; }
    void fail_next_restore() noexcept { fail_next_restore_ = true; }
    [[nodiscard]] int saves() const noexcept { return saves_; }
    [[nodiscard]] int restores() const noexcept { return restores_; }
    [[nodiscard]] std::vector<std::uint32_t> consumed() const { return consumed_; }
    [[nodiscard]] const std::vector<std::vector<std::uint32_t>>& appends() const noexcept {
        return appends_;
    }
    [[nodiscard]] std::vector<std::uint32_t> first_append() const {
        return appends_.empty() ? std::vector<std::uint32_t>{} : appends_.front();
    }
    [[nodiscard]] std::size_t append_count() const noexcept { return appends_.size(); }
    [[nodiscard]] int resets() const noexcept { return resets_; }
    void clear_appends() { appends_.clear(); }

private:
    // Greedy argmax lands on (sum over i of token_i + i) % vocabulary, so a
    // generated token is a function of the history and never of the sampler.
    void recompute_logits() {
        logits_.assign(kVocabulary, 0.0F);
        std::uint64_t sum = 0U;
        for (std::size_t i = 0; i < consumed_.size(); ++i) {
            sum += consumed_[i] + static_cast<std::uint64_t>(i);
        }
        logits_[static_cast<std::size_t>(sum % kVocabulary)] = 1.0F;
    }

    std::vector<std::uint32_t> consumed_;
    std::vector<std::vector<std::uint32_t>> appends_;
    std::vector<float> logits_;
    int resets_{};
    int saves_{};
    int restores_{};
    bool fail_next_append_{};
    bool fail_next_restore_{};
};

SequencePresentation presentation() {
    SequencePresentation p;
    p.vocabulary = kVocabulary;
    p.model_tag = 60;
    p.text_tag = 61;
    p.thinking_tag = 62;
    p.end_tag = 63;
    p.end_turn_tokens = {0U};
    // One ASCII byte per token, so the stream text is checkable.
    p.decode = [](std::uint32_t token) {
        ParseResult<std::string> piece;
        piece.value = std::string(1, static_cast<char>('a' + (token % 26U)));
        return piece;
    };
    return p;
}

GenerationOptions options_for(std::uint32_t maximum_new_tokens) {
    GenerationOptions options;
    options.maximum_new_tokens = maximum_new_tokens;
    options.sampling = greedy_sampling();
    return options;
}

const TokenStreamCallback kNoStream = [](std::uint32_t, std::string_view) {
    return true;
};

std::vector<std::uint32_t> tokens(std::initializer_list<std::uint32_t> values) {
    return std::vector<std::uint32_t>(values);
}

std::vector<std::uint32_t> with(std::vector<std::uint32_t> base,
                                std::initializer_list<std::uint32_t> suffix) {
    base.insert(base.end(), suffix.begin(), suffix.end());
    return base;
}

// A ledger entry point for tests: one request of `maximum_new_tokens`.
strata::GenerationResult run(FakeRuntime& runtime, SequenceLedger& ledger,
                             const std::vector<std::uint32_t>& prompt,
                             std::uint32_t maximum_new_tokens, bool continuation = true,
                             const GenerationOptions* overrides = nullptr) {
    PromptSnapshot none;
    const auto options =
        overrides != nullptr ? *overrides : options_for(maximum_new_tokens);
    return generate_sequence(runtime, ledger, none, prompt, options, presentation(),
                             continuation, kNoStream);
}

// Same, with a prompt-boundary snapshot carried between calls.
strata::GenerationResult run_with_snapshot(FakeRuntime& runtime, SequenceLedger& ledger,
                                          PromptSnapshot& snapshot,
                                          const std::vector<std::uint32_t>& prompt,
                                          std::uint32_t maximum_new_tokens) {
    return generate_sequence(runtime, ledger, snapshot, prompt, options_for(maximum_new_tokens),
                             presentation(), true, kNoStream);
}

}  // namespace

TEST_CASE("Inkling2 prefix continuation prefills a fresh sequence in full") {
    FakeRuntime runtime;
    SequenceLedger ledger;
    const auto prompt = tokens({1U, 2U, 3U, 4U});
    const auto result = run(runtime, ledger, prompt, 1U);
    REQUIRE(result.ok());
    REQUIRE(runtime.first_append() == prompt);
    REQUIRE(result.metrics.reused_prompt_tokens.value_or(99U) == 0U);
    REQUIRE(result.metrics.incremental_kv_continuation == false);
    REQUIRE(result.metrics.prompt_tokens == prompt.size());
    REQUIRE(result.metrics.prefill_tokens == prompt.size());
    REQUIRE(ledger.live());
    // The budget's last token is sampled but never appended, exactly as
    // before prefix reuse: no history has advanced for it.
    REQUIRE(ledger.consumed().size() == prompt.size());
}

TEST_CASE("Inkling2 prefix continuation prefills only the suffix of an extension") {
    FakeRuntime runtime;
    SequenceLedger ledger;
    const auto first = tokens({1U, 2U, 3U, 4U, 5U});
    REQUIRE(run(runtime, ledger, first, 1U).ok());
    const auto consumed = ledger.consumed();
    REQUIRE(consumed.size() == first.size());   // nothing past the prompt

    runtime.clear_appends();
    const auto second = with(std::vector<std::uint32_t>(consumed.begin(), consumed.end()),
                             {7U, 8U, 9U});
    const auto result = run(runtime, ledger, second, 1U);
    REQUIRE(result.ok());
    REQUIRE(runtime.first_append() == tokens({7U, 8U, 9U}));
    REQUIRE(result.metrics.reused_prompt_tokens.value_or(0U) == consumed.size());
    REQUIRE(result.metrics.prefill_tokens == 3U);
    REQUIRE(result.metrics.prompt_tokens == second.size());
    REQUIRE(result.metrics.incremental_kv_continuation == true);
    REQUIRE(runtime.resets() == 1);   // only the first request reset
    REQUIRE(ledger.consumed().size() == second.size());
}

TEST_CASE("Inkling2 prefix continuation recomputes a diverging prompt") {
    FakeRuntime runtime;
    SequenceLedger ledger;
    REQUIRE(run(runtime, ledger, tokens({10U, 11U, 12U}), 1U).ok());
    runtime.clear_appends();
    // Same prefix length, different middle token: not an extension.
    const auto diverging = tokens({10U, 13U, 12U, 14U});
    const auto result = run(runtime, ledger, diverging, 1U);
    REQUIRE(result.ok());
    REQUIRE(runtime.resets() == 2);
    REQUIRE(runtime.first_append() == diverging);
    REQUIRE(result.metrics.reused_prompt_tokens.value_or(99U) == 0U);
    REQUIRE(result.metrics.prefill_tokens == diverging.size());
}

TEST_CASE("Inkling2 prefix continuation recomputes a truncated prompt") {
    FakeRuntime runtime;
    SequenceLedger ledger;
    REQUIRE(run(runtime, ledger, tokens({1U, 2U, 3U}), 1U).ok());
    runtime.clear_appends();
    const auto shorter = tokens({1U, 2U});
    const auto result = run(runtime, ledger, shorter, 1U);
    REQUIRE(result.ok());
    REQUIRE(runtime.first_append() == shorter);
    REQUIRE(result.metrics.reused_prompt_tokens.value_or(99U) == 0U);
}

TEST_CASE("Inkling2 prefix continuation recomputes an identical prompt") {
    FakeRuntime runtime;
    SequenceLedger ledger;
    const auto prompt = tokens({5U, 6U, 7U});
    REQUIRE(run(runtime, ledger, prompt, 1U).ok());
    const auto consumed = ledger.consumed();
    runtime.clear_appends();
    // Nothing is left to append, and the runtime computes logits only for the
    // position it just consumed, so an identical prompt is prefilled again
    // rather than answered from a stale logits vector.
    const auto result = run(runtime, ledger, std::vector<std::uint32_t>(consumed.begin(),
                                                                        consumed.end()), 1U);
    REQUIRE(result.ok());
    REQUIRE(runtime.resets() == 2);
    REQUIRE(runtime.first_append().size() == consumed.size());
    REQUIRE(result.metrics.reused_prompt_tokens.value_or(99U) == 0U);
}

TEST_CASE("Inkling2 prefix continuation is disabled by the runtime flag") {
    FakeRuntime runtime;
    SequenceLedger ledger;
    const auto first = tokens({1U, 2U, 3U});
    REQUIRE(run(runtime, ledger, first, 1U, false).ok());
    const auto consumed = ledger.consumed();
    runtime.clear_appends();
    const auto second = with(std::vector<std::uint32_t>(consumed.begin(), consumed.end()), {4U});
    const auto result = run(runtime, ledger, second, 1U, false);
    REQUIRE(result.ok());
    REQUIRE(runtime.resets() == 2);
    REQUIRE(runtime.first_append() == second);
    REQUIRE(result.metrics.reused_prompt_tokens.value_or(99U) == 0U);
}

TEST_CASE("Inkling2 prefix continuation reuses the generated tokens too") {
    FakeRuntime runtime;
    SequenceLedger ledger;
    const auto first = tokens({20U, 21U});
    const auto first_result = run(runtime, ledger, first, 2U);
    REQUIRE(first_result.ok());
    // The budget's last token is not consumed by the runtime: the loop breaks
    // before appending it, so the ledger and the runtime both stop one token
    // short of the generated list.
    REQUIRE(first_result.generated_token_ids.size() == 2U);
    REQUIRE(!first_result.stopped);
    REQUIRE(ledger.consumed().size() == first.size() + 1U);
    REQUIRE(std::equal(ledger.consumed().begin(), ledger.consumed().end(),
                       runtime.consumed().begin()));

    const auto consumed = ledger.consumed();
    const auto second = with(std::vector<std::uint32_t>(consumed.begin(), consumed.end()),
                             {30U, 31U});
    runtime.clear_appends();
    const auto second_result = run(runtime, ledger, second, 1U);
    REQUIRE(second_result.ok());
    REQUIRE(runtime.first_append() == tokens({30U, 31U}));
    REQUIRE(second_result.metrics.reused_prompt_tokens.value_or(0U) == consumed.size());
}

TEST_CASE("Inkling2 prefix continuation does not consume the end-of-turn token") {
    FakeRuntime runtime;
    SequenceLedger ledger;
    // A single token 0 draws argmax 0 (sum 0), which this presentation treats
    // as the end-of-turn marker: the turn stops before the token joins the
    // sequence, so the next request cannot reuse it.
    const auto prompt = tokens({0U});
    const auto result = run(runtime, ledger, prompt, 4U);
    REQUIRE(result.ok());
    REQUIRE(result.stopped);
    REQUIRE(result.generated_token_ids.empty());
    REQUIRE(runtime.consumed() == prompt);
    REQUIRE(ledger.consumed().size() == prompt.size());
}

TEST_CASE("Inkling2 prefix continuation drops a stop-string token from the sequence") {
    FakeRuntime runtime;
    SequenceLedger ledger;
    const auto prompt = tokens({3U});
    // Greedy argmax for prompt {3} is (3 + 0) % 64 = 3 -> 'd'; a stop string of
    // "d" ends the request after that token is streamed but before it joins the
    // sequence.
    GenerationOptions options = options_for(4U);
    options.stop = {"d"};
    const auto result = run(runtime, ledger, prompt, 4U, true, &options);
    REQUIRE(result.ok());
    REQUIRE(result.stopped);
    REQUIRE(result.generated_token_ids.size() == 1U);
    REQUIRE(runtime.consumed() == prompt);
    REQUIRE(ledger.consumed().size() == prompt.size());
}

TEST_CASE("Inkling2 prefix continuation prefills nothing when no token is requested") {
    FakeRuntime runtime;
    SequenceLedger ledger;
    // maximum_new_tokens == 0 returns before touching the runtime, as it did
    // before prefix reuse existed.
    const auto result = run(runtime, ledger, tokens({1U, 2U}), 0U);
    REQUIRE(result.ok());
    REQUIRE(runtime.append_count() == 0U);
    REQUIRE(runtime.resets() == 0);
    REQUIRE(!ledger.live());
}

TEST_CASE("Inkling2 prefix continuation invalidates the ledger after a failed append") {
    FakeRuntime runtime;
    SequenceLedger ledger;
    const auto prompt = tokens({1U, 2U, 3U});
    REQUIRE(run(runtime, ledger, prompt, 1U).ok());
    REQUIRE(ledger.live());
    const auto consumed = ledger.consumed();
    runtime.fail_next_append();
    const auto second = with(std::vector<std::uint32_t>(consumed.begin(), consumed.end()), {4U});
    const auto failed = run(runtime, ledger, second, 1U);
    REQUIRE(!failed.ok());
    REQUIRE(!ledger.live());
    REQUIRE(failed.metrics.prompt_tokens == second.size());
    // The next request must prefill in full because the runtime's state is
    // unknown after the error.
    runtime.clear_appends();
    const auto recovered = run(runtime, ledger, second, 1U);
    REQUIRE(recovered.ok());
    REQUIRE(runtime.first_append() == second);
    REQUIRE(recovered.metrics.reused_prompt_tokens.value_or(99U) == 0U);
}

TEST_CASE("Inkling2 prefix continuation leaves the same state as a full prefill") {
    // The reuse rule is only sound if consuming (prefix, then suffix) leaves the
    // sequence in the state a fresh prefill of the concatenation would have.
    // The fake makes that observable: the state is the consumed token vector and
    // the logits are a function of it alone.
    FakeRuntime reused;
    SequenceLedger reused_ledger;
    const auto prefix = tokens({40U, 41U, 42U});
    REQUIRE(run(reused, reused_ledger, prefix, 1U).ok());
    const auto consumed = reused_ledger.consumed();
    const auto whole = with(std::vector<std::uint32_t>(consumed.begin(), consumed.end()),
                            {43U, 44U});
    const auto reused_result = run(reused, reused_ledger, whole, 4U);
    REQUIRE(reused_result.ok());

    FakeRuntime fresh;
    SequenceLedger fresh_ledger;
    const auto fresh_result = run(fresh, fresh_ledger, whole, 4U);
    REQUIRE(fresh_result.ok());

    REQUIRE(reused.consumed() == fresh.consumed());
    REQUIRE(reused.logits().size() == fresh.logits().size());
    REQUIRE(std::equal(reused.logits().begin(), reused.logits().end(),
                       fresh.logits().begin()));
    REQUIRE(reused_result.generated_token_ids == fresh_result.generated_token_ids);
    REQUIRE(reused_result.text == fresh_result.text);
    REQUIRE(reused_result.metrics.reused_prompt_tokens.value_or(0U) == consumed.size());
    REQUIRE(fresh_result.metrics.reused_prompt_tokens.value_or(99U) == 0U);
}

TEST_CASE("Inkling2 prompt snapshot restarts from the prompt boundary, not the generated tokens") {
    // The case this exists for: the client replays its own history and
    // normalizes the reasoning away, so the new prompt is an extension of the
    // previous *prompt* but not of what the runtime consumed while generating.
    FakeRuntime runtime;
    SequenceLedger ledger;
    PromptSnapshot snapshot(sizeof(std::uint32_t));
    const auto first = tokens({10U, 11U, 12U});
    const auto first_result = run_with_snapshot(runtime, ledger, snapshot, first, 2U);
    REQUIRE(first_result.ok());
    REQUIRE(snapshot.live());
    REQUIRE(runtime.saves() >= 1);
    REQUIRE(!snapshot.reusable(first));   // identical prompt is not an extension

    // The consumed state has advanced past the prompt; the snapshot has not.
    REQUIRE(ledger.consumed().size() == first.size() + 1U);
    const auto snapshot_position = snapshot.prompt().size();
    REQUIRE(snapshot_position == first.size());

    runtime.clear_appends();
    const auto second = with(first, {40U, 41U});
    const auto second_result = run_with_snapshot(runtime, ledger, snapshot, second, 1U);
    REQUIRE(second_result.ok());
    REQUIRE(runtime.restores() == 1);
    REQUIRE(runtime.resets() == 1);                        // only the first request reset
    REQUIRE(runtime.first_append() == tokens({40U, 41U}));  // the client's suffix only
    REQUIRE(second_result.metrics.reused_prompt_tokens.value_or(0U) == snapshot_position);
    REQUIRE(second_result.metrics.prefill_tokens == 2U);
    REQUIRE(second_result.metrics.incremental_kv_continuation == true);
    REQUIRE(ledger.consumed().size() == second.size());
}

TEST_CASE("Inkling2 prompt snapshot prefers extension reuse when it applies") {
    FakeRuntime runtime;
    SequenceLedger ledger;
    PromptSnapshot snapshot(sizeof(std::uint32_t));
    const auto first = tokens({1U, 2U, 3U, 4U});
    REQUIRE(run_with_snapshot(runtime, ledger, snapshot, first, 1U).ok());
    const auto consumed = ledger.consumed();
    runtime.clear_appends();
    // An exact extension of everything consumed: no restore, no reset.
    const auto second = with(std::vector<std::uint32_t>(consumed.begin(), consumed.end()),
                             {9U, 10U});
    const auto result = run_with_snapshot(runtime, ledger, snapshot, second, 1U);
    REQUIRE(result.ok());
    REQUIRE(runtime.restores() == 0);
    REQUIRE(runtime.resets() == 1);
    REQUIRE(runtime.first_append() == tokens({9U, 10U}));
    REQUIRE(result.metrics.reused_prompt_tokens.value_or(0U) == consumed.size());
}

TEST_CASE("Inkling2 prompt snapshot falls back to a full prefill when it cannot be used") {
    FakeRuntime runtime;
    SequenceLedger ledger;
    PromptSnapshot snapshot(sizeof(std::uint32_t));
    const auto first = tokens({5U, 6U, 7U});
    REQUIRE(run_with_snapshot(runtime, ledger, snapshot, first, 1U).ok());

    // A prompt that does not extend the snapshotted prompt at all.
    runtime.clear_appends();
    const auto rewritten = tokens({5U, 6U, 99U, 100U});
    // Two tokens so the sequence consumes one generated token: the next request
    // then cannot extend what was consumed, while the snapshot (taken at the end
    // of this prompt) still applies. That is the path under test below.
    const auto result = run_with_snapshot(runtime, ledger, snapshot, rewritten, 2U);
    REQUIRE(result.ok());
    REQUIRE(runtime.restores() == 0);
    REQUIRE(runtime.first_append() == rewritten);
    REQUIRE(result.metrics.reused_prompt_tokens.value_or(99U) == 0U);

    // A restore the runtime refuses must not be trusted: the next request
    // prefills in full and the snapshot is dropped.
    REQUIRE(snapshot.live());
    runtime.fail_next_restore();
    runtime.clear_appends();
    REQUIRE(ledger.consumed().size() == rewritten.size() + 1U);
    const auto generated = ledger.consumed().back();
    const auto third = with(rewritten, {generated == 101U ? 102U : 101U});
    const auto failed = run_with_snapshot(runtime, ledger, snapshot, third, 1U);
    REQUIRE(failed.ok());
    REQUIRE(runtime.first_append() == third);
    REQUIRE(failed.metrics.reused_prompt_tokens.value_or(99U) == 0U);
    REQUIRE(snapshot.live());   // the snapshot was retaken for this request's prompt
}

TEST_CASE("Inkling2 prompt snapshot is bounded by its byte budget") {
    FakeRuntime runtime;
    SequenceLedger ledger;
    // A budget under the fake's four-byte state: capture must decline rather
    // than allocate or half-write, and reuse degrades to extension only.
    PromptSnapshot too_small(1U);
    REQUIRE(run_with_snapshot(runtime, ledger, too_small, tokens({1U, 2U}), 1U).ok());
    REQUIRE(!too_small.live());
    REQUIRE(runtime.saves() == 0);

    PromptSnapshot disabled(0U);
    REQUIRE(run_with_snapshot(runtime, ledger, disabled, tokens({1U, 2U}), 1U).ok());
    REQUIRE(!disabled.live());
}

TEST_CASE("Inkling2 prompt snapshot keeps the ledger and the runtime state aligned") {
    // Whatever path a request takes (extension, restore, full prefill), the
    // resulting state must equal what consuming the prompt in full would give.
    FakeRuntime reused;
    SequenceLedger reused_ledger;
    PromptSnapshot snapshot(sizeof(std::uint32_t));
    const auto prompt_a = tokens({20U, 21U, 22U});
    REQUIRE(run_with_snapshot(reused, reused_ledger, snapshot, prompt_a, 1U).ok());
    // The client's next history differs from what the model generated, so only
    // the snapshot can help.
    const auto prompt_b = with(prompt_a, {30U, 31U, 32U});
    const auto reused_result = run_with_snapshot(reused, reused_ledger, snapshot, prompt_b, 3U);
    REQUIRE(reused_result.ok());

    FakeRuntime fresh;
    SequenceLedger fresh_ledger;
    PromptSnapshot fresh_snapshot(sizeof(std::uint32_t));
    const auto fresh_result = run_with_snapshot(fresh, fresh_ledger, fresh_snapshot, prompt_b, 3U);
    REQUIRE(fresh_result.ok());

    REQUIRE(reused.consumed() == fresh.consumed());
    REQUIRE(std::equal(reused.logits().begin(), reused.logits().end(), fresh.logits().begin()));
    REQUIRE(reused_result.generated_token_ids == fresh_result.generated_token_ids);
    REQUIRE(reused_result.text == fresh_result.text);
    REQUIRE(reused_result.metrics.reused_prompt_tokens.value_or(0U) == prompt_a.size());
}
