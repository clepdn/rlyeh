#pragma once

// Flint speculative decoding: a prompt-lookup drafter over the live token
// history, plus the acceptance rules that make verification exact.
//
// Drafting is deterministic, so a draft is a point mass and verification needs
// nothing but the target distribution of each verified row:
//
//   greedy  : commit the longest draft prefix whose row argmax equals the
//             drafted token; the first mismatch contributes that row's argmax
//             as the correction token.
//   sampled : commit draft token t with probability p(t), and on the first
//             rejection draw the correction from p with t removed and
//             renormalized. A fully accepted draft is followed by a draw from
//             the last row.
//
// Both produce exactly the distribution a non-speculative step has, provided
// each row is the distribution Strata's shared sampler would draw from.
// build_speculation_row() produces that distribution by asking the engine for
// the step's decision (prepare_sampling_decision) and materializing it
// (sampling_probabilities): the transforms live in src/engine/sampling.cpp
// only, so verification cannot drift from what a decode step would draw, and
// the sampler's one stochastic truncation stage (XTC) arrives as an exact
// mixture rather than a re-implementation. Future entropy needs forward passes
// of its own, so speculation refuses it instead of silently approximating it.
//
// The drafter is incremental: callers append tokens as they are committed and
// ask for a draft after each step. Its index is an n-gram -> most recent
// positions map over a bounded token ring, so both memory (a few entries per
// retained token per n-gram length) and the per-step cost are bounded,
// whatever the context length.

#include "strata/engine/sampling.hpp"
#include "strata/platform/result.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::flint {

// Widest draft length the acceptance path reasons about. Verification costs one
// row per draft plus one, and each row is a full forward pass, so the ceiling is
// a cost guard, not a correctness one.
inline constexpr std::uint32_t kSpeculationDraftLimit = 16U;
inline constexpr std::uint32_t kSpeculationNgramLimit = 8U;
inline constexpr std::uint32_t kSpeculationHistoryLimit = 131'072U;
// Measured starting point for STRATA_FLINT_SPECULATE; the runtimes pick their
// own default, this only exists so they agree on one.
inline constexpr std::uint32_t kSpeculationDraftDefault = 4U;

struct SpeculationSettings {
    // Drafts requested per decode step (K). 0 disables speculation.
    std::uint32_t draft_tokens{};
    // The suffix length range the drafter searches, longest first.
    std::uint32_t max_ngram_length{5U};
    std::uint32_t min_ngram_length{1U};
    // Token history retained by the drafter. Older tokens are dropped, which
    // also drops the matches that only they could anchor.
    std::size_t history_capacity{8192U};
};

// Strict parse of STRATA_FLINT_SPECULATE (0..kSpeculationDraftLimit),
// STRATA_FLINT_SPEC_NGRAM (1..kSpeculationNgramLimit, clamped against the
// history) and STRATA_FLINT_SPEC_HISTORY (64..kSpeculationHistoryLimit).
// Unset variables keep the defaults, so the drafter is off until asked for.
[[nodiscard]] ParseResult<SpeculationSettings> speculation_settings_from_environment();

struct SpeculationDraft {
    // Up to SpeculationSettings::draft_tokens tokens, in order.
    std::vector<std::uint32_t> tokens;
    // Length of the history suffix that matched; 0 when nothing matched.
    std::uint32_t matched_ngram{};
};

// Prompt-lookup drafter. The longest suffix of the retained history that
// occurs earlier predicts the tokens that followed that occurrence; the most
// recent occurrence wins, and the continuation is clipped to the tokens that
// end before the query suffix. The query suffix is never its own match.
class NgramDrafter {
public:
    explicit NgramDrafter(SpeculationSettings settings = {});

    // Forgets every token and every indexed n-gram.
    void reset();
    // Drops the history and indexes `context` instead; call after a prefill.
    void reset(std::span<const std::uint32_t> context);

    void append(std::uint32_t token);
    void append_tokens(std::span<const std::uint32_t> tokens);

    // Draft with the configured budget.
    [[nodiscard]] SpeculationDraft draft() const;
    // Draft with an explicit budget, which may not exceed the configured one.
    [[nodiscard]] SpeculationDraft draft(std::uint32_t budget) const;

    [[nodiscard]] const SpeculationSettings& settings() const noexcept { return settings_; }
    [[nodiscard]] std::uint32_t draft_budget() const noexcept { return settings_.draft_tokens; }
    // The retained history, oldest first.
    [[nodiscard]] std::span<const std::uint32_t> history() const noexcept { return tokens_; }
    // Indexed n-grams, exposed so tests can assert the bound.
    [[nodiscard]] std::size_t index_size() const noexcept { return index_.size(); }

private:
    struct Slot {
        std::uint64_t latest{};
        std::uint64_t previous{};
        std::uint8_t length{};
    };

    [[nodiscard]] std::uint64_t hash_at(std::uint64_t position, std::uint32_t length) const;
    [[nodiscard]] bool range_equal(std::uint64_t left, std::uint64_t right,
                                   std::uint32_t length) const;
    void index_ending_at(std::uint64_t position);
    void compact();

    SpeculationSettings settings_;
    std::vector<std::uint32_t> tokens_;
    // Absolute sequence index of tokens_.front(), so positions survive the
    // compaction that drops old tokens.
    std::uint64_t base_{};
    std::unordered_map<std::uint64_t, Slot> index_;
};

// Greedy rows are point masses; every other configuration needs the draw.
enum class SpeculationAcceptance : std::uint8_t { Greedy, Sampled };

// Which rule the given sampler options need. Greedy whenever a step is
// deterministic (temperature 0 and no stochastic truncation), sampled
// otherwise: XTC alone still makes a greedy step a mixture.
[[nodiscard]] SpeculationAcceptance speculation_acceptance_for(
    const SamplingOptions& options) noexcept;

// Row-major probability vectors, one per verified row: row i is the
// distribution for the token after draft token i-1, and there is one more row
// than there are drafts.
struct SpeculationRows {
    std::span<const double> probabilities;
    std::size_t vocab{};

    [[nodiscard]] std::span<const double> row(std::size_t index) const noexcept {
        return probabilities.subspan(index * vocab, vocab);
    }
    [[nodiscard]] std::size_t size() const noexcept {
        return vocab == 0U ? 0U : probabilities.size() / vocab;
    }
};

struct SpeculationAcceptanceResult {
    // Draft tokens committed, in order.
    std::vector<std::uint32_t> accepted;
    // The token committed after them. Always one: the correction that replaced
    // the first rejected draft, or the draw from the row after the last draft.
    std::uint32_t correction{};
    // True when the correction came from the row past the whole draft.
    bool all_accepted{};
};

// Errors on the wrong row count. `rows.size()` must be draft.size() + 1.
[[nodiscard]] SpeculationAcceptanceResult accept_speculation(
    std::span<const std::uint32_t> draft, const SpeculationRows& rows,
    SpeculationAcceptance acceptance, std::mt19937_64& generator);

// One row's draw, ties toward the lower token id. Zero mass everywhere is an
// error the caller has already prevented (build_speculation_row always leaves
// one token with mass); this returns 0 rather than throw.
[[nodiscard]] std::uint32_t sample_row(std::span<const double> probabilities,
                                       std::mt19937_64& generator);

// Commits one draft token: returns `draft` when p(draft) clears the acceptance
// draw, otherwise a draw from the row with that token removed and renormalized.
// This is the exact speculative-sampling test for a deterministic draft, and
// the returned token is the one the caller commits either way.
[[nodiscard]] std::uint32_t accept_draft_token(std::span<const double> probabilities,
                                               std::uint32_t draft,
                                               std::mt19937_64& generator);

// Turns one row's logits into the distribution sample_logits would draw from,
// for the history that row conditions on (include the draft tokens that were
// fed before it, because the penalties read the history). `probabilities` must
// have one entry per logit and is overwritten; the entries sum to 1.
[[nodiscard]] ValidationResult build_speculation_row(
    std::span<const float> logits, const SamplingOptions& options,
    const SamplingHistory& history, std::span<double> probabilities);

// Speculation is exact for every sampler stage except future entropy, which
// spends forward passes per candidate and would have to nest inside
// verification. An error here means: decode this request without speculation.
[[nodiscard]] ValidationResult speculation_supported(const SamplingOptions& options);

}  // namespace strata::flint
