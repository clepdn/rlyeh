#include "strata/models/flint/flint_speculation.hpp"

#include "test.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

using strata::SamplingHistory;
using strata::SamplingOptions;
namespace flint = strata::flint;

struct Preset {
    std::string name;
    SamplingOptions options;
};

std::vector<float> sample_logits_vector() {
    // 13 tokens: one clear favourite, a couple of plausible continuations, and
    // a tail that truncation should remove.
    return {2.0F, 1.2F, 0.6F, 0.2F, -0.4F, -1.0F, -1.5F,
            0.9F, 0.1F, -2.5F, 0.35F, -0.8F, 1.6F};
}

std::vector<std::uint32_t> sample_history() {
    return {3U, 5U, 1U, 1U, 8U, 2U, 2U, 12U, 1U, 4U};
}

std::vector<double> build_row(const std::vector<float>& logits,
                              const SamplingOptions& options,
                              std::span<const std::uint32_t> history) {
    std::vector<double> probabilities(logits.size());
    const auto built = flint::build_speculation_row(
        logits, options, SamplingHistory{std::span<const std::uint32_t>{}, history},
        probabilities);
    REQUIRE(built.ok());
    double sum = 0.0;
    for (const auto value : probabilities) {
        REQUIRE(value >= 0.0);
        sum += value;
    }
    REQUIRE(std::abs(sum - 1.0) < 1e-9);
    return probabilities;
}

std::uint32_t best_token(std::span<const double> probabilities) {
    std::uint32_t best = 0U;
    for (std::uint32_t token = 1U; token < probabilities.size(); ++token) {
        if (probabilities[token] > probabilities[best]) best = token;
    }
    return best;
}

}  // namespace

// ---------------------------------------------------------------------------
// Drafter
// ---------------------------------------------------------------------------

TEST_CASE("ngram drafter predicts the continuation of the longest earlier match") {
    flint::SpeculationSettings settings;
    settings.draft_tokens = 3U;
    settings.max_ngram_length = 4U;
    flint::NgramDrafter drafter(settings);
    const std::uint32_t history[] = {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 1U, 2U, 3U};
    drafter.reset(history);

    const auto draft = drafter.draft();
    REQUIRE(draft.matched_ngram == 3U);
    REQUIRE((draft.tokens == std::vector<std::uint32_t>{4U, 5U, 6U}));
    // The budget is a bound, not a promise.
    const auto short_draft = drafter.draft(1U);
    REQUIRE((short_draft.tokens == std::vector<std::uint32_t>{4U}));
    REQUIRE(short_draft.matched_ngram == 3U);
}

TEST_CASE("ngram drafter prefers the most recent of two equal-length matches") {
    flint::SpeculationSettings settings;
    settings.draft_tokens = 3U;
    flint::NgramDrafter drafter(settings);
    // The suffix [1,2] occurs twice: followed by 7 at the start and by 8 more
    // recently. Only the recent continuation is a prediction of what the model
    // is about to do.
    drafter.reset(std::vector<std::uint32_t>{1U, 2U, 7U, 1U, 2U, 8U, 1U, 2U});
    const auto draft = drafter.draft();
    REQUIRE(draft.matched_ngram == 2U);
    REQUIRE((draft.tokens == std::vector<std::uint32_t>{8U}));
}

TEST_CASE("ngram drafter never matches the query suffix against itself") {
    flint::SpeculationSettings settings;
    settings.draft_tokens = 4U;
    settings.max_ngram_length = 3U;
    flint::NgramDrafter drafter(settings);
    // A single repeated token: the newest occurrence is the query itself, so a
    // draft would have to come from the occurrence before it, and that one has
    // no room left to predict anything.
    drafter.reset(std::vector<std::uint32_t>{5U, 5U, 5U});
    REQUIRE(drafter.draft().tokens.empty());

    // Adjacent repetition of a longer run: the 3-token match ends exactly where
    // the query begins, so that match has nothing left to predict, and the
    // 2-token suffix falls back to the token that followed its earlier
    // occurrence.
    drafter.reset(std::vector<std::uint32_t>{1U, 2U, 3U, 1U, 2U, 3U});
    const auto adjacent = drafter.draft();
    REQUIRE(adjacent.matched_ngram == 2U);
    REQUIRE((adjacent.tokens == std::vector<std::uint32_t>{1U}));

    // With one token of room after the earlier occurrence, that token is the
    // draft even though the runs are adjacent.
    drafter.reset(std::vector<std::uint32_t>{1U, 2U, 3U, 9U, 1U, 2U, 3U});
    const auto draft = drafter.draft();
    REQUIRE(draft.matched_ngram == 3U);
    REQUIRE((draft.tokens == std::vector<std::uint32_t>{9U}));
}

TEST_CASE("ngram drafter is off without a match, without a budget, and needs history") {
    flint::SpeculationSettings off;
    off.draft_tokens = 0U;
    flint::NgramDrafter disabled(off);
    disabled.reset(std::vector<std::uint32_t>{1U, 2U, 1U});
    REQUIRE(disabled.draft().tokens.empty());

    flint::NgramDrafter empty;
    REQUIRE(empty.draft().tokens.empty());

    flint::SpeculationSettings settings;
    settings.draft_tokens = 4U;
    flint::NgramDrafter unique(settings);
    unique.reset(std::vector<std::uint32_t>{1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U});
    REQUIRE(unique.draft().tokens.empty());

    // A single token cannot be both the query suffix and have an earlier
    // occurrence with room to continue.
    unique.append(10U);
    REQUIRE(unique.draft().tokens.empty());
}

TEST_CASE("ngram drafter is incremental and bounded") {
    flint::SpeculationSettings settings;
    settings.draft_tokens = 4U;
    settings.max_ngram_length = 3U;
    settings.history_capacity = 64U;
    flint::NgramDrafter incremental(settings);

    // A repeating pattern: every step has a match and drafts the next tokens.
    std::vector<std::uint32_t> pattern;
    for (std::uint32_t index = 0U; index < 200U; ++index) {
        pattern.push_back(index % 7U);
        incremental.append(index % 7U);
    }
    REQUIRE(incremental.history().size() <= settings.history_capacity * 2U);
    REQUIRE(incremental.index_size() <=
            settings.history_capacity * 2U * settings.max_ngram_length);
    REQUIRE(incremental.draft().tokens.size() == settings.draft_tokens);

    // Incremental indexing and a bulk rebuild agree, which is what lets the
    // runtime hand the prompt over once.
    flint::NgramDrafter rebuilt(settings);
    rebuilt.reset(pattern);
    const auto direct = incremental.draft();
    const auto bulk = rebuilt.draft();
    REQUIRE(direct.tokens == bulk.tokens);
    REQUIRE(direct.matched_ngram == bulk.matched_ngram);

    // The retained window is what contributes to the index.
    incremental.reset();
    REQUIRE(incremental.history().empty());
    REQUIRE(incremental.index_size() == 0U);
}

TEST_CASE("ngram drafter settings come from the environment strictly") {
    unsetenv("STRATA_FLINT_SPECULATE");
    unsetenv("STRATA_FLINT_SPEC_NGRAM");
    unsetenv("STRATA_FLINT_SPEC_HISTORY");
    auto defaults = flint::speculation_settings_from_environment();
    REQUIRE(defaults.ok());
    REQUIRE(defaults.value.draft_tokens == 0U);
    REQUIRE(defaults.value.max_ngram_length == 5U);

    setenv("STRATA_FLINT_SPECULATE", "6", 1);
    setenv("STRATA_FLINT_SPEC_NGRAM", "4", 1);
    setenv("STRATA_FLINT_SPEC_HISTORY", "4096", 1);
    auto configured = flint::speculation_settings_from_environment();
    REQUIRE(configured.ok());
    REQUIRE(configured.value.draft_tokens == 6U);
    REQUIRE(configured.value.max_ngram_length == 4U);
    REQUIRE(configured.value.history_capacity == 4096U);

    setenv("STRATA_FLINT_SPECULATE", "17", 1);
    REQUIRE(!flint::speculation_settings_from_environment().ok());
    setenv("STRATA_FLINT_SPECULATE", "four", 1);
    REQUIRE(!flint::speculation_settings_from_environment().ok());
    setenv("STRATA_FLINT_SPECULATE", "2", 1);
    setenv("STRATA_FLINT_SPEC_NGRAM", "9", 1);
    REQUIRE(!flint::speculation_settings_from_environment().ok());

    unsetenv("STRATA_FLINT_SPECULATE");
    unsetenv("STRATA_FLINT_SPEC_NGRAM");
    unsetenv("STRATA_FLINT_SPEC_HISTORY");
}

// ---------------------------------------------------------------------------
// Row construction
// ---------------------------------------------------------------------------

TEST_CASE("speculation rows reject configurations verification cannot reproduce") {
    const auto logits = sample_logits_vector();
    std::vector<double> probabilities(logits.size());

    SamplingOptions entropy;
    entropy.future_entropy_candidates = 4U;
    REQUIRE(!flint::speculation_supported(entropy).ok());
    REQUIRE(!flint::build_speculation_row(
        logits, entropy, SamplingHistory{}, probabilities).ok());

    SamplingOptions valid;
    REQUIRE(flint::speculation_supported(valid).ok());
    REQUIRE(!flint::build_speculation_row(
        logits, valid, SamplingHistory{}, std::span<double>(probabilities).first(3)).ok());
}

TEST_CASE("greedy rows are one-hot at the sampler's argmax, not the raw argmax") {
    const auto logits = sample_logits_vector();
    const auto history = sample_history();

    SamplingOptions plain = strata::greedy_sampling();
    auto row = build_row(logits, plain, history);
    REQUIRE(best_token(row) == 0U);
    REQUIRE(std::abs(row[0] - 1.0) < 1e-12);

    // A negative bias on the raw argmax moves the sampler's choice.
    SamplingOptions biased = strata::greedy_sampling();
    biased.logit_bias.emplace_back(0U, -4.0);
    row = build_row(logits, biased, history);
    REQUIRE(best_token(row) == 12U);

    // And an n-gram ban removes it outright.
    SamplingOptions banned = strata::greedy_sampling();
    banned.no_repeat_ngram = 2U;
    // Ending in 6 after an earlier 6 makes the n-gram ban remove token 0.
    const std::vector<std::uint32_t> ban_history{6U, 0U, 5U, 6U};
    row = build_row(logits, banned, ban_history);
    REQUIRE(best_token(row) != 0U);
    // Sampler parity, which is the property the runtime relies on.
    std::mt19937_64 generator(7U);
    const auto reference = strata::sample_logits(
        logits, banned,
        SamplingHistory{std::span<const std::uint32_t>{}, ban_history}, generator);
    REQUIRE(best_token(row) == reference.token);
}

TEST_CASE("speculation rows narrow to the top-k the sampler draws from") {
    const auto logits = sample_logits_vector();
    SamplingOptions options;
    options.temperature = 1.0;
    options.top_k = 3U;
    const auto row = build_row(logits, options, std::span<const std::uint32_t>{});
    // 0, 12 and 1 are the three largest logits.
    REQUIRE(row[0] > 0.0);
    REQUIRE(row[12] > 0.0);
    REQUIRE(row[1] > 0.0);
    REQUIRE(row[2] == 0.0);
    REQUIRE(row[7] == 0.0);
}

// ---------------------------------------------------------------------------
// Greedy acceptance
// ---------------------------------------------------------------------------

TEST_CASE("greedy acceptance commits the longest matching draft prefix") {
    const std::size_t vocab = 4U;
    std::vector<double> probabilities(4U * vocab, 0.0);
    const auto mark = [&probabilities, vocab](std::size_t row, std::uint32_t token) {
        probabilities[row * vocab + token] = 1.0;
    };
    mark(0U, 1U);
    mark(1U, 2U);
    mark(2U, 3U);
    mark(3U, 0U);

    const flint::SpeculationRows rows{probabilities, vocab};
    const std::uint32_t draft[] = {1U, 2U, 3U};
    std::mt19937_64 generator(5U);
    const auto result = flint::accept_speculation(
        draft, rows, flint::SpeculationAcceptance::Greedy, generator);
    REQUIRE((result.accepted == std::vector<std::uint32_t>{1U, 2U, 3U}));
    REQUIRE(result.correction == 0U);
    REQUIRE(result.all_accepted);

    // Divergence at the third row: the first two drafts stand, and the row's
    // own argmax replaces the third.
    std::fill(probabilities.begin(), probabilities.end(), 0.0);
    mark(0U, 1U);
    mark(1U, 2U);
    mark(2U, 1U);
    mark(3U, 0U);
    std::mt19937_64 second_generator(5U);
    const auto diverged = flint::accept_speculation(
        draft, rows, flint::SpeculationAcceptance::Greedy, second_generator);
    REQUIRE((diverged.accepted == std::vector<std::uint32_t>{1U, 2U}));
    REQUIRE(diverged.correction == 1U);
    REQUIRE(!diverged.all_accepted);
}

TEST_CASE("greedy acceptance breaks probability ties toward the lower id") {
    const std::size_t vocab = 4U;
    std::vector<double> probabilities(2U * vocab, 0.0);
    probabilities[1U] = 0.5;
    probabilities[3U] = 0.5;
    probabilities[vocab + 2U] = 0.5;
    probabilities[vocab + 3U] = 0.5;
    const flint::SpeculationRows rows{probabilities, vocab};
    const std::uint32_t draft[] = {1U};
    std::mt19937_64 generator(1U);
    const auto result = flint::accept_speculation(
        draft, rows, flint::SpeculationAcceptance::Greedy, generator);
    REQUIRE((result.accepted == std::vector<std::uint32_t>{1U}));
    REQUIRE(result.correction == 2U);
}

TEST_CASE("acceptance rejects a row count that does not match the draft") {
    const std::size_t vocab = 4U;
    std::vector<double> probabilities(2U * vocab, 0.25);
    const flint::SpeculationRows rows{probabilities, vocab};
    const std::uint32_t draft[] = {1U, 2U};
    std::mt19937_64 generator(1U);
    bool threw = false;
    try {
        (void)flint::accept_speculation(draft, rows,
                                        flint::SpeculationAcceptance::Greedy, generator);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    REQUIRE(threw);
}

// ---------------------------------------------------------------------------
// Exact speculative sampling
// ---------------------------------------------------------------------------

TEST_CASE("speculation acceptance mode follows the sampler's determinism") {
    SamplingOptions greedy = strata::greedy_sampling();
    REQUIRE(flint::speculation_acceptance_for(greedy) ==
            flint::SpeculationAcceptance::Greedy);

    SamplingOptions warm = greedy;
    warm.temperature = 0.7;
    REQUIRE(flint::speculation_acceptance_for(warm) ==
            flint::SpeculationAcceptance::Sampled);

    SamplingOptions xtc = strata::greedy_sampling();
    xtc.xtc_probability = 0.5;
    REQUIRE(flint::speculation_acceptance_for(xtc) ==
            flint::SpeculationAcceptance::Sampled);
}

TEST_CASE("a rejected draft is resampled from the row without that token") {
    const std::size_t vocab = 6U;
    std::vector<double> row(2U * vocab, 0.0);
    // Deliberately zero mass on the draft token: rejection is certain.
    row[0U] = 0.0;
    row[1U] = 0.5;
    row[2U] = 0.25;
    row[3U] = 0.25;
    std::fill(row.begin() + static_cast<std::ptrdiff_t>(vocab), row.end(), 0.0);
    row[vocab + 1U] = 1.0;

    const std::uint32_t draft[] = {0U};
    const flint::SpeculationRows rows{row, vocab};
    std::vector<std::uint32_t> counts(vocab, 0U);
    constexpr std::size_t iterations = 20000U;
    for (std::size_t index = 0; index < iterations; ++index) {
        std::mt19937_64 draw(static_cast<std::uint64_t>(index));
        const auto result = flint::accept_speculation(
            draft, rows, flint::SpeculationAcceptance::Sampled, draw);
        REQUIRE(result.accepted.empty());
        REQUIRE(result.correction != 0U);
        ++counts[result.correction];
    }
    REQUIRE(std::abs(static_cast<double>(counts[1U]) / iterations - 0.5) < 0.02);
    REQUIRE(std::abs(static_cast<double>(counts[2U]) / iterations - 0.25) < 0.02);
    REQUIRE(std::abs(static_cast<double>(counts[3U]) / iterations - 0.25) < 0.02);
    REQUIRE(counts[0U] == 0U);
}

TEST_CASE("speculative sampling matches the shared sampler's distribution") {
    const auto logits = sample_logits_vector();
    const auto history = sample_history();
    const std::size_t vocab = logits.size();

    std::vector<Preset> presets;
    {
        Preset preset;
        preset.name = "plain temperature";
        preset.options.temperature = 1.0;
        presets.push_back(preset);
    }
    {
        Preset preset;
        preset.name = "top-k / top-p / min-p";
        preset.options.temperature = 0.8;
        preset.options.top_k = 8U;
        preset.options.top_p = 0.9;
        preset.options.min_p = 0.05;
        presets.push_back(preset);
    }
    {
        Preset preset;
        preset.name = "typical-p";
        preset.options.temperature = 1.0;
        preset.options.typical_p = 0.9;
        presets.push_back(preset);
    }
    {
        Preset preset;
        preset.name = "penalties, dry and n-gram ban";
        preset.options.temperature = 1.1;
        preset.options.presence_penalty = 0.5;
        preset.options.frequency_penalty = 0.25;
        preset.options.repetition_penalty = 1.1;
        preset.options.penalty_window = 6U;
        preset.options.dry_multiplier = 0.8;
        preset.options.dry_allowed_length = 2U;
        preset.options.no_repeat_ngram = 2U;
        preset.options.logit_bias.emplace_back(2U, 1.2);
        presets.push_back(preset);
    }
    {
        Preset preset;
        preset.name = "xtc mixture";
        preset.options.temperature = 0.9;
        preset.options.top_k = 6U;
        preset.options.xtc_probability = 0.5;
        preset.options.xtc_threshold = 0.08;
        presets.push_back(preset);
    }
    {
        Preset preset;
        preset.name = "greedy";
        preset.options = strata::greedy_sampling();
        preset.options.top_k = 4U;
        presets.push_back(preset);
    }
    {
        Preset preset;
        preset.name = "greedy with xtc";
        preset.options = strata::greedy_sampling();
        preset.options.xtc_probability = 0.4;
        preset.options.xtc_threshold = 0.1;
        presets.push_back(preset);
    }

    constexpr std::size_t iterations = 20000U;
    for (const auto& preset : presets) {
        const auto probabilities = build_row(logits, preset.options, history);
        const bool deterministic =
            preset.options.temperature <= 0.0 && preset.options.xtc_probability == 0.0;
        // Two drafts per preset: the favourite (accepted often) and a token
        // truncation removes (always rejected, so the residual path is
        // exercised).
        const std::uint32_t candidates[2] = {best_token(probabilities), 9U};
        for (const auto draft_token : candidates) {
            std::vector<double> rows(2U * vocab, 0.0);
            std::copy(probabilities.begin(), probabilities.end(), rows.begin());
            std::copy(probabilities.begin(), probabilities.end(),
                      rows.begin() + static_cast<std::ptrdiff_t>(vocab));
            const flint::SpeculationRows view{rows, vocab};
            const std::uint32_t draft[] = {draft_token};

            std::vector<std::uint32_t> spec_counts(vocab, 0U);
            std::vector<std::uint32_t> reference_counts(vocab, 0U);
            const SamplingHistory sampling_history{
                std::span<const std::uint32_t>{}, history};
            for (std::size_t index = 0; index < iterations; ++index) {
                std::mt19937_64 speculative_generator(index + 1U);
                const auto result = flint::accept_speculation(
                    draft, view, flint::speculation_acceptance_for(preset.options),
                    speculative_generator);
                const auto committed = result.accepted.empty()
                    ? result.correction
                    : result.accepted.front();
                ++spec_counts[committed];

                std::mt19937_64 reference_generator(index + 1U);
                const auto reference = strata::sample_logits(
                    logits, preset.options, sampling_history, reference_generator);
                ++reference_counts[reference.token];
                if (deterministic) {
                    // Temperature 0 has no draws to differ in: the two paths
                    // must commit the same token, exactly.
                    REQUIRE(committed == reference.token);
                }
            }
            for (std::uint32_t token = 0U; token < vocab; ++token) {
                const double speculative =
                    static_cast<double>(spec_counts[token]) / iterations;
                const double reference =
                    static_cast<double>(reference_counts[token]) / iterations;
                const double expected = probabilities[token];
                const double tolerance = 0.025;
                REQUIRE(std::abs(speculative - reference) < tolerance);
                if (expected > 0.001) {
                    REQUIRE(std::abs(speculative - expected) < tolerance);
                }
            }
        }
    }
}

TEST_CASE("rows reproduce the sampler's whole-history counts path") {
    const auto logits = sample_logits_vector();
    const auto history_tokens = sample_history();
    const std::size_t vocab = logits.size();

    // The shared sampler reads the runtime's histogram instead of the token
    // list when no penalty window is set, so verification has to as well.
    std::vector<std::uint32_t> counts(vocab, 0U);
    for (const auto token : history_tokens) ++counts[token];
    counts[0U] += 3U;
    counts[4U] += 1U;

    SamplingOptions options;
    options.temperature = 0.9;
    options.presence_penalty = 0.4;
    options.frequency_penalty = 0.2;
    options.repetition_penalty = 1.05;
    const SamplingHistory history{counts, history_tokens};

    std::vector<double> probabilities(vocab);
    const auto built = flint::build_speculation_row(logits, options, history, probabilities);
    REQUIRE(built.ok());
    double sum = 0.0;
    for (const auto value : probabilities) {
        REQUIRE(value >= 0.0);
        sum += value;
    }
    REQUIRE(std::abs(sum - 1.0) < 1e-9);

    std::vector<std::uint32_t> spec_counts(vocab, 0U);
    std::vector<std::uint32_t> reference_counts(vocab, 0U);
    constexpr std::size_t iterations = 20000U;
    std::vector<double> rows(2U * vocab, 0.0);
    std::copy(probabilities.begin(), probabilities.end(), rows.begin());
    std::copy(probabilities.begin(), probabilities.end(),
              rows.begin() + static_cast<std::ptrdiff_t>(vocab));
    const flint::SpeculationRows view{rows, vocab};
    const std::uint32_t draft[] = {best_token(probabilities)};
    for (std::size_t index = 0; index < iterations; ++index) {
        std::mt19937_64 speculative_generator(index + 7U);
        const auto result = flint::accept_speculation(
            draft, view, flint::SpeculationAcceptance::Sampled, speculative_generator);
        ++spec_counts[result.accepted.empty() ? result.correction : result.accepted.front()];

        std::mt19937_64 reference_generator(index + 7U);
        ++reference_counts[strata::sample_logits(logits, options, history,
                                                 reference_generator).token];
    }
    for (std::uint32_t token = 0U; token < vocab; ++token) {
        const double speculative = static_cast<double>(spec_counts[token]) / iterations;
        const double reference = static_cast<double>(reference_counts[token]) / iterations;
        REQUIRE(std::abs(speculative - reference) < 0.025);
        if (probabilities[token] > 0.001) {
            REQUIRE(std::abs(speculative - probabilities[token]) < 0.025);
        }
    }
}

TEST_CASE("a fully accepted draft ends with a draw from the row past it") {
    const std::size_t vocab = 4U;
    std::vector<double> rows(3U * vocab, 0.0);
    // Two drafts, both accepted with certainty, then a uniform third row.
    rows[0U] = 1.0;
    rows[vocab + 1U] = 1.0;
    for (std::uint32_t token = 0U; token < vocab; ++token) {
        rows[2U * vocab + token] = 0.25;
    }
    const flint::SpeculationRows view{rows, vocab};
    const std::uint32_t draft[] = {0U, 1U};
    std::vector<std::uint32_t> counts(vocab, 0U);
    constexpr std::size_t iterations = 20000U;
    for (std::size_t index = 0; index < iterations; ++index) {
        std::mt19937_64 generator(static_cast<std::uint64_t>(index) + 99U);
        const auto result = flint::accept_speculation(
            draft, view, flint::SpeculationAcceptance::Sampled, generator);
        REQUIRE(result.accepted == std::vector<std::uint32_t>({0U, 1U}));
        REQUIRE(result.all_accepted);
        ++counts[result.correction];
    }
    for (const auto count : counts) {
        REQUIRE(std::abs(static_cast<double>(count) / iterations - 0.25) < 0.02);
    }
}
