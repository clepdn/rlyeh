#include "strata/models/flint/flint_speculation.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace strata::flint {
namespace {

constexpr std::uint64_t kNoPosition = std::numeric_limits<std::uint64_t>::max();

// One uniform in (0,1), the same convention the shared sampler draws with: the
// 0.5 offset keeps the draw off both endpoints.
double draw_uniform(std::mt19937_64& generator) {
    const long double denominator =
        static_cast<long double>(std::numeric_limits<std::uint64_t>::max()) + 1.0L;
    return static_cast<double>(
        (static_cast<long double>(generator()) + 0.5L) / denominator);
}

[[nodiscard]] std::uint32_t argmax_token(std::span<const double> probabilities) {
    std::uint32_t best = 0U;
    for (std::uint32_t token = 1U; token < probabilities.size(); ++token) {
        if (probabilities[token] > probabilities[best]) best = token;
    }
    return best;
}

// Draws from a dense row by inverse CDF. Distributionally identical to the
// sampler's Gumbel-max over its candidate set.
[[nodiscard]] std::uint32_t draw_row(std::span<const double> probabilities,
                                     std::uint32_t skip, std::mt19937_64& generator) {
    double total = 0.0;
    for (std::uint32_t token = 0U; token < probabilities.size(); ++token) {
        if (token != skip) total += probabilities[token];
    }
    if (!(total > 0.0)) {
        // Nothing to draw from: commit the likeliest token that is left, which
        // is also what the sampler's empty-candidate fallback does.
        return argmax_token(probabilities);
    }
    const double target = draw_uniform(generator) * total;
    double cumulative = 0.0;
    std::uint32_t last = 0U;
    bool seen = false;
    for (std::uint32_t token = 0U; token < probabilities.size(); ++token) {
        if (token == skip || probabilities[token] <= 0.0) continue;
        last = token;
        seen = true;
        cumulative += probabilities[token];
        if (target < cumulative) return token;
    }
    return seen ? last : argmax_token(probabilities);
}

bool parse_env_uint(const char* text, std::uint64_t& out) {
    if (text == nullptr || *text == '\0') return false;
    std::uint64_t value = 0U;
    for (const char* cursor = text; *cursor != '\0'; ++cursor) {
        if (*cursor < '0' || *cursor > '9') return false;
        const auto digit = static_cast<std::uint64_t>(*cursor - '0');
        if (value > (std::numeric_limits<std::uint64_t>::max() - digit) / 10U) return false;
        value = value * 10U + digit;
    }
    out = value;
    return true;
}

SpeculationSettings normalized(SpeculationSettings settings) {
    settings.max_ngram_length = std::clamp(settings.max_ngram_length, 1U,
                                            kSpeculationNgramLimit);
    settings.history_capacity = std::clamp<std::size_t>(
        settings.history_capacity, static_cast<std::size_t>(settings.max_ngram_length) + 2U,
        static_cast<std::size_t>(kSpeculationHistoryLimit));
    settings.min_ngram_length = std::clamp(settings.min_ngram_length, 1U,
                                            settings.max_ngram_length);
    settings.draft_tokens = std::min(settings.draft_tokens, kSpeculationDraftLimit);
    return settings;
}

}  // namespace

ParseResult<SpeculationSettings> speculation_settings_from_environment() {
    ParseResult<SpeculationSettings> result;
    SpeculationSettings settings;
    settings.draft_tokens = 0U;
    std::uint64_t parsed = 0U;
    if (const char* value = std::getenv("STRATA_FLINT_SPECULATE")) {
        if (!parse_env_uint(value, parsed) || parsed > kSpeculationDraftLimit) {
            result.errors.emplace_back("STRATA_FLINT_SPECULATE must be an integer in 0..16");
        } else {
            settings.draft_tokens = static_cast<std::uint32_t>(parsed);
        }
    }
    if (const char* value = std::getenv("STRATA_FLINT_SPEC_NGRAM")) {
        if (!parse_env_uint(value, parsed) || parsed < 1U || parsed > kSpeculationNgramLimit) {
            result.errors.emplace_back("STRATA_FLINT_SPEC_NGRAM must be an integer in 1..8");
        } else {
            settings.max_ngram_length = static_cast<std::uint32_t>(parsed);
        }
    }
    if (const char* value = std::getenv("STRATA_FLINT_SPEC_HISTORY")) {
        if (!parse_env_uint(value, parsed) || parsed < 64U ||
            parsed > kSpeculationHistoryLimit) {
            result.errors.emplace_back(
                "STRATA_FLINT_SPEC_HISTORY must be an integer in 64..131072");
        } else {
            settings.history_capacity = static_cast<std::size_t>(parsed);
        }
    }
    if (!result.ok()) return result;
    result.value = normalized(settings);
    return result;
}

NgramDrafter::NgramDrafter(SpeculationSettings settings)
    : settings_(normalized(settings)) {
    tokens_.reserve(std::min<std::size_t>(settings_.history_capacity,
                                          static_cast<std::size_t>(4096)));
}

void NgramDrafter::reset() {
    tokens_.clear();
    base_ = 0U;
    index_.clear();
}

void NgramDrafter::reset(std::span<const std::uint32_t> context) {
    reset();
    tokens_.reserve(std::min<std::size_t>(context.size(),
                                          settings_.history_capacity * 2U));
    for (const auto token : context) append(token);
}

void NgramDrafter::append(std::uint32_t token) {
    tokens_.push_back(token);
    index_ending_at(base_ + tokens_.size() - 1U);
    compact();
}

void NgramDrafter::append_tokens(std::span<const std::uint32_t> tokens) {
    if (tokens.empty()) return;
    tokens_.reserve(tokens_.size() + tokens.size());
    for (const auto token : tokens) append(token);
}

std::uint64_t NgramDrafter::hash_at(std::uint64_t position,
                                    std::uint32_t length) const {
    std::uint64_t hash = 0xcbf29ce484222325ULL ^
        (static_cast<std::uint64_t>(length) * 0x9e3779b97f4a7c15ULL);
    const auto start = static_cast<std::size_t>(position - base_);
    for (std::uint32_t index = 0U; index < length; ++index) {
        hash ^= static_cast<std::uint64_t>(tokens_[start + index]);
        hash *= 0x100000001b3ULL;
        hash ^= hash >> 29U;
    }
    hash ^= hash >> 33U;
    hash *= 0xff51afd7ed558ccdULL;
    hash ^= hash >> 33U;
    return hash;
}

bool NgramDrafter::range_equal(std::uint64_t left, std::uint64_t right,
                               std::uint32_t length) const {
    const std::uint64_t end = base_ + tokens_.size();
    if (left < base_ || right < base_ || left + length > end || right + length > end) {
        return false;
    }
    if (left == right) return true;
    const auto* first = tokens_.data() + (left - base_);
    const auto* second = tokens_.data() + (right - base_);
    return std::equal(first, first + length, second);
}

void NgramDrafter::index_ending_at(std::uint64_t position) {
    for (std::uint32_t length = settings_.min_ngram_length;
         length <= settings_.max_ngram_length; ++length) {
        if (position + 1U < length) break;
        const std::uint64_t start = position + 1U - length;
        const auto key = hash_at(start, length);
        auto [entry, inserted] = index_.try_emplace(key);
        Slot& slot = entry->second;
        if (!inserted && slot.length == static_cast<std::uint8_t>(length) &&
            range_equal(slot.latest, start, length)) {
            // The same n-gram again: the new occurrence becomes the newest, so
            // the drafter's "most recent match" stays the previous one.
            slot.previous = slot.latest;
            slot.latest = start;
            continue;
        }
        slot.latest = start;
        slot.previous = kNoPosition;
        slot.length = static_cast<std::uint8_t>(length);
    }
}

void NgramDrafter::compact() {
    const std::size_t capacity = settings_.history_capacity;
    if (tokens_.size() <= capacity * 2U) return;
    const std::size_t drop = tokens_.size() - capacity;
    tokens_.erase(tokens_.begin(), tokens_.begin() + static_cast<std::ptrdiff_t>(drop));
    base_ += drop;
    // Every n-gram that started in the dropped prefix can no longer match, and
    // once they are gone the index is bounded by capacity * max_ngram_length.
    for (auto entry = index_.begin(); entry != index_.end();) {
        auto& slot = entry->second;
        if (slot.latest == kNoPosition || slot.latest < base_) {
            entry = index_.erase(entry);
            continue;
        }
        if (slot.previous != kNoPosition && slot.previous < base_) {
            slot.previous = kNoPosition;
        }
        ++entry;
    }
}

SpeculationDraft NgramDrafter::draft() const {
    return draft(settings_.draft_tokens);
}

SpeculationDraft NgramDrafter::draft(std::uint32_t budget) const {
    SpeculationDraft result;
    const std::uint32_t limit = std::min(budget, settings_.draft_tokens);
    if (limit == 0U || tokens_.size() < 2U) return result;

    const std::uint64_t last = base_ + tokens_.size() - 1U;
    const auto widest = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(settings_.max_ngram_length, tokens_.size() - 1U));
    // Longest suffix first: a longer match is a stronger prediction, so a
    // shorter one is only consulted when the longer suffix has nothing left to
    // predict.
    for (std::int32_t length = static_cast<std::int32_t>(widest);
         length >= static_cast<std::int32_t>(settings_.min_ngram_length); --length) {
        const auto width = static_cast<std::uint32_t>(length);
        const std::uint64_t query = last + 1U - width;
        const auto found = index_.find(hash_at(query, width));
        if (found == index_.end()) continue;
        const Slot& slot = found->second;

        // The newest occurrence of the query suffix is the suffix itself, so it
        // answers with the occurrence before it instead.
        std::uint64_t positions[2] = {kNoPosition, kNoPosition};
        if (slot.latest == query) {
            positions[0] = slot.previous;
        } else {
            positions[0] = slot.latest;
            positions[1] = slot.previous;
        }
        for (const auto position : positions) {
            // The occurrence must end before the query suffix: its continuation
            // is the run of already-known tokens that followed it.
            if (position == kNoPosition) continue;
            if (position + width >= query) continue;
            if (!range_equal(position, query, width)) continue;  // hash collision
            const std::uint64_t available = query - (position + width);
            const auto count = static_cast<std::size_t>(
                std::min<std::uint64_t>(limit, available));
            const auto start = static_cast<std::size_t>(position + width - base_);
            result.tokens.assign(tokens_.begin() + static_cast<std::ptrdiff_t>(start),
                                 tokens_.begin() +
                                     static_cast<std::ptrdiff_t>(start + count));
            result.matched_ngram = width;
            return result;
        }
    }
    return result;
}

SpeculationAcceptance speculation_acceptance_for(
    const SamplingOptions& options) noexcept {
    // XTC draws, so even a temperature-0 step is a mixture and needs the
    // sampled rule; every other stage only reshapes the row.
    return options.temperature <= 0.0 && options.xtc_probability == 0.0
        ? SpeculationAcceptance::Greedy
        : SpeculationAcceptance::Sampled;
}

ValidationResult speculation_supported(const SamplingOptions& options) {
    ValidationResult result;
    std::string message;
    if (!validate_sampling_options(options, message)) {
        result.errors.emplace_back("sampling: " + message);
        return result;
    }
    // The one stage that needs a forward pass per candidate: it cannot nest
    // inside a speculative verification, and approximating it would change the
    // output distribution.
    if (options.future_entropy_candidates != 0U) {
        result.errors.emplace_back(
            "future-entropy sampling cannot be verified speculatively");
    }
    return result;
}

ValidationResult build_speculation_row(std::span<const float> logits,
                                       const SamplingOptions& options,
                                       const SamplingHistory& history,
                                       std::span<double> probabilities) {
    ValidationResult result;
    if (probabilities.size() != logits.size()) {
        result.errors.emplace_back(
            "speculation row: probabilities must have one entry per logit");
        return result;
    }
    auto supported = speculation_supported(options);
    if (!supported.ok()) return supported;
    if (logits.empty()) {
        std::fill(probabilities.begin(), probabilities.end(), 0.0);
        return result;
    }
    // The row is the sampler's own decision, materialized: the shared engine
    // owns every transform, so verification cannot drift from what a
    // non-speculative step would draw.
    SamplingDecision decision;
    auto prepared = prepare_sampling_decision(logits, options, history, decision);
    if (!prepared.ok()) return prepared;
    sampling_probabilities(decision, probabilities);
    return result;
}

std::uint32_t sample_row(std::span<const double> probabilities,
                         std::mt19937_64& generator) {
    return draw_row(probabilities, std::numeric_limits<std::uint32_t>::max(), generator);
}

std::uint32_t accept_draft_token(std::span<const double> probabilities,
                                 std::uint32_t draft,
                                 std::mt19937_64& generator) {
    if (draft >= probabilities.size()) {
        // A draft outside the vocabulary cannot be accepted; the row's draw is
        // the only token that can be committed.
        return draw_row(probabilities, std::numeric_limits<std::uint32_t>::max(), generator);
    }
    const double mass = probabilities[draft];
    // The uniform is drawn even when the token is certain, so the stream stays
    // a function of the number of verified rows.
    const double uniform = draw_uniform(generator);
    if (uniform < mass) return draft;
    return draw_row(probabilities, draft, generator);
}

SpeculationAcceptanceResult accept_speculation(
    std::span<const std::uint32_t> draft, const SpeculationRows& rows,
    SpeculationAcceptance acceptance, std::mt19937_64& generator) {
    if (rows.size() != draft.size() + 1U) {
        throw std::invalid_argument(
            "speculation: one probability row per draft token plus one for the correction");
    }
    SpeculationAcceptanceResult result;
    result.accepted.reserve(draft.size());
    for (std::size_t index = 0U; index < draft.size(); ++index) {
        const auto row = rows.row(index);
        if (acceptance == SpeculationAcceptance::Greedy) {
            const auto pick = argmax_token(row);
            if (pick != draft[index]) {
                result.correction = pick;
                return result;
            }
            result.accepted.push_back(pick);
            continue;
        }
        const auto committed = accept_draft_token(row, draft[index], generator);
        if (committed != draft[index]) {
            result.correction = committed;
            return result;
        }
        result.accepted.push_back(committed);
    }
    result.correction = acceptance == SpeculationAcceptance::Greedy
        ? argmax_token(rows.row(draft.size()))
        : sample_row(rows.row(draft.size()), generator);
    result.all_accepted = true;
    return result;
}

}  // namespace strata::flint
