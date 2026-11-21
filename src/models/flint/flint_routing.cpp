#include "strata/models/flint/flint_routing.hpp"

#include "strata/engine/expert_substitution.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace strata::flint {

namespace {

[[nodiscard]] bool has_unique_ids(std::span<const RoutingCandidate> candidates) noexcept {
    if (candidates.size() > kFlintExpertLimit) return false;
    std::array<std::uint32_t, kFlintExpertLimit> seen{};
    std::size_t count = 0;
    for (const auto& candidate : candidates) {
        if (candidate.expert >= kFlintExpertLimit) return false;
        for (std::size_t i = 0; i < count; ++i)
            if (seen[i] == candidate.expert) return false;
        seen[count++] = candidate.expert;
    }
    return true;
}

[[nodiscard]] RoutingDecision renormalize(
    std::span<const RoutingCandidate> candidates,
    const std::array<std::uint32_t, kFlintTopK>& chosen) {
    RoutingDecision decision;
    float sum = 0.0F;
    for (std::uint32_t rank = 0; rank < kFlintTopK; ++rank) {
        const auto& candidate = candidates[chosen[rank]];
        decision.ids[rank] = candidate.expert;
        decision.weights[rank] = candidate.score;
        sum += candidate.score;
    }
    const float denominator = sum + kFlintRouteEpsilon;
    for (auto& weight : decision.weights) weight /= denominator;
    return decision;
}

}  // namespace

ParseResult<SubstitutionMode> parse_substitution_mode(std::string_view value) {
    return parse_expert_substitution_mode(value, "STRATA_FLINT_SUBSTITUTE");
}

RoutingDecision select_exact_routes(std::span<const RoutingCandidate> candidates) {
    RoutingDecision decision;
    if (candidates.size() < kFlintTopK) return decision;
    std::array<std::uint32_t, kFlintTopK> chosen{};
    for (std::uint32_t rank = 0; rank < kFlintTopK; ++rank) chosen[rank] = rank;
    return renormalize(candidates, chosen);
}

RoutingDecision select_routes(std::span<const RoutingCandidate> candidates,
                              SubstitutionMode mode, std::uint32_t protect_ranks, bool decode,
                              const std::function<ResidencyTier(std::uint32_t)>& residency) {
    if (!decode || mode == SubstitutionMode::Off || protect_ranks >= kFlintTopK ||
        candidates.size() <= kFlintTopK || !has_unique_ids(candidates)) {
        return select_exact_routes(candidates);
    }
    // Candidates are in descending score order, so the first eligible one
    // outside the selected set is the best-ranked replacement.
    std::array<std::uint32_t, kFlintTopK> chosen{};
    const std::uint32_t substitutions = substitute_resident_ranks(
        candidates.size(), chosen, protect_ranks, [&](std::uint32_t index) {
            return expert_substitution_eligible(mode, residency(candidates[index].expert));
        });
    auto decision = renormalize(candidates, chosen);
    decision.substitutions = substitutions;
    return decision;
}

}  // namespace strata::flint
