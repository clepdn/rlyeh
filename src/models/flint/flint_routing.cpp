#include "strata/models/flint/flint_routing.hpp"

#include <algorithm>
#include <array>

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
    ParseResult<SubstitutionMode> result;
    if (value == "off") {
        result.value = SubstitutionMode::Off;
    } else if (value == "ssd") {
        result.value = SubstitutionMode::Ssd;
    } else if (value == "vram") {
        result.value = SubstitutionMode::Vram;
    } else {
        result.errors.emplace_back("STRATA_FLINT_SUBSTITUTE must be off, ssd or vram");
    }
    return result;
}

bool substitution_eligible(SubstitutionMode mode, ResidencyTier tier) noexcept {
    switch (mode) {
        case SubstitutionMode::Off: return false;
        case SubstitutionMode::Vram: return tier == ResidencyTier::Vram;
        case SubstitutionMode::Ssd: return tier == ResidencyTier::Ram || tier == ResidencyTier::Vram;
    }
    return false;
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
    const auto eligible = [&](std::uint32_t expert) {
        return substitution_eligible(mode, residency(expert));
    };
    std::array<std::uint32_t, kFlintTopK> chosen{};
    std::array<std::uint8_t, kFlintExpertLimit> used{};
    for (std::uint32_t rank = 0; rank < kFlintTopK; ++rank) {
        chosen[rank] = rank;
        used[rank] = 1U;
    }
    std::uint32_t substitutions = 0;
    // Candidates are in descending score order, so the first eligible one
    // outside the selected set is the best-ranked replacement. `next` only
    // moves forward: candidates at or above kFlintTopK are never released.
    std::size_t next = kFlintTopK;
    for (std::uint32_t rank = protect_ranks; rank < kFlintTopK; ++rank) {
        if (eligible(candidates[chosen[rank]].expert)) continue;
        while (next < candidates.size() && (used[next] != 0U || !eligible(candidates[next].expert)))
            ++next;
        if (next >= candidates.size()) break;
        used[chosen[rank]] = 0U;
        chosen[rank] = static_cast<std::uint32_t>(next);
        used[next] = 1U;
        ++next;
        ++substitutions;
    }
    auto decision = renormalize(candidates, chosen);
    decision.substitutions = substitutions;
    return decision;
}

}  // namespace strata::flint
