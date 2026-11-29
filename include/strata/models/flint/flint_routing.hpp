#pragma once

// Flint routing: sigmoid top-k selection and the optional decode-only
// resident-expert substitution.
//
// The device produces the top `candidates` experts by raw sigmoid score in
// descending order (ties toward the lower expert id). Everything that turns
// that list into the six experts actually executed is host-side and lives
// here, so the exact and approximate paths can be tested without a GPU.
//
// Exact routing is the checkpoint's rule: take the first six candidates and
// renormalize their original sigmoid scores (sum + 1e-20).
//
// Substitution is the engine's opt-in approximate decode mode
// (strata/engine/expert_substitution.hpp): the first `protect_ranks` picks
// stay exact; a lower-ranked pick that is not already in the eligible
// residency tier is replaced by the best-ranked candidate outside the
// selected set that is in that tier. Flint's part is the weight rule: the
// original sigmoid scores of the final selected set, renormalized the same
// way. Prompt prefill never substitutes.

#include "strata/engine/expert_substitution.hpp"
#include "strata/engine/expert_tiers.hpp"
#include "strata/platform/result.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <string_view>

namespace strata::flint {

inline constexpr std::uint32_t kFlintTopK = 6U;
inline constexpr std::uint32_t kFlintExpertLimit = 256U;
inline constexpr float kFlintRouteEpsilon = 1e-20F;

// Flint's names for the engine vocabulary. The device constants kTier* and
// kSubstitute* in flint_device.hpp mirror these enumerators.
using SubstitutionMode = ExpertSubstitutionMode;
using ResidencyTier = ExpertResidencyTier;

struct RoutingCandidate {
    std::uint32_t expert{};
    float score{};
};

struct RoutingDecision {
    std::uint32_t ids[kFlintTopK]{};
    float weights[kFlintTopK]{};
    std::uint32_t substitutions{};
};

// Strict parse of STRATA_FLINT_SUBSTITUTE. Empty is not accepted; the caller
// treats an unset variable as Off.
[[nodiscard]] ParseResult<SubstitutionMode> parse_substitution_mode(std::string_view value);

// Exact top-k over `candidates` (which must be sorted descending, unique, and
// at least kFlintTopK long). Weights are the candidates' original scores
// renormalized over the selected set.
[[nodiscard]] RoutingDecision select_exact_routes(std::span<const RoutingCandidate> candidates);

// `residency(expert)` must describe the tiers as they were before this token
// uploaded anything, so a selected expert's own fetch cannot make a later
// replacement candidate look resident. `decode` is false for prompt prefill,
// which never substitutes.
[[nodiscard]] RoutingDecision select_routes(
    std::span<const RoutingCandidate> candidates, SubstitutionMode mode,
    std::uint32_t protect_ranks, bool decode,
    const std::function<ResidencyTier(std::uint32_t)>& residency);

}  // namespace strata::flint
