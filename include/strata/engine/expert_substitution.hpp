#pragma once

// Opt-in approximate routing over the tiered expert cache.
//
// Substitution is an explicitly approximate decode mode. The first
// `protect_ranks` routes stay exact; a lower-ranked route whose expert is not
// in the eligible residency tier is replaced by the best-ranked router
// candidate outside the selected set that is. The model then recomputes the
// route weights from the final set with its own rule (renormalization is
// model math, not cache policy). Prompt prefill never substitutes, and with
// substitution off routing is exact: the cache either places every selected
// expert or the forward fails.

#include "strata/engine/expert_tiers.hpp"
#include "strata/platform/result.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace strata {

enum class ExpertSubstitutionMode : std::uint8_t {
    Off,
    // Eligible when the bytes are in pinned RAM or VRAM (no NVMe read).
    Ssd,
    // Only VRAM residency counts; a RAM-resident expert still costs an upload.
    Vram,
};

// Strict parse of "off" | "ssd" | "vram"; `setting` names the operator
// control in the error message.
[[nodiscard]] ParseResult<ExpertSubstitutionMode> parse_expert_substitution_mode(
    std::string_view value, std::string_view setting);

[[nodiscard]] bool expert_substitution_eligible(ExpertSubstitutionMode mode,
                                                ExpertResidencyTier tier) noexcept;

// Chooses which router candidates a token executes. Candidates are indexed
// 0..candidate_count-1 in descending score order and must have unique expert
// ids; `chosen` (top-k entries) receives candidate indices in rank order.
// `eligible(index)` reports whether candidate `index` is in the eligible
// tier, as the tiers were before this pass placed anything. Returns the
// number of replaced ranks. Replacements are taken strictly in candidate
// order and never reuse a selected candidate.
template <typename Eligible>
std::uint32_t substitute_resident_ranks(std::size_t candidate_count, std::span<std::uint32_t> chosen,
                                        std::uint32_t protect_ranks, const Eligible& eligible) {
    const std::size_t top_k = chosen.size();
    for (std::size_t rank = 0; rank < top_k; ++rank) chosen[rank] = static_cast<std::uint32_t>(rank);
    std::uint32_t substitutions = 0;
    // `next` only moves forward, so a candidate at or above top-k is chosen
    // at most once and the original top-k are never revisited.
    std::size_t next = top_k;
    for (std::size_t rank = protect_ranks; rank < top_k; ++rank) {
        if (eligible(chosen[rank])) continue;
        while (next < candidate_count && !eligible(static_cast<std::uint32_t>(next))) ++next;
        if (next >= candidate_count) break;
        chosen[rank] = static_cast<std::uint32_t>(next++);
        ++substitutions;
    }
    return substitutions;
}

}  // namespace strata
