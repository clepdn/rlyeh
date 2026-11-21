#include "strata/engine/expert_substitution.hpp"

#include <string>
#include <string_view>

namespace strata {

ParseResult<ExpertSubstitutionMode> parse_expert_substitution_mode(std::string_view value,
                                                                   std::string_view setting) {
    ParseResult<ExpertSubstitutionMode> result;
    if (value == "off") {
        result.value = ExpertSubstitutionMode::Off;
    } else if (value == "ssd") {
        result.value = ExpertSubstitutionMode::Ssd;
    } else if (value == "vram") {
        result.value = ExpertSubstitutionMode::Vram;
    } else {
        result.errors.push_back(std::string(setting) + " must be off, ssd or vram");
    }
    return result;
}

bool expert_substitution_eligible(ExpertSubstitutionMode mode, ExpertResidencyTier tier) noexcept {
    switch (mode) {
        case ExpertSubstitutionMode::Off: return false;
        case ExpertSubstitutionMode::Vram: return tier == ExpertResidencyTier::Vram;
        case ExpertSubstitutionMode::Ssd:
            return tier == ExpertResidencyTier::Ram || tier == ExpertResidencyTier::Vram;
    }
    return false;
}

}  // namespace strata
