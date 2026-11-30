#include "strata/models/inkling2/inkling2_vram_experts.hpp"

#include <cctype>
#include <string>

namespace strata::inkling2 {
namespace {

// Env text: trim the ends and fold case, so " On " from a shell means the same
// as "on" from a config file.
std::string normalize(std::string_view text) {
    std::size_t begin = 0, end = text.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(text[begin]))) ++begin;
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
    std::string out{text.substr(begin, end - begin)};
    for (auto& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

}  // namespace

VramExpertPlan plan_vram_experts(const VramExpertBudget& budget) noexcept {
    VramExpertPlan plan;
    // Subtract before comparing: the record set and a 22 GB card are both far
    // inside 64 bits, but a reader should not have to check that the sum is.
    const std::uint64_t fixed = budget.spine_bytes + budget.workspace_bytes + budget.reserve_bytes;
    plan.base_fits = budget.free_vram_bytes >= fixed;
    const std::uint64_t spare = plan.base_fits ? budget.free_vram_bytes - fixed : 0;
    plan.records_fit = plan.base_fits && budget.expert_bytes <= spare;
    switch (budget.mode) {
        case VramExpertMode::Off:
            plan.reason = "disabled by request";
            break;
        case VramExpertMode::On:
            plan.enabled = plan.records_fit;
            plan.reason = plan.records_fit ? std::string_view{} : "the whole expert set must fit in VRAM";
            break;
        case VramExpertMode::Auto:
            plan.enabled = plan.records_fit && budget.expert_bytes != 0;
            plan.reason = budget.expert_bytes == 0 ? "no expert records"
                : plan.records_fit              ? std::string_view{}
                                                 : "the expert set does not fit in VRAM";
            break;
    }
    if (plan.enabled) {
        plan.bytes = budget.expert_bytes;
        plan.pinned_bytes = budget.expert_bytes;
        plan.cpu_workers_allowed = false;
    }
    return plan;
}

bool parse_vram_expert_mode(std::string_view text, VramExpertMode& mode) noexcept {
    const auto name = normalize(text);
    if (name.empty() || name == "auto") {
        mode = VramExpertMode::Auto;
        return true;
    }
    if (name == "on" || name == "1" || name == "yes" || name == "true") {
        mode = VramExpertMode::On;
        return true;
    }
    if (name == "off" || name == "0" || name == "no" || name == "false") {
        mode = VramExpertMode::Off;
        return true;
    }
    return false;
}

std::string_view vram_expert_mode_name(VramExpertMode mode) noexcept {
    switch (mode) {
        case VramExpertMode::Auto: return "auto";
        case VramExpertMode::On: return "on";
        case VramExpertMode::Off: return "off";
    }
    return "auto";
}

}  // namespace strata::inkling2
