#include "test.hpp"

#include "strata/models/inkling2/inkling2_vram_experts.hpp"

#include <cstdint>
#include <limits>
#include <string>

namespace {
using namespace strata;
using namespace strata::inkling2;

constexpr std::uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

// A 22 GB card: 13.8 GiB of records, a 2.3 GiB spine, 0.4 GiB of workspace and a
// half GiB reserve.
VramExpertBudget fits() {
    VramExpertBudget b;
    b.free_vram_bytes = 21ULL * kGiB;
    b.spine_bytes = 23ULL * kGiB / 10;
    b.workspace_bytes = 4ULL * kGiB / 10;
    b.reserve_bytes = kGiB / 2;
    b.expert_bytes = 14ULL * kGiB;
    return b;
}

}  // namespace

TEST_CASE("Inkling2 all-VRAM plan admits the expert set when it fits") {
    auto budget = fits();
    const auto plan = plan_vram_experts(budget);
    REQUIRE(plan.base_fits);
    REQUIRE(plan.records_fit);
    REQUIRE(plan.enabled);
    REQUIRE(plan.bytes == budget.expert_bytes);
    REQUIRE(plan.pinned_bytes == budget.expert_bytes);
    REQUIRE(!plan.cpu_workers_allowed);
    REQUIRE(plan.reason.empty());
    // Auto is the same decision.
    budget.mode = VramExpertMode::Auto;
    REQUIRE(plan_vram_experts(budget).enabled);
}

TEST_CASE("Inkling2 all-VRAM plan keeps the pinned copy when the records do not fit") {
    auto budget = fits();
    budget.expert_bytes = 20ULL * kGiB;
    const auto plan = plan_vram_experts(budget);
    REQUIRE(plan.base_fits);
    REQUIRE(!plan.records_fit);
    REQUIRE(!plan.enabled);
    REQUIRE(plan.bytes == 0);
    REQUIRE(plan.pinned_bytes == 0);
    REQUIRE(plan.cpu_workers_allowed);
    REQUIRE(plan.reason.find("fit") != std::string_view::npos);
    // Forced off says so, whatever the numbers.
    budget.mode = VramExpertMode::Off;
    budget.expert_bytes = 1;
    const auto off = plan_vram_experts(budget);
    REQUIRE(!off.enabled);
    REQUIRE(off.reason == "disabled by request");
    // Forced on still refuses an expert set that does not fit: the load then
    // fails instead of silently pinning 14 GiB the operator did not expect.
    budget.mode = VramExpertMode::On;
    budget.expert_bytes = 20ULL * kGiB;
    const auto on = plan_vram_experts(budget);
    REQUIRE(!on.enabled);
    REQUIRE(!on.records_fit);
    REQUIRE(on.reason.find("must fit") != std::string_view::npos);
}

TEST_CASE("Inkling2 all-VRAM plan reports a base that does not fit at all") {
    auto budget = fits();
    budget.free_vram_bytes = 2ULL * kGiB;  // no room even for the spine
    for (const auto mode : {VramExpertMode::Auto, VramExpertMode::On, VramExpertMode::Off}) {
        budget.mode = mode;
        const auto plan = plan_vram_experts(budget);
        REQUIRE(!plan.base_fits);
        REQUIRE(!plan.records_fit);
        REQUIRE(!plan.enabled);
    }
}

TEST_CASE("Inkling2 all-VRAM plan is exact at the boundary and overflow-safe") {
    VramExpertBudget budget{};
    budget.spine_bytes = 100;
    budget.workspace_bytes = 20;
    budget.reserve_bytes = 5;
    budget.expert_bytes = 75;
    // free == fixed + records exactly: the last byte is enough.
    budget.free_vram_bytes = 125 + 75;
    REQUIRE(plan_vram_experts(budget).enabled);
    budget.free_vram_bytes = 125 + 74;
    REQUIRE(!plan_vram_experts(budget).enabled);
    // A record set larger than the whole address space must not wrap into a
    // decision to enable all-VRAM.
    budget.free_vram_bytes = std::numeric_limits<std::uint64_t>::max() / 2;
    budget.expert_bytes = std::numeric_limits<std::uint64_t>::max();
    const auto plan = plan_vram_experts(budget);
    REQUIRE(plan.base_fits);
    REQUIRE(!plan.records_fit);
    REQUIRE(!plan.enabled);
    // No expert records is not a reason to change the layout.
    budget.expert_bytes = 0;
    const auto empty = plan_vram_experts(budget);
    REQUIRE(!empty.enabled);
    REQUIRE(empty.reason == "no expert records");
}

TEST_CASE("Inkling2 all-VRAM mode parsing") {
    VramExpertMode mode{VramExpertMode::Off};
    for (const auto* text : {"auto", "AUTO", "Auto", "on", "ON", "1", "yes", "true", "off", "0", "no", "false"}) {
        REQUIRE(parse_vram_expert_mode(text, mode));
    }
    REQUIRE(parse_vram_expert_mode("auto", mode));
    REQUIRE(mode == VramExpertMode::Auto);
    REQUIRE(parse_vram_expert_mode("", mode));
    REQUIRE(mode == VramExpertMode::Auto);
    REQUIRE(parse_vram_expert_mode(" On ", mode));  // an env value may carry spaces
    REQUIRE(mode == VramExpertMode::On);
    REQUIRE(mode == VramExpertMode::On);
    REQUIRE(parse_vram_expert_mode("0", mode));
    REQUIRE(mode == VramExpertMode::Off);
    REQUIRE(!parse_vram_expert_mode("sometimes", mode));
    REQUIRE(vram_expert_mode_name(VramExpertMode::Auto) == "auto");
    REQUIRE(vram_expert_mode_name(VramExpertMode::On) == "on");
    REQUIRE(vram_expert_mode_name(VramExpertMode::Off) == "off");
}
