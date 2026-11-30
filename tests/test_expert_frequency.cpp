#include "test.hpp"

#include "strata/engine/expert_frequency.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace {

using strata::ExpertFrequencyCache;
using strata::ExpertFrequencyPolicy;
using strata::ExpertLayerSpec;
using strata::ExpertPromotion;

}  // namespace

TEST_CASE("expert frequency: empty slots fill with the best-scored experts first") {
    const std::vector<ExpertLayerSpec> layers{{8U, 2U, 0U, 1U}, {8U, 2U, 1U, 3U}};
    const std::array<std::size_t, 2> slots{2U, 1U};
    ExpertFrequencyCache cache;
    REQUIRE(cache.configure(layers, slots, {1.0, 1.0, 0.0}).ok());
    cache.observe(0, 3U);
    cache.observe(0, 5U, 3.0);
    cache.observe(0, 1U, 2.0);
    cache.observe(1, 7U);
    std::vector<ExpertPromotion> out;
    REQUIRE(cache.plan(2, out) == 2U);
    REQUIRE(out[0].layer == 0 && out[0].expert == 5U && out[0].victim_layer == -1);
    REQUIRE(out[1].layer == 0 && out[1].expert == 1U);
    REQUIRE(cache.slot_of(0, 5U) >= 0);
    REQUIRE(cache.slot_of(0, 3U) == -1);
    // Class 0 is full; class 1 still has a free slot.
    REQUIRE(cache.plan(4, out) == 1U);
    REQUIRE(out[2].layer == 1 && out[2].expert == 7U && out[2].record_class == 1U && out[2].slot == 0U);
    REQUIRE(cache.resident(0) == 2U);
    REQUIRE(cache.resident(1) == 1U);
}

TEST_CASE("expert frequency: swaps need a margin and evict the weakest resident of the class") {
    const std::vector<ExpertLayerSpec> layers{{8U, 2U, 0U, 1U}};
    const std::array<std::size_t, 1> slots{2U};
    ExpertFrequencyCache cache;
    REQUIRE(cache.configure(layers, slots, {0.5, 1.0, 1.0}).ok());
    cache.observe(0, 0U, 4.0);
    cache.observe(0, 1U, 2.0);
    std::vector<ExpertPromotion> out;
    REQUIRE(cache.plan(8, out) == 2U);
    cache.end_tokens(1);  // scores 2, 1
    cache.observe(0, 2U, 1.5);
    out.clear();
    REQUIRE(cache.plan(8, out) == 0U);  // 1.5 is not > 1 + 1
    cache.observe(0, 2U, 1.0);         // 2.5 > 2
    REQUIRE(cache.plan(8, out) == 1U);
    REQUIRE(out[0].expert == 2U && out[0].victim_layer == 0 && out[0].victim_expert == 1U);
    REQUIRE(cache.slot_of(0, 1U) == -1);
    REQUIRE(cache.slot_of(0, 2U) == static_cast<int>(out[0].slot));
    REQUIRE(cache.stats().evictions == 1U);
    cache.observe(0, 2U);
    REQUIRE(cache.stats().resident_uses == 1U);
    // A budget caps the plan.
    cache.observe(0, 5U, 100.0);
    cache.observe(0, 6U, 100.0);
    out.clear();
    REQUIRE(cache.plan(1, out) == 1U);
}

TEST_CASE("expert frequency: invalid policies and layers are rejected") {
    const std::vector<ExpertLayerSpec> layers{{8U, 2U, 0U, 1U}};
    const std::array<std::size_t, 1> slots{2U};
    ExpertFrequencyCache cache;
    REQUIRE(!cache.configure(layers, slots, {0.0, 1.0, 0.0}).ok());
    REQUIRE(!cache.configure(layers, slots, {0.9, 0.5, 0.0}).ok());
    const std::vector<ExpertLayerSpec> bad{{8U, 2U, 3U, 1U}};
    REQUIRE(!cache.configure(bad, slots).ok());
}

TEST_CASE("expert frequency: reserved slots leave the plan and come back empty and warm") {
    const std::vector<ExpertLayerSpec> layers{{8U, 2U, 0U, 1U}};
    const std::array<std::size_t, 1> slots{4U};
    strata::ExpertFrequencyCache cache;
    REQUIRE(cache.configure(layers, slots, {1.0, 1.0, 0.0}).ok());
    for (std::uint32_t e = 0; e < 4U; ++e) cache.observe(0, e, 10.0 - e);
    std::vector<strata::ExpertPromotion> out;
    REQUIRE(cache.plan(4, out) == 4U);
    REQUIRE(cache.resident(0) == 4U);

    // Two slots are handed back: their residents are reported and stop being
    // resident, the scores of every expert stay.
    std::array<std::size_t, 1> want{2U};
    std::vector<strata::ExpertSlotRelease> released;
    REQUIRE(cache.reserve_slots(want, released) == 2U);
    REQUIRE(released.size() == 2U);
    REQUIRE(cache.usable_slots(0) == 2U);
    REQUIRE(cache.resident(0) == 2U);
    for (const auto& r : released) {
        REQUIRE(r.layer == 0);
        REQUIRE(cache.slot_of(r.layer, r.expert) == -1);
    }
    REQUIRE(cache.score(0, released.front().expert) > 0.0);

    // Nothing can be promoted while they are reserved: the plan has no slots
    // left and no resident is at risk.
    out.clear();
    REQUIRE(cache.plan(8, out) == 0U);

    // Giving them back makes them available empty, not to their old owners.
    cache.release_slots();
    REQUIRE(cache.usable_slots(0) == 4U);
    out.clear();
    REQUIRE(cache.plan(8, out) == 2U);
    REQUIRE(out[0].victim_layer == -1);
    REQUIRE(out[1].victim_layer == -1);
    REQUIRE(cache.resident(0) == 4U);

    // Reserving more than is held clamps instead of over-releasing.
    std::array<std::size_t, 1> too_many{99U};
    released.clear();
    REQUIRE(cache.reserve_slots(too_many, released) == 4U);
    REQUIRE(cache.usable_slots(0) == 0U);
    REQUIRE(released.size() == 4U);
    cache.release_slots();
    REQUIRE(cache.usable_slots(0) == 4U);
}
