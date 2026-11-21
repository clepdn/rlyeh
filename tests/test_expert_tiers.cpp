#include "test.hpp"

#include "strata/engine/expert_record.hpp"
#include "strata/engine/expert_substitution.hpp"
#include "strata/engine/expert_tiers.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <set>
#include <span>
#include <vector>

namespace {

using strata::ExpertLayerSpec;
using strata::ExpertResidencyTier;
using strata::ExpertTierCache;
using strata::ExpertTierClassConfig;
using strata::ExpertTierLayout;

// `count` layers of `experts` routed experts selecting `selected`, one pass,
// record class 0. Layers listed in `dense` have no routed experts.
std::vector<ExpertLayerSpec> uniform_layers(std::size_t count, std::uint32_t experts,
                                            std::uint32_t selected,
                                            std::initializer_list<std::size_t> dense = {}) {
    std::vector<ExpertLayerSpec> layers(count, ExpertLayerSpec{experts, selected, 0U, 1U});
    for (const auto index : dense) layers[index] = ExpertLayerSpec{};
    return layers;
}

// A hand-made layout: `quota` slots for each listed layer and `stream`
// streaming slots.
ExpertTierLayout manual_layout(std::size_t layers, std::initializer_list<std::pair<int, std::uint32_t>> quotas,
                               std::size_t stream) {
    ExpertTierLayout layout;
    layout.quota.assign(layers, 0U);
    for (const auto& [layer, slots] : quotas) layout.quota[static_cast<std::size_t>(layer)] = slots;
    layout.admit_ranks = layout.quota;
    layout.stream_slots = stream;
    layout.total_slots = layout.resident_total() + stream;
    return layout;
}

}  // namespace

TEST_CASE("expert record: key space packs layer and expert with the widest layer as stride") {
    std::vector<ExpertLayerSpec> layers{{128U, 8U, 0U, 1U}, {}, {64U, 4U, 1U, 1U}};
    const auto keys = strata::expert_key_space(layers);
    REQUIRE(keys.stride() == 128U);
    REQUIRE(keys.key(2, 63U) == 2 * 128 + 63);
    REQUIRE(keys.layer_of(keys.key(2, 63U)) == 2);
    REQUIRE(keys.expert_of(keys.key(2, 63U)) == 63U);
    const auto unpacked = keys.unpack(keys.key(0, 127U));
    REQUIRE(unpacked.layer == 0U);
    REQUIRE(unpacked.expert == 127U);
    REQUIRE(strata::validate_expert_layers(layers, 2).ok());
    REQUIRE(!strata::validate_expert_layers(layers, 1).ok());
    layers[0].selected = 129U;
    REQUIRE(!strata::validate_expert_layers(layers, 2).ok());
    layers[0].selected = 8U;
    layers[0].passes_per_token = 0U;
    REQUIRE(!strata::validate_expert_layers(layers, 2).ok());
    REQUIRE(!strata::validate_expert_layers(std::vector<ExpertLayerSpec>(3), 1).ok());
}

TEST_CASE("expert record: block formats report their stored size") {
    using strata::ExpertWeightFormat;
    // A separate-projection NVFP4 expert: 768 x 2048 gate/up, 2048 x 768 down.
    REQUIRE(strata::expert_weight_bytes(ExpertWeightFormat::Nvfp4, 768, 2048) == 768U * 32U * 36U);
    REQUIRE(strata::expert_weight_bytes(ExpertWeightFormat::Bf16, 768, 2048) == 768U * 2048U * 2U);
    REQUIRE(strata::expert_weight_bytes(ExpertWeightFormat::Q8_0, 2304, 1152) == 2304U * 36U * 34U);
    REQUIRE(strata::expert_weight_bytes(ExpertWeightFormat::Q5_K, 2304, 2304) == 2304U * 9U * 176U);
    REQUIRE(strata::expert_weight_bytes(ExpertWeightFormat::Q4_K, 1, 256) == 144U);
    REQUIRE(strata::expert_weight_bytes(ExpertWeightFormat::Q6_K, 1, 256) == 210U);
    REQUIRE(strata::expert_weight_bytes(ExpertWeightFormat::Mxfp4, 1, 64) == 34U);
    // Not a whole number of blocks.
    REQUIRE(strata::expert_weight_bytes(ExpertWeightFormat::Q5_K, 1, 1152) == 0U);
    REQUIRE(strata::expert_weight_format_name(ExpertWeightFormat::Q5_K) == "q5_k");
}

TEST_CASE("expert record: layouts describe separate and fused gate/up records") {
    using strata::ExpertTensorRole;
    using strata::ExpertWeightFormat;
    strata::ExpertRecordLayout separate;
    separate.append(ExpertTensorRole::Gate, ExpertWeightFormat::Nvfp4, 768, 2048, 1000);
    separate.append(ExpertTensorRole::Up, ExpertWeightFormat::Nvfp4, 768, 2048, 1000);
    separate.append(ExpertTensorRole::Down, ExpertWeightFormat::Nvfp4, 2048, 768, 900);
    REQUIRE(separate.validate().ok());
    REQUIRE(!separate.fused_gate_up());
    REQUIRE(separate.bytes() == 2900U);
    REQUIRE(separate.find(ExpertTensorRole::Down)->offset == 2000U);

    // Fused gate_up in one format, down in another, plus a scale tensor, with
    // 256-byte part alignment.
    strata::ExpertRecordLayout fused;
    fused.append(ExpertTensorRole::GateUp, ExpertWeightFormat::Q5_K, 2304, 2304, 1000, 256);
    fused.append(ExpertTensorRole::Down, ExpertWeightFormat::Q8_0, 2304, 1152, 700, 256);
    fused.append(ExpertTensorRole::Scale, ExpertWeightFormat::F32, 1, 1, 4, 256);
    REQUIRE(fused.validate().ok());
    REQUIRE(fused.fused_gate_up());
    REQUIRE(fused.find(ExpertTensorRole::Down)->offset == 1024U);
    REQUIRE(fused.find(ExpertTensorRole::Scale)->offset == 1792U);
    REQUIRE(fused.bytes() == 1796U);
    REQUIRE(fused.find(ExpertTensorRole::Gate) == nullptr);

    strata::ExpertRecordLayout missing_down;
    missing_down.append(ExpertTensorRole::GateUp, ExpertWeightFormat::Bf16, 2, 2, 8);
    REQUIRE(!missing_down.validate().ok());
    strata::ExpertRecordLayout both;
    both.append(ExpertTensorRole::GateUp, ExpertWeightFormat::Bf16, 2, 2, 8);
    both.append(ExpertTensorRole::Gate, ExpertWeightFormat::Bf16, 2, 2, 8);
    both.append(ExpertTensorRole::Up, ExpertWeightFormat::Bf16, 2, 2, 8);
    both.append(ExpertTensorRole::Down, ExpertWeightFormat::Bf16, 2, 2, 8);
    REQUIRE(!both.validate().ok());
    REQUIRE(!strata::ExpertRecordLayout{}.validate().ok());
}

TEST_CASE("expert tiers: the default plan splits the arena evenly for single-pass layers") {
    // 47 routed layers of 256 experts, top-6, after one dense layer.
    const auto layers = uniform_layers(48, 256U, 6U, {0});
    const auto layout = strata::plan_expert_tier_layout(2400, layers, 0);
    REQUIRE(layout.quota_of(0) == 0U);
    REQUIRE(layout.quota_of(1) == 50U);
    REQUIRE(layout.quota_of(47) == 50U);
    REQUIRE(layout.stream_slots == 50U);
    REQUIRE(layout.resident_total() + layout.stream_slots == 2400U);
    REQUIRE(layout.admit_ranks_of(5) == 50U);
    REQUIRE(layout.max_quota() == 50U);
    REQUIRE(strata::validate_expert_tier_layout(layout, 2400, layers, 0).ok());
    // Quotas are capped by the layer's expert count, never by top-k.
    const auto capped = strata::plan_expert_tier_layout(47U * 300U + 6U, layers, 0);
    REQUIRE(capped.quota_of(1) == 256U);
    REQUIRE(capped.resident_total() + capped.stream_slots == 47U * 300U + 6U);
    // Too small for any resident.
    const auto none = strata::plan_expert_tier_layout(6, layers, 0);
    REQUIRE(none.resident_total() == 0U);
    REQUIRE(none.stream_slots == 6U);
}

TEST_CASE("expert tiers: looped layers get quota in proportion to their passes") {
    // 24 physical layers, 128 experts top-8; layers 6..17 run three times per
    // token. Layers 20..23 use a second record class.
    std::vector<ExpertLayerSpec> layers(24, ExpertLayerSpec{128U, 8U, 0U, 1U});
    for (std::size_t layer = 6; layer < 18; ++layer) layers[layer].passes_per_token = 3U;
    for (std::size_t layer = 20; layer < 24; ++layer) layers[layer].record_class = 1U;
    // 8 single-pass + 12 triple-pass layers = weight 44 in class 0.
    const auto first = strata::plan_expert_tier_layout(8U + 44U * 10U, layers, 0);
    REQUIRE(first.quota_of(0) == 10U);
    REQUIRE(first.quota_of(6) == 30U);
    REQUIRE(first.quota_of(17) == 30U);
    REQUIRE(first.quota_of(19) == 10U);
    REQUIRE(first.quota_of(20) == 0U);
    REQUIRE(first.stream_slots == 8U);
    REQUIRE(strata::validate_expert_tier_layout(first, 8U + 440U, layers, 0).ok());
    const auto second = strata::plan_expert_tier_layout(48, layers, 1);
    REQUIRE(second.quota_of(19) == 0U);
    REQUIRE(second.quota_of(20) == 10U);
    REQUIRE(second.stream_slots == 8U);
    // Explicit weights override passes_per_token.
    std::vector<std::uint32_t> weights(24, 1U);
    const auto flat = strata::plan_expert_tier_layout(8U + 20U * 10U, layers, 0, weights);
    REQUIRE(flat.quota_of(6) == 10U);
    REQUIRE(flat.quota_of(0) == 10U);
    // A layout that gives another class's layer a quota is rejected.
    auto wrong = first;
    wrong.quota[20] = 1U;
    wrong.stream_slots -= 1U;
    REQUIRE(!strata::validate_expert_tier_layout(wrong, 8U + 440U, layers, 0).ok());
    auto short_stream = first;
    short_stream.quota[0] += 2U;
    short_stream.stream_slots -= 2U;
    REQUIRE(!strata::validate_expert_tier_layout(short_stream, 8U + 440U, layers, 0).ok());
}

TEST_CASE("expert tiers: prefill waves fill the quota first, then stream") {
    std::vector<strata::ExpertWave> waves;
    strata::plan_expert_waves(20, 4, 6, 256, waves);
    REQUIRE(waves.size() == 3U);
    REQUIRE(waves[0].begin == 0U);
    REQUIRE(waves[0].count == 10U);
    REQUIRE(waves[1].begin == 10U);
    REQUIRE(waves[1].count == 6U);
    REQUIRE(waves[1].first_rank == 10U);
    REQUIRE(waves[2].count == 4U);
    strata::plan_expert_waves(0, 4, 6, 256, waves);
    REQUIRE(waves.empty());
    strata::plan_expert_waves(300, 200, 100, 128, waves);
    REQUIRE(waves.front().count == 128U);
}

TEST_CASE("expert tiers: slot LRU erase frees a slot and protected keys are skipped") {
    strata::ExpertSlotLru lru;
    lru.reset(3);
    REQUIRE(lru.acquire(1).slot >= 0);
    REQUIRE(lru.acquire(2).slot >= 0);
    REQUIRE(lru.acquire(3).slot >= 0);
    const std::int64_t protected_keys[1] = {1};
    const auto acquired = lru.acquire(4, protected_keys);
    REQUIRE(acquired.victim == 2);
    REQUIRE(lru.find(1) >= 0);
    REQUIRE(lru.erase(3));
    REQUIRE(lru.find(3) < 0);
    REQUIRE(lru.acquire(5).victim == -1);
    // A filter that retains everything still lets the LRU evict (counted),
    // and one that pins everything makes acquisition fail.
    const auto retained = lru.acquire(6, {}, [](int) { return strata::SlotVerdict::Retained; });
    REQUIRE(retained.slot >= 0);
    REQUIRE(retained.retention_override);
    REQUIRE(lru.acquire(7, {}, [](int) { return strata::SlotVerdict::Pinned; }).slot < 0);
}

TEST_CASE("expert tiers: partitioned VRAM keeps per-layer residents across tokens") {
    const auto layers = uniform_layers(3, 256U, 6U);
    const auto layout = strata::plan_expert_tier_layout(16, layers, 0);
    REQUIRE(layout.quota_of(0) == 3U);
    REQUIRE(layout.stream_slots == 7U);
    strata::ExpertVramPartition cache;
    cache.configure(layout, layers, strata::expert_key_space(layers));
    std::uint32_t hits = 0;
    for (int token = 0; token < 4; ++token) {
        cache.begin_token();
        for (int layer = 0; layer < 3; ++layer) {
            cache.begin_pass(layer);
            for (std::uint32_t rank = 0; rank < 6U; ++rank) {
                const auto base = static_cast<std::uint32_t>(layer * 10);
                const std::uint32_t expert =
                    rank < 3U ? base + rank : base + rank + static_cast<std::uint32_t>(token % 2) * 3U;
                if (cache.find_hit(layer, expert).slot >= 0) {
                    ++hits;
                    continue;
                }
                const auto admitted = cache.admit(layer, expert, rank);
                REQUIRE(admitted.slot >= 0);
                REQUIRE(static_cast<std::size_t>(admitted.slot) < layout.total_slots);
                REQUIRE(admitted.quota == (rank < 3U));
            }
        }
    }
    REQUIRE(hits >= 27U);
}

TEST_CASE("expert tiers: quota victims are reported in the global key space") {
    // Layer 2 of 128-expert layers: a bare expert id and its key differ.
    auto layers = uniform_layers(3, 128U, 6U, {0, 1});
    const auto layout = strata::plan_expert_tier_layout(10, layers, 0);
    REQUIRE(layout.quota_of(2) == 4U);
    strata::ExpertVramPartition cache;
    const auto keys = strata::expert_key_space(layers);
    cache.configure(layout, layers, keys);
    cache.begin_pass(2);
    for (std::uint32_t rank = 0; rank < 4U; ++rank) REQUIRE(cache.admit(2, rank, rank).quota);
    cache.begin_pass(2);
    for (std::uint32_t rank = 0; rank < 4U; ++rank) {
        const auto admitted = cache.admit(2, 100U + rank, rank);
        REQUIRE(admitted.victim_quota);
        REQUIRE(admitted.victim == keys.key(2, rank));
    }
    REQUIRE(!cache.resident(0, 1U));
    REQUIRE(cache.slot_of(2, 100U) >= 0);
}

namespace {

// One routed layer (2) with a quota of four, six streaming slots and twelve
// RAM slots: the classic exclusive-tier fixture.
struct TierFixture {
    ExpertTierCache tiers;
    std::vector<ExpertLayerSpec> layers = uniform_layers(3, 256U, 6U, {0, 1});
    ExpertTierCache::Placement placement;
    TierFixture() {
        const ExpertTierClassConfig config{10U, 12U, {}};
        REQUIRE(tiers.configure(layers, std::span<const ExpertTierClassConfig>(&config, 1)).ok());
    }
    void run(std::uint32_t base) {
        std::array<std::uint32_t, 6> selected{};
        for (std::uint32_t index = 0; index < 6U; ++index) selected[index] = base + index;
        REQUIRE(tiers.place_selected(2, selected, placement));
        for (std::uint32_t rank = 0; rank < 6U; ++rank)
            if (placement.entries[rank].promote)
                tiers.uploaded(2, selected[rank], placement.entries[rank].ram_slot);
    }
};

}  // namespace

TEST_CASE("expert tiers: promotion releases RAM, eviction demotes, demoted experts hit RAM") {
    TierFixture fixture;
    auto& tiers = fixture.tiers;
    REQUIRE(tiers.layout().quota_of(2) == 4U);
    fixture.run(0U);
    REQUIRE(tiers.ram_resident_count() == 2U);
    for (std::uint32_t expert = 0; expert < 4U; ++expert) {
        REQUIRE(tiers.quota_resident(2, expert));
        REQUIRE(!tiers.ram_resident(2, expert));
        REQUIRE(tiers.tier(2, expert) == ExpertResidencyTier::Vram);
    }
    std::array<std::uint32_t, 6> replaced{10U, 11U, 12U, 13U, 14U, 15U};
    auto& placement = fixture.placement;
    REQUIRE(tiers.place_selected(2, replaced, placement));
    REQUIRE(placement.demotions.size() == 4U);
    for (std::uint32_t rank = 0; rank < 4U; ++rank) {
        REQUIRE(placement.demotions[rank].from_vram == placement.entries[rank].vram_slot);
        tiers.uploaded(2, replaced[rank], placement.entries[rank].ram_slot);
    }
    for (std::uint32_t expert = 0; expert < 4U; ++expert)
        REQUIRE(tiers.tier(2, expert) == ExpertResidencyTier::Ram);
    std::array<std::uint32_t, 6> again{0U, 1U, 2U, 3U, 20U, 21U};
    REQUIRE(tiers.place_selected(2, again, placement));
    for (std::uint32_t rank = 0; rank < 4U; ++rank) {
        REQUIRE(!placement.entries[rank].ssd);
        REQUIRE(placement.entries[rank].promote);
    }
    REQUIRE(placement.entries[4].ssd);
    REQUIRE(tiers.stats().demotions == 8U);
    REQUIRE(tiers.stats().nvme_reads == 14U);
    REQUIRE(tiers.stats().ram_hits == 4U);
    // Exactly one tier claims each expert once its promotion completed.
    for (std::uint32_t rank = 0; rank < 4U; ++rank)
        tiers.uploaded(2, again[rank], placement.entries[rank].ram_slot);
    for (std::uint32_t expert = 0; expert < 32U; ++expert)
        REQUIRE(!(tiers.quota_resident(2, expert) && tiers.ram_resident(2, expert)));
    REQUIRE(tiers.record_class(0) == -1);
    REQUIRE(tiers.tier(0, 1U) == ExpertResidencyTier::None);
    std::array<std::uint32_t, 1> dense{1U};
    REQUIRE(!tiers.place_selected(0, dense, placement));
}

TEST_CASE("expert tiers: record classes keep separate arenas and RAM tiers") {
    // Layers 0-1 use record class 0, layer 2 a larger class 1 record.
    std::vector<ExpertLayerSpec> layers{{64U, 2U, 0U, 1U}, {64U, 2U, 0U, 1U}, {32U, 2U, 1U, 1U}};
    const std::array<ExpertTierClassConfig, 2> classes{ExpertTierClassConfig{6U, 8U, {}},
                                                        ExpertTierClassConfig{4U, 2U, {}}};
    ExpertTierCache tiers;
    REQUIRE(tiers.configure(layers, classes).ok());
    REQUIRE(tiers.classes() == 2U);
    REQUIRE(tiers.layout(0).quota_of(0) == 2U);
    REQUIRE(tiers.layout(1).quota_of(2) == 2U);
    REQUIRE(tiers.layout(1).quota_of(0) == 0U);
    ExpertTierCache::Placement placement;
    std::array<std::uint32_t, 2> pair{5U, 6U};
    REQUIRE(tiers.place_selected(2, pair, placement));
    REQUIRE(placement.record_class == 1U);
    REQUIRE(placement.entries[0].vram_slot < 4);
    REQUIRE(tiers.ram_resident_count(1) == 2U);
    REQUIRE(tiers.ram_resident_count(0) == 0U);
    REQUIRE(tiers.place_selected(0, pair, placement));
    REQUIRE(placement.record_class == 0U);
    REQUIRE(tiers.ram_resident_count(0) == 2U);
    // Same expert id in different layers are different experts.
    REQUIRE(tiers.slot_of(0, 5U) >= 0);
    REQUIRE(tiers.slot_of(1, 5U) < 0);
    // Class 1's two RAM slots still stage experts 5 and 6 (never released by
    // uploaded()); when both are protected, the next pass cannot stage its
    // NVMe reads and the placement fails instead of dropping a route.
    const auto keys = tiers.keys();
    const std::array<std::int64_t, 2> busy{keys.key(2, 5U), keys.key(2, 6U)};
    std::array<std::uint32_t, 2> next{7U, 8U};
    tiers.begin_pass(2);
    REQUIRE(!tiers.place(2, next, 0U, placement, busy));
    // An invalid explicit layout is rejected.
    std::array<ExpertTierClassConfig, 2> bad = classes;
    bad[0].layout = manual_layout(3, {{0, 5U}}, 0U);
    REQUIRE(!tiers.configure(layers, bad).ok());
}

TEST_CASE("expert tiers: loop retention keeps a looped layer's streamed experts between passes") {
    // Layer 0 is looped (two passes); layers 1 and 2 run once. Per token:
    // layer 0 pass 0, layer 1, layer 2, layer 0 pass 1. Stream-only arena.
    std::vector<ExpertLayerSpec> layers{{32U, 2U, 0U, 2U}, {32U, 2U, 0U, 1U}, {32U, 2U, 0U, 1U}};
    const auto run_token = [&](strata::ExpertTierPolicy policy) {
        ExpertTierCache tiers;
        const ExpertTierClassConfig config{4U, 16U, manual_layout(3, {}, 4U)};
        REQUIRE(tiers.configure(layers, std::span<const ExpertTierClassConfig>(&config, 1), policy).ok());
        ExpertTierCache::Placement placement;
        tiers.begin_token();
        std::array<std::uint32_t, 2> looped{1U, 2U};
        REQUIRE(tiers.place_selected(0, looped, placement, 0U));
        std::array<std::uint32_t, 2> first{3U, 4U};
        REQUIRE(tiers.place_selected(1, first, placement));
        std::array<std::uint32_t, 2> second{5U, 6U};
        REQUIRE(tiers.place_selected(2, second, placement));
        REQUIRE(tiers.place_selected(0, looped, placement, 1U));
        return std::pair<bool, strata::ExpertTierStats>(
            placement.entries[0].vram_hit && placement.entries[1].vram_hit, tiers.stats());
    };
    const auto [kept, stats] = run_token(strata::ExpertTierPolicy{});
    REQUIRE(kept);
    REQUIRE(stats.retention_overrides == 0U);
    // Plain LRU evicts the looped layer's experts (the least recently used)
    // before its second pass.
    const auto [lost, plain] =
        run_token(strata::ExpertTierPolicy{strata::ExpertLoopRetention::Off});
    REQUIRE(!lost);
    REQUIRE(plain.stream_hits == 0U);
}

TEST_CASE("expert tiers: retention yields instead of failing and never splits a pass") {
    std::vector<ExpertLayerSpec> layers{{32U, 2U, 0U, 3U}, {32U, 4U, 0U, 1U}};
    ExpertTierCache tiers;
    const ExpertTierClassConfig config{4U, 16U, manual_layout(2, {}, 4U)};
    REQUIRE(tiers.configure(layers, std::span<const ExpertTierClassConfig>(&config, 1)).ok());
    ExpertTierCache::Placement placement;
    tiers.begin_token();
    std::array<std::uint32_t, 2> looped{1U, 2U};
    REQUIRE(tiers.place_selected(0, looped, placement, 0U));
    // Layer 1 needs the whole stream: two free slots, then both retained
    // looped experts must yield. Its four experts get four distinct slots.
    std::array<std::uint32_t, 4> wide{3U, 4U, 5U, 6U};
    REQUIRE(tiers.place_selected(1, wide, placement));
    std::set<int> slots;
    for (const auto& entry : placement.entries) slots.insert(entry.vram_slot);
    REQUIRE(slots.size() == 4U);
    REQUIRE(tiers.stats().retention_overrides == 2U);
    // A new token ends retention: no overrides are counted for evicting the
    // previous token's looped experts.
    tiers.begin_token();
    REQUIRE(tiers.place_selected(0, looped, placement, 0U));
    REQUIRE(tiers.stats().retention_overrides == 2U);
}

TEST_CASE("expert tiers: quota retention prefers entries not used this token") {
    // A looped layer with a three-slot quota and no stream admissions of its
    // own: pass 1 must evict the entry the previous token used, not the one
    // pass 0 used, even though LRU order alone would agree here.
    std::vector<ExpertLayerSpec> layers{{32U, 1U, 0U, 3U}};
    ExpertTierCache tiers;
    const ExpertTierClassConfig config{4U, 8U, manual_layout(1, {{0, 3U}}, 1U)};
    REQUIRE(tiers.configure(layers, std::span<const ExpertTierClassConfig>(&config, 1)).ok());
    ExpertTierCache::Placement placement;
    tiers.begin_token();
    for (std::uint32_t pass = 0; pass < 3U; ++pass) {
        std::array<std::uint32_t, 1> expert{10U + pass};
        REQUIRE(tiers.place_selected(0, expert, placement, pass));
    }
    tiers.begin_token();
    std::array<std::uint32_t, 1> fresh{20U};
    REQUIRE(tiers.place_selected(0, fresh, placement, 0U));
    REQUIRE(!tiers.quota_resident(0, 10U));
    std::array<std::uint32_t, 1> other{21U};
    REQUIRE(tiers.place_selected(0, other, placement, 1U));
    REQUIRE(tiers.quota_resident(0, 20U));
    REQUIRE(!tiers.quota_resident(0, 11U));
    REQUIRE(tiers.stats().retention_overrides == 0U);
}

TEST_CASE("expert tiers: preload maps the quota first and RAM for the rest") {
    TierFixture fixture;
    std::vector<std::uint32_t> experts(256);
    for (std::uint32_t expert = 0; expert < 256U; ++expert) experts[expert] = expert;
    std::vector<ExpertTierCache::PreloadSlot> slots;
    // Twelve RAM slots cannot hold 252 records: the RAM LRU recycles, so only
    // the last twelve stay mapped. The caller checks capacity before a preload.
    REQUIRE(fixture.tiers.preload_layer(2, experts, slots));
    REQUIRE(fixture.tiers.tier(2, 4U) == ExpertResidencyTier::None);
    REQUIRE(fixture.tiers.tier(2, 255U) == ExpertResidencyTier::Ram);
    REQUIRE(fixture.tiers.ram_resident_count() == 12U);
    fixture.tiers.reset();
    std::vector<std::uint32_t> few{0U, 1U, 2U, 3U, 4U, 5U, 6U};
    REQUIRE(fixture.tiers.preload_layer(2, few, slots));
    REQUIRE(slots.size() == 7U);
    for (std::size_t index = 0; index < 4U; ++index) REQUIRE(slots[index].vram_slot >= 0);
    for (std::size_t index = 4; index < 7U; ++index) REQUIRE(slots[index].ram_slot >= 0);
    REQUIRE(fixture.tiers.tier(2, 6U) == ExpertResidencyTier::Ram);
}

TEST_CASE("expert substitution: eligibility and resident rank replacement") {
    using strata::ExpertSubstitutionMode;
    REQUIRE(strata::parse_expert_substitution_mode("vram", "X").value == ExpertSubstitutionMode::Vram);
    const auto bad = strata::parse_expert_substitution_mode("VRAM", "SETTING");
    REQUIRE(!bad.ok());
    REQUIRE(bad.errors.front() == "SETTING must be off, ssd or vram");
    REQUIRE(!strata::expert_substitution_eligible(ExpertSubstitutionMode::Off, ExpertResidencyTier::Vram));
    REQUIRE(strata::expert_substitution_eligible(ExpertSubstitutionMode::Ssd, ExpertResidencyTier::Ram));
    REQUIRE(!strata::expert_substitution_eligible(ExpertSubstitutionMode::Vram, ExpertResidencyTier::Ram));

    // Eight candidates, top-4, protect 2. Candidates 2 and 3 are cold; 4 is
    // cold, 5 and 7 are resident.
    const std::array<bool, 8> resident{true, false, false, false, false, true, false, true};
    std::array<std::uint32_t, 4> chosen{};
    const auto replaced = strata::substitute_resident_ranks(
        8, chosen, 2U, [&](std::uint32_t index) { return resident[index]; });
    REQUIRE(replaced == 2U);
    REQUIRE(chosen[0] == 0U);
    REQUIRE(chosen[1] == 1U);  // protected even though cold
    REQUIRE(chosen[2] == 5U);
    REQUIRE(chosen[3] == 7U);
    // Too few eligible candidates: the remaining ranks stay as they were.
    const auto partial = strata::substitute_resident_ranks(
        6, chosen, 0U, [&](std::uint32_t index) { return resident[index]; });
    REQUIRE(partial == 1U);
    REQUIRE(chosen[1] == 5U);
    REQUIRE(chosen[2] == 2U);
}
