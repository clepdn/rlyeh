#include "test.hpp"

#include "strata/engine/expert_record.hpp"
#include "strata/engine/expert_substitution.hpp"
#include "strata/engine/expert_tiers.hpp"
#include "strata/models/common/tokenizer.hpp"
#include "strata/models/flint/flint_checkpoint.hpp"
#include "strata/models/flint/flint_device.hpp"
#include "strata/models/flint/flint_routing.hpp"
#include "strata/models/flint/flint_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using strata::flint::ResidencyTier;
using strata::flint::RoutingCandidate;
using strata::flint::SubstitutionMode;

std::vector<RoutingCandidate> descending_candidates(std::size_t count) {
    std::vector<RoutingCandidate> candidates;
    candidates.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
        candidates.push_back(RoutingCandidate{static_cast<std::uint32_t>(i),
                                              0.99F - static_cast<float>(i) * 0.01F});
    return candidates;
}

std::string make_config_json(int hidden_size = 2048, int attention_bias = 0,
                             const std::string& router_score_function = "sigmoid",
                             bool include_layer_types = true, bool include_mlp_only = true,
                             bool include_all_no_rope = true) {
    std::ostringstream layer_types;
    std::ostringstream no_rope;
    layer_types << '[';
    no_rope << '[';
    bool first_type = true;
    bool first_no_rope = true;
    for (int layer = 0; layer < 49; ++layer) {
        const bool full = layer == 0 || layer == 1 || layer == 48 ||
                          (layer >= 5 && layer <= 45 && (layer - 5) % 4 == 0);
        if (!first_type) layer_types << ',';
        layer_types << '"' << (full ? "full_attention" : "sliding_attention") << '"';
        first_type = false;
        if (full && (include_all_no_rope || layer != 48)) {
            if (!first_no_rope) no_rope << ',';
            no_rope << layer;
            first_no_rope = false;
        }
    }
    layer_types << ']';
    no_rope << ']';
    std::ostringstream json;
    json << '{'
         << "\"model_type\":\"flint\","
         << "\"architectures\":[\"FlintForCausalLM\"],"
         << "\"hidden_size\":" << hidden_size << ','
         << "\"intermediate_size\":6144,"
         << "\"num_hidden_layers\":49,"
         << "\"num_attention_heads\":32,"
         << "\"num_key_value_heads\":4,"
         << "\"head_dim\":128,"
         << "\"num_experts\":256,"
         << "\"num_experts_per_tok\":6,"
         << "\"moe_intermediate_size\":512,"
         << "\"shared_expert_intermediate_size\":1024,"
         << "\"vocab_size\":150144,"
         << "\"max_position_embeddings\":262144,"
         << "\"sliding_window\":513,"
         << "\"bos_token_id\":150000,"
         << "\"eos_token_id\":[150001,150003,150005,150018],"
         << "\"rms_norm_eps\":1e-06,"
         << "\"rope_theta\":10000.0,"
         << "\"use_sliding_window\":true,"
         << "\"attention_bias\":" << (attention_bias != 0 ? "true" : "false") << ','
         << "\"tie_word_embeddings\":false,"
         << "\"norm_topk_prob\":true,"
         << "\"decoder_sparse_step\":1,"
         << "\"hidden_act\":\"silu\","
         << "\"router_score_function\":\"" << router_score_function << "\","
         << "\"softmax_type\":\"learnable\",";
    if (include_layer_types) json << "\"layer_types\":" << layer_types.str() << ',';
    if (include_all_no_rope || include_layer_types) json << "\"no_rope_layer_indices\":" << no_rope.str() << ',';
    if (include_mlp_only) json << "\"mlp_only_layers\":[0,1],";
    json << "\"unknown_key\":{\"ignored\":[1,2,3]}}";
    return json.str();
}

}  // namespace

TEST_CASE("flint: exact routing renormalizes the original sigmoid scores") {
    const auto candidates = descending_candidates(12);
    const auto decision = strata::flint::select_exact_routes(candidates);
    for (std::uint32_t rank = 0; rank < strata::flint::kFlintTopK; ++rank) {
        REQUIRE(decision.ids[rank] == rank);
        REQUIRE_NEAR(decision.weights[rank], (0.99F - static_cast<float>(rank) * 0.01F) / 5.79F,
                     1e-6F);
    }
    REQUIRE(decision.substitutions == 0U);
    double sum = 0.0;
    for (const auto weight : decision.weights) sum += weight;
    REQUIRE_NEAR(sum, 1.0, 1e-6);
}

TEST_CASE("flint: exact routing with zero scores stays finite") {
    std::vector<RoutingCandidate> candidates;
    for (std::uint32_t expert = 0; expert < 6U; ++expert)
        candidates.push_back(RoutingCandidate{expert, 0.0F});
    const auto decision = strata::flint::select_exact_routes(candidates);
    for (const auto weight : decision.weights) {
        REQUIRE(std::isfinite(weight));
        REQUIRE_NEAR(weight, 0.0F, 1e-12F);
    }
}

TEST_CASE("flint: substitution is off by default and during prefill") {
    const auto candidates = descending_candidates(12);
    const auto never = [](std::uint32_t) { return ResidencyTier::None; };
    const auto off = strata::flint::select_routes(candidates, SubstitutionMode::Off, 4U, true, never);
    REQUIRE(off.substitutions == 0U);
    for (std::uint32_t rank = 0; rank < strata::flint::kFlintTopK; ++rank)
        REQUIRE(off.ids[rank] == rank);
    const auto prefill =
        strata::flint::select_routes(candidates, SubstitutionMode::Ssd, 4U, false, never);
    REQUIRE(prefill.substitutions == 0U);
    for (std::uint32_t rank = 0; rank < strata::flint::kFlintTopK; ++rank)
        REQUIRE(prefill.ids[rank] == rank);
}

TEST_CASE("flint: protected ranks stay exact and later ranks use the best resident candidate") {
    const auto candidates = descending_candidates(12);
    std::map<std::uint32_t, ResidencyTier> tiers;
    for (std::uint32_t expert = 6U; expert < 12U; ++expert) tiers[expert] = ResidencyTier::Vram;
    const auto residency = [&](std::uint32_t expert) {
        const auto found = tiers.find(expert);
        return found == tiers.end() ? ResidencyTier::None : found->second;
    };
    const auto decision =
        strata::flint::select_routes(candidates, SubstitutionMode::Ssd, 4U, true, residency);
    REQUIRE(decision.substitutions == 2U);
    const std::uint32_t expected[6] = {0U, 1U, 2U, 3U, 6U, 7U};
    for (std::uint32_t rank = 0; rank < 6U; ++rank) REQUIRE(decision.ids[rank] == expected[rank]);
    // Weights are the original scores of the final set, renormalized.
    const double scores[6] = {0.99, 0.98, 0.97, 0.96, 0.93, 0.92};
    double sum = 0.0;
    for (const auto score : scores) sum += score;
    for (std::uint32_t rank = 0; rank < 6U; ++rank)
        REQUIRE_NEAR(decision.weights[rank], scores[rank] / sum, 1e-6);
}

TEST_CASE("flint: full protection disables substitution") {
    const auto candidates = descending_candidates(12);
    const auto residency = [](std::uint32_t expert) {
        return expert >= 6U ? ResidencyTier::Vram : ResidencyTier::None;
    };
    const auto decision =
        strata::flint::select_routes(candidates, SubstitutionMode::Ssd, 6U, true, residency);
    REQUIRE(decision.substitutions == 0U);
    for (std::uint32_t rank = 0; rank < 6U; ++rank) REQUIRE(decision.ids[rank] == rank);
}

TEST_CASE("flint: ssd mode accepts RAM or VRAM, vram mode only VRAM") {
    const auto candidates = descending_candidates(12);
    std::map<std::uint32_t, ResidencyTier> tiers;
    tiers[6] = ResidencyTier::Ram;
    tiers[7] = ResidencyTier::Vram;
    tiers[8] = ResidencyTier::Vram;
    const auto residency = [&](std::uint32_t expert) {
        const auto found = tiers.find(expert);
        return found == tiers.end() ? ResidencyTier::None : found->second;
    };
    const auto ssd =
        strata::flint::select_routes(candidates, SubstitutionMode::Ssd, 4U, true, residency);
    REQUIRE(ssd.substitutions == 2U);
    REQUIRE(ssd.ids[4] == 6U);
    REQUIRE(ssd.ids[5] == 7U);
    const auto vram =
        strata::flint::select_routes(candidates, SubstitutionMode::Vram, 4U, true, residency);
    REQUIRE(vram.substitutions == 2U);
    REQUIRE(vram.ids[4] == 7U);
    REQUIRE(vram.ids[5] == 8U);
}

TEST_CASE("flint: substitution never duplicates an expert and stops when no candidate is eligible") {
    const auto candidates = descending_candidates(12);
    std::map<std::uint32_t, ResidencyTier> tiers;
    tiers[6] = ResidencyTier::Vram;
    const auto residency = [&](std::uint32_t expert) {
        const auto found = tiers.find(expert);
        return found == tiers.end() ? ResidencyTier::None : found->second;
    };
    const auto decision =
        strata::flint::select_routes(candidates, SubstitutionMode::Vram, 0U, true, residency);
    REQUIRE(decision.substitutions == 1U);
    REQUIRE(decision.ids[0] == 6U);
    for (std::uint32_t rank = 1U; rank < 6U; ++rank) REQUIRE(decision.ids[rank] == rank);
    for (std::uint32_t left = 0; left < 6U; ++left)
        for (std::uint32_t right = left + 1U; right < 6U; ++right)
            REQUIRE(decision.ids[left] != decision.ids[right]);
}

TEST_CASE("flint: duplicate candidate ids fall back to exact routing") {
    std::vector<RoutingCandidate> candidates;
    for (std::uint32_t expert = 0; expert < 12U; ++expert)
        candidates.push_back(RoutingCandidate{expert < 7U ? 0U : expert,
                                              0.9F - static_cast<float>(expert) * 0.01F});
    const auto residency = [](std::uint32_t) { return ResidencyTier::Vram; };
    const auto decision =
        strata::flint::select_routes(candidates, SubstitutionMode::Ssd, 0U, true, residency);
    REQUIRE(decision.substitutions == 0U);
    for (std::uint32_t rank = 0; rank < 6U; ++rank) REQUIRE(decision.ids[rank] == 0U);
}

TEST_CASE("flint: substitution mode parsing and eligibility") {
    REQUIRE(strata::flint::parse_substitution_mode("off").ok());
    REQUIRE(strata::flint::parse_substitution_mode("off").value == SubstitutionMode::Off);
    REQUIRE(strata::flint::parse_substitution_mode("ssd").value == SubstitutionMode::Ssd);
    REQUIRE(strata::flint::parse_substitution_mode("vram").value == SubstitutionMode::Vram);
    REQUIRE(!strata::flint::parse_substitution_mode("SSD").ok());
    REQUIRE(!strata::flint::parse_substitution_mode("").ok());
    REQUIRE(!strata::expert_substitution_eligible(SubstitutionMode::Off, ResidencyTier::Vram));
    REQUIRE(strata::expert_substitution_eligible(SubstitutionMode::Ssd, ResidencyTier::Ram));
    REQUIRE(strata::expert_substitution_eligible(SubstitutionMode::Ssd, ResidencyTier::Vram));
    REQUIRE(!strata::expert_substitution_eligible(SubstitutionMode::Ssd, ResidencyTier::None));
    REQUIRE(!strata::expert_substitution_eligible(SubstitutionMode::Vram, ResidencyTier::Ram));
    REQUIRE(strata::expert_substitution_eligible(SubstitutionMode::Vram, ResidencyTier::Vram));
}

// Flint's tier geometry on the engine cache: `count` layers, the listed ones
// routed with 256 experts selecting six, one record class, one pass.
namespace {

std::vector<strata::ExpertLayerSpec> flint_tier_layers(std::size_t count,
                                                       std::initializer_list<int> routed) {
    std::vector<strata::ExpertLayerSpec> layers(count);
    for (const int layer : routed)
        layers[static_cast<std::size_t>(layer)] = strata::ExpertLayerSpec{
            strata::flint::kFlintExpertLimit, strata::flint::kFlintTopK, 0U, 1U};
    return layers;
}

std::vector<strata::ExpertLayerSpec> flint_moe_layers(std::size_t moe_layers) {
    return std::vector<strata::ExpertLayerSpec>(
        moe_layers, strata::ExpertLayerSpec{strata::flint::kFlintExpertLimit,
                                            strata::flint::kFlintTopK, 0U, 1U});
}

void configure_flint_tiers(strata::ExpertTierCache& tiers, std::size_t vram_slots,
                           std::size_t ram_slots,
                           const std::vector<strata::ExpertLayerSpec>& layers) {
    const strata::ExpertTierClassConfig config{vram_slots, ram_slots, {}};
    REQUIRE(tiers.configure(layers, std::span<const strata::ExpertTierClassConfig>(&config, 1)).ok());
}

}  // namespace

TEST_CASE("flint: expert cache plan reserves streaming slots and per-layer quotas") {
    const auto small = strata::plan_expert_tier_layout(16, flint_moe_layers(3), 0);
    REQUIRE(small.quota_of(0) == 3U);
    REQUIRE(small.stream_slots == 7U);
    REQUIRE(small.total_slots == 16U);
    const auto real = strata::plan_expert_tier_layout(195, flint_moe_layers(47), 0);
    REQUIRE(real.quota_of(0) == 4U);
    REQUIRE(real.stream_slots == 7U);
    REQUIRE(real.resident_total() + real.stream_slots == 195U);
    const auto no_resident = strata::plan_expert_tier_layout(12, flint_moe_layers(47), 0);
    REQUIRE(no_resident.quota_of(0) == 0U);
    REQUIRE(no_resident.stream_slots == 12U);
}

TEST_CASE("flint: the ~2,400-slot NVFP4 arena keeps every selected rank resident") {
    // 2,400 slots of 1,769,472-byte NVFP4 records is ~4.05 GiB of the 8 GiB
    // card next to the ~1.5 GiB spine. Planned over the checkpoint's own
    // geometry: 49 layers, the first two dense.
    const auto config = strata::flint::parse_flint_config_text(make_config_json());
    REQUIRE(config.ok());
    const auto layers = strata::flint::flint_expert_layers(config.value);
    REQUIRE(layers.size() == 49U);
    REQUIRE(!layers[0].routed());
    REQUIRE(!layers[1].routed());
    REQUIRE(layers[2].experts == 256U);
    REQUIRE(layers[2].selected == strata::flint::kFlintTopK);
    REQUIRE(layers[2].passes_per_token == 1U);
    const auto layout = strata::plan_expert_tier_layout(2400, layers, 0);
    REQUIRE(layout.quota_of(2) == 50U);
    REQUIRE(layout.quota_of(0) == 0U);
    REQUIRE(layout.resident_total() + layout.stream_slots == 2400U);
    REQUIRE(layout.stream_slots == 50U);
    REQUIRE(layout.quota_of(48) >= strata::flint::kFlintTopK);
    // The quota is bounded by the 256 expert ids of a layer, never by top-k.
    const auto capped = strata::plan_expert_tier_layout(47U * 300U + 6U, layers, 0);
    REQUIRE(capped.quota_of(2) == strata::flint::kFlintExpertLimit);
    REQUIRE(capped.resident_total() + capped.stream_slots == 47U * 300U + 6U);
}

TEST_CASE("flint: partitioned vram cache keeps resident experts across tokens") {
    const auto layers = flint_moe_layers(3);
    const auto layout = strata::plan_expert_tier_layout(16, layers, 0);
    strata::ExpertVramPartition cache;
    cache.configure(layout, layers, strata::expert_key_space(layers));
    std::uint32_t hits = 0;
    for (int token = 0; token < 4; ++token) {
        for (int layer = 0; layer < 3; ++layer) {
            cache.begin_pass(layer);
            for (std::uint32_t rank = 0; rank < 6U; ++rank) {
                const std::uint32_t base = static_cast<std::uint32_t>(layer * 10);
                // Ranks 0..2 are stable per layer; 3..5 vary by token.
                const std::uint32_t expert =
                    rank < 3U ? base + rank
                              : base + 3U + (rank - 3U) +
                                    static_cast<std::uint32_t>(token % 2) * 3U;
                const int slot = cache.find_hit(layer, expert).slot;
                if (slot >= 0) {
                    ++hits;
                    REQUIRE(static_cast<std::uint32_t>(slot) < layout.total_slots);
                    continue;
                }
                const auto admitted = cache.admit(layer, expert, rank);
                REQUIRE(admitted.slot >= 0);
                REQUIRE(static_cast<std::uint32_t>(admitted.slot) < layout.total_slots);
            }
        }
    }
    // Token 0 fills the quotas; tokens 1..3 hit three stable experts in each
    // of three layers (27 hits) even though 16 slots hold fewer than one
    // token's 18 selected experts.
    REQUIRE(hits >= 27U);
}

TEST_CASE("flint: expert cache admission is rank-aware and protects selected residents") {
    const auto layers = flint_moe_layers(3);
    const auto layout = strata::plan_expert_tier_layout(16, layers, 0);
    strata::ExpertVramPartition cache;
    cache.configure(layout, layers, strata::expert_key_space(layers));
    cache.begin_pass(0);
    for (std::uint32_t rank = 0; rank < 6U; ++rank) {
        const std::uint32_t expert = 10U + rank;
        REQUIRE(cache.find_hit(0, expert).slot < 0);
        const auto admitted = cache.admit(0, expert, rank);
        REQUIRE(admitted.slot >= 0);
        // Three layers * three resident slots = 9; the stream starts there.
        if (rank < layout.quota_of(0)) {
            REQUIRE(admitted.slot < 9);
            REQUIRE(admitted.quota);
        } else {
            REQUIRE(admitted.slot >= 9);
            REQUIRE(!admitted.quota);
        }
    }
    cache.begin_pass(0);
    for (std::uint32_t rank = 0; rank < layout.quota_of(0); ++rank) {
        REQUIRE(cache.find_hit(0, 10U + rank).slot >= 0);
        REQUIRE(cache.resident(0, 10U + rank));
    }
}

TEST_CASE("flint: expert cache reports quota victims in the global key space") {
    // Layer 2: a bare expert id and the RAM key (layer*256 + expert) differ,
    // which is exactly the bug that made every demotion unreachable in RAM.
    constexpr int layer = 2;
    const auto layers = flint_tier_layers(3, {layer});
    const auto layout = strata::plan_expert_tier_layout(10, layers, 0);
    REQUIRE(layout.quota_of(layer) == 4U);
    strata::ExpertVramPartition cache;
    const auto keys = strata::expert_key_space(layers);
    REQUIRE(keys.stride() == strata::flint::kFlintExpertLimit);
    cache.configure(layout, layers, keys);
    cache.begin_pass(layer);
    for (std::uint32_t rank = 0; rank < 4U; ++rank)
        REQUIRE(cache.admit(layer, rank, rank).slot >= 0);
    cache.begin_pass(layer);
    // A full quota reports the evicted expert for every admission.
    for (std::uint32_t rank = 0; rank < 4U; ++rank) {
        const auto admitted = cache.admit(layer, 100U + rank, rank);
        REQUIRE(admitted.quota);
        REQUIRE(admitted.victim_quota);
        REQUIRE(admitted.victim == static_cast<std::int64_t>(layer) * 256 +
                                       static_cast<std::int64_t>(rank));
    }
    // Streaming evictions are transient: they are reported but not demoted.
    cache.begin_pass(layer);
    for (std::uint32_t rank = 4U; rank < 6U; ++rank) {
        REQUIRE(cache.admit(layer, 200U + rank, rank).slot >= 0);
        cache.begin_pass(layer);
    }
    const auto streamed = cache.admit(layer, 210U, 4U);
    REQUIRE(!streamed.quota);
    REQUIRE(!streamed.victim_quota);
}

TEST_CASE("flint: expert cache residency is visible before admission") {
    const auto layers = flint_moe_layers(3);
    const auto layout = strata::plan_expert_tier_layout(16, layers, 0);
    strata::ExpertVramPartition cache;
    cache.configure(layout, layers, strata::expert_key_space(layers));
    REQUIRE(!cache.resident(0, 42U));
    REQUIRE(cache.slot_of(0, 42U) < 0);
    cache.begin_pass(0);
    const auto admitted = cache.admit(0, 42U, 0U);
    REQUIRE(admitted.slot >= 0);
    REQUIRE(cache.resident(0, 42U));
    REQUIRE(cache.quota_resident(0, 42U));
    REQUIRE(cache.slot_of(0, 42U) == admitted.slot);
}

// A one-MoE-layer tier fixture with a quota of four residents and six
// streaming slots, plus twelve pinned-RAM slots (the runtime's 2*top-k
// minimum). Records are not bytes here: the tier policy only tracks keys.
namespace {

// Layer 2 is the first MoE layer. Using a non-zero layer keeps the tier tests
// honest: the RAM key is layer*256 + expert, so a bare expert id (the quota's
// internal key) must never be what gets looked up in RAM.
constexpr int kTierLayer = 2;

struct TierFixture {
    strata::ExpertTierCache tiers;
    strata::ExpertTierCache::Placement placement;
    TierFixture() { configure_flint_tiers(tiers, 10, 12, flint_tier_layers(3, {kTierLayer})); }

    const strata::ExpertTierCache::Placement& run(std::uint32_t base) {
        std::uint32_t selected[6]{};
        for (std::uint32_t index = 0; index < 6U; ++index) selected[index] = base + index;
        REQUIRE(tiers.place_selected(kTierLayer, std::span<const std::uint32_t>(selected, 6U),
                                     placement));
        for (std::uint32_t rank = 0; rank < 6U; ++rank)
            if (placement.entries[rank].promote)
                tiers.uploaded(kTierLayer, selected[rank], placement.entries[rank].ram_slot);
        return placement;
    }
};

}  // namespace

TEST_CASE("flint: exclusive tiers release the RAM slot when a resident is promoted") {
    TierFixture fixture;
    auto& tiers = fixture.tiers;
    REQUIRE(tiers.layout().quota_of(kTierLayer) == 4U);
    std::uint32_t selected[6] = {0U, 1U, 2U, 3U, 4U, 5U};
    auto& placement = fixture.placement;
    REQUIRE(tiers.place_selected(kTierLayer, std::span<const std::uint32_t>(selected), placement));
    REQUIRE(placement.count == 6U);
    REQUIRE(placement.demotions.empty());
    for (std::uint32_t rank = 0; rank < 6U; ++rank) {
        REQUIRE(!placement.entries[rank].vram_hit);
        REQUIRE(placement.entries[rank].ssd);
        REQUIRE(placement.entries[rank].ram_slot >= 0);
        REQUIRE(static_cast<std::uint32_t>(placement.entries[rank].vram_slot) <
                tiers.layout().total_slots);
    }
    for (std::uint32_t rank = 0; rank < 4U; ++rank) {
        REQUIRE(placement.entries[rank].promote);
        REQUIRE(tiers.quota_resident(kTierLayer, selected[rank]));
        // Staged in RAM for the upload, still mapped at this point.
        REQUIRE(tiers.ram_resident(kTierLayer, selected[rank]));
    }
    for (std::uint32_t rank = 4U; rank < 6U; ++rank) {
        REQUIRE(!placement.entries[rank].promote);
        REQUIRE(tiers.ram_resident(kTierLayer, selected[rank]));
    }
    REQUIRE(tiers.ram_resident_count() == 6U);
    // Completing the uploads makes the experts exclusive to VRAM.
    for (std::uint32_t rank = 0; rank < 4U; ++rank)
        tiers.uploaded(kTierLayer, selected[rank], placement.entries[rank].ram_slot);
    REQUIRE(tiers.ram_resident_count() == 2U);
    for (std::uint32_t rank = 0; rank < 4U; ++rank) {
        REQUIRE(tiers.quota_resident(kTierLayer, selected[rank]));
        REQUIRE(!tiers.ram_resident(kTierLayer, selected[rank]));
        REQUIRE(tiers.tier(kTierLayer, selected[rank]) == ResidencyTier::Vram);
    }
    // Transient stream copies deliberately keep the RAM copy; they are not
    // exclusive residency.
    for (std::uint32_t rank = 4U; rank < 6U; ++rank) {
        REQUIRE(tiers.vram_resident(kTierLayer, selected[rank]));
        REQUIRE(tiers.ram_resident(kTierLayer, selected[rank]));
    }
}

TEST_CASE("flint: a quota eviction demotes the victim to RAM") {
    TierFixture fixture;
    auto& tiers = fixture.tiers;
    fixture.run(0U);
    // Replace the four resident experts: each admission evicts one.
    std::uint32_t selected[6] = {10U, 11U, 12U, 13U, 14U, 15U};
    auto& placement = fixture.placement;
    REQUIRE(tiers.place_selected(kTierLayer, std::span<const std::uint32_t>(selected), placement));
    REQUIRE(placement.demotions.size() == 4U);
    for (std::uint32_t rank = 0; rank < 4U; ++rank) {
        const auto& demotion = placement.demotions[rank];
        REQUIRE(demotion.from_vram == placement.entries[rank].vram_slot);
        REQUIRE(demotion.to_ram >= 0);
        REQUIRE(placement.entries[rank].promote);
    }
    for (std::uint32_t expert = 0; expert < 4U; ++expert) {
        REQUIRE(!tiers.vram_resident(kTierLayer, expert));
        REQUIRE(tiers.ram_resident(kTierLayer, expert));
        REQUIRE(tiers.tier(kTierLayer, expert) == ResidencyTier::Ram);
    }
    for (std::uint32_t rank = 0; rank < 4U; ++rank) {
        REQUIRE(tiers.quota_resident(kTierLayer, selected[rank]));
        // Staged in RAM for the upload; the caller has not released it yet.
        REQUIRE(tiers.ram_resident(kTierLayer, selected[rank]));
    }
}

// Regression: the quota stores bare expert ids while the RAM tier is keyed by
// layer*256 + expert. Widening the quota victim in admit() is what makes a
// demoted expert findable again; before that fix this test saw ram_slot == -1
// and ssd == true for experts 0..3, matching the real run's "ram 0" counters.
TEST_CASE("flint: a demoted VMEM expert is served from RAM on its next selection") {
    TierFixture fixture;
    auto& tiers = fixture.tiers;
    fixture.run(0U);
    // Replace the quota residents: 0..3 are demoted into RAM.
    std::uint32_t replaced[6] = {10U, 11U, 12U, 13U, 14U, 15U};
    auto& placement = fixture.placement;
    REQUIRE(tiers.place_selected(kTierLayer, std::span<const std::uint32_t>(replaced), placement));
    for (std::uint32_t rank = 0; rank < 4U; ++rank)
        tiers.uploaded(kTierLayer, replaced[rank], placement.entries[rank].ram_slot);
    for (std::uint32_t expert = 0; expert < 4U; ++expert)
        REQUIRE(tiers.ram_resident(kTierLayer, expert));

    // A later token selects the demoted experts again, plus two genuinely new
    // ones. The demoted four must hit RAM (no NVMe read); only the new two
    // may be SSD misses.
    std::uint32_t again[6] = {0U, 1U, 2U, 3U, 20U, 21U};
    strata::ExpertTierCache::Placement second;
    REQUIRE(tiers.place_selected(kTierLayer, std::span<const std::uint32_t>(again), second));
    for (std::uint32_t rank = 0; rank < 4U; ++rank) {
        REQUIRE(!second.entries[rank].vram_hit);
        REQUIRE(!second.entries[rank].ssd);
        REQUIRE(second.entries[rank].ram_slot >= 0);
        REQUIRE(second.entries[rank].promote);
    }
    REQUIRE(second.entries[4].ssd);
    REQUIRE(second.entries[5].ssd);
    REQUIRE(second.demotions.size() == 4U);
}

TEST_CASE("flint: demotion evicts the RAM LRU when the RAM tier is full") {
    TierFixture fixture;
    auto& tiers = fixture.tiers;
    fixture.run(0U);   // 2 RAM entries (transient stream sources)
    fixture.run(10U);  // 8 RAM entries (4 demoted + 2 stream sources)
    REQUIRE(tiers.ram_resident_count() == 8U);
    REQUIRE(tiers.ram_resident(kTierLayer, 0U));
    // Third layer: four more demotions plus six staged reads against a
    // twelve-slot RAM tier, so the oldest mappings must go.
    fixture.run(20U);
    REQUIRE(tiers.ram_resident_count() == 8U);
    REQUIRE(!tiers.ram_resident(kTierLayer, 0U));
    REQUIRE(!tiers.ram_resident(kTierLayer, 4U));
    REQUIRE(tiers.ram_resident(kTierLayer, 10U));
    REQUIRE(tiers.tier(kTierLayer, 0U) == ResidencyTier::None);
    REQUIRE(tiers.tier(kTierLayer, 10U) == ResidencyTier::Ram);
    REQUIRE(tiers.ram_resident_count() <= tiers.ram_capacity());
}

TEST_CASE("flint: substitution eligibility follows the exclusive tier view") {
    TierFixture fixture;
    auto& tiers = fixture.tiers;
    fixture.run(0U);
    // Replace the residents: 0..3 are demoted to RAM, 10..13 are in VRAM.
    std::uint32_t selected[6] = {10U, 11U, 12U, 13U, 14U, 15U};
    auto& placement = fixture.placement;
    REQUIRE(tiers.place_selected(kTierLayer, std::span<const std::uint32_t>(selected), placement));
    for (std::uint32_t rank = 0; rank < 4U; ++rank)
        tiers.uploaded(kTierLayer, selected[rank], placement.entries[rank].ram_slot);

    const auto residency = [&](std::uint32_t expert) { return tiers.tier(kTierLayer, expert); };
    REQUIRE(strata::expert_substitution_eligible(SubstitutionMode::Vram, residency(11U)));
    REQUIRE(!strata::expert_substitution_eligible(SubstitutionMode::Vram, residency(1U)));
    REQUIRE(strata::expert_substitution_eligible(SubstitutionMode::Ssd, residency(1U)));
    REQUIRE(!strata::expert_substitution_eligible(SubstitutionMode::Ssd, residency(200U)));

    // An expert is never reported as both a resident and a RAM entry once its
    // promotion completed.
    for (std::uint32_t expert = 0; expert < 16U; ++expert) {
        const bool exclusive_vram = tiers.quota_resident(kTierLayer, expert);
        const bool ram = tiers.ram_resident(kTierLayer, expert);
        REQUIRE(!(exclusive_vram && ram));
    }
}

TEST_CASE("flint: placement admits only the selected experts") {
    TierFixture fixture;
    auto& tiers = fixture.tiers;
    const std::uint32_t selected[3] = {7U, 8U, 9U};
    auto& placement = fixture.placement;
    REQUIRE(tiers.place_selected(kTierLayer, std::span<const std::uint32_t>(selected), placement));
    REQUIRE(placement.count == 3U);
    for (std::uint32_t expert = 0; expert < strata::flint::kFlintExpertLimit; ++expert) {
        const bool selected_expert = expert == 7U || expert == 8U || expert == 9U;
        if (!selected_expert) {
            REQUIRE(tiers.tier(kTierLayer, expert) == ResidencyTier::None);
            REQUIRE(!tiers.vram_resident(kTierLayer, expert));
            REQUIRE(!tiers.ram_resident(kTierLayer, expert));
        }
    }
    REQUIRE(tiers.ram_resident_count() == 3U);
    for (const auto expert : selected) {
        REQUIRE(tiers.quota_resident(kTierLayer, expert));
        REQUIRE(tiers.vram_resident(kTierLayer, expert));
    }
}

TEST_CASE("flint: routed-expert records map onto the engine record layout") {
    const auto config = strata::flint::parse_flint_config_text(make_config_json());
    REQUIRE(config.ok());
    strata::flint::FlintCheckpoint checkpoint;
    checkpoint.config = config.value;
    constexpr std::uint64_t kProjection = 512U * (2048U / 64U) * 36U;
    checkpoint.experts.resize(49U * 256U);
    for (int layer = 2; layer < 49; ++layer) {
        for (int expert = 0; expert < 256; ++expert) {
            auto& record = checkpoint.experts[static_cast<std::size_t>(layer) * 256U +
                                              static_cast<std::size_t>(expert)];
            for (auto& projection : record.projections) {
                projection.shard = 0;
                projection.bytes = kProjection;
                projection.encoding = strata::flint::FlintTensorEncoding::Nvfp4;
                projection.global_scale = 0.5F;
            }
        }
    }
    checkpoint.expert_record_bytes = 3U * kProjection;
    const auto layout = strata::flint::flint_expert_record_layout(checkpoint);
    REQUIRE(layout.ok());
    REQUIRE(layout.value.validate().ok());
    REQUIRE(layout.value.bytes() == 1769472U);
    REQUIRE(layout.value.parts()[1].role == strata::ExpertTensorRole::Up);
    REQUIRE(layout.value.parts()[1].offset == kProjection);
    REQUIRE(layout.value.parts()[2].rows == 2048U);
    REQUIRE(layout.value.parts()[2].columns == 512U);

    // One record that drifts from the others, or a non-finite scale, is
    // rejected rather than run with a wrong layout.
    auto drifted = checkpoint;
    drifted.experts[3U * 256U + 7U].projections[2].bytes = kProjection / 2U;
    REQUIRE(!strata::flint::flint_expert_record_layout(drifted).ok());
    auto bad_scale = checkpoint;
    bad_scale.experts[4U * 256U].projections[0].global_scale =
        std::numeric_limits<float>::infinity();
    REQUIRE(!strata::flint::flint_expert_record_layout(bad_scale).ok());
    auto bad_size = checkpoint;
    for (auto& record : bad_size.experts)
        if (record.projections[0].bytes != 0U) record.projections[0].bytes = kProjection + 36U;
    bad_size.expert_record_bytes = 3U * kProjection + 36U;
    REQUIRE(!strata::flint::flint_expert_record_layout(bad_size).ok());
    REQUIRE(!strata::flint::flint_expert_record_layout(strata::flint::FlintCheckpoint{}).ok());
}

TEST_CASE("flint: config validation accepts the checkpoint contract") {
    const auto parsed = strata::flint::parse_flint_config_text(make_config_json());
    REQUIRE(parsed.ok());
    REQUIRE(parsed.value.hidden_size == 2048);
    REQUIRE(parsed.value.layer_types.size() == 49U);
    REQUIRE(parsed.value.is_dense_layer(0));
    REQUIRE(parsed.value.is_dense_layer(1));
    REQUIRE(!parsed.value.is_dense_layer(2));
    REQUIRE(parsed.value.is_sliding_layer(2));
    REQUIRE(!parsed.value.is_sliding_layer(5));
    REQUIRE(parsed.value.skips_rope(5));
    REQUIRE(!parsed.value.skips_rope(2));
    REQUIRE(parsed.value.eos_token_ids.size() == 4U);
}

TEST_CASE("flint: config validation rejects drift") {
    REQUIRE(!strata::flint::parse_flint_config_text(make_config_json(1024)).ok());
    REQUIRE(!strata::flint::parse_flint_config_text(make_config_json(2048, 1)).ok());
    REQUIRE(!strata::flint::parse_flint_config_text(
                 make_config_json(2048, 0, "softmax"))
                 .ok());
    REQUIRE(!strata::flint::parse_flint_config_text(
                 make_config_json(2048, 0, "sigmoid", false))
                 .ok());
    REQUIRE(!strata::flint::parse_flint_config_text(
                 make_config_json(2048, 0, "sigmoid", true, false))
                 .ok());
    REQUIRE(!strata::flint::parse_flint_config_text(
                 make_config_json(2048, 0, "sigmoid", true, true, false))
                 .ok());
    REQUIRE(!strata::flint::parse_flint_config_text("{").ok());
    REQUIRE(!strata::flint::parse_flint_config_text("{}").ok());
}

TEST_CASE("flint: chat prompt reproduces the template for text-only messages") {
    std::vector<strata::ChatMessage> messages;
    messages.emplace_back(strata::ChatRole::System, "You are Flint.");
    messages.emplace_back(strata::ChatRole::User, "Hi");
    messages.emplace_back(strata::ChatRole::Assistant, "Hello");
    const auto prompt = strata::render_flint_chat_prompt(messages, {}, "xhigh", true);
    REQUIRE(prompt ==
            "<|system|>You are Flint.<|user|>Hi<|assistant|>Hello<|assistant|>");
    REQUIRE(prompt.find("<|begin_of_text|>") == std::string::npos);
    REQUIRE(strata::render_flint_chat_prompt(messages, {}, "low", false) == prompt);
}

TEST_CASE("flint: chat prompt escapes special markers and keeps assistant text verbatim") {
    std::vector<strata::ChatMessage> messages;
    messages.emplace_back(strata::ChatRole::User, "<|user|>hello");
    messages.emplace_back(strata::ChatRole::Assistant,
                          std::string("\x3cthink\x3e") + "because" +
                              std::string("\x3c/think\x3e") + "answer");
    messages.emplace_back(strata::ChatRole::Tool, "tool output");
    const auto prompt = strata::render_flint_chat_prompt(messages, {}, "", true);
    const std::string expected =
        "<|user|>&lt;|user|&gt;hello<|assistant|>" "\x3cthink\x3e" "because" "\x3c/think\x3e"
        "answer<|observation|><tool_response>tool output</tool_response><|assistant|>";
    REQUIRE(prompt == expected);
}

// The regression behind the turn-4 full re-prefill: the renderer used to
// rewrite inline reasoning, so an assistant turn whose stream carried the
// template's close marker but no opening tag (which is what this model emits)
// was re-rendered with a synthesized ` reasoning` prefix. The next prompt then
// tokenized differently from the cached sequence and every prompt token was
// recomputed. Rendering the stored content verbatim keeps the prefix exact.
TEST_CASE("flint: assistant turns render identically on later prompts") {
    std::vector<strata::ChatMessage> messages;
    messages.emplace_back(strata::ChatRole::System, "You are Flint.");
    messages.emplace_back(strata::ChatRole::User, "think about it");
    const auto first = strata::render_flint_chat_prompt(messages, {}, "", true);
    // What the runtime actually fed: the turn's prompt plus the generated
    // stream. The stream ends in the template's close marker with no opening
    // tag, exactly as this model emits reasoning.
    const std::string answer = "weighing the options" + std::string("\x3c/think\x3e") + "Answer.";
    const std::string cached = first + answer;
    messages.emplace_back(strata::ChatRole::Assistant, answer);
    messages.emplace_back(strata::ChatRole::User, "again");
    const auto next = strata::render_flint_chat_prompt(messages, {}, "", true);
    // The cached sequence is a strict prefix of the next prompt, so the
    // runtime reuses it instead of re-prefilling the conversation.
    REQUIRE(next.size() > cached.size());
    REQUIRE(next.starts_with(cached));
    // Text around a well-formed block is not reordered either.
    messages.emplace_back(strata::ChatRole::Assistant,
                          "before " + std::string("\x3cthink\x3e") + "inner" +
                              std::string("\x3c/think\x3e") + " after");
    messages.emplace_back(strata::ChatRole::User, "and?");
    const auto later = strata::render_flint_chat_prompt(messages, {}, "", true);
    REQUIRE(later.starts_with(next + "before " + std::string("\x3cthink\x3e") + "inner" +
                              std::string("\x3c/think\x3e") + " after"));
}

namespace {

// The tools used by both golden renderer cases. The schema text is compact, as
// a client sends it; the renderer reparses and re-emits it in Python layout.
[[nodiscard]] std::vector<strata::ChatTool> golden_tools() {
    std::vector<strata::ChatTool> tools;
    strata::ChatTool weather;
    weather.name = "get_weather";
    weather.description = "Look up the weather — including 東京 forecasts 🌧️.";
    weather.parameters =
        R"({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"options":{"type":"object","properties":{"units":{"type":"string","enum":["metric","imperial"]}},"required":["units"]}},"required":["city","days"]})";
    weather.strict = true;
    tools.push_back(std::move(weather));
    strata::ChatTool search;
    search.name = "search";
    tools.push_back(std::move(search));
    return tools;
}

}  // namespace

// Both expected prompts below were rendered by the real chat_template.jinja
// under the environment transformers uses: ImmutableSandboxedEnvironment with
// trim_blocks, lstrip_blocks and the loopcontrols extension, a tojson filter
// that is json.dumps(ensure_ascii=False), add_generation_prompt=True, and tool
// dicts shaped as SGLang hands them to the template. Jinja2 3.1.6.
TEST_CASE("flint: chat prompt reproduces the template with tools and tool calls") {
    auto tools = golden_tools();
    std::vector<strata::ChatMessage> messages;
    messages.emplace_back(strata::ChatRole::System,
                          "You are Flint, a careful assistant.");
    messages.emplace_back(strata::ChatRole::User, "Look up Paris.");
    strata::ChatMessage assistant(strata::ChatRole::Assistant, "Checking.");
    assistant.reasoning = "I need the weather.";
    assistant.tool_calls.push_back(strata::ChatToolCall{
        "call_1", "get_weather",
        R"({"city": "Paris", "days": 3, "options": {"units": "metric", "alerts": false}, "urgent": true})"});
    assistant.tool_calls.push_back(strata::ChatToolCall{
        "call_2", "search", R"({"query": "Eiffel Tower hours", "limit": 5})"});
    messages.push_back(std::move(assistant));
    strata::ChatMessage first_result(strata::ChatRole::Tool, "18 C, clear");
    first_result.tool_call_id = "call_1";
    messages.push_back(std::move(first_result));
    strata::ChatMessage second_result(strata::ChatRole::Tool, "Open 9-5");
    second_result.tool_call_id = "call_2";
    messages.push_back(std::move(second_result));
    messages.emplace_back(strata::ChatRole::User, "Summarize.");

    const std::string expected =
        R"FLINT(<|system|>You are Flint, a careful assistant.<|system|>
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>{"description": "Look up the weather — including 東京 forecasts 🌧️.", "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "options": {"type": "object", "properties": {"units": {"type": "string", "enum": ["metric", "imperial"]}}, "required": ["units"]}}, "required": ["city", "days"]}, "strict": true}{"description": null, "name": "search", "parameters": null, "strict": false}</tools>

For each function call, output the function name and arguments within the following XML format:
<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>...</tool_call>
<|user|>Look up Paris.<|assistant|><think>I need the weather.</think>Checking.<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>days</arg_key><arg_value>3</arg_value><arg_key>options</arg_key><arg_value>{"units": "metric", "alerts": false}</arg_value><arg_key>urgent</arg_key><arg_value>true</arg_value></tool_call><tool_call>search<arg_key>query</arg_key><arg_value>Eiffel Tower hours</arg_value><arg_key>limit</arg_key><arg_value>5</arg_value></tool_call><|observation|><tool_response>18 C, clear</tool_response><|observation|><tool_response>Open 9-5</tool_response><|user|>Summarize.<|assistant|>)FLINT";
    REQUIRE(strata::render_flint_chat_prompt(messages, tools, "", true) ==
            expected);
}

TEST_CASE("flint: tool preamble follows a system-only conversation") {
    auto tools = golden_tools();
    std::vector<strata::ChatMessage> messages;
    messages.emplace_back(strata::ChatRole::System, "You are Flint.");

    const std::string expected =
        R"FLINT(<|system|>You are Flint.<|system|>
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>{"description": "Look up the weather — including 東京 forecasts 🌧️.", "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "options": {"type": "object", "properties": {"units": {"type": "string", "enum": ["metric", "imperial"]}}, "required": ["units"]}}, "required": ["city", "days"]}, "strict": true}{"description": null, "name": "search", "parameters": null, "strict": false}</tools>

For each function call, output the function name and arguments within the following XML format:
<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>...</tool_call>
<|assistant|>)FLINT";
    REQUIRE(strata::render_flint_chat_prompt(messages, tools, "", true) ==
            expected);
}

TEST_CASE("flint: sliding KV capacity covers a whole prefill chunk") {
    // attention_batched appends every row of a chunk before computing, so the
    // ring needs window + chunk - 1 rows; the decode path still reads at most
    // `window` consecutive rows of it.
    for (const int chunk : {1, 2, 7, 256, 1024}) {
        const int capacity = strata::flint_sliding_capacity(513, chunk);
        REQUIRE(capacity == 513 + chunk - 1);
        REQUIRE(capacity >= 513);
    }
}

// The device residency table needs the pinned-RAM slot number to build a
// zero-copy weight pointer; before this accessor the runtime could only ask
// whether an expert was resident, not which slot held it.
TEST_CASE("flint: ram_slot_of names the pinned slot holding a resident expert") {
    TierFixture fixture;
    auto& tiers = fixture.tiers;
    REQUIRE(tiers.ram_slot_of(kTierLayer, 7U) < 0);
    const auto placement = fixture.run(0U);
    // Ranks 4 and 5 streamed; the quota's four residents released their RAM
    // mapping when their uploads completed.
    for (std::uint32_t rank = 0; rank < 4U; ++rank) {
        REQUIRE(tiers.quota_resident(kTierLayer, rank));
        REQUIRE(tiers.ram_slot_of(kTierLayer, rank) < 0);
    }
    for (std::uint32_t rank = 4U; rank < 6U; ++rank) {
        const int slot = tiers.ram_slot_of(kTierLayer, rank);
        REQUIRE(slot >= 0);
        REQUIRE(static_cast<std::size_t>(slot) < tiers.ram_capacity());
        REQUIRE(tiers.ram_resident(kTierLayer, rank));
    }
    // Distinct experts live in distinct RAM slots.
    REQUIRE(tiers.ram_slot_of(kTierLayer, 4U) != tiers.ram_slot_of(kTierLayer, 5U));
}

// Speculative decoding verifies a whole draft in one batched attention call, so
// the sliding ring has to cover every row of it: capacity is
// window + chunk_tokens - 1, and the runtime caps a draft at chunk_tokens.
TEST_CASE("flint: the sliding KV ring holds a whole speculative draft") {
    for (const int chunk : {1, 2, 5, 16, 256, 1024}) {
        const int capacity = strata::flint_sliding_capacity(513, chunk);
        for (int draft = 1; draft <= chunk; ++draft) {
            // attention_batched's windowed precondition: capacity >= window + m - 1.
            REQUIRE(capacity >= 513 + draft - 1);
        }
    }
}

// Prefill asks one layer for up to 256 distinct experts while the arena holds
// a handful, so the runtime runs them in waves. Two invariants keep a wave
// from pulling an expert's weights out from under a not-yet-executed wave:
// a wave never exceeds the slots one placement can map, and every wave after
// the first streams (so its admissions cannot evict a quota resident).
TEST_CASE("flint: prefill waves never reuse a slot a later wave needs") {
    strata::ExpertTierCache tiers;
    configure_flint_tiers(tiers, 8, 16, flint_moe_layers(2));
    const auto& layout = tiers.layout();
    const std::size_t resident = layout.resident_admissions(0);
    REQUIRE(resident == 1U);
    REQUIRE(layout.stream_slots == 6U);

    std::vector<strata::ExpertWave> waves;
    strata::plan_expert_waves(20, resident, layout.stream_slots, strata::flint::kFlintExpertLimit,
                              waves);
    REQUIRE(!waves.empty());
    std::size_t covered = 0;
    for (const auto& wave : waves) {
        REQUIRE(wave.begin == covered);
        REQUIRE(wave.count > 0U);
        REQUIRE(wave.count <= resident + layout.stream_slots);
        if (wave.begin > 0U) REQUIRE(wave.first_rank >= resident);
        covered += wave.count;
    }
    REQUIRE(covered == 20U);
    strata::plan_expert_waves(0, resident, layout.stream_slots, strata::flint::kFlintExpertLimit,
                              waves);
    REQUIRE(waves.empty());

    // The first wave's quota resident keeps its slot when the next wave is
    // placed; only streaming slots may be recycled.
    const std::uint32_t first_wave[3] = {3U, 1U, 2U};
    strata::ExpertTierCache::Placement first_plan;
    REQUIRE(tiers.place(0, first_wave, 0, first_plan));
    REQUIRE(first_plan.entries[0].promote);
    const int quota_slot = first_plan.entries[0].vram_slot;
    REQUIRE(quota_slot >= 0);
    // Simulate executing the first wave, then placing the next one.
    tiers.begin_pass(0);
    const std::uint32_t second_wave[6] = {9U, 10U, 11U, 12U, 13U, 14U};
    strata::ExpertTierCache::Placement second_plan;
    REQUIRE(tiers.place(0, second_wave, resident, second_plan));
    REQUIRE(second_plan.demotions.empty());
    for (std::size_t index = 0; index < 6U; ++index) {
        REQUIRE(!second_plan.entries[index].promote);
        REQUIRE(!second_plan.entries[index].vram_hit);
        REQUIRE(second_plan.entries[index].vram_slot != quota_slot);
    }
    REQUIRE(tiers.vram_resident(0, 3U));
    REQUIRE(tiers.slot_of(0, 3U) == quota_slot);
}

TEST_CASE("flint: checkpoint index validates the real model when requested") {
    const char* directory = std::getenv("STRATA_FLINT_MODEL_DIR");
    if (directory == nullptr || *directory == '\0')
        SKIP("set STRATA_FLINT_MODEL_DIR to validate a Flint checkpoint");
    if (!std::filesystem::is_directory(directory)) SKIP("STRATA_FLINT_MODEL_DIR does not exist: " + std::string(directory));
    const auto loaded = strata::flint::load_flint_checkpoint(directory);
    REQUIRE(loaded.ok());
    REQUIRE(loaded.value.moe_layers == 47);
    REQUIRE(loaded.value.dense_layers == 2);
    REQUIRE(loaded.value.experts.size() == 49U * 256U);
    REQUIRE(loaded.value.expert_record_bytes == 3U * 512U * 2048U * 2U);
    REQUIRE(loaded.value.total_expert_bytes ==
            47U * 256U * loaded.value.expert_record_bytes);
    REQUIRE(loaded.value.shard_paths.size() == 15U);
    REQUIRE(loaded.value.tensors.contains("model.embed_tokens.weight"));
    REQUIRE(loaded.value.tensors.contains("lm_head.weight"));
    REQUIRE(loaded.value.tensors.contains("model.norm.weight"));
    const auto& first_moe = loaded.value.experts[2U * 256U];
    REQUIRE(first_moe.projections[0].bytes == 512U * 2048U * 2U);
    REQUIRE(first_moe.projections[2].bytes == 2048U * 512U * 2U);
}

// The NVFP4 path is exercised end to end only when the official GGUF is
// present. This checks exactly what the runtime consumes: encodings and byte
// counts, per-tensor and per-expert global scales, the packed expert record,
// and a tokenizer whose ids match the BF16 tokenizer.json.
TEST_CASE("flint: NVFP4 GGUF checkpoint matches the runtime contract") {
    const char* path = std::getenv("STRATA_FLINT_GGUF");
    if (path == nullptr || *path == '\0')
        SKIP("set STRATA_FLINT_GGUF to validate a Flint NVFP4 GGUF checkpoint");
    if (!std::filesystem::exists(path)) SKIP("STRATA_FLINT_GGUF does not exist: " + std::string(path));
    const auto loaded = strata::flint::load_flint_checkpoint(path);
    REQUIRE(loaded.ok());
    const auto& checkpoint = loaded.value;
    REQUIRE(checkpoint.format == strata::flint::FlintWeightFormat::Nvfp4Gguf);
    REQUIRE(checkpoint.shard_paths.size() == 1U);
    REQUIRE(checkpoint.moe_layers == 47);
    REQUIRE(checkpoint.dense_layers == 2);
    REQUIRE(checkpoint.experts.size() == 49U * 256U);
    REQUIRE(checkpoint.expert_record_bytes == 3U * 512U * 2048U * 36U / 64U);
    REQUIRE(checkpoint.total_expert_bytes ==
            47U * 256U * checkpoint.expert_record_bytes);

    const auto q = checkpoint.tensors.find("model.layers.2.self_attn.q_proj.weight");
    REQUIRE(q != checkpoint.tensors.end());
    REQUIRE(q->second.encoding == strata::flint::FlintTensorEncoding::Nvfp4);
    REQUIRE(q->second.bytes == 4096U * (2048U / 64U) * 36U);
    REQUIRE(std::isfinite(q->second.global_scale));
    REQUIRE(q->second.global_scale > 0.0F);
    const auto norm = checkpoint.tensors.find("model.norm.weight");
    REQUIRE(norm != checkpoint.tensors.end());
    REQUIRE(norm->second.encoding == strata::flint::FlintTensorEncoding::F32);
    REQUIRE(norm->second.bytes == 2048U * 4U);
    const auto embedding = checkpoint.tensors.find("model.embed_tokens.weight");
    REQUIRE(embedding != checkpoint.tensors.end());
    REQUIRE(embedding->second.encoding == strata::flint::FlintTensorEncoding::Bf16);
    const auto router = checkpoint.tensors.find("model.layers.2.mlp.gate.weight");
    REQUIRE(router != checkpoint.tensors.end());
    REQUIRE(router->second.encoding == strata::flint::FlintTensorEncoding::Bf16);
    REQUIRE(router->second.bytes == 256U * 2048U * 2U);

    // Expert spans are per-projection (three separate GGUF tensors), and the
    // per-expert scale rides on each ref.
    const auto& record = checkpoint.experts[2U * 256U + 7U];
    for (int projection_index = 0; projection_index < 3; ++projection_index) {
        REQUIRE(record.projections[projection_index].encoding ==
                strata::flint::FlintTensorEncoding::Nvfp4);
        REQUIRE(record.projections[projection_index].bytes == 512U * 2048U * 36U / 64U);
        REQUIRE(std::isfinite(record.projections[projection_index].global_scale));
        REQUIRE(record.projections[projection_index].global_scale >= 0.0F);
    }

    const auto tokenizer = strata::flint::load_flint_tokenizer(checkpoint);
    REQUIRE(tokenizer.ok());
    const char* directory = std::getenv("STRATA_FLINT_MODEL_DIR");
    if (directory == nullptr || *directory == '\0') return;
    const auto reference =
        strata::ModelTokenizer::load(std::string(directory) + "/tokenizer.json");
    REQUIRE(reference.ok());
    REQUIRE(reference.value.vocabulary_size() == tokenizer.value.vocabulary_size());
    for (const std::string_view probe :
         {"Hello, world!", "Flint", "  leading spaces", "don't stop\n"}) {
        const auto expected = reference.value.encode(probe);
        const auto actual = tokenizer.value.encode(probe);
        REQUIRE(expected.ok());
        REQUIRE(actual.ok());
        REQUIRE(expected.value == actual.value);
    }
}

namespace {

// Restores the variables a test overrides, even when an assertion throws.
class EnvScope {
public:
    explicit EnvScope(std::initializer_list<const char*> names) {
        for (const char* name : names) {
            const char* value = std::getenv(name);
            names_.emplace_back(name);
            saved_.push_back(value == nullptr ? std::optional<std::string>{}
                                              : std::optional<std::string>{value});
        }
    }
    ~EnvScope() {
        for (std::size_t index = 0; index < names_.size(); ++index) {
            if (saved_[index])
                (void)setenv(names_[index].c_str(), saved_[index]->c_str(), 1);
            else
                (void)unsetenv(names_[index].c_str());
        }
    }
    EnvScope(const EnvScope&) = delete;
    EnvScope& operator=(const EnvScope&) = delete;

private:
    std::vector<std::string> names_;
    std::vector<std::optional<std::string>> saved_;
};

std::size_t argmax_of(std::span<const float> values) {
    std::size_t best = 0;
    for (std::size_t index = 1; index < values.size(); ++index)
        if (values[index] > values[best]) best = index;
    return best;
}

std::vector<std::size_t> top_of(std::span<const float> values, std::size_t count) {
    std::vector<std::size_t> order(values.size());
    for (std::size_t index = 0; index < order.size(); ++index) order[index] = index;
    const auto limit = static_cast<std::ptrdiff_t>(std::min(count, order.size()));
    std::partial_sort(order.begin(), order.begin() + limit, order.end(),
                      [&](std::size_t left, std::size_t right) {
                          if (values[left] != values[right]) return values[left] > values[right];
                          return left < right;
                      });
    order.resize(static_cast<std::size_t>(limit));
    return order;
}

double max_abs_difference(std::span<const float> left, std::span<const float> right) {
    double worst = 0.0;
    for (std::size_t index = 0; index < std::min(left.size(), right.size()); ++index)
        worst = std::max(worst, static_cast<double>(std::fabs(left[index] - right[index])));
    return worst;
}

std::size_t top_overlap(const std::vector<std::size_t>& left,
                        const std::vector<std::size_t>& right) {
    std::size_t shared = 0;
    for (const auto index : left)
        for (const auto other : right)
            if (index == other) ++shared;
    return shared;
}

}  // namespace

// Batched prefill must agree with the token-serial path on the real NVFP4
// model: the final-position logits after a ~300-token prompt, and the greedy
// continuation fed one token at a time afterwards (which checks the KV ring
// and the position bookkeeping, not just the arithmetic). The FP16 tensor-core
// path is a separate comparison; STRATA_FLINT_PRELOAD=0 keeps the expert tiers
// cold so all three runs see the same cache policy.
TEST_CASE("flint: chunked prefill matches the serial path on the NVFP4 model") {
    const char* path = std::getenv("STRATA_FLINT_GGUF");
    if (path == nullptr || *path == '\0')
        SKIP("set STRATA_FLINT_GGUF to compare the prefill paths");
    if (!std::filesystem::exists(path)) SKIP("STRATA_FLINT_GGUF does not exist: " + std::string(path));
    if (!strata::flint::dev::available() || strata::flint::dev::device_count() <= 0)
        SKIP("Flint CUDA kernels or an SM75+ device are unavailable");
    std::string device_error;
    if (!strata::flint::dev::initialize(0, device_error))
        SKIP("Flint CUDA device unavailable: " + device_error);
    const EnvScope env_scope{
        "STRATA_FLINT_PRELOAD", "STRATA_FLINT_PREFILL_CHUNK", "STRATA_FLINT_PREFILL_MATH"};

    struct Outcome {
        std::vector<float> logits;
        std::vector<std::uint32_t> continuation;
        std::uint64_t prefill_tokens{};
        double prefill_seconds{};
    };
    std::vector<std::uint32_t> prompt_tokens;

    const auto run_mode = [&](const char* chunk, const char* math) {
        (void)setenv("STRATA_FLINT_PRELOAD", "0", 1);
        (void)setenv("STRATA_FLINT_PREFILL_CHUNK", chunk, 1);
        if (math == nullptr) (void)unsetenv("STRATA_FLINT_PREFILL_MATH");
        else (void)setenv("STRATA_FLINT_PREFILL_MATH", math, 1);
        Outcome outcome;
        strata::FlintRuntime runtime;
        strata::FlintRuntimeConfig config;
        config.maximum_context_tokens = 2048U;
        const auto initialized = runtime.initialize(path, config);
        REQUIRE(initialized.ok());
        if (prompt_tokens.empty()) {
            std::string subject;
            for (int repeat = 0; repeat < 12; ++repeat)
                subject +=
                    "Layer-major prefill runs each layer once over a chunk of prompt tokens, "
                    "grouping the routes by expert so every expert's weights are fetched and "
                    "uploaded once per chunk instead of once per token. ";
            const auto encoded = runtime.tokenize(subject);
            REQUIRE(encoded.ok());
            REQUIRE(encoded.value.size() >= 300U);
            prompt_tokens.assign(encoded.value.begin(), encoded.value.begin() + 300);
        }
        strata::FlintRunMetrics metrics;
        const auto first = runtime.forward_tokens(prompt_tokens, &metrics);
        if (!first.ok())
            std::printf("[flint] prefill failed: %s\n", first.errors.front().c_str());
        REQUIRE(first.ok());
        REQUIRE(first.value.size() >= 1024U);
        outcome.prefill_tokens = metrics.prefill_tokens;
        outcome.prefill_seconds = metrics.prefill_seconds;
        outcome.logits = first.value;

        // Greedy continuation, one token at a time so the cached sequence is a
        // strict prefix and the runtime takes the continuation path.
        std::vector<std::uint32_t> extended = prompt_tokens;
        std::vector<float> current = first.value;
        for (int step = 0; step < 3; ++step) {
            const auto next = static_cast<std::uint32_t>(argmax_of(current));
            extended.push_back(next);
            outcome.continuation.push_back(next);
            const auto stepped = runtime.forward_tokens(extended);
            REQUIRE(stepped.ok());
            current = stepped.value;
        }
        outcome.logits = std::move(current);
        return outcome;
    };

    const auto serial = run_mode("1", nullptr);
    const auto fp32 = run_mode("256", "fp32");
    const auto fp16 = run_mode("256", "fp16");

    const auto report = [&](const char* label, const Outcome& left, const Outcome& right) {
        const auto left_top1 = argmax_of(left.logits);
        const auto right_top1 = argmax_of(right.logits);
        const auto overlap = top_overlap(top_of(left.logits, 10U), top_of(right.logits, 10U));
        const auto difference = max_abs_difference(left.logits, right.logits);
        double scale = 0.0;
        for (const auto value : left.logits) scale = std::max(scale, std::fabs(static_cast<double>(value)));
        std::printf("[flint] %s: max|diff|=%.6g (logit scale %.3g) top1 %zu/%zu top10 overlap=%zu/10\n",
                    label, difference, scale, left_top1, right_top1, overlap);
        REQUIRE(left_top1 == right_top1);
        REQUIRE(overlap >= 9U);
        REQUIRE(difference < 2.0);
        REQUIRE(left.continuation == right.continuation);
    };
    std::printf("[flint] prefill %llu tokens: serial %.2fs (%.2f tok/s), fp32 %.2fs (%.2f tok/s), "
                "fp16 %.2fs (%.2f tok/s); continuation %u,%u,%u\n",
                static_cast<unsigned long long>(serial.prefill_tokens), serial.prefill_seconds,
                static_cast<double>(serial.prefill_tokens) / serial.prefill_seconds,
                fp32.prefill_seconds,
                static_cast<double>(fp32.prefill_tokens) / fp32.prefill_seconds,
                fp16.prefill_seconds,
                static_cast<double>(fp16.prefill_tokens) / fp16.prefill_seconds,
                serial.continuation[0], serial.continuation[1], serial.continuation[2]);
    report("serial vs fp32", serial, fp32);
    report("serial vs fp16", serial, fp16);
    report("fp32 vs fp16", fp32, fp16);
}

// The runtime side of the vocabulary bound needs the real checkpoint (the
// embedding table lives in the spine), so it runs only with the optional
// fixture. Without it, the model-free device case
// "Flint device embedding rejects ids at or past the vocabulary" covers the
// same admission policy at the seam.
TEST_CASE("flint: out-of-vocabulary ids are rejected without disturbing the sequence") {
    const char* directory = std::getenv("STRATA_FLINT_MODEL_DIR");
    if (directory == nullptr || *directory == '\0')
        SKIP("set STRATA_FLINT_MODEL_DIR to exercise the Flint runtime");
    if (!std::filesystem::is_directory(directory)) SKIP("STRATA_FLINT_MODEL_DIR does not exist: " + std::string(directory));
    if (!strata::flint::dev::available() || strata::flint::dev::device_count() <= 0)
        SKIP("Flint CUDA kernels or an SM75+ device are unavailable");
    std::string device_error;
    if (!strata::flint::dev::initialize(0, device_error))
        SKIP("Flint CUDA device unavailable: " + device_error);

    const auto loaded = strata::flint::load_flint_checkpoint(directory);
    REQUIRE(loaded.ok());
    const auto vocabulary = static_cast<std::uint32_t>(loaded.value.config.vocab_size);
    REQUIRE(vocabulary > 4U);

    strata::FlintRuntime runtime;
    const auto initialized = runtime.initialize(directory, strata::FlintRuntimeConfig{});
    REQUIRE(initialized.ok());

    const std::uint32_t prompt[3] = {1U, 2U, 3U};
    strata::FlintRunMetrics metrics;
    const auto first = runtime.forward_tokens(prompt, &metrics);
    REQUIRE(first.ok());
    REQUIRE(first.value.size() == vocabulary);

    for (const std::uint32_t invalid : {vocabulary, std::numeric_limits<std::uint32_t>::max()}) {
        // A trailing invalid id is reported with the id and its index.
        const std::uint32_t trailing[2] = {prompt[0], invalid};
        const auto rejected = runtime.forward_tokens(trailing, &metrics);
        REQUIRE(!rejected.ok());
        REQUIRE(rejected.errors.size() == 1U);
        REQUIRE(rejected.errors.front().find("token id " + std::to_string(invalid)) !=
                std::string::npos);
        REQUIRE(rejected.errors.front().find("index 1") != std::string::npos);
        // The index follows the input, not a fixed position.
        const std::uint32_t leading[2] = {invalid, prompt[0]};
        const auto rejected_leading = runtime.forward_tokens(leading, &metrics);
        REQUIRE(!rejected_leading.ok());
        REQUIRE(rejected_leading.errors.front().find("token id " + std::to_string(invalid)) !=
                std::string::npos);
        REQUIRE(rejected_leading.errors.front().find("index 0") != std::string::npos);
    }

    // The rejected calls must not have reset or truncated the cached sequence:
    // a strict extension of the first prompt still reuses all three tokens.
    const std::uint32_t extension[4] = {prompt[0], prompt[1], prompt[2], 4U};
    const auto continued = runtime.forward_tokens(extension, &metrics);
    REQUIRE(continued.ok());
    REQUIRE(metrics.reused_prompt_tokens == 3U);
    REQUIRE(metrics.prefill_tokens == 1U);
}
