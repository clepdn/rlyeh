#include "test.hpp"

#include "strata/models/inkling2/inkling2_kv4.hpp"
#include "strata/models/inkling2/inkling2_sparse.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

using namespace strata::inkling2;

constexpr int kDim = kAttentionHeadSize;
constexpr int kHeads = kAttentionHeads;
constexpr int kKvHeads = kAttentionKvHeads;
constexpr int kTable = kAttentionExtent + 1;

// Deterministic pseudo-random numbers, so a failure reproduces.
struct Random {
    std::uint64_t state;
    explicit Random(std::uint64_t seed) : state(seed) {}

    std::uint32_t bits() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(state >> 33);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(bits() % 100003U) / 100003.0F;
    }
    // Six uniforms, roughly standard normal.
    float normal() {
        float sum = 0.0F;
        for (int i = 0; i < 6; ++i) sum += uniform(0.0F, 1.0F);
        return (sum - 3.0F) * 1.41421356F;
    }
};

// The ring a caller hands the oracle is already FP16-rounded; the oracle does
// not round again, so the tests pass values the checkpoint would store.
float round_to_kv(float value) { return value; }

std::array<float, kDim> rotated(const std::array<float, kDim>& vector) {
    std::array<float, kDim> copy = vector;
    kv4_rotate(copy.data());
    return copy;
}

}  // namespace

TEST_CASE("Inkling 2 sparse: a sketch decodes to the levels it was cut from") {
    // Every coordinate sits on a level, so the encoding is exact and the score
    // is the plain dot product with the rotated query.
    std::array<float, kDim> levels{};
    constexpr std::array<int, 4> pattern{3, -1, 1, -3};
    for (int d = 0; d < kDim; ++d) levels[static_cast<std::size_t>(d)] = static_cast<float>(pattern[static_cast<std::size_t>(d & 3)]);
    std::array<float, kDim> mean = levels;
    kv4_rotate(mean.data());  // the transform is its own inverse
    SparseSubSketch sketch;
    sparse_sketch_encode(mean.data(), sketch);
    // The transform is orthonormal, so the rotated mean is the level pattern up
    // to float rounding: the scale is one to within a few ULP.
    REQUIRE_NEAR(sketch.scale, 1.0F, 1e-6);
    for (int d = 0; d < kDim; ++d) {
        REQUIRE_NEAR(sparse_sketch_value(sketch, d), levels[static_cast<std::size_t>(d)], 1e-5);
    }

    std::array<float, kDim> query{};
    for (int d = 0; d < kDim; ++d) query[static_cast<std::size_t>(d)] = static_cast<float>((d % 7) - 3);
    const auto rotated_query = rotated(query);
    double exact = 0.0;
    for (int d = 0; d < kDim; ++d) {
        exact += static_cast<double>(rotated_query[static_cast<std::size_t>(d)]) * levels[static_cast<std::size_t>(d)];
    }
    REQUIRE(std::fabs(static_cast<double>(sparse_sketch_score(rotated_query.data(), sketch)) - exact) <=
            1e-5 * std::max(1.0, std::fabs(exact)));
}

TEST_CASE("Inkling 2 sparse: an all-zero sub-block decodes to exactly zero") {
    std::array<float, kDim> zero{};
    SparseSubSketch sketch;
    sparse_sketch_encode(zero.data(), sketch);
    REQUIRE(sketch.scale == 0.0F);
    for (int d = 0; d < kDim; ++d) {
        // Digit 1 is the stored field everywhere.
        REQUIRE(((sketch.code[d >> 4] >> (2 * (d & 15))) & 0x3U) == 1U);
        REQUIRE(sparse_sketch_value(sketch, d) == 0.0F);
    }
    std::array<float, kDim> query{};
    for (auto& value : query) value = 1.0F;
    REQUIRE(sparse_sketch_score(query.data(), sketch) == 0.0F);
}

TEST_CASE("Inkling 2 sparse: a sketch stays within one scale of the rotated mean") {
    Random random(0x9ae7b1c0d2f34a51ULL);
    double worst_ratio = 0.0;
    for (int trial = 0; trial < 48; ++trial) {
        std::array<float, kDim> mean{};
        for (auto& value : mean) value = 0.6F * random.normal();
        SparseSubSketch sketch;
        sparse_sketch_encode(mean.data(), sketch);
        const auto exact = rotated(mean);
        REQUIRE(sketch.scale > 0.0F);
        for (int d = 0; d < kDim; ++d) {
            const double error = std::fabs(static_cast<double>(sparse_sketch_value(sketch, d)) -
                                           static_cast<double>(exact[static_cast<std::size_t>(d)]));
            REQUIRE(error <= static_cast<double>(sketch.scale) * 1.000001);
            worst_ratio = std::max(worst_ratio, error / static_cast<double>(sketch.scale));
        }
    }
    std::printf("  worst coordinate error as a fraction of the scale: %.4f\n", worst_ratio);
}

TEST_CASE("Inkling 2 sparse: the always-on pages and the selected count follow the rule") {
    struct Case {
        int position;
        int count;
        std::vector<int> forced;
    };
    const std::vector<Case> cases{
        {0, 1, {0}},
        {1, 1, {0}},
        {63, 1, {0}},
        {64, 2, {0, 1}},
        {127, 2, {0, 1}},
        {128, 3, {0, 1, 2}},
        {129, 3, {0, 1, 2}},
        {191, 3, {0, 1, 2}},
        {192, 4, {0, 2, 3}},
        {127 * 64 + 5, 125, {0, 126, 127}},
        // A position that is not a multiple of the page size: own = 4687.
        {300000, 125, {0, 4686, 4687}},
        {300032, 125, {0, 4687, 4688}},
    };
    for (const auto& item : cases) {
        REQUIRE(sparse_selected_count(item.position) == item.count);
        for (int page = 0; page < 6000; ++page) {
            const bool expected = std::find(item.forced.begin(), item.forced.end(), page) != item.forced.end();
            REQUIRE(sparse_forced_page(page, item.position) == expected);
        }
    }
    REQUIRE(sparse_forced_page(2, 191));   // the query's own page at position 191
    REQUIRE(!sparse_forced_page(3, 191));  // which does not exist yet
    REQUIRE(sparse_forced_page(3, 192));
}

TEST_CASE("Inkling 2 sparse: selection is the stable top of the complete pages") {
    Random random(0x1f39a7c5d20b8643ULL);
    const std::vector<int> positions{0, 1, 63, 64, 65, 128, 200, 640, 1000, 4096, 9000, 12000};
    for (const int position : positions) {
        const int complete = position / kSparsePageTokens;
        std::vector<float> scores(static_cast<std::size_t>(complete));
        for (auto& score : scores) {
            // Many exact ties, so the page-order tie break is exercised.
            score = random.bits() % 4 == 0 ? 1.0F : random.uniform(-20.0F, 20.0F);
        }
        const auto selection = sparse_select(position, scores);
        REQUIRE(selection.pages == sparse_selected_count(position));
        for (int i = 0; i < selection.pages; ++i) {
            REQUIRE(selection.list[i] >= 0);
            REQUIRE(selection.list[i] <= position / kSparsePageTokens);
            if (i > 0) REQUIRE(selection.list[i] > selection.list[i - 1]);
        }
        // Brute force: every forced page, then the best of the rest.
        std::vector<int> expected;
        for (int page = 0; page <= complete; ++page) {
            if (sparse_forced_page(page, position)) expected.push_back(page);
        }
        std::vector<int> rest;
        for (int page = 0; page < complete; ++page) {
            if (!sparse_forced_page(page, position)) rest.push_back(page);
        }
        std::stable_sort(rest.begin(), rest.end(),
                         [&](int a, int b) { return scores[static_cast<std::size_t>(a)] > scores[static_cast<std::size_t>(b)]; });
        for (const int page : rest) {
            if (static_cast<int>(expected.size()) == selection.pages) break;
            expected.push_back(page);
        }
        std::sort(expected.begin(), expected.end());
        REQUIRE(expected.size() == static_cast<std::size_t>(selection.pages));
        for (std::size_t i = 0; i < expected.size(); ++i) REQUIRE(expected[i] == selection.list[i]);
    }
    bool refused = false;
    try {
        (void)sparse_select(640, std::span<const float>());
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    REQUIRE(refused);
}

TEST_CASE("Inkling 2 sparse: attention over every page is dense attention") {
    // A small ring, a synthetic query, and a page list that covers the visible
    // keys: the paged path must reduce to the dense one.
    constexpr int slots = 192;
    Random random(0x51cd892ab7e04f17ULL);
    std::vector<float> keys(static_cast<std::size_t>(slots) * kKvHeads * kDim);
    std::vector<float> values(keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i) {
        keys[i] = round_to_kv(random.normal());
        values[i] = round_to_kv(random.normal());
    }
    std::vector<float> query(static_cast<std::size_t>(kHeads) * kDim);
    for (auto& value : query) value = random.normal();
    std::vector<float> bias(static_cast<std::size_t>(kHeads) * kTable);
    for (auto& value : bias) value = 0.1F * random.normal();
    const int position = 191;
    const SparseAttentionInputs inputs{query.data(), bias.data(), keys.data(), values.data(), slots, position};

    std::vector<float> dense(static_cast<std::size_t>(kHeads) * kDim);
    std::vector<float> paged(dense.size());
    sparse_attention_mix(inputs, {}, dense.data());
    std::vector<int> pages;
    for (int page = 0; page * kSparsePageTokens <= position; ++page) pages.push_back(page);
    sparse_attention_mix(inputs, pages, paged.data());
    double worst = 0.0;
    for (std::size_t i = 0; i < dense.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(dense[i] - paged[i])));
    REQUIRE(worst <= 1e-6);
}

TEST_CASE("Inkling 2 sparse: dropping a dominant page changes the mix, keeping it does not") {
    constexpr int slots = 192;
    Random random(0x7b1e4c90a3d5826fULL);
    std::vector<float> keys(static_cast<std::size_t>(slots) * kKvHeads * kDim, 0.0F);
    std::vector<float> values(keys.size(), 0.0F);
    std::vector<float> query(static_cast<std::size_t>(kHeads) * kDim, 0.0F);
    for (auto& value : query) value = random.normal();
    std::vector<float> bias(static_cast<std::size_t>(kHeads) * kTable, 0.0F);
    // Every page but one is noise; page 2 holds a key that matches the query.
    for (std::size_t i = 0; i < keys.size(); ++i) {
        keys[i] = round_to_kv(0.02F * random.normal());
        values[i] = round_to_kv(random.normal());
    }
    const int hot_page = 2;
    const int hot_key = hot_page * kSparsePageTokens + 7;
    for (int head = 0; head < kHeads; ++head) {
        const float* q = query.data() + static_cast<std::size_t>(head) * kDim;
        float* k = keys.data() + (static_cast<std::size_t>(hot_key % slots) * kKvHeads + head / (kHeads / kKvHeads)) * kDim;
        for (int d = 0; d < kDim; ++d) k[d] = round_to_kv(6.0F * q[d]);
    }
    const int position = 191;
    const SparseAttentionInputs inputs{query.data(), bias.data(), keys.data(), values.data(), slots, position};
    std::vector<float> dense(static_cast<std::size_t>(kHeads) * kDim);
    sparse_attention_mix(inputs, {}, dense.data());

    std::vector<int> kept;
    for (int page = 0; page * kSparsePageTokens <= position; ++page) {
        if (page != hot_page) kept.push_back(page);
    }
    std::vector<float> dropped(dense.size());
    sparse_attention_mix(inputs, kept, dropped.data());
    double worst_dropped = 0.0, worst_kept = 0.0;
    for (std::size_t i = 0; i < dense.size(); ++i) {
        worst_dropped = std::max(worst_dropped, std::fabs(static_cast<double>(dropped[i] - dense[i])));
    }
    std::vector<int> all;
    for (int page = 0; page * kSparsePageTokens <= position; ++page) all.push_back(page);
    std::vector<float> again(dense.size());
    sparse_attention_mix(inputs, all, again.data());
    for (std::size_t i = 0; i < dense.size(); ++i) {
        worst_kept = std::max(worst_kept, std::fabs(static_cast<double>(again[i] - dense[i])));
    }
    REQUIRE(worst_dropped > 0.05);
    REQUIRE(worst_kept <= 1e-6);
}

TEST_CASE("Inkling 2 sparse: a page whose relevance is one key ranks low on a mean sketch") {
    // This pins the limitation that keeps the flag off (docs/models/
    // inkling2-sparse.md): the sketch summarizes a sub-block by its mean key, so
    // a page that matters through one key among sixteen looks irrelevant to it.
    Random random(0x2d9e6f1a4b7c3058ULL);
    std::array<float, kDim> dominant{};
    for (auto& value : dominant) value = 0.0F;
    // Sixteen unrelated keys and one that lines up with the query.
    std::array<float, kDim> query{};
    for (auto& value : query) value = random.normal();
    const auto rotated_query = rotated(query);
    std::array<float, kDim> mean{};
    for (int i = 0; i < kSparseSubTokens; ++i) {
        for (int d = 0; d < kDim; ++d) mean[static_cast<std::size_t>(d)] += 0.05F * random.normal();
    }
    for (int d = 0; d < kDim; ++d) {
        mean[static_cast<std::size_t>(d)] += 6.0F * query[static_cast<std::size_t>(d)];
    }
    for (int d = 0; d < kDim; ++d) mean[static_cast<std::size_t>(d)] /= static_cast<float>(kSparseSubTokens);

    SparseSubSketch sketch;
    sparse_sketch_encode(mean.data(), sketch);
    double exact = 0.0;  // the hooky key itself, which the mean only partially carries
    for (int d = 0; d < kDim; ++d) {
        exact += static_cast<double>(rotated_query[static_cast<std::size_t>(d)]) * 6.0 *
                 static_cast<double>(rotated_query[static_cast<std::size_t>(d)]);
    }
    const double sketch_score = sparse_sketch_score(rotated_query.data(), sketch);
    // The mean dilutes the hook by kSparseSubTokens, so the sketch finds roughly
    // a sixteenth of the page's real match.
    std::printf("  one hooky key of sixteen: exact %.1f, sketch %.1f (%.0f%%)\n", exact, sketch_score,
                100.0 * sketch_score / exact);
    REQUIRE(exact > 0.0);
    REQUIRE(sketch_score < 0.25 * exact);
}

TEST_CASE("Inkling 2 sparse: the sketch size matches the page count and its limit") {
    REQUIRE(sparse_sketch_bytes(0) == 0U);
    REQUIRE(sparse_sketch_bytes(64) == 8U * kKvHeads * kSparseSubs * sizeof(SparseSubSketch));
    REQUIRE(sparse_sketch_bytes(128) == 2U * 8U * kKvHeads * kSparseSubs * sizeof(SparseSubSketch));
    REQUIRE(sparse_sketch_bytes(kSparseMaxPages * kSparsePageTokens) != 0U);
    REQUIRE(sparse_sketch_bytes(kSparseMaxPages * kSparsePageTokens + 1) == 0U);
}
