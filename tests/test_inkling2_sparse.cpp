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
    float normal() {
        float sum = 0.0F;
        for (int i = 0; i < 6; ++i) sum += uniform(0.0F, 1.0F);
        return (sum - 3.0F) * 1.41421356F;
    }
};

std::array<float, kDim> rotated(const std::array<float, kDim>& vector) {
    std::array<float, kDim> copy = vector;
    kv4_rotate(copy.data());
    return copy;
}

// `count` keys of one head, rotated, the layout sparse_page_sketch expects.
std::vector<float> rotated_page(Random& random, int count) {
    std::vector<float> rows(static_cast<std::size_t>(count) * kDim);
    for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = random.normal();
    return rows;
}

}  // namespace

TEST_CASE("Inkling 2 sparse: a page's sketch bounds every key it holds") {
    Random random(0x4f21a9c35b08e7d1ULL);
    double worst_slack = 1e9;
    double worst_ratio = 0.0;
    for (int trial = 0; trial < 24; ++trial) {
        const auto rows = rotated_page(random, kSparsePageTokens);
        std::array<float, kDim> query{};
        for (auto& value : query) value = random.normal();
        SparsePageSketch sketch;
        sparse_page_sketch(rows.data(), kSparsePageTokens, sketch);
        // The bound must sit above every key, including the one that matches best.
        float best = -INFINITY;
        for (int row = 0; row < kSparsePageTokens; ++row) {
            float dot = 0.0F;
            for (int d = 0; d < kDim; ++d) {
                dot += query[static_cast<std::size_t>(d)] *
                       rows[static_cast<std::size_t>(row * kDim + d)];
            }
            best = std::max(best, dot);
        }
        const float bound = sparse_page_score(query.data(), sketch);
        REQUIRE(bound >= best);
        worst_slack = std::min(worst_slack, static_cast<double>(bound - best));
        worst_ratio = std::max(worst_ratio, static_cast<double>(bound - best) / std::max(1.0, std::fabs(best)));
    }
    std::printf("  bound stays above every key (worst slack %.3g, worst relative slack %.2f)\n", worst_slack,
                worst_ratio);
}

TEST_CASE("Inkling 2 sparse: a page holding one key that matches ranks above one that does not") {
    // The reason this replaced a mean-key sketch: a single key that lines up with
    // the query has to lift its page, and the page's other keys must not drown it.
    Random random(0x8c3d57e1b6a0492fULL);
    std::array<float, kDim> query{};
    for (auto& value : query) value = random.normal();
    auto hooky = rotated_page(random, kSparsePageTokens);  // noise, then one hook
    for (int d = 0; d < kDim; ++d) {
        hooky[static_cast<std::size_t>(5 * kDim + d)] =
            0.0F;  // the hook is written in the rotated domain below
    }
    // Rotating is orthonormal, so building the hook in the rotated domain is what
    // the ring sees after rotation anyway.
    for (int d = 0; d < kDim; ++d) {
        hooky[static_cast<std::size_t>(5 * kDim + d)] = 3.0F * query[static_cast<std::size_t>(d)];
    }
    const auto plain = rotated_page(random, kSparsePageTokens);
    SparsePageSketch with_hook;
    SparsePageSketch without;
    sparse_page_sketch(hooky.data(), kSparsePageTokens, with_hook);
    sparse_page_sketch(plain.data(), kSparsePageTokens, without);
    const float hooked = sparse_page_score(query.data(), with_hook);
    const float boring = sparse_page_score(query.data(), without);
    // The hook's own score, which the bound must sit just above.
    float true_hook = 0.0F;
    for (int d = 0; d < kDim; ++d) {
        true_hook += query[static_cast<std::size_t>(d)] * hooky[static_cast<std::size_t>(5 * kDim + d)];
    }
    std::printf("  page with a matching key %.1f (true key %.1f), page without %.1f\n", hooked, true_hook, boring);
    // A page holding the matching key ranks clearly above a page of noise, and
    // its bound is tight around that key rather than inflated by the others.
    REQUIRE(hooked > 1.4F * boring);
    REQUIRE(hooked >= true_hook);
    REQUIRE(hooked <= 1.25F * true_hook);
}

TEST_CASE("Inkling 2 sparse: an all-zero page sketches to zero without a divide") {
    std::vector<float> zeros(static_cast<std::size_t>(kSparsePageTokens) * kDim, 0.0F);
    SparsePageSketch sketch;
    sparse_page_sketch(zeros.data(), kSparsePageTokens, sketch);
    REQUIRE(sketch.scale == 0.0F);
    std::array<float, kDim> query{};
    for (auto& value : query) value = 1.0F;
    REQUIRE(sparse_page_score(query.data(), sketch) == 0.0F);
    for (int d = 0; d < kDim; ++d) {
        REQUIRE(sketch.k_min[d] == 0);
        REQUIRE(sketch.k_max[d] == 0);
    }
}

TEST_CASE("Inkling 2 sparse: the stored bounds contain the page's coordinates") {
    Random random(0x6bb0c4e59d17a382ULL);
    for (int trial = 0; trial < 8; ++trial) {
        const auto rows = rotated_page(random, kSparsePageTokens);
        SparsePageSketch sketch;
        sparse_page_sketch(rows.data(), kSparsePageTokens, sketch);
        for (int d = 0; d < kDim; ++d) {
            float true_low = INFINITY, true_high = -INFINITY;
            for (int row = 0; row < kSparsePageTokens; ++row) {
                const float value = rows[static_cast<std::size_t>(row * kDim + d)];
                true_low = std::min(true_low, value);
                true_high = std::max(true_high, value);
            }
            float low = 0.0F, high = 0.0F;
            sparse_page_bounds(sketch, d, low, high);
            const float step = sketch.scale;  // outward rounding costs at most one step
            REQUIRE(low <= true_low + step);
            REQUIRE(high >= true_high - step);
            REQUIRE(low <= true_high);
            REQUIRE(high >= true_low);
        }
    }
}

TEST_CASE("Inkling 2 sparse: the always-on pages and the selected count follow the rule") {
    struct Case {
        int position;
        int count;
        std::vector<int> forced;
    };
    const std::vector<Case> cases{
        {0, 1, {0}},        {1, 1, {0}},          {63, 1, {0}},        {64, 2, {0, 1}},
        {127, 2, {0, 1}},   {128, 3, {0, 1, 2}},  {129, 3, {0, 1, 2}}, {191, 3, {0, 1, 2}},
        {192, 4, {0, 2, 3}}, {127 * 64 + 5, 125, {0, 126, 127}}, {300000, 125, {0, 4686, 4687}},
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
    REQUIRE(!sparse_forced_page(3, 191));   // which does not exist yet
    REQUIRE(sparse_forced_page(3, 192));
}

TEST_CASE("Inkling 2 sparse: selection is the stable top of the complete pages") {
    Random random(0x1f39a7c5d20b8643ULL);
    const std::vector<int> positions{0, 1, 63, 64, 65, 128, 200, 640, 1000, 4096, 9000, 12000};
    for (const int position : positions) {
        const int complete = position / kSparsePageTokens;
        std::vector<float> scores(static_cast<std::size_t>(complete));
        for (auto& score : scores) {
            score = random.bits() % 4 == 0 ? 1.0F : random.uniform(-20.0F, 20.0F);
        }
        const auto selection = sparse_select(position, scores);
        REQUIRE(selection.pages == sparse_selected_count(position));
        for (int i = 0; i < selection.pages; ++i) {
            REQUIRE(selection.list[i] >= 0);
            REQUIRE(selection.list[i] <= position / kSparsePageTokens);
            if (i > 0) REQUIRE(selection.list[i] > selection.list[i - 1]);
        }
        std::vector<int> expected;
        for (int page = 0; page <= complete; ++page) {
            if (sparse_forced_page(page, position)) expected.push_back(page);
        }
        std::vector<int> rest;
        for (int page = 0; page < complete; ++page) {
            if (!sparse_forced_page(page, position)) rest.push_back(page);
        }
        std::stable_sort(rest.begin(), rest.end(), [&](int a, int b) {
            return scores[static_cast<std::size_t>(a)] > scores[static_cast<std::size_t>(b)];
        });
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
    constexpr int slots = 192;
    Random random(0x51cd892ab7e04f17ULL);
    std::vector<float> keys(static_cast<std::size_t>(slots) * kKvHeads * kDim);
    std::vector<float> values(keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i) {
        keys[i] = random.normal();
        values[i] = random.normal();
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
    for (std::size_t i = 0; i < dense.size(); ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(dense[i] - paged[i])));
    }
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
    for (std::size_t i = 0; i < keys.size(); ++i) {
        keys[i] = 0.02F * random.normal();
        values[i] = random.normal();
    }
    const int hot_page = 2;
    const int hot_key = hot_page * kSparsePageTokens + 7;
    for (int head = 0; head < kHeads; ++head) {
        const float* q = query.data() + static_cast<std::size_t>(head) * kDim;
        float* k = keys.data() + (static_cast<std::size_t>(hot_key % slots) * kKvHeads + head / (kHeads / kKvHeads)) * kDim;
        for (int d = 0; d < kDim; ++d) k[d] = 6.0F * q[d];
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
    double worst_dropped = 0.0;
    for (std::size_t i = 0; i < dense.size(); ++i) {
        worst_dropped = std::max(worst_dropped, std::fabs(static_cast<double>(dropped[i] - dense[i])));
    }
    std::vector<int> all;
    for (int page = 0; page * kSparsePageTokens <= position; ++page) all.push_back(page);
    std::vector<float> again(dense.size());
    sparse_attention_mix(inputs, all, again.data());
    double worst_kept = 0.0;
    for (std::size_t i = 0; i < dense.size(); ++i) {
        worst_kept = std::max(worst_kept, std::fabs(static_cast<double>(again[i] - dense[i])));
    }
    REQUIRE(worst_dropped > 0.05);
    REQUIRE(worst_kept <= 1e-6);
}

TEST_CASE("Inkling 2 sparse: the sketch size matches the page count and its limit") {
    REQUIRE(sparse_sketch_bytes(0) == 0U);
    REQUIRE(sparse_sketch_bytes(64) == 8U * kKvHeads * sizeof(SparsePageSketch));
    REQUIRE(sparse_sketch_bytes(128) == 2U * 8U * kKvHeads * sizeof(SparsePageSketch));
    REQUIRE(sparse_sketch_bytes(kSparseMaxPages * kSparsePageTokens) != 0U);
    REQUIRE(sparse_sketch_bytes(kSparseMaxPages * kSparsePageTokens + 1) == 0U);
    REQUIRE(sizeof(SparsePageSketch) == 260U);
}
