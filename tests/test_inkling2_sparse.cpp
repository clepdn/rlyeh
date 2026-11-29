#include "test.hpp"

#include "strata/kernels/ggml_half.hpp"
#include "strata/models/inkling2/inkling2_attention.hpp"
#include "strata/models/inkling2/inkling2_kv4.hpp"
#include "strata/models/inkling2/inkling2_sparse.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace strata::inkling2;

constexpr int dim = kAttentionHeadSize;
constexpr int heads = kAttentionHeads;
constexpr int kv_heads = kAttentionKvHeads;
constexpr int kv_width = kv_heads * dim;
constexpr int table = kAttentionExtent + 1;

struct Noise {
    std::uint64_t state;

    explicit Noise(std::uint64_t seed) : state(seed) {}

    std::uint32_t next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(state >> 33);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(next() % 1000003) / 1000003.0F;
    }
    // Near-Gaussian by summing six uniforms.
    float normal() {
        float sum = 0.0F;
        for (int i = 0; i < 6; ++i) sum += uniform(-1.0F, 1.0F);
        return sum * 0.70710678F;
    }
};

float round_to_f16(float x) { return strata::ggml_fp16_to_f32(strata::ggml_f32_to_fp16(x)); }

// The selection rule spelled out independently of sparse_select: every
// always-on page, then the best remaining complete pages by score (stable sort
// keeps the lower page first on ties), emitted ascending.
SparseSelection reference_select(int position, std::span<const float> scores) {
    const int own = position / kSparsePageTokens;
    const int complete = own;
    const int count = sparse_selected_count(position);

    std::vector<int> always_on;
    for (int p = 0; p < complete; ++p) {
        if (sparse_forced_page(p, position)) always_on.push_back(p);
    }
    if (sparse_forced_page(own, position)) always_on.push_back(own);

    std::vector<int> candidates;
    for (int p = 0; p < complete; ++p) {
        if (!sparse_forced_page(p, position)) candidates.push_back(p);
    }
    std::stable_sort(candidates.begin(), candidates.end());
    std::stable_sort(candidates.begin(), candidates.end(), [&](int a, int b) {
        return scores[static_cast<std::size_t>(a)] > scores[static_cast<std::size_t>(b)];
    });

    SparseSelection result;
    result.pages = 0;
    for (const int p : always_on) result.list[result.pages++] = p;
    const int take = std::max(0, count - static_cast<int>(always_on.size()));
    for (int i = 0; i < take && i < static_cast<int>(candidates.size()); ++i) {
        result.list[result.pages++] = candidates[static_cast<std::size_t>(i)];
    }
    std::sort(result.list, result.list + result.pages);
    return result;
}

void dense_mix(const SparseAttentionInputs& in, float* mix) {
    kv4_attention_mix(in.query, in.bias, in.keys, in.values, 0, in.position, in.slots, false, mix);
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        worst = std::max(worst, static_cast<double>(std::fabs(a[i] - b[i])));
    }
    return worst;
}


}  // namespace

TEST_CASE("Inkling 2 sparse: WHT identity use and sketch quantization stay within one scale") {
    Noise noise(0x243f6a8885a308d3ULL);
    for (int trial = 0; trial < 64; ++trial) {
        std::vector<float> mean(dim);
        for (auto& x : mean) x = noise.normal() * 0.7F;
        SparseSubSketch sketch;
        sparse_sketch_encode(mean.data(), sketch);

        std::vector<float> rotated = mean;
        kv4_rotate(rotated.data());
        float largest = 0.0F;
        for (float x : rotated) largest = std::max(largest, std::fabs(x));
        const float expected_scale = largest / 3.0F;
        REQUIRE(std::fabs(sketch.scale - expected_scale) <= 1e-6F * std::max(1.0F, expected_scale));

        for (int d = 0; d < dim; ++d) {
            const float t = rotated[static_cast<std::size_t>(d)] / sketch.scale;
            const int m = (std::fabs(t) <= 2.0F ? 1 : 3) * (t < 0.0F ? -1 : 1);
            const float expected = static_cast<float>(m) * sketch.scale;
            const float got = sparse_sketch_value(sketch, d);
            REQUIRE(got == expected);
            // Quantization error is at most one scale: the levels are spaced
            // 2 * scale apart.
            REQUIRE(std::fabs(got - rotated[static_cast<std::size_t>(d)]) <= sketch.scale * 1.0001F);
        }
    }

    // The all-zero vector decodes to exact zeros: scale 0, every digit 1.
    std::vector<float> zero(dim, 0.0F);
    SparseSubSketch sketch;
    sparse_sketch_encode(zero.data(), sketch);
    REQUIRE(sketch.scale == 0.0F);
    for (int d = 0; d < dim; ++d) {
        REQUIRE(sparse_sketch_value(sketch, d) == 0.0F);
        const std::uint32_t word = sketch.code[d >> 4];
        REQUIRE(((word >> (2 * (d & 15))) & 0x3U) == 1U);
    }
}

TEST_CASE("Inkling 2 sparse: sketch score matches the rotated dot product") {
    // A two-bit sketch can be off by up to one scale per coordinate, so the
    // score tracks dot(q, rotated mean) statistically, not exactly. Bound the
    // mean and the worst relative error: a wrong sign, a wrong rotation, or a
    // dropped scale all push the mean far past this.
    Noise noise(933);
    double mean_error = 0.0;
    double worst_error = 0.0;
    for (int trial = 0; trial < 32; ++trial) {
        std::vector<float> mean(dim);
        std::vector<float> q(dim);
        for (auto& x : mean) x = noise.normal() * 0.6F;
        for (auto& x : q) x = noise.normal();

        SparseSubSketch sketch;
        sparse_sketch_encode(mean.data(), sketch);
        std::vector<float> rotated_mean = mean;
        kv4_rotate(rotated_mean.data());
        std::vector<float> rotated_q = q;
        kv4_rotate(rotated_q.data());

        double exact = 0.0;
        for (int d = 0; d < dim; ++d) {
            exact += static_cast<double>(rotated_q[static_cast<std::size_t>(d)]) *
                     static_cast<double>(rotated_mean[static_cast<std::size_t>(d)]);
        }
        const float score = sparse_sketch_score(rotated_q.data(), sketch);
        const double relative = std::fabs(score - exact) / std::max(1.0, std::fabs(exact));
        mean_error += relative;
        worst_error = std::max(worst_error, relative);
    }
    mean_error /= 32.0;
    std::cout << "  sketch score vs rotated mean: mean rel " << mean_error << ", worst rel " << worst_error
              << '\n';
    REQUIRE(mean_error <= 0.5);
    REQUIRE(worst_error <= 1.5);

    // A vector whose coordinates all sit on the levels {-3,-1,1,3} (with the
    // largest magnitude 3, so scale == 1) is reproduced exactly, so its score
    // equals the dot product with the rotated vector exactly.
    std::vector<float> rotated(dim);
    const int pattern[4] = {3, 1, -3, -1};
    for (int d = 0; d < dim; ++d) rotated[static_cast<std::size_t>(d)] = static_cast<float>(pattern[d & 3]);
    std::vector<float> mean = rotated;
    kv4_rotate(mean.data());  // the WHT is its own inverse
    SparseSubSketch sketch;
    sparse_sketch_encode(mean.data(), sketch);
    REQUIRE_NEAR(sketch.scale, 1.0F, 1e-5F);
    for (int d = 0; d < dim; ++d) {
        REQUIRE(std::fabs(sparse_sketch_value(sketch, d) - rotated[static_cast<std::size_t>(d)]) <= 1e-5F);
    }
    std::vector<float> q(dim);
    for (int d = 0; d < dim; ++d) q[static_cast<std::size_t>(d)] = static_cast<float>((d % 7) - 3);
    std::vector<float> rotated_q = q;
    kv4_rotate(rotated_q.data());
    double exact = 0.0;
    for (int d = 0; d < dim; ++d) {
        exact += static_cast<double>(rotated_q[static_cast<std::size_t>(d)]) *
                 static_cast<double>(rotated[static_cast<std::size_t>(d)]);
    }
    REQUIRE(std::fabs(sparse_sketch_score(rotated_q.data(), sketch) - exact) <= 1e-5 * std::fabs(exact));
}

TEST_CASE("Inkling 2 sparse: forced pages and selected count follow the page rule") {
    struct Case {
        int position;
        int count;
        std::vector<int> forced;
    };
    const std::vector<Case> cases{
        {0, 1, {0}},
        {63, 1, {0}},
        {64, 2, {0, 1}},
        {65, 2, {0, 1}},
        {128, 3, {0, 1, 2}},
        {129, 3, {0, 1, 2}},
        {127 * 64, 125, {0, 126, 127}},
        {300000, 125, {0, 4686, 4687}},
    };
    for (const auto& c : cases) {
        REQUIRE(sparse_selected_count(c.position) == c.count);
        for (int p = 0; p < 6000; ++p) {
            const bool expected = std::find(c.forced.begin(), c.forced.end(), p) != c.forced.end();
            REQUIRE(sparse_forced_page(p, c.position) == expected);
        }
    }
}

TEST_CASE("Inkling 2 sparse: selection matches a brute-force stable sort") {
    Noise noise(0xa4093822299f31d0ULL);
    for (const int position : {0, 63, 64, 65, 100, 128, 129, 300, 1000, 2000, 4096, 5000, 9000}) {
        const int complete = position / kSparsePageTokens;
        std::vector<float> scores(static_cast<std::size_t>(complete));
        for (auto& s : scores) s = noise.normal();
        const SparseSelection got = sparse_select(position, scores);
        const SparseSelection ref = reference_select(position, scores);
        REQUIRE(got.pages == ref.pages);
        for (int i = 0; i < got.pages; ++i) REQUIRE(got.list[i] == ref.list[i]);
    }

    // All-equal scores: ties are broken by the lower page index.
    const int position = 3000;
    const int complete = position / kSparsePageTokens;
    std::vector<float> scores(static_cast<std::size_t>(complete), 1.0F);
    const SparseSelection got = sparse_select(position, scores);
    const SparseSelection ref = reference_select(position, scores);
    REQUIRE(got.pages == ref.pages);
    for (int i = 0; i < got.pages; ++i) REQUIRE(got.list[i] == ref.list[i]);
    for (int i = 1; i < got.pages; ++i) REQUIRE(got.list[i - 1] < got.list[i]);

    // Infinities rank but never break the sort; NaN is not used.
    for (const int pos : {0, 64, 500, 1000}) {
        const int n = pos / kSparsePageTokens;
        std::vector<float> s(static_cast<std::size_t>(n), -std::numeric_limits<float>::infinity());
        if (n > 1) {
            s[static_cast<std::size_t>(1)] = std::numeric_limits<float>::infinity();
        }
        const SparseSelection g = sparse_select(pos, s);
        const SparseSelection r = reference_select(pos, s);
        REQUIRE(g.pages == r.pages);
        for (int i = 0; i < g.pages; ++i) REQUIRE(g.list[i] == r.list[i]);
    }

    // A context of at most kSparseTopPages pages selects every page ascending.
    const int small = 4000;  // 62 complete pages < 125
    const int small_complete = small / kSparsePageTokens;
    std::vector<float> small_scores(static_cast<std::size_t>(small_complete));
    for (auto& s : small_scores) s = noise.uniform(-1.0F, 1.0F);
    const SparseSelection all = sparse_select(small, small_scores);
    REQUIRE(all.pages == small_complete + 1);
    for (int i = 0; i < all.pages; ++i) REQUIRE(all.list[i] == i);

    // A too-short score span is rejected.
    bool threw = false;
    try {
        (void)sparse_select(64, std::span<const float>{});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    REQUIRE(threw);
}

TEST_CASE("Inkling 2 sparse: attention over every page matches the dense oracle") {
    constexpr int slots = 768;
    constexpr int position = 700;
    Noise noise(0xc6e00bf3ba5b0000ULL);
    std::vector<float> q(static_cast<std::size_t>(heads) * dim);
    std::vector<float> bias(static_cast<std::size_t>(heads) * table);
    std::vector<float> keys(static_cast<std::size_t>(slots) * kv_width);
    std::vector<float> values(keys.size());
    for (auto& x : q) x = noise.normal();
    for (auto& x : bias) x = 0.2F * noise.normal();
    for (auto& x : keys) x = round_to_f16(noise.normal() * 0.5F);
    for (auto& x : values) x = round_to_f16(noise.normal() * 0.5F);

    SparseAttentionInputs in;
    in.query = q.data();
    in.bias = bias.data();
    in.keys = keys.data();
    in.values = values.data();
    in.slots = slots;
    in.position = position;

    std::vector<float> dense(static_cast<std::size_t>(heads) * dim);
    dense_mix(in, dense.data());

    const int complete = position / kSparsePageTokens;
    std::vector<int> pages(static_cast<std::size_t>(complete) + 1);
    for (int i = 0; i <= complete; ++i) pages[static_cast<std::size_t>(i)] = i;
    std::vector<float> paged(dense.size());
    sparse_attention_mix(in, pages, paged.data());

    const double diff = max_abs_diff(paged, dense);
    std::cout << "  paged-all vs dense max abs " << diff << '\n';
    REQUIRE(diff <= 1e-5);

    // Determinism: the same inputs produce the same bits.
    std::vector<float> again(dense.size());
    sparse_attention_mix(in, pages, again.data());
    REQUIRE(again == paged);
}

TEST_CASE("Inkling 2 sparse: a restricted selection drops a dominant key") {
    // A ring where one key's logit dwarfs every other: when its page is
    // selected the paged mix equals the dense mix, and when its page is left
    // out the two differ (self-consistency, not a quality claim).
    constexpr int slots = 320;
    constexpr int position = 200;
    constexpr int hot_position = 100;  // page 1
    Noise noise(0x9b05688c2b3e6c1fULL);
    std::vector<float> q(static_cast<std::size_t>(heads) * dim);
    std::vector<float> bias(static_cast<std::size_t>(heads) * table);
    std::vector<float> keys(static_cast<std::size_t>(slots) * kv_width);
    std::vector<float> values(keys.size());
    for (auto& x : q) x = noise.normal();
    for (auto& x : bias) x = 0.1F * noise.normal();
    for (auto& x : keys) x = round_to_f16(noise.normal() * 0.2F);
    for (auto& x : values) x = round_to_f16(noise.normal() * 0.2F);
    for (int h = 0; h < kv_heads; ++h) {
        const auto at = static_cast<std::size_t>(hot_position * kv_heads + h) * dim;
        for (int d = 0; d < dim; ++d) keys[at + static_cast<std::size_t>(d)] = 1.0e6F;
        for (int d = 0; d < dim; ++d) values[at + static_cast<std::size_t>(d)] = 5.0F;
    }

    SparseAttentionInputs in;
    in.query = q.data();
    in.bias = bias.data();
    in.keys = keys.data();
    in.values = values.data();
    in.slots = slots;
    in.position = position;

    std::vector<float> dense(static_cast<std::size_t>(heads) * dim);
    dense_mix(in, dense.data());

    const int complete = position / kSparsePageTokens;
    std::vector<float> scores(static_cast<std::size_t>(complete));
    // A page score is dominated by its largest key; the hot page's score is
    // astronomically larger than any other page's, so it must be selected.
    for (int p = 0; p < complete; ++p) {
        float best = -std::numeric_limits<float>::infinity();
        for (int h = 0; h < kv_heads; ++h) {
            float sum = 0.0F;
            const auto at = static_cast<std::size_t>(p * kSparsePageTokens * kv_heads + h) * dim;
            for (int d = 0; d < dim; ++d) sum += keys[at + static_cast<std::size_t>(d)];
            best = std::max(best, sum);
        }
        scores[static_cast<std::size_t>(p)] = best;
    }

    const SparseSelection selected = sparse_select(position, scores);
    REQUIRE(std::find(selected.list, selected.list + selected.pages, 1) !=
            selected.list + selected.pages);

    std::vector<float> paged(dense.size());
    sparse_attention_mix(in, std::span<const int>(selected.list, static_cast<std::size_t>(selected.pages)),
                         paged.data());
    const double with_hot = max_abs_diff(paged, dense);
    std::cout << "  selected (hot page kept) vs dense max abs " << with_hot << '\n';
    REQUIRE(with_hot <= 1e-5);

    // Remove the hot page from the selection; the mix must move.
    std::vector<int> restricted;
    for (int i = 0; i < selected.pages; ++i) {
        if (selected.list[i] != 1) restricted.push_back(selected.list[i]);
    }
    std::vector<float> dropped(dense.size());
    sparse_attention_mix(in, restricted, dropped.data());
    const double without_hot = max_abs_diff(dropped, dense);
    std::cout << "  restricted (hot page dropped) vs dense max abs " << without_hot << '\n';
    REQUIRE(without_hot > 1e-3);
}
