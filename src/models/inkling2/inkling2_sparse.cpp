#include "strata/models/inkling2/inkling2_sparse.hpp"

#include "strata/models/inkling2/inkling2_kv4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace strata::inkling2 {
namespace {

// 1 / sqrt(kAttentionHeadSize): the device divides the score dot product by the
// square root of the head width, and this oracle has to use the same constant.
constexpr float kLogitScale = 0.08838834764831845F;

// The stored bounds of one coordinate, as levels times the grid stride.
inline void bounds_at(const SparsePageSketch& sketch, int coordinate, float& low, float& high) noexcept {
    low = static_cast<float>(sketch.k_min[coordinate]) * sketch.scale;
    high = static_cast<float>(sketch.k_max[coordinate]) * sketch.scale;
}

}  // namespace

void sparse_page_sketch(const float* rows, int count, SparsePageSketch& sketch) noexcept {
    float low[kAttentionHeadSize];
    float high[kAttentionHeadSize];
    for (int d = 0; d < kAttentionHeadSize; ++d) {
        low[d] = rows[d];
        high[d] = rows[d];
    }
    for (int row = 1; row < count; ++row) {
        const float* values = rows + static_cast<std::size_t>(row) * kAttentionHeadSize;
        for (int d = 0; d < kAttentionHeadSize; ++d) {
            low[d] = std::min(low[d], values[d]);
            high[d] = std::max(high[d], values[d]);
        }
    }
    float magnitude = 0.0F;
    for (int d = 0; d < kAttentionHeadSize; ++d) {
        magnitude = std::max(magnitude, std::max(std::fabs(low[d]), std::fabs(high[d])));
    }
    sketch.scale = magnitude / static_cast<float>(kSparseBoundLevels);
    if (sketch.scale == 0.0F) {
        for (int d = 0; d < kAttentionHeadSize; ++d) {
            sketch.k_min[d] = 0;
            sketch.k_max[d] = 0;
        }
        return;
    }
    // Round the stored interval outward, so a page's stored bounds always
    // contain the keys it holds and the score stays an upper bound.
    const auto clamp_level = [](double level) {
        return static_cast<std::int8_t>(std::max(-double{kSparseBoundLevels},
                                                 std::min(double{kSparseBoundLevels}, level)));
    };
    for (int d = 0; d < kAttentionHeadSize; ++d) {
        sketch.k_min[d] = clamp_level(std::floor(static_cast<double>(low[d]) / sketch.scale));
        sketch.k_max[d] = clamp_level(std::ceil(static_cast<double>(high[d]) / sketch.scale));
    }
}

void sparse_page_bounds(const SparsePageSketch& sketch, int coordinate, float& low, float& high) noexcept {
    bounds_at(sketch, coordinate, low, high);
}

float sparse_page_score(const float* rotated_query, const SparsePageSketch& sketch) noexcept {
    // The per-coordinate maximum bounds every key in the page from above: a key's
    // coordinate lies inside its stored interval, so q_d * k_d is at most the
    // larger of the two endpoints.
    float total = 0.0F;
    for (int d = 0; d < kAttentionHeadSize; ++d) {
        const float q = rotated_query[d];
        const float low = static_cast<float>(sketch.k_min[d]);
        const float high = static_cast<float>(sketch.k_max[d]);
        total += std::max(q * low, q * high);
    }
    return total * sketch.scale;
}

bool sparse_forced_page(int page, int position) noexcept {
    if (position < 0) return false;
    const int own = position / kSparsePageTokens;
    return page == 0 || (page >= own - (kSparseRecentPages - 1) && page <= own);
}

int sparse_selected_count(int position) noexcept {
    if (position < 0) return 0;
    return std::min(kSparseTopPages, position / kSparsePageTokens + 1);
}

SparseSelection sparse_select(int position, std::span<const float> scores) {
    if (position < 0) throw std::invalid_argument("sparse_select: negative position");
    const int own = position / kSparsePageTokens;
    if (scores.size() < static_cast<std::size_t>(own)) {
        throw std::invalid_argument("sparse_select: scores do not cover the complete pages");
    }
    const int count = sparse_selected_count(position);
    if (count > kSparseMaxTopPages) throw std::invalid_argument("sparse_select: too many pages");

    SparseSelection selection;
    // Always-on pages first, then the best of what is left. Sorting by score and
    // page index is the rule the device's radix select reduces to.
    std::vector<int> ranked;
    ranked.reserve(static_cast<std::size_t>(own));
    for (int page = 0; page < own; ++page) ranked.push_back(page);
    std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) {
        return scores[static_cast<std::size_t>(a)] > scores[static_cast<std::size_t>(b)];
    });
    for (int page = 0; page <= own; ++page) {
        if (!sparse_forced_page(page, position)) continue;
        if (selection.pages == kSparseMaxTopPages) break;
        selection.list[selection.pages++] = page;
    }
    for (const int page : ranked) {
        if (selection.pages >= count) break;
        if (sparse_forced_page(page, position)) continue;
        selection.list[selection.pages++] = page;
    }
    std::sort(selection.list, selection.list + selection.pages);
    return selection;
}

void sparse_attention_mix(const SparseAttentionInputs& inputs, std::span<const int> pages, float* mix) {
    constexpr int heads = kAttentionHeads;
    constexpr int group = kAttentionHeads / kAttentionKvHeads;
    constexpr int table = kAttentionExtent + 1;

    // The keys this call attends, ascending. An empty page list is the whole
    // visible ring, i.e. the dense reference.
    std::vector<int> visible;
    if (pages.empty()) {
        visible.resize(static_cast<std::size_t>(inputs.position) + 1);
        std::iota(visible.begin(), visible.end(), 0);
    } else {
        for (const int page : pages) {
            const int first = page * kSparsePageTokens;
            const int last = std::min(first + kSparsePageTokens - 1, inputs.position);
            for (int key = first; key <= last; ++key) visible.push_back(key);
        }
    }

    std::vector<double> logits(visible.size());
    std::vector<double> weight(visible.size());
    for (int head = 0; head < heads; ++head) {
        const std::size_t kv_head = static_cast<std::size_t>(head / group);
        const float* bias = inputs.bias + static_cast<std::size_t>(head) * table;
        const float* query = inputs.query + static_cast<std::size_t>(head) * kAttentionHeadSize;
        double largest = 0.0;  // the virtual sink takes part with logit 0
        for (std::size_t i = 0; i < visible.size(); ++i) {
            const int key = visible[i];
            const float* row = inputs.keys + (static_cast<std::size_t>(key % inputs.slots) * kAttentionKvHeads + kv_head) *
                                                 kAttentionHeadSize;
            double dot = 0.0;
            for (int d = 0; d < kAttentionHeadSize; ++d) {
                dot += static_cast<double>(query[d]) * static_cast<double>(row[d]);
            }
            const int distance = std::min(inputs.position - key, kAttentionExtent);
            logits[i] = dot * kLogitScale + static_cast<double>(bias[distance]);
            largest = std::max(largest, logits[i]);
        }
        double denominator = std::exp(-largest);
        for (std::size_t i = 0; i < visible.size(); ++i) {
            weight[i] = std::exp(logits[i] - largest);
            denominator += weight[i];
        }
        double acc[kAttentionHeadSize] = {};
        for (std::size_t i = 0; i < visible.size(); ++i) {
            const int key = visible[i];
            const float* row = inputs.values +
                               (static_cast<std::size_t>(key % inputs.slots) * kAttentionKvHeads + kv_head) * kAttentionHeadSize;
            for (int d = 0; d < kAttentionHeadSize; ++d) acc[d] += weight[i] * static_cast<double>(row[d]);
        }
        for (int d = 0; d < kAttentionHeadSize; ++d) {
            mix[static_cast<std::size_t>(head) * kAttentionHeadSize + d] =
                static_cast<float>(acc[d] / denominator);
        }
    }
}

std::uint64_t sparse_sketch_bytes(int context) noexcept {
    if (context <= 0) return 0U;
    const auto pages = static_cast<std::uint64_t>((context + kSparsePageTokens - 1) / kSparsePageTokens);
    if (pages > static_cast<std::uint64_t>(kSparseMaxPages)) return 0U;
    // Every sixth visit is a full-attention one: eight of the 48 keep sketches.
    constexpr std::uint64_t full_visits = 8U;
    return pages * static_cast<std::uint64_t>(kAttentionKvHeads) * full_visits *
           static_cast<std::uint64_t>(sizeof(SparsePageSketch));
}

}  // namespace strata::inkling2
