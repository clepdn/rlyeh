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

// The two-bit field for one coordinate of an encoded sub-block.
inline unsigned digit_at(const SparseSubSketch& sketch, int coordinate) noexcept {
    return (sketch.code[coordinate >> 4] >> (2 * (coordinate & 15))) & 0x3U;
}

// (2 * digit - 3) is the level multiplier in {-3, -1, +1, +3}.
inline float level_of(unsigned digit) noexcept {
    return 2.0F * static_cast<float>(digit) - 3.0F;
}

}  // namespace

void sparse_sketch_encode(const float* mean, SparseSubSketch& sketch) noexcept {
    // The transform spreads the sub-block's mean key over all 128 coordinates,
    // which is what lets one scale serve the whole vector.
    float rotated[kAttentionHeadSize];
    std::copy_n(mean, kAttentionHeadSize, rotated);
    kv4_rotate(rotated);

    float largest = 0.0F;
    for (const float value : rotated) largest = std::max(largest, std::fabs(value));
    sketch.scale = largest / static_cast<float>(kSparseLevels);

    std::uint32_t words[kSparseCodes] = {};
    if (sketch.scale > 0.0F) {
        for (int d = 0; d < kAttentionHeadSize; ++d) {
            const float t = rotated[d] / sketch.scale;
            // Nearest odd level: 0 and the dead zone around it fall to +1.
            const int magnitude = std::fabs(t) <= 2.0F ? 1 : 3;
            const int multiplier = t < 0.0F ? -magnitude : magnitude;
            const auto digit = static_cast<std::uint32_t>((multiplier + 3) / 2);
            words[d >> 4] |= digit << (2 * (d & 15));
        }
    } else {
        // An all-zero vector keeps digit 1 (multiplier -1) everywhere; with
        // scale 0 that decodes to exactly zero.
        for (std::uint32_t& word : words) {
            for (int i = 0; i < 16; ++i) word |= 1U << (2 * i);
        }
    }
    std::copy_n(words, kSparseCodes, sketch.code);
}

float sparse_sketch_value(const SparseSubSketch& sketch, int coordinate) noexcept {
    return level_of(digit_at(sketch, coordinate)) * sketch.scale;
}

float sparse_sketch_score(const float* rotated_query, const SparseSubSketch& sketch) noexcept {
    // Same accumulation as the selection kernel: a fused multiply-add per
    // coordinate in ascending order, then one multiply by the group scale, so
    // the oracle and the device rank pages by the same numbers.
    float dot = 0.0F;
    for (int d = 0; d < kAttentionHeadSize; ++d) {
        dot = std::fma(rotated_query[d], level_of(digit_at(sketch, d)), dot);
    }
    return dot * sketch.scale;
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

    SparseSelection selection;
    // Always-on pages first, then the best of what is left. Sorting by score and
    // page index is the rule the device's radix select reduces to.
    std::vector<int> ranked;
    ranked.reserve(static_cast<std::size_t>(own));
    for (int page = 0; page < own; ++page) {
        ranked.push_back(page);
    }
    std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) {
        return scores[static_cast<std::size_t>(a)] > scores[static_cast<std::size_t>(b)];
    });

    for (int page = 0; page < own + 1; ++page) {
        if (!sparse_forced_page(page, position)) continue;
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
    return pages * static_cast<std::uint64_t>(kSparseSubs) * static_cast<std::uint64_t>(kAttentionKvHeads) *
           full_visits * static_cast<std::uint64_t>(sizeof(SparseSubSketch));
}

}  // namespace strata::inkling2
