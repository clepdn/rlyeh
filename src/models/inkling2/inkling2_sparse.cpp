#include "strata/models/inkling2/inkling2_sparse.hpp"

#include "strata/models/inkling2/inkling2_kv4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strata::inkling2 {
namespace {

constexpr double kSparseLogitScale = 0.08838834764831845;  // 1 / sqrt(kAttentionHeadSize)

// The two-bit field at coordinate `coordinate` of an encoded sub-block.
int sketch_digit(const SparseSubSketch& sketch, int coordinate) noexcept {
    return static_cast<int>((sketch.code[coordinate >> 4] >> (2 * (coordinate & 15))) & 0x3U);
}

}  // namespace

void sparse_sketch_encode(const float* mean, SparseSubSketch& sketch) noexcept {
    float rotated[kAttentionHeadSize];
    for (int d = 0; d < kAttentionHeadSize; ++d) rotated[d] = mean[d];
    kv4_rotate(rotated);

    float largest = 0.0F;
    for (int d = 0; d < kAttentionHeadSize; ++d) largest = std::max(largest, std::fabs(rotated[d]));
    const float scale = largest / static_cast<float>(kSparseLevels);
    sketch.scale = scale;

    for (int w = 0; w < kSparseCodes; ++w) sketch.code[w] = 0;
    if (scale == 0.0F) {
        // An all-zero sub-block stores digit 1 (level multiplier -1) in every
        // coordinate; decoders multiply by scale, so this decodes to exact 0.
        for (int w = 0; w < kSparseCodes; ++w) {
            std::uint32_t word = 0;
            for (int i = 0; i < 16; ++i) word |= 1U << (2 * i);
            sketch.code[w] = word;
        }
        return;
    }

    for (int d = 0; d < kAttentionHeadSize; ++d) {
        const float t = rotated[d] / scale;
        const int m = (std::fabs(t) <= 2.0F ? 1 : 3) * (t < 0.0F ? -1 : 1);
        const std::uint32_t c = static_cast<std::uint32_t>((m + 3) / 2);
        sketch.code[d >> 4] |= c << (2 * (d & 15));
    }
}

float sparse_sketch_value(const SparseSubSketch& sketch, int coordinate) noexcept {
    // digit 1 is level multiplier -1; 2 * digit - 3 turns 0,1,2,3 into
    // -3,-1,+1,+3. Multiplying by scale makes an all-zero sub-block decode to
    // exactly zero, not -scale.
    const float level = static_cast<float>(2 * sketch_digit(sketch, coordinate) - 3);
    return level * sketch.scale;
}

float sparse_sketch_score(const float* rotated_query, const SparseSubSketch& sketch) noexcept {
    double sum = 0.0;
    for (int d = 0; d < kAttentionHeadSize; ++d) {
        sum += static_cast<double>(rotated_query[d]) *
               static_cast<double>(sparse_sketch_value(sketch, d));
    }
    return static_cast<float>(sum);
}

bool sparse_forced_page(int page, int position) noexcept {
    const int own = position / kSparsePageTokens;
    return page == 0 || (page >= own - (kSparseRecentPages - 1) && page <= own);
}

int sparse_selected_count(int position) noexcept {
    const int own = position / kSparsePageTokens;
    return std::min(kSparseTopPages, own + 1);
}

SparseSelection sparse_select(int position, std::span<const float> scores) {
    const int own = position / kSparsePageTokens;
    const int complete = own;
    if (own < 0 || static_cast<std::size_t>(complete) > scores.size()) {
        throw std::invalid_argument("sparse_select: scores too short for position");
    }

    const int count = sparse_selected_count(position);

    // Always-on pages: the sink and the recent window. The query's own page is
    // included even when it is not complete, so an unsketched page is attended
    // exactly. Chosen pages are later emitted in ascending order.
    std::vector<int> always_on;
    if (sparse_forced_page(0, position)) always_on.push_back(0);
    const int first_recent = std::max(1, own - (kSparseRecentPages - 1));
    for (int p = first_recent; p <= own; ++p) always_on.push_back(p);

    // Candidates are the complete pages the always-on set does not already
    // keep. Stable sort by score descending keeps the lower page first on ties.
    std::vector<int> candidates;
    for (int p = 0; p < complete; ++p) {
        if (!sparse_forced_page(p, position)) candidates.push_back(p);
    }
    std::stable_sort(candidates.begin(), candidates.end(), [&](int a, int b) {
        return scores[static_cast<std::size_t>(a)] > scores[static_cast<std::size_t>(b)];
    });

    const int always = static_cast<int>(always_on.size());
    const int take = std::max(0, count - always);
    SparseSelection result;
    result.pages = 0;
    for (const int p : always_on) result.list[result.pages++] = p;
    for (int i = 0; i < take && i < static_cast<int>(candidates.size()); ++i) {
        result.list[result.pages++] = candidates[static_cast<std::size_t>(i)];
    }
    std::sort(result.list, result.list + result.pages);
    return result;
}

void sparse_attention_mix(const SparseAttentionInputs& in, std::span<const int> pages, float* mix) {
    constexpr int heads = kAttentionHeads;
    constexpr int head_size = kAttentionHeadSize;
    constexpr int table = kAttentionExtent + 1;
    constexpr int group = kAttentionHeads / kAttentionKvHeads;

    if (pages.empty()) {
        // Dense reference: the same oracle the four-bit cache uses.
        kv4_attention_mix(in.query, in.bias, in.keys, in.values, 0, in.position, in.slots, false, mix);
        return;
    }

    std::vector<int> positions;
    for (const int page : pages) {
        const int first = page * kSparsePageTokens;
        const int last = std::min(first + kSparsePageTokens - 1, in.position);
        for (int p = first; p <= last; ++p) positions.push_back(p);
    }

    std::vector<double> logits(positions.size());
    for (int h = 0; h < heads; ++h) {
        const int kv_head = h / group;
        const float* row_bias = in.bias + static_cast<std::size_t>(h) * table;
        for (std::size_t i = 0; i < positions.size(); ++i) {
            const int position = positions[i];
            const int slot = position % in.slots;
            const float* key = in.keys +
                (static_cast<std::size_t>(slot) * kAttentionKvHeads + kv_head) * head_size;
            double dot = 0.0;
            for (int d = 0; d < head_size; ++d) {
                dot += static_cast<double>(in.query[static_cast<std::size_t>(h) * head_size + d]) * key[d];
            }
            const int distance = std::min(in.position - position, kAttentionExtent);
            logits[i] = dot * kSparseLogitScale + row_bias[distance];
        }

        double largest = 0.0;
        for (double value : logits) largest = std::max(largest, value);
        double denominator = std::exp(-largest);
        for (double value : logits) denominator += std::exp(value - largest);
        double acc[head_size] = {};
        for (std::size_t i = 0; i < positions.size(); ++i) {
            const int slot = positions[i] % in.slots;
            const float* value = in.values +
                (static_cast<std::size_t>(slot) * kAttentionKvHeads + kv_head) * head_size;
            const double weight = std::exp(logits[i] - largest);
            for (int d = 0; d < head_size; ++d) acc[d] += weight * value[d];
        }
        for (int d = 0; d < head_size; ++d) {
            mix[static_cast<std::size_t>(h) * head_size + d] = static_cast<float>(acc[d] / denominator);
        }
    }
}

std::uint64_t sparse_sketch_bytes(int context) noexcept {
    if (context <= 0) return 0;
    const int pages = (context + kSparsePageTokens - 1) / kSparsePageTokens;
    if (pages > kSparseMaxPages) return 0;
    // Inkling 2 has eight full-attention visits (every sixth of the 48); only
    // those keep sketches.
    constexpr int full_visits = 8;
    return static_cast<std::uint64_t>(pages) * kSparseSubs * kAttentionKvHeads *
           static_cast<std::uint64_t>(full_visits) * sizeof(SparseSubSketch);
}

}  // namespace strata::inkling2
