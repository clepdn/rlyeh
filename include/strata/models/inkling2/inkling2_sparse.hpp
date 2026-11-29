#pragma once

// Opt-in sparse paging of the eight full-attention visits of Inkling 2 Mini
// (docs/models/inkling2-sparse.md).
//
// A page is kSparsePageTokens consecutive positions of one full visit's KV
// ring. Every complete page keeps, per KV head, the per-coordinate bounds of
// the keys it holds, quantized to int8 in the Walsh-Hadamard domain. A decode
// row scores a page with `sum_d max(q_d * low_d, q_d * high_d)`, which bounds
// from above the score of every key in the page, keeps the kSparseTopPages
// highest, drains the rest, and then runs the existing split attention over the
// pages that survived.
//
// The bounds are what makes this a page ranker rather than a page average: one
// key that lines up with the query sets `high` on the coordinates where it
// points, so a page that holds it ranks well even though its other 63 keys are
// unrelated. The mean-key sketch this replaces could not see that key.
//
// Nothing here allocates, and every function is plain host code: the header is
// the format both the CUDA kernels and the host oracle implement, so it is
// owned by strata_inkling2_device like the four-bit format next to it.

#include "strata/models/inkling2/inkling2_attention.hpp"

#include <cstdint>
#include <span>

namespace strata::inkling2 {

// Page size in tokens. It must stay equal to the attention kernel's key tile
// (kTileKeys, 64): a selected page is then exactly one split tile, and 64
// divides every prefill chunk the runtime admits.
inline constexpr int kSparsePageTokens = 64;
// Always-on pages: page 0 (the attention sink) and the query's own page plus
// the one before it.
inline constexpr int kSparseSinkPages = 1;
inline constexpr int kSparseRecentPages = 2;
// Selected pages per decode row and KV head, the always-on ones included.
inline constexpr int kSparseTopPages = 125;
// Largest selected-page count the page merge can carry: one split per page, and
// the merge walks the splits a thread at a time, so this is a memory bound
// rather than a width.
inline constexpr int kSparseMaxTopPages = 256;
// Largest page count the selection kernel supports (its per-row score and rank
// arrays live in shared memory), i.e. a 262144-token context.
inline constexpr int kSparseMaxPages = 4096;

// Symmetric int8 grid the bounds are stored on: the stored value times `scale`
// is a key coordinate, and the grid always covers the true bounds (the minimum
// rounds down, the maximum rounds up).
inline constexpr int kSparseBoundLevels = 127;

// One page's key bounds for one KV head, in the rotated domain.
struct SparsePageSketch {
    // Coordinate d of the page's smallest and largest key, as level * scale.
    std::int8_t k_min[kAttentionHeadSize];
    std::int8_t k_max[kAttentionHeadSize];
    // Grid stride: at least the page's largest magnitude over both bounds.
    float scale;
};
static_assert(sizeof(SparsePageSketch) == 2 * kAttentionHeadSize + sizeof(float),
              "the sketch record is read by packed kernels");

// One page's sketch from `count` keys of one KV head, `rows` of
// kAttentionHeadSize in the ROTATED domain (the caller rotates FP16 rows; a
// compressed visit stores its rows rotated already). The smallest key sets
// k_min and the largest k_max, rounded outward so the stored interval always
// contains the true one.
void sparse_page_sketch(const float* rows, int count, SparsePageSketch& sketch) noexcept;

// Decoded bounds of one coordinate, for tests and the host oracle.
void sparse_page_bounds(const SparsePageSketch& sketch, int coordinate, float& low, float& high) noexcept;

// Upper bound on dot(rotated_query, key) over every key the page holds,
// `rotated_query` being kAttentionHeadSize coordinates in the rotated domain.
[[nodiscard]] float sparse_page_score(const float* rotated_query, const SparsePageSketch& sketch) noexcept;

// Always-on page: page 0 and the recent window
// [max(0, own - (kSparseRecentPages - 1)), own], own = position / kSparsePageTokens.
[[nodiscard]] bool sparse_forced_page(int page, int position) noexcept;

// Selected pages for a row at `position`: min(kSparseTopPages, own + 1).
[[nodiscard]] int sparse_selected_count(int position) noexcept;

// The pages a row at `position` attends, ascending.
struct SparseSelection {
    int pages{};
    int list[kSparseMaxTopPages]{};
};

// The selection rule the device kernels implement. `scores[p]` is the bound of
// complete page p (< position / kSparsePageTokens) for one KV head; entries for
// incomplete pages are never read. Every always-on page is selected, then the
// highest-scoring remaining complete pages, ties broken by the lower page index.
// Throws std::invalid_argument when `scores` is too short for the position.
[[nodiscard]] SparseSelection sparse_select(int position, std::span<const float> scores);

// Host oracle of one full visit's paged attention, the reference the device
// kernels are tested against. It reproduces the device arithmetic: the logit of
// key p for Q head h is 0.08838834764831845 * dot(q_h, k_p) plus
// bias[h * (kAttentionExtent + 1) + min(position - p, kAttentionExtent)], a
// virtual zero logit joins the softmax normalizer once, and the value mix is
// accumulated in double and rounded once. Keys and values are ring rows
// [slots][kKvHeads * kAttentionHeadSize] of FP16-rounded FP32, in the ring's
// own (unrotated) domain.
struct SparseAttentionInputs {
    const float* query{};   // [kAttentionHeads * kAttentionHeadSize]
    const float* bias{};    // [kAttentionHeads * (kAttentionExtent + 1)]
    const float* keys{};    // [slots][kKvHeads * kAttentionHeadSize]
    const float* values{};  // [slots][kKvHeads * kAttentionHeadSize]
    int slots{};
    int position{};         // the query's position; it attends keys 0..position
};

// `mix` (before the output gate) for all kAttentionHeads * kAttentionHeadSize
// coordinates, from the keys of `pages` only. An empty span means every visible
// key, which is the dense reference.
void sparse_attention_mix(const SparseAttentionInputs& inputs, std::span<const int> pages, float* mix);

// Bytes of sketch records one sequence needs for `context` tokens, over the
// eight full-attention visits. Zero when the context needs more than
// kSparseMaxPages pages, which is the paging limit.
[[nodiscard]] std::uint64_t sparse_sketch_bytes(int context) noexcept;

}  // namespace strata::inkling2
