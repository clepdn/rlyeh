#pragma once

// Opt-in sparse paging of the eight full-attention visits of Inkling 2 Mini
// (docs/models/inkling2-sparse.md).
//
// A page is kSparsePageTokens consecutive positions of one full visit's KV
// ring. Every complete page keeps one sketch per KV head: kSparseSubs
// sub-block sketches of the sub-block's *mean* key, two-bit quantized after
// the same normalized Walsh-Hadamard rotation the four-bit cache uses. A
// decode row scores pages with the query in that rotated domain, keeps
// kSparseTopPages of them (plus a sink page and a recent window) and runs the
// existing split attention over the selected pages only.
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
// Tokens per sub-block sketch: one page is kSparseSubs = 4 sub-blocks.
inline constexpr int kSparseSubTokens = 16;
inline constexpr int kSparseSubs = kSparsePageTokens / kSparseSubTokens;
// Two-bit coordinates per sub-block: 128 coordinates / 16 per word.
inline constexpr int kSparseCodes = kAttentionHeadSize / 16;
// Symmetric quantization levels are {-3, -1, +1, +3} * scale, so the largest
// coordinate of a sub-block maps exactly and `kSparseLevels` is its multiplier.
inline constexpr int kSparseLevels = 3;
// Always-on pages: page 0 (the attention sink) and the query's own page plus
// the one before it.
inline constexpr int kSparseSinkPages = 1;
inline constexpr int kSparseRecentPages = 2;
// Selected pages per decode row and KV head, the always-on ones included. It
// is the attention kernel's split capacity (kMaxSplits = 128) minus three, so a
// row's selected pages never exceed the partials it has room for.
inline constexpr int kSparseTopPages = 125;
// Largest page count the selection kernel supports (its per-row score and rank
// arrays live in shared memory), i.e. a 262144-token context.
inline constexpr int kSparseMaxPages = 4096;

// One two-bit sketch of a sub-block's mean key, in the rotated domain.
struct SparseSubSketch {
    // Coordinate d lives in code[d >> 4] at bits 2 * (d & 15); the field is
    // c = (m + 3) / 2 for the level multiplier m in {-3, -1, +1, +3} and the
    // decoded value is (2c - 3) * scale.
    std::uint32_t code[kSparseCodes];
    // max|rotated| / 3, so a decoded coordinate differs from the input by at
    // most one scale. Zero for an all-zero sub-block.
    float scale;
};
static_assert(sizeof(SparseSubSketch) == 36, "the sketch record is read by packed kernels");

// Encodes `mean` (kAttentionHeadSize FP32 coordinates of the sub-block mean key,
// in the ring's own domain): rotate with the normalized WHT-128 the four-bit
// cache uses, then quantize. A zero vector stores scale 0 and digit 1
// everywhere, which decodes to exactly 0.
void sparse_sketch_encode(const float* mean, SparseSubSketch& sketch) noexcept;

// One dequantized coordinate of an encoded sub-block, in the rotated domain.
[[nodiscard]] float sparse_sketch_value(const SparseSubSketch& sketch, int coordinate) noexcept;

// dot(rotated_query, decoded sub-block), with `rotated_query` already in the
// rotated domain (kAttentionHeadSize F32 coordinates).
[[nodiscard]] float sparse_sketch_score(const float* rotated_query,
                                        const SparseSubSketch& sketch) noexcept;

// Always-on page: page 0 and the recent window
// [max(0, own - (kSparseRecentPages - 1)), own], own = position / kSparsePageTokens.
[[nodiscard]] bool sparse_forced_page(int page, int position) noexcept;

// Selected pages for a row at `position`: min(kSparseTopPages, own + 1).
[[nodiscard]] int sparse_selected_count(int position) noexcept;

// The pages a row at `position` attends, ascending.
struct SparseSelection {
    int pages{};
    int list[kSparseTopPages]{};
};

// The selection rule the device kernels implement. `scores[p]` is the sketch
// score of complete page p (< position / kSparsePageTokens) for one KV head;
// entries for incomplete pages are never read. Every always-on page is
// selected, then the best remaining complete pages by score, ties broken by
// the lower page index. Throws std::invalid_argument when `scores` is too
// short for the position.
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
