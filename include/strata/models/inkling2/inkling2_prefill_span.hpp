#pragma once

// Host-side planning for Inkling 2's visit-major prompt prefill (a "span").
//
// The default prefill path runs all 48 logical visits over `chunk` prompt
// tokens at a time. Each visit reads every expert record it routes to from
// host RAM once, so one expert record serves `chunk` tokens. A span prefill
// runs all 48 visits over `span` tokens (a whole number of chunks): the tile
// loop moves inside the visit loop and the expert projection covers the whole
// span, so the same record serves `span` tokens instead of `chunk`. Only the
// per-token residual streams (and the per-visit KV cache and short-conv
// histories, which already live across forwards) are carried between visits;
// the attention, loop-message and MoE scratch stay tile-sized.
//
// Exactness contract: the tile is the chunk. Every span is a whole number of
// chunks, so the tile partition of a prompt is exactly the chunked partition.
// Each per-tile and per-token operation is then issued with the same
// arguments, in the same order, as in the chunked path, and the two paths
// produce bit-identical logits. Nothing in this file may reintroduce a
// token-count-dependent kernel choice for the pieces that must stay identical
// (attention splits, router, per-route expert dots, combine order).
//
// This header is the arithmetic behind docs/models/inkling2-prefill-span.md:
// the runtime validates options with it and the tests pin the cost model.

#include "strata/models/inkling2/inkling2_attention.hpp"
#include "strata/models/inkling2/inkling2_moe.hpp"
#include "strata/platform/result.hpp"

#include <cstdint>
#include <vector>

namespace strata::inkling2 {

// Device buffers that must scale with the prefill page, in units of rows
// (`span` for a span plan, `chunk` for the chunked path):
//   current, attention branch, bank_first, bank_last, and the four saved
//   residual blocks.
inline constexpr int kPrefillStreamRows = 8;
// Buffers that stay tile-sized because they are consumed within one tile:
//   Q/K/V attention inputs (3), loop messages for K/V (4, two streams each),
//   loop controllers (3) and the attention output (1).
inline constexpr int kPrefillTileRows = 11;
// Per-token cost of the 48-row route log ([visit][token][top-k]).
inline constexpr int kPrefillRouteIntsPerToken = kAttentionVisits * kMoeTop;
// Extra KV ring slots a slide-window visit needs so a tile's own K/V append
// cannot evict a key its first query rows still see (see the attention
// implementation).
inline constexpr int kPrefillAttentionRingSlack = 1024 - 1;

struct PrefillSpanOptions {
    std::uint32_t chunk{1024};  // tile: attention and KV-append granularity
    std::uint32_t span{};       // 0: chunked path; else a whole number of chunks
    std::uint32_t context{};    // sequence capacity
};

struct PrefillSpanPlan {
    int chunk{};
    int span{};     // 0 for the chunked path
    int context{};

    // A page of one chunk is the chunked path: same tile, same order.
    [[nodiscard]] bool visit_major() const noexcept { return span > chunk; }
    // Rows of the buffers that scale with the page.
    [[nodiscard]] int rows() const noexcept { return page(); }
    // Tokens of one page handed to the device in one forward.
    [[nodiscard]] int page() const noexcept { return span > chunk ? span : chunk; }
};

// Rejects a span that is not a whole number of chunks (it would shift the
// chunk partition and break exactness), a span beyond the context, or sizes
// the kernels cannot address. A zero span selects the chunked path.
[[nodiscard]] ParseResult<PrefillSpanPlan> plan_prefill_span(const PrefillSpanOptions& options);

enum class PrefillSpanStage {
    Attention,  // one visit's attention for one tile
    Expert,     // one visit's router, expert projection and combine for the page
};

struct PrefillSpanStep {
    PrefillSpanStage stage{};
    int visit{};     // 0..47, execution order
    int position{};  // absolute position of the step's first token
    int tokens{};    // rows the step covers

    friend bool operator==(const PrefillSpanStep&, const PrefillSpanStep&) = default;
};

// The issue order of one forward for `tokens` tokens starting at `position`,
// which must be a whole number of tiles (a chunked page: all 48 visits per
// chunk, attention then experts; a span page: per visit, every tile's
// attention and then the experts for the whole page).
[[nodiscard]] ParseResult<std::vector<PrefillSpanStep>> prefill_span_steps(
    const PrefillSpanPlan& plan, int position, int tokens);

// Device bytes of a plan. `stream_bytes` and `tile_bytes` are the runtime's
// scratch; `attention_bytes` is the attention object's KV cache, conv history
// and shared scratch. The chunked path is plan with span == 0.
struct PrefillSpanFootprint {
    std::uint64_t stream_bytes{};
    std::uint64_t tile_bytes{};
    std::uint64_t attention_bytes{};
    [[nodiscard]] std::uint64_t total_bytes() const noexcept {
        return stream_bytes + tile_bytes + attention_bytes;
    }
};

[[nodiscard]] PrefillSpanFootprint prefill_span_footprint(const PrefillSpanPlan& plan);

// Resident expert bytes read for one visit when every routed expert record is
// a miss: 128 records of the physical block the visit's weights live in.
[[nodiscard]] std::uint64_t prefill_span_visit_expert_bytes(int visit);

// Host-to-device expert bytes per prompt token of one page, at a steady-state
// VRAM hit rate over routed uses. This is the quantity a span amortizes; it
// does not include the resident path.
[[nodiscard]] double prefill_span_expert_bytes_per_token(const PrefillSpanPlan& plan,
                                                         double vram_hit_rate);

// Multiply-accumulate work per prompt token at `position`: the 48 visits'
// expert projections, routers and attention projections, plus the attention
// score/value products over the keys each visit can see.
[[nodiscard]] double prefill_span_flops_per_token(const PrefillSpanPlan& plan, int position);

}  // namespace strata::inkling2
