#include "strata/models/inkling2/inkling2_prefill_span.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::inkling2 {
namespace {

// The attention object's own layout (src/models/inkling2/inkling2_attention.cu).
constexpr int kKv = kAttentionKvHeads * kAttentionHeadSize;   // 1024
constexpr int kEmb = kAttentionEmbedding;                     // 2304
constexpr int kQ = kAttentionHeads * kAttentionHeadSize;      // 3072
constexpr int kHeads = kAttentionHeads;
constexpr int kRel = kAttentionRelative;
constexpr int kDyn = kAttentionKvHeads * 4;
constexpr int kTable = kAttentionExtent + 1;
constexpr int kSplitStride = kAttentionHeadSize + 2;          // 130
constexpr int kMaxSplits = 1024 / kAttentionKvHeads;          // 128
constexpr int kHistoryFloats = 3 * (2 * kKv + kEmb);          // per visit

// Expert storage. Every Mini expert record is one gate/up matrix plus one
// down matrix; the block's format decides the per-value byte counts.
constexpr std::uint64_t kNvfp4Values = 64;
constexpr std::uint64_t kNvfp4Bytes = 36;
constexpr std::uint64_t kQ5KValues = 256;
constexpr std::uint64_t kQ5KBytes = 176;
constexpr std::uint64_t kQ8_0Values = 32;
constexpr std::uint64_t kQ8_0Bytes = 34;
constexpr std::uint32_t kNvfp4Blocks = 20;  // physical blocks 0..19

// Mini visit order (physical_block): a six-visit prelude, three passes over
// the twelve-block core, then a six-visit coda.
int physical_block(int visit) {
    constexpr int core_begin = 6;
    constexpr int core_length = 12;  // kMoeCoreEnd - kMoeCoreBegin
    constexpr int loops = 3;
    if (visit < core_begin) return visit;
    const int in_core = visit - core_begin;
    if (in_core < core_length * loops) return core_begin + in_core % core_length;
    return visit - core_length * (loops - 1);
}

std::uint64_t expert_record_bytes(int block) {
    const std::uint64_t gate_up = static_cast<std::uint64_t>(2) * kMoeIntermediate * kMoeHidden;
    const std::uint64_t down = static_cast<std::uint64_t>(kMoeHidden) * kMoeIntermediate;
    if (block < static_cast<int>(kNvfp4Blocks)) {
        return gate_up / kNvfp4Values * kNvfp4Bytes + down / kNvfp4Values * kNvfp4Bytes;
    }
    return gate_up / kQ5KValues * kQ5KBytes + down / kQ8_0Values * kQ8_0Bytes;
}

int visible_keys(int visit, int position) {
    const int keys = position + 1;
    // A full-attention visit is every sixth (is_full in the attention code).
    return (visit + 1) % 6 == 0 ? keys : std::min(keys, kAttentionExtent);
}

std::uint64_t kv_bytes(int context, int chunk) {
    std::uint64_t elements = 0;
    for (int visit = 0; visit < kAttentionVisits; ++visit) {
        // Full visits keep the whole context; slide-window visits keep the
        // window plus enough slack that one tile's append cannot evict a key
        // its own first query rows still see.
        const int slots = (visit + 1) % 6 == 0 ? context : std::min(context, kAttentionExtent + chunk - 1);
        elements += static_cast<std::uint64_t>(slots) * kKv;
    }
    return elements * 2 * sizeof(std::uint16_t);  // FP16 keys and values
}

}  // namespace

ParseResult<PrefillSpanPlan> plan_prefill_span(const PrefillSpanOptions& options) {
    ParseResult<PrefillSpanPlan> result;
    const auto fail = [&result](std::string message) {
        result.errors.push_back(std::move(message));
        return result;
    };
    if (options.context == 0) return fail("Inkling 2 prefill span: context capacity is zero");
    if (options.chunk == 0) return fail("Inkling 2 prefill span: chunk is zero");
    if (options.chunk > options.context) {
        return fail("Inkling 2 prefill span: chunk exceeds the context capacity");
    }
    if (options.chunk > static_cast<std::uint32_t>(kMoeMaxBatch)) {
        return fail("Inkling 2 prefill span: chunk exceeds the kernel token limit");
    }
    if (options.span != 0) {
        if (options.span % options.chunk != 0) {
            return fail("Inkling 2 prefill span: span must be a whole number of chunks, "
                        "or the tile partition would not be the chunk partition");
        }
        if (options.span > options.context) {
            return fail("Inkling 2 prefill span: span exceeds the context capacity");
        }
        if (options.span > static_cast<std::uint32_t>(kMoeMaxBatch)) {
            return fail("Inkling 2 prefill span: span exceeds the kernel token limit");
        }
    }
    result.value = {static_cast<int>(options.chunk), static_cast<int>(options.span),
                    static_cast<int>(options.context)};
    return result;
}

ParseResult<std::vector<PrefillSpanStep>> prefill_span_steps(const PrefillSpanPlan& plan,
                                                            int position, int tokens) {
    ParseResult<std::vector<PrefillSpanStep>> result;
    const auto fail = [&result](std::string message) {
        result.errors.push_back(std::move(message));
        return result;
    };
    if (plan.chunk <= 0 || plan.context <= 0 || plan.span < 0) {
        return fail("Inkling 2 prefill span: invalid plan");
    }
    if (tokens <= 0 || tokens > plan.page()) {
        return fail("Inkling 2 prefill span: forward length is not a page");
    }
    if (position < 0 || position % plan.chunk != 0 || tokens > plan.context - position) {
        return fail("Inkling 2 prefill span: forward position is not on a chunk boundary "
                    "or exceeds the context");
    }
    auto& steps = result.value;
    if (!plan.visit_major()) {
        steps.reserve(2 * kAttentionVisits);
        for (int visit = 0; visit < kAttentionVisits; ++visit) {
            steps.push_back({PrefillSpanStage::Attention, visit, position, tokens});
            steps.push_back({PrefillSpanStage::Expert, visit, position, tokens});
        }
        return result;
    }
    for (int visit = 0; visit < kAttentionVisits; ++visit) {
        for (int offset = 0; offset < tokens; offset += plan.chunk) {
            const int length = std::min(plan.chunk, tokens - offset);
            steps.push_back({PrefillSpanStage::Attention, visit, position + offset, length});
        }
        steps.push_back({PrefillSpanStage::Expert, visit, position, tokens});
    }
    return result;
}

PrefillSpanFootprint prefill_span_footprint(const PrefillSpanPlan& plan) {
    PrefillSpanFootprint footprint;
    if (plan.chunk <= 0) return footprint;
    const auto rows = static_cast<std::uint64_t>(plan.rows());
    const auto chunk = static_cast<std::uint64_t>(plan.chunk);
    constexpr std::uint64_t float_bytes = sizeof(float);
    const std::uint64_t stream_floats =
        static_cast<std::uint64_t>(kPrefillStreamRows) * kMoeHidden +      // residual streams
        kMoeHidden +                                                      // normalized FFN input
        kMoeExperts +                                                     // router logits
        kMoeTop +                                                         // router weights
        static_cast<std::uint64_t>(kMoeTop) * kMoeIntermediate +          // expert situs
        static_cast<std::uint64_t>(kMoeTop) * kMoeHidden +                // expert downs
        1;                                                                // token ids
    footprint.stream_bytes = rows * stream_floats * float_bytes +
                             rows * kPrefillRouteIntsPerToken * sizeof(std::int32_t);
    footprint.pinned_route_bytes = rows * kPrefillRouteIntsPerToken * sizeof(std::int32_t);
    const std::uint64_t tile_floats =
        static_cast<std::uint64_t>(kPrefillTileRows) * kMoeHidden +       // attention/loop scratch
        3 * 64;                                                           // loop controller ranks
    footprint.tile_bytes = chunk * tile_floats * float_bytes;
    const std::uint64_t scratch_per_token =
        4 * kEmb + 4 * kQ + 4 * kKv + kHeads * (kRel + 1 + kTable) + 2 * kDyn;
    footprint.attention_bytes =
        kv_bytes(plan.context, plan.chunk) +
        (static_cast<std::uint64_t>(chunk) * scratch_per_token +
         std::max<std::uint64_t>(chunk, kMaxSplits) * kHeads * kSplitStride) * float_bytes +
        static_cast<std::uint64_t>(kHistoryFloats) * kAttentionVisits * float_bytes +
        kAttentionVisits * sizeof(int);
    return footprint;
}

std::uint64_t prefill_span_visit_expert_bytes(int visit) {
    if (visit < 0 || visit >= kAttentionVisits) return 0;
    return static_cast<std::uint64_t>(kMoeExperts) * expert_record_bytes(physical_block(visit));
}

double prefill_span_expert_bytes_per_token(const PrefillSpanPlan& plan, double vram_hit_rate) {
    if (plan.chunk <= 0) return 0.0;
    const double hit = std::clamp(vram_hit_rate, 0.0, 1.0);
    double misses = 0.0;
    for (int visit = 0; visit < kAttentionVisits; ++visit) {
        misses += static_cast<double>(prefill_span_visit_expert_bytes(visit));
    }
    return misses * (1.0 - hit) / static_cast<double>(plan.page());
}

double prefill_span_flops_per_token(const PrefillSpanPlan& plan, int position) {
    (void)plan;
    if (position < 0) return 0.0;
    const double hidden = kMoeHidden;
    const double intermediate = kMoeIntermediate;
    // Expert gate/up/down, eight routed experts, and the router.
    const double experts = static_cast<double>(kMoeTop) * (3.0 * intermediate * hidden) * 2.0;
    const double router = hidden * kMoeExperts * 2.0;
    // Q, K, V, relative, gate, sink and the two dynamic taps, then the output.
    const double attention_projections =
        (static_cast<double>(kQ) + 2.0 * kKv + kHeads * kRel + kQ + kHeads + 2.0 * kDyn) * hidden * 2.0 +
        static_cast<double>(kEmb) * kQ * 2.0;
    double total = static_cast<double>(kAttentionVisits) *
                   (experts + router + attention_projections);
    for (int visit = 0; visit < kAttentionVisits; ++visit) {
        // One multiply-accumulate for q.k and one for p.v per head and key.
        total += static_cast<double>(kHeads) *
                 static_cast<double>(visible_keys(visit, position)) *
                 (static_cast<double>(kAttentionHeadSize) * 2.0) * 2.0;
    }
    return total;
}

}  // namespace strata::inkling2
