#include "test.hpp"

#include "strata/models/inkling2/inkling2_prefill_span.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace strata::inkling2;

constexpr double kMiB = 1048576.0;

PrefillSpanPlan plan(std::uint32_t chunk, std::uint32_t span, std::uint32_t context) {
    const auto result = plan_prefill_span({chunk, span, context});
    if (!result.ok()) throw std::runtime_error(result.errors.front());
    return result.value;
}

// ---------------------------------------------------------------------------
// A toy model of the runtime's state, driven only by prefill_span_steps().
//
// It keeps exactly the state the real runtime keeps between tiles and visits
// (residual streams, per-visit KV, per-visit conv histories) and nothing that
// is tile-sized. Every per-token computation depends only on that state and
// on the token, as in the real kernels, so two schedules that issue the same
// per-token arguments in any order must produce bit-identical results. The
// test runs the chunked schedule and the span schedule over it and compares
// them bitwise; a deliberately broken schedule must differ, which is what
// gives the comparison its power.
//
// What this pins is the SCHEDULE: which token range each attention and expert
// step covers, in which order, and that the per-visit state (the residual bank
// counter, the KV, the conv histories) is reached identically either way. The
// counter rule itself — attention inputs use the pre-visit counter, while the
// FFN input and the MoE use it after the visit's save — is a property of the
// device code, so the CUDA runtime test is what exercises it end to end.
// ---------------------------------------------------------------------------
struct ToyEngine {
    static constexpr int kHidden = 2;
    static constexpr int kVisits = kAttentionVisits;
    static constexpr int kSaved = 4;   // residual blocks kept, as in the runtime
    static constexpr int kExtent = 5;  // slide-window extent of the toy attention

    using Row = std::array<double, kHidden>;

    explicit ToyEngine(int context)
        : cur(static_cast<std::size_t>(context)), branch(static_cast<std::size_t>(context)),
          blocks(kSaved, std::vector<Row>(static_cast<std::size_t>(context))),
          keys(kVisits, std::vector<Row>(static_cast<std::size_t>(context))),
          values(kVisits, std::vector<Row>(static_cast<std::size_t>(context))),
          ffn_history(kVisits, {0.0, 0.0, 0.0}), attn_history(kVisits, {0.0, 0.0, 0.0}),
          embedded(static_cast<std::size_t>(context), 0) {}

    std::vector<Row> cur;      // current residual stream
    std::vector<Row> branch;   // visit output before the residual update
    std::vector<std::vector<Row>> blocks;  // saved residual blocks, oldest first
    std::array<int, kVisits> ffn_streams{};  // counter the FFN input of each visit sees
    std::vector<std::vector<Row>> keys;     // [visit][position]
    std::vector<std::vector<Row>> values;   // [visit][position]
    std::vector<std::array<double, 3>> ffn_history;
    std::vector<std::array<double, 3>> attn_history;
    std::vector<char> embedded;
    int saved{};
    int last_attention_visit{-1};
    long long attention_calls{};
    long long expert_calls{};

    static double weight(int visit, int index) {
        return 0.5 + 0.25 * std::sin(0.7 * visit + 1.3 * index) + 0.125 * std::cos(0.11 * index * visit);
    }

    // Stream mix: blend the saved blocks (newest first, as the runtime orders
    // them) with the current stream, weighted by a per-visit query.
    // Bounded blend weights (1 + tanh) keep the toy well-conditioned; only the
    // order of the operations, not the arithmetic form, is under test.
    //
    // `streams` is how many saved blocks the mix sees: the visit's attention
    // input uses the counter as of the visit's start, the FFN input, the MoE
    // and the output norm use it AFTER this visit's bank save, exactly as
    // Inkling2Runtime::forward orders them for one chunk.
    Row mix(int visit, int streams, std::size_t position, int query) const {
        Row out{};
        double total = 0.0;
        const int count = streams + 1;
        for (int s = 0; s < count; ++s) {
            const Row& source = s == streams ? cur[position]
                                             : blocks[static_cast<std::size_t>(streams - 1 - s)][position];
            double score = 0.0;
            for (int i = 0; i < kHidden; ++i) score += source[static_cast<std::size_t>(i)] * weight(visit, 4 * query + i);
            const double p = 1.0 + 0.5 * std::tanh(score);
            total += p;
            out[static_cast<std::size_t>(query)] += p * source[static_cast<std::size_t>(query)];
        }
        out[static_cast<std::size_t>(query)] /= total;
        return out;
    }

    void attention(int visit, int position, int tokens, bool last_tile, bool broken = false) {
        ++attention_calls;
        // Visits 18..41 are the loop's message visits; the first of each pass
        // restarts the residual bank from B0 and resets `saved` to one, exactly
        // as Inkling2Runtime::forward does.
        const bool messages = visit >= 18 && visit < 42;
        const bool restart = messages && (visit == 18 || visit == 30);
        // The bank shift, `saved` and the residual update are per VISIT; only
        // the token rows they touch are per tile. Getting this wrong is what a
        // tiled visit loop can silently do, so the toy counts it explicitly.
        const bool first_tile = last_attention_visit != visit;
        last_attention_visit = visit;
        if (first_tile && restart) saved = 1;
        const bool block_start = visit % 6 == 0;
        for (int t = 0; t < tokens; ++t) {
            const auto p = static_cast<std::size_t>(position + t);
            const Row q = mix(visit, saved, p, 0);  // the visit's attention inputs
            Row k = mix(visit, saved, p, 1);
            Row v = mix(visit, saved, p, 0);
            // The per-visit short convolution over the token axis.
            auto& history = attn_history[static_cast<std::size_t>(visit)];
            for (int i = 0; i < kHidden; ++i) {
                k[static_cast<std::size_t>(i)] = k[static_cast<std::size_t>(i)] * 0.5 + history[static_cast<std::size_t>(i)] * 0.5;
            }
            history = {k[0], k[1], v[0]};
            keys[static_cast<std::size_t>(visit)][p] = k;
            values[static_cast<std::size_t>(visit)][p] = v;
            const int oldest = std::max(0, position + t - kExtent + 1);
            double denominator = 0.0;
            Row accum{};
            for (int key = oldest; key <= position + t; ++key) {
                double score = 0.0;
                for (int i = 0; i < kHidden; ++i) {
                    score += q[static_cast<std::size_t>(i)] * keys[static_cast<std::size_t>(visit)][static_cast<std::size_t>(key)][static_cast<std::size_t>(i)];
                }
                const double p_weight = 1.0 + 0.5 * std::tanh(score);
                denominator += p_weight;
                for (int i = 0; i < kHidden; ++i) {
                    accum[static_cast<std::size_t>(i)] += p_weight * values[static_cast<std::size_t>(visit)][static_cast<std::size_t>(key)][static_cast<std::size_t>(i)];
                }
            }
            for (int i = 0; i < kHidden; ++i) branch[p][static_cast<std::size_t>(i)] = accum[static_cast<std::size_t>(i)] / denominator;
        }
        // The runtime's residual bookkeeping, per visit: a block-start visit
        // saves the incoming stream and replaces it, every other visit adds.
        for (int t = 0; t < tokens; ++t) {
            const auto p = static_cast<std::size_t>(position + t);
            if (block_start && saved < kSaved) {
                blocks[static_cast<std::size_t>(saved)][p] = cur[p];
                if (broken && !restart) {
                    // The mutation: read the block output before it is written.
                    for (int i = 0; i < kHidden; ++i) branch[p][static_cast<std::size_t>(i)] += cur[p][static_cast<std::size_t>(i)];
                }
                // A damped residual keeps the toy bounded over 48 visits; the
                // real runtime's mix is bounded by construction.
                for (int i = 0; i < kHidden; ++i) {
                    cur[p][static_cast<std::size_t>(i)] = 0.5 * cur[p][static_cast<std::size_t>(i)] +
                                                          0.5 * branch[p][static_cast<std::size_t>(i)];
                }
            } else {
                for (int i = 0; i < kHidden; ++i) {
                    cur[p][static_cast<std::size_t>(i)] += 0.1 * branch[p][static_cast<std::size_t>(i)];
                }
            }
        }
        // The bank counter and its swap are per VISIT: the runtime advances
        // them after the visit's last tile, so every tile of the visit mixes
        // the same attention inputs. Advancing per tile would mix one stream
        // too many from the second tile on. The FFN input, the MoE and the
        // output norm see the counter AFTER this visit's save, so record that
        // count here for expert().
        ffn_streams[static_cast<std::size_t>(visit)] = saved + (block_start ? 1 : 0);
        if (block_start && last_tile) ++saved;
    }

    void expert(int visit, int position, int tokens) {
        ++expert_calls;
        auto& history = ffn_history[static_cast<std::size_t>(visit)];
        const int streams = ffn_streams[static_cast<std::size_t>(visit)];
        for (int t = 0; t < tokens; ++t) {
            const auto p = static_cast<std::size_t>(position + t);
            const Row x = mix(visit, streams, p, 0);
            Row y{};
            for (int i = 0; i < kHidden; ++i) {
                const double gate = std::tanh(weight(visit, 64 + i) * x[static_cast<std::size_t>(i)]);
                y[static_cast<std::size_t>(i)] = gate * std::sin(1.0 + history[static_cast<std::size_t>(i)]);
            }
            history = {y[0], y[1], x[0]};
            for (int i = 0; i < kHidden; ++i) cur[p][static_cast<std::size_t>(i)] += 0.1 * y[static_cast<std::size_t>(i)];
        }
    }

    // Executes one forward's steps. `broken` perturbs the attention residual
    // so the equivalence check is shown to be able to fail.
    void run(const PrefillSpanPlan& span_plan, int position, int tokens, bool broken = false) {
        const auto steps = prefill_span_steps(span_plan, position, tokens);
        if (!steps.ok()) throw std::runtime_error(steps.errors.front());
        // The embedding is the only input: one deterministic value per token,
        // written once per position whichever schedule reaches it first.
        for (int t = 0; t < tokens; ++t) {
            const auto p = static_cast<std::size_t>(position + t);
            if (embedded[p]) continue;
            for (int i = 0; i < kHidden; ++i) cur[p][static_cast<std::size_t>(i)] = weight(1000 + i, position + t);
            embedded[p] = 1;
        }
        saved = 0;
        last_attention_visit = -1;
        for (std::size_t i = 0; i < steps.value.size(); ++i) {
            const auto& step = steps.value[i];
            if (step.stage == PrefillSpanStage::Attention) {
                const bool last_tile = i + 1 == steps.value.size() ||
                                       steps.value[i + 1].stage != PrefillSpanStage::Attention;
                attention(step.visit, step.position, step.tokens, last_tile, broken);
            } else {
                expert(step.visit, step.position, step.tokens);
            }
        }
    }
};

constexpr int kContext = 16;
constexpr int kTokens = 16;

std::vector<ToyEngine::Row> run_schedule(std::uint32_t chunk, std::uint32_t span, bool broken = false,
                                        int total = kTokens) {
    ToyEngine engine(kContext);
    const auto toy = plan(chunk, span, kContext);
    int position = 0;
    while (position < total) {
        const int tokens = std::min<int>(toy.page(), total - position);
        engine.run(toy, position, tokens, broken);
        position += tokens;
    }
    engine.cur.resize(static_cast<std::size_t>(total));
    return engine.cur;
}

}  // namespace

TEST_CASE("Inkling 2 prefill span: plan validation keeps the chunk partition") {
    REQUIRE(plan_prefill_span({1024, 0, 32768}).value.visit_major() == false);
    REQUIRE(plan_prefill_span({1024, 4096, 32768}).value.span == 4096);
    // One chunk per page is the chunked path, not a degenerate page.
    REQUIRE(!plan_prefill_span({1024, 1024, 32768}).value.visit_major());
    // A span must be whole chunks, or the tile partition would move.
    const auto ragged = plan_prefill_span({1024, 1536, 32768});
    REQUIRE(!ragged.ok());
    REQUIRE(ragged.errors.front().find("whole number of chunks") != std::string::npos);
    REQUIRE(!plan_prefill_span({1024, 0, 512}).ok());      // chunk beyond the context
    REQUIRE(!plan_prefill_span({1024, 65536, 131072}).ok());  // beyond the kernel token limit
    REQUIRE(!plan_prefill_span({0, 0, 1024}).ok());
    REQUIRE(!plan_prefill_span({1024, 0, 0}).ok());
}

TEST_CASE("Inkling 2 prefill span: steps issue every tile and the whole page") {
    const auto chunked = plan(1024, 0, 8192);
    const auto single = prefill_span_steps(chunked, 0, 1024);
    REQUIRE(single.ok());
    REQUIRE(single.value.size() == 2 * kAttentionVisits);
    for (int visit = 0; visit < kAttentionVisits; ++visit) {
        REQUIRE((single.value[static_cast<std::size_t>(2 * visit)] ==
                 PrefillSpanStep{PrefillSpanStage::Attention, visit, 0, 1024}));
        REQUIRE((single.value[static_cast<std::size_t>(2 * visit + 1)] ==
                 PrefillSpanStep{PrefillSpanStage::Expert, visit, 0, 1024}));
    }

    const auto span_plan = plan(1024, 4096, 16384);
    const auto steps = prefill_span_steps(span_plan, 4096, 4096);
    REQUIRE(steps.ok());
    // Per visit: one attention step per tile, then one expert step for the page.
    REQUIRE(steps.value.size() == kAttentionVisits * 5);
    for (int visit = 0; visit < kAttentionVisits; ++visit) {
        const auto base = static_cast<std::size_t>(visit * 5);
        for (int tile = 0; tile < 4; ++tile) {
            REQUIRE((steps.value[base + static_cast<std::size_t>(tile)] ==
                     PrefillSpanStep{PrefillSpanStage::Attention, visit, 4096 + tile * 1024, 1024}));
        }
        REQUIRE((steps.value[base + 4] == PrefillSpanStep{PrefillSpanStage::Expert, visit, 4096, 4096}));
    }
    // The tail page keeps the chunk boundaries of the chunked path.
    const auto tail = prefill_span_steps(span_plan, 8192, 900);
    REQUIRE(tail.ok());
    REQUIRE(tail.value.front().tokens == 900);
    REQUIRE(tail.value[1] == (PrefillSpanStep{PrefillSpanStage::Expert, 0, 8192, 900}));
    // Any start position works: both paths step by chunk from it, so a prefix
    // reuse suffix or a restored snapshot keeps the chunked partition.
    const auto offset_page = prefill_span_steps(span_plan, 100, 2048);
    REQUIRE(offset_page.ok());
    REQUIRE(offset_page.value.front().position == 100);
    REQUIRE(offset_page.value.front().tokens == 1024);
    REQUIRE(offset_page.value[1] == (PrefillSpanStep{PrefillSpanStage::Attention, 0, 1124, 1024}));
    REQUIRE(offset_page.value[2] == (PrefillSpanStep{PrefillSpanStage::Expert, 0, 100, 2048}));
    REQUIRE(!prefill_span_steps(span_plan, 0, 8192).ok());
    REQUIRE(!prefill_span_steps(chunked, 0, 0).ok());
}

TEST_CASE("Inkling 2 prefill span: chunked and span schedules are bit-identical") {
    const auto chunked_run = run_schedule(4, 0);
    const auto span_run = run_schedule(4, 8);
    REQUIRE(chunked_run.back()[0] != 0.0);  // the toy is not degenerate
    REQUIRE(chunked_run.size() == span_run.size());
    for (std::size_t position = 0; position < chunked_run.size(); ++position) {
        if (chunked_run[position] != span_run[position]) {
            std::cout << "first difference at token " << position << ": chunked="
                      << chunked_run[position][0] << ',' << chunked_run[position][1] << " span="
                      << span_run[position][0] << ',' << span_run[position][1] << '\n';
        }
        for (int i = 0; i < ToyEngine::kHidden; ++i) {
            REQUIRE(chunked_run[position][static_cast<std::size_t>(i)] ==
                    span_run[position][static_cast<std::size_t>(i)]);
        }
    }
    // A prompt that ends inside a page, and a page of three tiles, must match
    // the chunked partition too (the tail keeps the chunk boundaries).
    for (const auto& [chunk, span, total] : {std::array<int, 3>{4, 8, 14}, std::array<int, 3>{4, 12, 14},
                                             std::array<int, 3>{4, 8, 6}}) {
        const auto a = run_schedule(static_cast<std::uint32_t>(chunk), 0, false, total);
        const auto b = run_schedule(static_cast<std::uint32_t>(chunk), static_cast<std::uint32_t>(span), false,
                                    total);
        REQUIRE(a.size() == b.size());
        for (std::size_t position = 0; position < a.size(); ++position) {
            for (int i = 0; i < ToyEngine::kHidden; ++i) {
                REQUIRE(a[position][static_cast<std::size_t>(i)] == b[position][static_cast<std::size_t>(i)]);
            }
        }
    }
    // The comparison has to be able to fail: a schedule that folds the
    // residual in the wrong order must not match.
    const auto broken_run = run_schedule(4, 8, /*broken=*/true);
    bool differs = false;
    for (std::size_t position = 0; position < broken_run.size() && !differs; ++position) {
        for (int i = 0; i < ToyEngine::kHidden; ++i) {
            differs = differs || broken_run[position][static_cast<std::size_t>(i)] !=
                                     span_run[position][static_cast<std::size_t>(i)];
        }
    }
    REQUIRE(differs);
}

TEST_CASE("Inkling 2 prefill span: cost model matches docs/models/inkling2-prefill-span.md") {
    const auto chunked = plan(1024, 0, 32768);
    const auto span = plan(1024, 4096, 32768);
    const auto footprint_chunked = prefill_span_footprint(chunked);
    const auto footprint_span = prefill_span_footprint(span);
    std::cout << "footprint chunked MiB: stream=" << static_cast<double>(footprint_chunked.stream_bytes) / kMiB
              << " tile=" << static_cast<double>(footprint_chunked.tile_bytes) / kMiB
              << " attention=" << static_cast<double>(footprint_chunked.attention_bytes) / kMiB
              << " total=" << static_cast<double>(footprint_chunked.total_bytes()) / kMiB << '\n';
    std::cout << "footprint span4096 MiB: stream=" << static_cast<double>(footprint_span.stream_bytes) / kMiB
              << " tile=" << static_cast<double>(footprint_span.tile_bytes) / kMiB
              << " attention=" << static_cast<double>(footprint_span.attention_bytes) / kMiB
              << " total=" << static_cast<double>(footprint_span.total_bytes()) / kMiB << '\n';
    // Pinned host staging of the route log scales with the page too.
    REQUIRE(footprint_chunked.pinned_route_bytes == 1024ULL * kAttentionVisits * kMoeTop * sizeof(std::int32_t));
    REQUIRE(footprint_span.pinned_route_bytes == 4 * footprint_chunked.pinned_route_bytes);
    // Attention scratch and KV do not scale with the span.
    REQUIRE(footprint_span.attention_bytes == footprint_chunked.attention_bytes);
    REQUIRE(footprint_span.tile_bytes == footprint_chunked.tile_bytes);
    REQUIRE(footprint_span.stream_bytes == 4 * footprint_chunked.stream_bytes);
    REQUIRE(footprint_span.total_bytes() < 4 * footprint_chunked.total_bytes());
    // Raising the chunk instead would also quadruple the attention scratch.
    const auto wide = plan_prefill_span({4096, 0, 32768});
    REQUIRE(wide.ok());
    // The KV cache dominates it, so a 4x chunk only grows it by the sliding
    // rings and the 4x scratch.
    REQUIRE(prefill_span_footprint(wide.value).attention_bytes >
            footprint_chunked.attention_bytes + 1024ULL * 1024 * 1024);

    // Expert traffic is the quantity a span amortizes.
    const double chunked_bytes = prefill_span_expert_bytes_per_token(chunked, 0.5);
    const double span_bytes = prefill_span_expert_bytes_per_token(span, 0.5);
    REQUIRE(chunked_bytes > 0.0);
    REQUIRE_NEAR(span_bytes, chunked_bytes / 4.0, 1.0);
    REQUIRE(prefill_span_expert_bytes_per_token(chunked, 1.0) == 0.0);
    std::cout << "expert MiB/token at 50% hit: chunked=" << chunked_bytes / kMiB
              << " span4096=" << span_bytes / kMiB << '\n';
    std::uint64_t visit_bytes = 0;
    for (int visit = 0; visit < kAttentionVisits; ++visit) {
        visit_bytes += prefill_span_visit_expert_bytes(visit);
    }
    // 20 NVFP4 blocks (12 of them looped three times) and four Q5_K/Q8_0.
    std::cout << "all-miss expert bytes per page visit sum=" << visit_bytes << '\n';
    // 44 NVFP4 visits (incl. the twelve looped blocks three times) and four
    // Q5_K/Q8_0 visits, 128 records each: 28,538,044,416 bytes.
    REQUIRE(visit_bytes == 28538044416ULL);

    // Steady-state arithmetic that the design document quotes.
    const double flops = prefill_span_flops_per_token(span, 4096);
    std::cout << "flops/token at position 4096: " << flops / 1e9 << " GFLOP\n";
    REQUIRE(flops > 8.0e9 && flops < 12.0e9);
    REQUIRE(prefill_span_flops_per_token(span, 8192) > flops);
}
