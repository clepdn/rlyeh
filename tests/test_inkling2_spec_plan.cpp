#include "test.hpp"

#include "../src/models/inkling2/inkling2_sequence.hpp"

#include "strata/models/inkling2/inkling2_moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

// The speculative draft width (SpeculationPlan in inkling2_sequence.hpp) is host
// code: it decides, from measured rates, how many drafts a block proposes and
// when to fall back to plain appends. These cases drive it with synthetic timings
// so the "never worse than plain decode" property is checked without a model.
namespace {

using namespace strata::inkling2;

// A cost model with the shape measured on the RTX 2080 SUPER (one decode step
// 31.5 ms; a verify of n rows 16.1 + 15.4 n ms, which is 31.5 / 52.8 / 88.6 / 139
// for 1 / 2 / 4 / 8 rows) and a 9 ms draft.
struct Timing {
    double decode_ms{31.5};
    double draft_ms{9.0};
    double verify_fixed_ms{16.1};
    double verify_row_ms{15.4};
    // A plain append that follows a block: the block's expert reads evicted the
    // arena, so this step is slower than decode. It is what made the plan keep
    // running losing blocks (docs/models/inkling2-mtp.md, "Round 5").
    double disturbed_ms{46.0};

    [[nodiscard]] double verify_ms(int rows) const noexcept {
        return verify_fixed_ms + verify_row_ms * static_cast<double>(rows);
    }
};

struct Run {
    std::size_t tokens{};
    double elapsed_ms{};
};

// Decodes `tokens` tokens through the plan, `landed_of` deciding how many of a
// block's proposals the target accepts (it is called with the proposal count).
template <typename Landed>
Run simulate(SpeculationPlan plan, const Timing& timing, std::size_t tokens, Landed landed_of) {
    Run run;
    bool previous_plain = true;
    while (run.tokens < tokens) {
        const auto remaining = static_cast<std::uint32_t>(tokens - run.tokens);
        const int proposable = plan.drafts(static_cast<int>(run.tokens), remaining + 1);
        if (proposable == 0) {
            // The first append after a block pays for the block's churn.
            const double step_ms = previous_plain ? timing.decode_ms : timing.disturbed_ms;
            run.elapsed_ms += step_ms;
            run.tokens += 1;
            plan.observe_plain(step_ms, previous_plain);
            previous_plain = true;
            continue;
        }
        const int landed = std::min<int>(proposable, landed_of(proposable, run.tokens));
        const double spent = timing.draft_ms + timing.verify_ms(proposable + 1);
        run.elapsed_ms += spent;
        run.tokens += static_cast<std::size_t>(1 + landed);
        plan.observe_block(proposable, landed, timing.draft_ms, timing.verify_ms(proposable + 1), 0.0);
        previous_plain = false;
    }
    return run;
}

}  // namespace

TEST_CASE("Inkling 2 speculation plan calibrates a plain decode step first") {
    SpeculationPlan plan;
    const Timing timing;
    // Nothing is proposed before the calibration appends have measured a plain
    // step: a block is only worth it if the rate it must beat is known.
    REQUIRE(plan.drafts(0, 64U) == 0);
    for (int i = 0; i < SpeculationPlan::kCalibration - 1; ++i) {
        plan.observe_plain(timing.decode_ms, true);
        REQUIRE(plan.drafts(0, 64U) == 0);
    }
    plan.observe_plain(timing.decode_ms, true);
    REQUIRE(plan.drafts(0, 64U) == 2);
    REQUIRE(std::abs(plan.plain_ms - timing.decode_ms) < 1e-9);
}

TEST_CASE("Inkling 2 speculation plan backs off to plain appends and probes again") {
    SpeculationPlan plan;
    const Timing timing;
    for (int i = 0; i < SpeculationPlan::kCalibration; ++i) plan.observe_plain(timing.decode_ms, true);
    REQUIRE(plan.drafts(0, 256U) == 2);
    // A marginal block -- one draft of two landed, so two tokens for the cost of a
    // three-row verify -- is a sample, not a rate: the first one keeps the width and
    // a second one backs off. (The whole gain on the tool-style prompt was lost when
    // one marginal block dropped it.)
    plan.observe_block(2, 1, timing.draft_ms, timing.verify_ms(3), 0.0);
    REQUIRE(plan.drafts(0, 256U) == 2);
    plan.observe_block(2, 1, timing.draft_ms, timing.verify_ms(3), 0.0);
    REQUIRE(plan.drafts(0, 256U) == 0);
    // Plain appends accumulate until the probe, which retries with two drafts.
    for (int i = 0; i < SpeculationPlan::kProbeTokens - 1; ++i) {
        plan.observe_plain(timing.decode_ms, true);
        REQUIRE(plan.drafts(0, 256U) == 0);
    }
    plan.observe_plain(timing.decode_ms, true);
    REQUIRE(plan.drafts(0, 256U) == 2);
}

// The baseline a block is measured against has to be a plain step that followed a
// plain step. The append right after a block is slower than decode -- the block's
// expert reads churned the arena -- and counting it let a block that loses 30% per
// token look like a win: on a code prompt at 10k the plan ran 25 of them and the
// turn came out at 0.77x plain decode (docs/models/inkling2-mtp.md, "Round 5").
TEST_CASE("Inkling 2 speculation plan never takes its baseline from a step after a block") {
    SpeculationPlan plan;
    const Timing timing;
    for (int i = 0; i < SpeculationPlan::kCalibration; ++i) plan.observe_plain(timing.decode_ms, true);
    REQUIRE(std::abs(plan.plain_ms - timing.decode_ms) < 1e-9);
    // A losing block, then the disturbed append it leaves behind: the baseline
    // does not move, so the second losing block backs the plan off.
    plan.observe_block(2, 0, timing.draft_ms, timing.verify_ms(3), 0.0);
    plan.observe_plain(timing.disturbed_ms, false);
    REQUIRE(std::abs(plan.plain_ms - timing.decode_ms) < 1e-9);
    plan.observe_block(2, 0, timing.draft_ms, timing.verify_ms(3), 0.0);
    REQUIRE(plan.drafts(0, 256U) == 0);
    // A clean step can only lower the baseline: the first appends of a turn are
    // cold, and a mean of them would be optimistic in the block's favour too.
    plan.observe_plain(20.0, true);
    REQUIRE(std::abs(plan.plain_ms - 20.0) < 1e-9);
    plan.observe_plain(26.0, true);
    REQUIRE(std::abs(plan.plain_ms - 20.0) < 1e-9);
}

// A block that loses a third of a token's cost is not a cold-start sample: waiting
// for a second one doubled the exploration waste on a turn whose drafter never lands
// (prose-10k: two blocks at 0.46x plain cost 6% of a 96-token turn).
TEST_CASE("Inkling 2 speculation plan backs off after one severe block") {
    SpeculationPlan plan;
    const Timing timing;
    for (int i = 0; i < SpeculationPlan::kCalibration; ++i) plan.observe_plain(timing.decode_ms, true);
    REQUIRE(plan.drafts(0, 256U) == 2);
    // lands nothing: one token for a draft plus a three-row verify
    plan.observe_block(2, 0, timing.draft_ms, timing.verify_ms(3), 0.0);
    REQUIRE(plan.drafts(0, 256U) == 0);
}

TEST_CASE("Inkling 2 speculation plan grows on full blocks and stops at the block size") {
    SpeculationPlan plan;
    const Timing timing;
    for (int i = 0; i < SpeculationPlan::kCalibration; ++i) plan.observe_plain(timing.decode_ms, true);
    // A drafter that lands every draft: each block is faster per token, so the
    // width climbs by one per full block and never past the block geometry.
    int last = plan.drafts(0, 4096U);
    for (int i = 0; i < 16; ++i) {
        const int proposed = plan.drafts(0, 4096U);
        plan.observe_block(proposed, proposed, timing.draft_ms, timing.verify_ms(proposed + 1), 0.0);
        const int grown = plan.drafts(0, 4096U);
        REQUIRE(grown >= last);
        REQUIRE(grown <= SpeculationPlan::kMaximum);
        last = grown;
    }
    REQUIRE(plan.drafts(0, 4096U) == SpeculationPlan::kMaximum);
    // The acceptance is an exponential moving average, so it approaches 1.
    REQUIRE(plan.acceptance > 0.99);
}

TEST_CASE("Inkling 2 speculation plan never proposes past the context or a split band") {
    SpeculationPlan plan;
    for (int i = 0; i < SpeculationPlan::kCalibration; ++i) plan.observe_plain(30.0, true);
    for (int i = 0; i < 8; ++i) plan.observe_block(7, 7, 9.0, 130.0, 0.0);
    REQUIRE(plan.drafts(0, 4096U) == SpeculationPlan::kMaximum);
    // The last rows of a prompt: `remaining + 1` is what the caller passes, and a
    // block must not propose more drafts than there are tokens left to emit.
    REQUIRE(plan.drafts(0, 1U) == 0);
    REQUIRE(plan.drafts(0, 3U) == 2);
    // A verify must not straddle a multiple of 8192 positions (the full-attention
    // split shape changes there), so the block shrinks as it approaches one.
    REQUIRE(plan.drafts(8191, 4096U) == 0);
    REQUIRE(plan.drafts(8189, 4096U) == 2);
    REQUIRE(plan.drafts(8192, 4096U) == SpeculationPlan::kMaximum);
}

TEST_CASE("Inkling 2 speculation plan is never much worse than plain decode") {
    const Timing timing;
    // A drafter that lands nothing at all: the plan must find its way back to
    // plain appends and stay near plain cost (the calibration and one probe are
    // the only waste).
    const std::size_t tokens = 400;
    const Run plain_only = simulate(SpeculationPlan{}, timing, tokens, [](int, std::size_t) { return 0; });
    const double plain_ms = static_cast<double>(tokens) * timing.decode_ms;
    std::cout << "  dead drafter: " << plain_only.elapsed_ms << " ms vs plain " << plain_ms << " ms ("
              << (plain_only.elapsed_ms / plain_ms) << "x)\n";
    REQUIRE(plain_only.elapsed_ms < plain_ms * 1.03);

    // A drafter that lands everything: the block rate has to beat plain decode by
    // a wide margin, or the plan would be pointless.
    const Run perfect = simulate(SpeculationPlan{}, timing, tokens,
                                [](int proposed, std::size_t) { return proposed; });
    std::cout << "  perfect drafter: " << perfect.elapsed_ms << " ms vs plain " << plain_ms << " ms ("
              << (plain_ms / perfect.elapsed_ms) << "x faster)\n";
    REQUIRE(perfect.elapsed_ms < plain_ms * 0.75);

    // Half of the drafts land: at the measured costs that is about break-even, so
    // the plan may settle at a small width or fall back; either way it must not
    // cost much more than plain.
    const Run half = simulate(SpeculationPlan{}, timing, tokens,
                             [](int proposed, std::size_t at) {
                                 int landed = 0;
                                 for (int i = 0; i < proposed; ++i) landed += ((at + static_cast<std::size_t>(i)) % 2U) == 0U ? 1 : 0;
                                 return landed;
                             });
    std::cout << "  half landing: " << half.elapsed_ms << " ms vs plain " << plain_ms << " ms ("
              << (plain_ms / half.elapsed_ms) << "x)\n";
    REQUIRE(half.elapsed_ms < plain_ms * 1.03);
}

// The rollback story ("nothing is snapshotted, the rejected rows are never read
// again") rests on every ring being wide enough for a verify's rejected rows. The
// short-conv and FFN post-conv histories are indexed by the absolute position and
// a convolution reads three positions back, so a ring must cover the
// kAttentionDecodeRows - 1 positions a block can consume without keeping, plus
// those three: 4 slots satisfied "a row reads three back" and still let the
// rejections of p+1 and p+2 overwrite the taps of p-3 and p-2 (the identity
// gate's 65/96). Cheap to state, so state it.
TEST_CASE("Inkling 2 speculation: the conv history rings survive a verify's rewind") {
    constexpr int rows = kAttentionDecodeRows;
    REQUIRE(kMoeConvHistory > (rows - 1) + 3);
    REQUIRE(kAttentionHistorySlots > (rows - 1) + 3);
    REQUIRE((kMoeConvHistory & (kMoeConvHistory - 1)) == 0);
    REQUIRE((kAttentionHistorySlots & (kAttentionHistorySlots - 1)) == 0);
}

// STRATA_INKLING2_SPEC_WIDTH pins a width for measurement; nothing may then move
// it, and `drafts` still respects the context and the split band.
TEST_CASE("Inkling 2 speculation: a pinned width keeps every block at that width") {
    SpeculationPlan plan;
    plan.fixed = 3;
    plan.width = 0;
    REQUIRE(plan.drafts(100, 8U) == 3);
    plan.observe_plain(10.0, true);    // would otherwise probe or calibrate
    plan.observe_block(3, 3, 100.0, 100.0, 10.0);  // would otherwise back off
    REQUIRE(plan.width == 0);
    REQUIRE(plan.drafts(100, 8U) == 3);
    REQUIRE(plan.drafts(100, 3U) == 2);           // remaining tokens cap it
    REQUIRE(plan.drafts(8190, 8U) == 1);          // split band caps it
    plan.fixed = 0;
    REQUIRE(plan.drafts(100, 8U) == 0);
}
