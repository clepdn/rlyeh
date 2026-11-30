#include "test.hpp"

#include "strata/models/inkling2/inkling2_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include <cuda_runtime.h>

// The speculative verify step: one forward of a candidate block reports the
// target's logits at every candidate position, the accept rule keeps the
// longest prefix that matches, and a rewind drops the rest. What has to hold is
// that the sequence then continues as if it had consumed only the kept tokens:
// every piece of state a sequence carries is position-addressed, so the only
// thing a rewind has to put back is the position counters.
namespace {

using namespace strata::inkling2;

std::uint32_t argmax(std::span<const float> row) {
    REQUIRE(!row.empty());
    std::uint32_t best = 0;
    for (std::uint32_t i = 1; i < row.size(); ++i) {
        if (row[i] > row[best]) best = i;
    }
    return best;
}

void check(const strata::ValidationResult& result) {
    if (!result.ok()) throw std::runtime_error(result.errors.front());
}

double max_abs_difference(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    double worst = 0;
    for (std::size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::abs(static_cast<double>(a[i]) - b[i]));
    return worst;
}

}  // namespace

// The drafter is conditioned on four taps per position: the residual entering
// visits 5, 23 and 41, and the final normalized hidden. Slot 4 of the runtime's
// tap buffer is the *embedding* stage, which is the one the runtime can recompute
// independently for any token - so it is the check on the whole tap plumbing
// (slot order, row addressing, stride, and the BF16 rounding). If a draft block
// proposes nothing usable, this is the first thing to look at.
TEST_CASE("Inkling 2 runtime: the embedding tap equals the anchor embedding") {
    const char* model = std::getenv("STRATA_INKLING2_GGUF");
    if (model == nullptr || *model == '\0') SKIP("set STRATA_INKLING2_GGUF to run the tap check");
    if (strata::inkling2::MtpDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    if (const char* drafter = std::getenv("STRATA_INKLING2_MTP"); drafter == nullptr || *drafter == '\0') {
        SKIP("set STRATA_INKLING2_MTP to run the tap check");
    }
    RuntimeOptions options{};
    options.context = 64;
    options.chunk = 32;
    options.speculation = true;
    Inkling2Runtime runtime;
    check(runtime.initialize(model, options));
    // A short prompt of ordinary ids: the checker records token ids, so any
    // in-vocabulary sequence exercises the embedding stage.
    std::vector<std::uint32_t> prompt;
    for (std::uint32_t i = 0; i < 8; ++i) prompt.push_back(1000U + i * 7919U % 4096U);
    check(runtime.append(prompt));
    // The slot pitch is the tap buffer's, not the forward's: the device sizes
    // the slots for the prefill page (the chunk), and a short forward only fills
    // the rows it consumed. Reading slot 4 at four *rows* would land inside slot
    // 3 for any chunk wider than the prompt.
    const std::size_t stride = runtime.tap_stride();
    REQUIRE(stride == runtime.tap_rows() * strata::inkling2::kMtpHidden);
    REQUIRE(runtime.tap_last_rows() == prompt.size());
    const std::uint16_t* taps = runtime.taps();
    REQUIRE(taps != nullptr);

    std::uint16_t* anchor = nullptr;
    REQUIRE(cudaMalloc(reinterpret_cast<void**>(&anchor), strata::inkling2::kMtpHidden * sizeof(std::uint16_t)) ==
            cudaSuccess);
    std::vector<std::uint16_t> tap_row(strata::inkling2::kMtpHidden);
    std::vector<std::uint16_t> anchor_row(strata::inkling2::kMtpHidden);
    std::size_t worst = 0;
    for (std::size_t row = 0; row < prompt.size(); ++row) {
        check(runtime.embed_anchor(prompt[row], anchor));
        // Slot 4 is the embedding tap (the runtime's taps are [5][rows][hidden],
        // and `stride` is the buffer's slot pitch).
        REQUIRE(cudaMemcpy(tap_row.data(),
                           taps + 4U * stride + row * strata::inkling2::kMtpHidden,
                           tap_row.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        REQUIRE(cudaMemcpy(anchor_row.data(), anchor, anchor_row.size() * sizeof(std::uint16_t),
                           cudaMemcpyDeviceToHost) == cudaSuccess);
        std::size_t differ = 0;
        for (std::size_t i = 0; i < tap_row.size(); ++i) differ += tap_row[i] != anchor_row[i] ? 1U : 0U;
        std::cout << "  row " << row << ": " << differ << " of " << tap_row.size()
                  << " embedding taps differ from the anchor embedding\n";
        worst = std::max(worst, differ);
    }
    REQUIRE(cudaFree(anchor) == cudaSuccess);
    REQUIRE(worst == 0U);
}

TEST_CASE("Inkling 2 runtime: a verify of a candidate block rewinds to its accepted prefix") {
    const char* model = std::getenv("STRATA_INKLING2_GGUF");
    if (model == nullptr || *model == '\0') {
        SKIP("set STRATA_INKLING2_GGUF to run the Inkling 2 verify/rewind check");
    }
    if (Inkling2Runtime::device_count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    RuntimeOptions options{};
    options.context = 1400;
    options.chunk = 256;
    options.snapshot_gib = 0.0;
    options.speculation = true;
    Inkling2Runtime runtime;
    REQUIRE(runtime.initialize(model, options).ok());
    const std::size_t vocabulary = runtime.logits(0).empty() ? 0U : 0U;
    (void)vocabulary;

    // Long enough that the verify's attention split shape has to be chosen to
    // match a one-token forward's (past 1152 positions the tokens-aware shape
    // would pick a different partition).
    std::vector<std::uint32_t> prompt(1200);
    for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<std::uint32_t>(1 + (i * 7919) % 190000);
    REQUIRE(runtime.append(prompt).ok());
    const auto vocab = runtime.logits().size();
    REQUIRE(vocab > 1000U);

    // Baseline: plain one-token appends, recording the logits each one left.
    constexpr std::size_t steps = 6;
    std::vector<std::uint32_t> greedy;
    std::vector<std::vector<float>> baseline;
    for (std::size_t i = 0; i < steps; ++i) {
        const auto token = argmax(runtime.logits());
        greedy.push_back(token);
        baseline.emplace_back(runtime.logits().begin(), runtime.logits().end());
        REQUIRE(runtime.append(std::span<const std::uint32_t>(&token, 1)).ok());
    }

    // The same prompt, then one verify of the block the target itself would have
    // produced: the candidates are the baseline's own greedy tokens, so every
    // row of the verify should agree with the baseline's argmax.
    REQUIRE(runtime.reset().ok());
    REQUIRE(runtime.append(prompt).ok());
    std::vector<std::uint32_t> candidates{0, 0, 0, 0, 0};
    for (std::size_t i = 0; i + 1 < candidates.size(); ++i) candidates[i] = greedy[i];
    candidates.back() = greedy[4];
    std::vector<float> rows(candidates.size() * vocab);
    check(runtime.verify(candidates, rows));
    REQUIRE(runtime.position() == prompt.size() + candidates.size());

    // Accept the longest prefix of candidates[1..] that the target agrees with,
    // exactly as the runtime's speculation loop does, then rewind to it.
    std::size_t keep = 0;
    while (keep + 1 < candidates.size() &&
           argmax(std::span(rows).subspan(keep * vocab, vocab)) == candidates[keep + 1]) {
        ++keep;
    }
    REQUIRE(keep >= 2U);
    // Verify row i is the logits of position p+i, i.e. the baseline's logits
    // after i+1 appends.
    double worst = 0.0;
    for (std::size_t i = 0; i <= keep; ++i) {
        worst = std::max(worst, max_abs_difference(std::span(rows).subspan(i * vocab, vocab), baseline[i + 1]));
        REQUIRE(argmax(std::span(rows).subspan(i * vocab, vocab)) == argmax(baseline[i + 1]));
    }
    const auto accepted_position = static_cast<std::uint32_t>(prompt.size() + keep + 1);
    check(runtime.rewind(accepted_position, std::span(rows).subspan(keep * vocab, vocab)));
    REQUIRE(runtime.position() == accepted_position);
    REQUIRE(max_abs_difference(runtime.logits(), std::span(rows).subspan(keep * vocab, vocab)) == 0.0);

    // And the sequence continues on the baseline's trajectory: the next greedy
    // token, and the one after it, are the baseline's.
    for (std::size_t i = keep + 1; i < steps; ++i) {
        REQUIRE(argmax(runtime.logits()) == argmax(baseline[i]));
        const auto token = argmax(runtime.logits());
        REQUIRE(runtime.append(std::span<const std::uint32_t>(&token, 1)).ok());
    }
    std::cout << "  verify rows vs one-token logits: worst max-abs " << worst << " over " << (keep + 1)
              << " positions, accepted " << (keep + 1) << " of " << candidates.size() << '\n';
}

TEST_CASE("Inkling 2 runtime: verify and rewind validate their arguments") {
    const char* model = std::getenv("STRATA_INKLING2_GGUF");
    if (model == nullptr || *model == '\0') {
        SKIP("set STRATA_INKLING2_GGUF to run the Inkling 2 verify/rewind check");
    }
    if (Inkling2Runtime::device_count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    RuntimeOptions options{};
    options.context = 32;
    options.chunk = 8;
    options.snapshot_gib = 0.0;
    options.speculation = true;
    options.cpu_threads = 0;
    Inkling2Runtime runtime;
    REQUIRE(runtime.initialize(model, options).ok());
    const std::vector<std::uint32_t> prompt{1, 2, 3, 4};
    REQUIRE(runtime.append(prompt).ok());
    const auto vocab = runtime.logits().size();
    std::vector<float> rows(9 * vocab);
    const std::vector<std::uint32_t> nine(9, 1);
    // Two to eight candidates, and one vocabulary row each.
    REQUIRE(!runtime.verify(std::span(nine).first(1), rows).ok());
    REQUIRE(!runtime.verify(std::span(nine).first(9), rows).ok());
    REQUIRE(!runtime.verify(std::span(nine).first(4), std::span(rows).first(3 * vocab)).ok());
    REQUIRE(runtime.verify(std::span(nine).first(4), std::span(rows).first(4 * vocab)).ok());
    REQUIRE(runtime.position() == prompt.size() + 4);
    // A rewind cannot move forward, and a keep position needs one logits row.
    REQUIRE(!runtime.rewind(static_cast<std::uint32_t>(prompt.size() + 9),
                            std::span(rows).first(vocab)).ok());
    REQUIRE(!runtime.rewind(static_cast<std::uint32_t>(prompt.size() + 2), {}).ok());
    REQUIRE(runtime.rewind(static_cast<std::uint32_t>(prompt.size() + 2), std::span(rows).first(vocab)).ok());
    REQUIRE(runtime.position() == prompt.size() + 2);
    // The sequence is usable again, at the position it was rewound to.
    REQUIRE(runtime.append(std::span(nine).first(1)).ok());
    REQUIRE(runtime.position() == prompt.size() + 3);
}

// A block that lands nothing rejects every candidate but the anchor, and those
// rejected rows wrote the short-conv and FFN histories of positions the next
// forward reads back. The histories are 16-slot rings for exactly this reason: a
// 4-slot ring satisfies "a row reads three positions back" and still lets the
// rejections of p+1, p+2 overwrite the taps of p-3, p-2, which perturbs the first
// token after the block and then flips a near-tie tens of tokens later (the
// identity gate's 65/96 and 41/96). This case is that failure mode, at the logits
// level and then over a few tokens.
TEST_CASE("Inkling 2 runtime: a rejected candidate block leaves the plain trajectory exact") {
    const char* model = std::getenv("STRATA_INKLING2_GGUF");
    if (model == nullptr || *model == '\0') {
        SKIP("set STRATA_INKLING2_GGUF to run the rejected-block check");
    }
    if (Inkling2Runtime::device_count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    RuntimeOptions options{};
    options.context = 1400;
    options.chunk = 256;
    options.snapshot_gib = 0.0;
    options.speculation = true;
    Inkling2Runtime runtime;
    REQUIRE(runtime.initialize(model, options).ok());
    // Past the sliding ring's wrap for a 256-token chunk (unlike a bare 1k
    // context, where the ring holds the whole sequence and hides rewind bugs).
    std::vector<std::uint32_t> prompt(1100);
    for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<std::uint32_t>(1 + (i * 7919) % 190000);
    REQUIRE(runtime.append(prompt).ok());
    const auto vocab = runtime.logits().size();
    REQUIRE(vocab > 1000U);

    constexpr std::size_t steps = 4;
    std::vector<std::vector<float>> baseline;
    std::vector<std::uint32_t> greedy;
    for (std::size_t i = 0; i < steps; ++i) {
        greedy.push_back(argmax(runtime.logits()));
        baseline.emplace_back(runtime.logits().begin(), runtime.logits().end());
        REQUIRE(runtime.append(std::span<const std::uint32_t>(&greedy.back(), 1)).ok());
    }

    REQUIRE(runtime.reset().ok());
    REQUIRE(runtime.append(prompt).ok());
    // The anchor is the target's own choice; draft i is the token the target
    // itself picks at that position plus i + 1, so every draft is rejected
    // whatever the target's logits say.
    const auto vocabulary = static_cast<std::uint32_t>(vocab);
    std::vector<std::uint32_t> candidates(8U, 0U);
    candidates[0] = greedy[0];
    for (std::size_t i = 0; i < 7; ++i) {
        const auto next = greedy[std::min(i + 1, steps - 1)];
        candidates[i + 1] = (next + 1U + static_cast<std::uint32_t>(i)) % vocabulary;
    }
    std::vector<float> rows(candidates.size() * vocab);
    check(runtime.verify(candidates, rows));
    std::size_t keep = 0;
    while (keep + 1 < candidates.size() &&
           argmax(std::span(rows).subspan(keep * vocab, vocab)) == candidates[keep + 1]) {
        ++keep;
    }
    REQUIRE(keep == 0U);
    check(runtime.rewind(static_cast<std::uint32_t>(prompt.size() + 1), std::span(rows).first(vocab)));
    // The kept row is the baseline's, bit for bit, and so is everything after it:
    // the rejected rows must have left nothing the next forwards can read.
    REQUIRE(max_abs_difference(runtime.logits(), baseline[1]) == 0.0);
    for (std::size_t i = 2; i < steps; ++i) {
        REQUIRE(argmax(runtime.logits()) == greedy[i - 1]);
        REQUIRE(runtime.append(std::span<const std::uint32_t>(&greedy[i - 1], 1)).ok());
        REQUIRE(max_abs_difference(runtime.logits(), baseline[i]) == 0.0);
    }
}
