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
