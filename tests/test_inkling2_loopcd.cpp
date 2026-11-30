#include "test.hpp"

#include "inkling2_device_fixture.hpp"

#include "../src/models/inkling2/inkling2_runtime_device.hpp"

#include "strata/models/inkling2/inkling2_loopcd.hpp"
#include "strata/models/inkling2/inkling2_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <vector>

using namespace strata::inkling2::testing;
using namespace strata::inkling2;

namespace {

bool same_bits(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

// z' = z3 + w (z3 - z1), the same fma the device kernel issues.
std::vector<float> guided(std::span<const float> final_logits, std::span<const float> reference, float w) {
    std::vector<float> out(final_logits.begin(), final_logits.end());
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = std::fma(w, out[i] - reference[i], out[i]);
    return out;
}

// Comparisons below are bitwise, so every configuration of a test must run with
// the same prefill page: a page halved under VRAM pressure walks different tile
// lengths and therefore a different FP32 accumulation order. The fixture is
// designed at the shared kChunk page, and a test that does not get it (a busy
// card halves it) skips instead of claiming a bit difference.

// One forward of the fixture: what the runtime returned, the reference logits and
// guidance weights it staged, and the prefill chunk the device admitted.
struct Run {
    std::vector<float> logits;
    std::vector<float> reference;
    std::vector<float> weights;
    int chunk{};
    int span{};
};

// Runs one configuration on its own device and destroys the device before
// returning, so two configurations in one test never hold VRAM at the same time.
Run run_chunked(SyntheticModel& model, const LoopcdSpec& spec, std::span<const std::uint32_t> prompt,
                const std::function<void(RuntimeWeights&)>& tune = {}, std::uint32_t chunk = kChunk) {
    Run run;
    RuntimeDevice device;
    RuntimeWeights w{};
    std::string error;
    auto options = device_options(1);
    options.chunk = chunk;
    options.loopcd = spec;
    REQUIRE(device.initialize(options, model.upload_bytes(), model.expert_bytes(), error));
    model.upload(device, w, error);
    REQUIRE(error.empty());
    if (tune) tune(w);
    std::array<std::size_t, 2> slots{};
    REQUIRE(device.configure_experts(w, options, slots, error));
    run.logits = append_chunked(device, w, 0, prompt, error, chunk);
    REQUIRE(run.logits.size() == kVocab);
    if (spec.enabled()) {
        const auto reference = device.first_loop_logits(1);
        const auto weights = device.loopcd_weights(1);
        REQUIRE(reference.size() == kVocab);
        REQUIRE(weights.size() == 1U);
        run.reference.assign(reference.begin(), reference.end());
        run.weights.assign(weights.begin(), weights.end());
    }
    run.chunk = static_cast<int>(device.profile().prefill_chunk_tokens);
    return run;
}

// A visit-major page for the whole prompt (every row in one span call).
Run run_page(SyntheticModel& model, const LoopcdSpec& spec, std::span<const std::uint32_t> prompt,
             std::uint32_t chunk, std::uint32_t span) {
    Run run;
    RuntimeDevice device;
    RuntimeWeights w{};
    std::string error;
    auto options = device_options(1);
    options.chunk = chunk;
    options.prefill_span = span;
    options.loopcd = spec;
    REQUIRE(device.initialize(options, model.upload_bytes(), model.expert_bytes(), error));
    model.upload(device, w, error);
    REQUIRE(error.empty());
    std::array<std::size_t, 2> slots{};
    REQUIRE(device.configure_experts(w, options, slots, error));
    run.logits.assign(kVocab, 0.0F);
    REQUIRE(device.forward_span(w, 0, prompt, run.logits, {}, error));
    if (spec.enabled()) {
        const auto reference = device.first_loop_logits(1);
        REQUIRE(reference.size() == kVocab);
        run.reference.assign(reference.begin(), reference.end());
    }
    run.chunk = static_cast<int>(device.profile().prefill_chunk_tokens);
    run.span = static_cast<int>(device.profile().prefill_page_tokens);
    return run;
}

// Two configurations may only be compared bitwise when the device admitted the
// same prefill page for both: a page halved under VRAM pressure walks different
// tile lengths and therefore different FP32 accumulation orders, which is the
// documented behaviour of --prefill-page-tokens, not a bug in either path.
void require_same_chunk(const Run& a, const Run& b) {
    if (a.chunk != b.chunk) {
        SKIP("free VRAM admitted prefill chunks " + std::to_string(a.chunk) + " and " +
             std::to_string(b.chunk) + " tokens; the bit comparison needs the same page");
    }
}

}  // namespace

// --- the option string --------------------------------------------------------

TEST_CASE("LoopCD spec parses 0, off, adaptive and fixed:<w>") {
    struct Case {
        std::string_view text;
        LoopcdMode mode;
        double strength;
    };
    const Case cases[] = {
        {"", LoopcdMode::Off, 0.5},
        {"0", LoopcdMode::Off, 0.5},
        {"off", LoopcdMode::Off, 0.5},
        {" off ", LoopcdMode::Off, 0.5},
        {"adaptive", LoopcdMode::Adaptive, 0.5},
        {"fixed:0.5", LoopcdMode::Fixed, 0.5},
        {"fixed:0", LoopcdMode::Fixed, 0.0},
        {"fixed:0.35", LoopcdMode::Fixed, 0.35},
        {"fixed:1", LoopcdMode::Fixed, 1.0},
    };
    for (const auto& c : cases) {
        const auto parsed = parse_loopcd_spec(c.text);
        REQUIRE(parsed.ok());
        REQUIRE(parsed.value.mode == c.mode);
        REQUIRE_NEAR(parsed.value.strength, c.strength, 1e-12);
        REQUIRE(parsed.value.enabled() == (c.mode != LoopcdMode::Off));
    }
    // A typo must be refused loudly instead of silently running unguided.
    for (const std::string_view text : {"adaptive:0.4", "FIXED", "Adaptive", "fixed:", "fixed:-0.1",
                                        "fixed:1.5", "fixed:abc", "fixed:0.5x", "1", "0.5", "on"}) {
        const auto parsed = parse_loopcd_spec(text);
        REQUIRE(!parsed.ok());
        REQUIRE(!parsed.errors.empty());
    }
}

TEST_CASE("LoopCD spec names round-trip through the parser") {
    for (const char* text : {"off", "adaptive", "fixed:0.35"}) {
        const auto spec = parse_loopcd_spec(text);
        REQUIRE(spec.ok());
        const auto named = loopcd_spec_name(spec.value);
        const auto again = parse_loopcd_spec(named);
        REQUIRE(again.ok());
        REQUIRE(again.value == spec.value);
    }
}

// --- the guidance weight and the combine --------------------------------------

TEST_CASE("LoopCD weight is the paper's adaptive rule over softmax of the final logits") {
    // Hand-computed: a uniform 4-token distribution has p1 == p2 == 0.25, so
    // w = w_max (1 - 0) = w_max; a one-hot distribution has p1 = 1, p2 = 0, so
    // w = 0.
    const LoopcdSpec adaptive{LoopcdMode::Adaptive, 0.5};
    const float uniform[] = {1.0F, 1.0F, 1.0F, 1.0F};
    REQUIRE_NEAR(loopcd_weight(adaptive, uniform), 0.5, 1e-6);
    const float one_hot[] = {30.0F, -30.0F, -30.0F, -30.0F};
    REQUIRE_NEAR(loopcd_weight(adaptive, one_hot), 0.0, 1e-6);
    // Logits {ln 2, 0, -30}: the exponentials are 2, 1, ~0, so p1 = 2/3 and
    // p2 = 1/3, and w = 0.5 (1 - 1/3) = 1/3.
    const float two[] = {0.6931472F, 0.0F, -30.0F};
    REQUIRE_NEAR(loopcd_weight(adaptive, two), 0.5 * (1.0 - (2.0 / 3.0 - 1.0 / 3.0)), 1e-5);
    // A tighter top-2 pair guides harder than a looser one.
    const float close[] = {2.0F, 1.9F, 0.0F};
    const float far[] = {2.0F, 0.0F, -1.0F};
    REQUIRE(loopcd_weight(adaptive, close) > loopcd_weight(adaptive, far));
    // Fixed ignores the distribution; Off is always zero.
    REQUIRE_NEAR(loopcd_weight(LoopcdSpec{LoopcdMode::Fixed, 0.35}, close), 0.35, 1e-12);
    REQUIRE(loopcd_weight(LoopcdSpec{}, close) == 0.0);
}

TEST_CASE("LoopCD combine leaves the final logits untouched at zero weight") {
    const float final_logits[] = {3.5F, -2.0F, 0.25F, 30.0F};
    const float reference[] = {-1.0F, 7.0F, 0.5F, -30.0F};
    std::vector<float> guided_logits(std::begin(final_logits), std::end(final_logits));
    loopcd_combine(guided_logits, reference, 0.0);
    REQUIRE(same_bits(guided_logits, final_logits));
    loopcd_combine(guided_logits, reference, 0.5);
    for (std::size_t i = 0; i < guided_logits.size(); ++i) {
        REQUIRE_NEAR(guided_logits[i], final_logits[i] + 0.5F * (final_logits[i] - reference[i]), 1e-6);
    }
    // A mismatched reference is a no-op instead of an out-of-bounds read.
    std::vector<float> short_reference{1.0F};
    std::vector<float> copy(std::begin(final_logits), std::end(final_logits));
    loopcd_combine(copy, short_reference, 0.5);
    REQUIRE(same_bits(copy, final_logits));
}

// --- the device path ----------------------------------------------------------

// The exactness anchor: when the first core pass is the last visit, the state
// LoopCD captures is the state the output interface already consumes, so z1 must
// reproduce z3 bit for bit and the guided logits must be identical too. This
// catches a wrong bank index, a wrong saved-stream count, a stale row and a
// different mix or head path, none of which a tolerance would catch.
TEST_CASE("Inkling 2 device: LoopCD's loop exit reproduces the final logits when it is the final visit") {
    if (RuntimeDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    SyntheticModel model;
    model.build_sources();
    const std::uint32_t prompt[] = {1, 2, 3, 4, 5, 6, 7, 1, 2, 3};
    // A single core pass with no post block: visits 0..47 are the core, so the
    // pass-1 exit is visit 47 and LoopCD's reference is the model's own output.
    const auto single_pass = [](RuntimeWeights& w) {
        w.core_begin = 0;
        w.core_end = kAttentionVisits;
        w.core_loops = 1;
        w.residual_block_size = 12;
    };
    const Run off = run_chunked(model, LoopcdSpec{}, prompt, single_pass);
    const Run on = run_chunked(model, LoopcdSpec{LoopcdMode::Adaptive, 0.5}, prompt, single_pass);
    require_same_chunk(off, on);
    REQUIRE(on.reference.size() == off.logits.size());
    REQUIRE(same_bits(on.reference, off.logits));
    REQUIRE(same_bits(on.logits, off.logits));
    const double expected = loopcd_weight(LoopcdSpec{LoopcdMode::Adaptive, 0.5}, off.logits);
    std::cout << "single-pass z3";
    for (const float value : off.logits) std::cout << ' ' << value;
    std::cout << "\n  device weight=" << on.weights.front() << " host=" << expected << '\n';
    REQUIRE_NEAR(on.weights.front(), expected, 1e-5);
}

// The flag's identity gate: the capture and the combine run, and the logits are
// still the bits the off path produced. A combine of w == 0 is an exact fma, so
// anything that changes a bit here is the capture disturbing the forward.
TEST_CASE("Inkling 2 device: LoopCD with a zero weight keeps every logit bit") {
    if (RuntimeDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    SyntheticModel model;
    model.build_sources();
    // The prompt the visit-major case below also uses, at the fixture's own page:
    // its activations stay inside fp32 all the way through. The synthetic weights
    // overflow for other token sequences (and at any page smaller than eight the
    // off path's own logits are already NaN), which would test the fixture's
    // range, not this flag: the pass-1 bank is where an overflow first shows up.
    const std::uint32_t prompt[] = {1, 3, 5, 7, 2, 4, 6, 0, 1, 3, 5, 7, 2, 4, 6, 0};
    const Run off = run_chunked(model, LoopcdSpec{}, prompt);
    const Run zero = run_chunked(model, LoopcdSpec{LoopcdMode::Fixed, 0.0}, prompt);
    require_same_chunk(off, zero);
    if (!same_bits(zero.logits, off.logits)) {
        std::cout << "off z3";
        for (const float value : off.logits) std::cout << ' ' << value;
        std::cout << "\n  fixed:0 z3";
        for (const float value : zero.logits) std::cout << ' ' << value;
        std::cout << "\n  pages " << off.chunk << " and " << zero.chunk << '\n';
    }
    for (const float value : off.logits) {
        if (!std::isfinite(value)) SKIP("the synthetic fixture overflowed: the off path's logits are not finite");
    }
    for (const float value : zero.reference) {
        if (!std::isfinite(value)) SKIP("the synthetic fixture overflowed in the pass-1 bank; z1 is not finite");
    }
    REQUIRE(same_bits(zero.logits, off.logits));
    REQUIRE(zero.weights.front() == 0.0F);
    // The reference is not the final logits: the post block and the extra bank
    // stream change the state the output interface reads.
    REQUIRE(zero.reference.size() == off.logits.size());
    REQUIRE(!same_bits(zero.reference, off.logits));
}

// The guided logits the runtime reports must be exactly the combine of the two
// vocabularies it also reports, with the weight the kernel computed. The fma on
// the host repeats the kernel's one operation per element, so this is bitwise.
TEST_CASE("Inkling 2 device: LoopCD guides with the device weight it applied to z3 and z1") {
    if (RuntimeDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    SyntheticModel model;
    model.build_sources();
    // The same in-range prompt the other two cases use: some token sequences push
    // the fixture's activations past fp32, and saturated logits make z1 and z3
    // equal bit for bit, which is the fixture's range again, not this flag.
    const std::uint32_t prompt[] = {1, 3, 5, 7, 2, 4, 6, 0, 1, 3, 5, 7, 2, 4, 6, 0};
    const LoopcdSpec adaptive{LoopcdMode::Adaptive, 0.5};
    const Run z3 = run_chunked(model, LoopcdSpec{LoopcdMode::Fixed, 0.0}, prompt);
    const Run on = run_chunked(model, adaptive, prompt);
    require_same_chunk(z3, on);
    REQUIRE(on.reference.size() == z3.logits.size());
    REQUIRE(!same_bits(on.reference, z3.logits));
    const float weight = on.weights.front();
    // The device's own weight reproduces the guided logits bit for bit...
    REQUIRE(same_bits(on.logits, guided(z3.logits, on.reference, weight)));
    // ...and the weight is the host's formula on the same z3 (the device sums in
    // fp32, the host in double).
    REQUIRE_NEAR(weight, loopcd_weight(adaptive, z3.logits), 1e-5);
    REQUIRE(weight > 0.0);
    REQUIRE(weight <= 0.5);
    const Run fixed = run_chunked(model, LoopcdSpec{LoopcdMode::Fixed, 0.25}, prompt);
    require_same_chunk(z3, fixed);
    REQUIRE_NEAR(fixed.weights.front(), 0.25, 1e-12);
    REQUIRE(same_bits(fixed.logits, guided(z3.logits, fixed.reference, 0.25F)));
}

// A batched decode step carries one (z3, z1) pair and one weight per row, through
// the same kernels as a single sequence: each row must be the token appended to
// that sequence alone, guided with that row's own weight.
TEST_CASE("Inkling 2 device: LoopCD guides every row of a batched decode step with its own weight") {
    if (RuntimeDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    SyntheticModel model;
    model.build_sources();
    constexpr int sequences = 3;
    const std::array<std::vector<std::uint32_t>, sequences> prompts{{
        {1, 2, 3, 4, 5, 6},
        {3, 1},
        {2, 0, 3, 3, 1, 0, 2},
    }};
    const LoopcdSpec adaptive{LoopcdMode::Adaptive, 0.5};

    const auto run = [&](const LoopcdSpec& spec, std::vector<float>* reference, std::vector<double>* weights) {
        RuntimeDevice device;
        RuntimeWeights w{};
        std::string error;
        auto options = device_options(kSequences);
        options.loopcd = spec;
        REQUIRE(device.initialize(options, model.upload_bytes(), model.expert_bytes(), error));
        model.upload(device, w, error);
        REQUIRE(error.empty());
        std::array<std::size_t, 2> slots{};
        REQUIRE(device.configure_experts(w, options, slots, error));
        for (int s = 0; s < sequences; ++s) {
            const auto& prompt = prompts[static_cast<std::size_t>(s)];
            if (prompt.size() > 1U) {
                std::string step;
                REQUIRE(device.forward_sequence(w, s, device.position(s),
                                                std::span<const std::uint32_t>(prompt).first(prompt.size() - 1U),
                                                {}, {}, step));
            }
        }
        std::vector<int> positions(sequences);
        std::vector<int> slot_rows(sequences);
        std::vector<std::uint32_t> tokens(sequences);
        for (int s = 0; s < sequences; ++s) {
            positions[static_cast<std::size_t>(s)] = device.position(s);
            slot_rows[static_cast<std::size_t>(s)] = s;
            tokens[static_cast<std::size_t>(s)] = prompts[static_cast<std::size_t>(s)].back();
        }
        std::vector<float> logits(static_cast<std::size_t>(sequences) * kVocab, 0.0F);
        REQUIRE(device.forward_batch(w, positions, slot_rows, tokens, logits, error));
        if (reference != nullptr) {
            const auto staged = device.first_loop_logits(sequences);
            REQUIRE(staged.size() == logits.size());
            reference->assign(staged.begin(), staged.end());
        }
        if (weights != nullptr) {
            const auto staged = device.loopcd_weights(sequences);
            REQUIRE(staged.size() == static_cast<std::size_t>(sequences));
            weights->assign(staged.begin(), staged.end());
        }
        return logits;
    };

    const std::vector<float> z3 = run(LoopcdSpec{LoopcdMode::Fixed, 0.0}, nullptr, nullptr);
    std::vector<float> z1;
    std::vector<double> weights;
    const std::vector<float> logits = run(adaptive, &z1, &weights);
    REQUIRE(z3.size() == static_cast<std::size_t>(sequences) * kVocab);
    REQUIRE(z1.size() == z3.size());
    REQUIRE(weights.size() == static_cast<std::size_t>(sequences));
    for (int s = 0; s < sequences; ++s) {
        const auto row = static_cast<std::size_t>(s) * kVocab;
        const std::span<const float> row_z3(z3.data() + row, kVocab);
        const std::span<const float> row_z1(z1.data() + row, kVocab);
        const std::span<const float> row_logits(logits.data() + row, kVocab);
        REQUIRE(!same_bits(row_z1, row_z3));
        REQUIRE(same_bits(row_logits, guided(row_z3, row_z1, static_cast<float>(weights[static_cast<std::size_t>(s)]))));
        REQUIRE_NEAR(weights[static_cast<std::size_t>(s)], loopcd_weight(adaptive, row_z3), 1e-5);
    }
    // Rows of the batch are distinct tokens of distinct sequences, so their
    // guidance must differ: a per-row weight that leaked across rows would show
    // up as three identical values.
    REQUIRE((weights[0] != weights[1] || weights[1] != weights[2]));
}

// The prefill path on a visit-major page goes through forward_span, which has its
// own visit loop: its capture must land on the same state, so the page's last row
// is guided like the same prompt prefilled in chunks. The two partitions walk
// different tile lengths only if the admitted chunk differs; when it does not,
// the page path is explicitly bit-identical to the chunked one (that is the span
// invariant), so the comparison here is exact.
TEST_CASE("Inkling 2 device: LoopCD guides a visit-major page like the chunked path") {
    if (RuntimeDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    SyntheticModel model;
    model.build_sources();
    const std::uint32_t prompt[] = {1, 3, 5, 7, 2, 4, 6, 0, 1, 3, 5, 7, 2, 4, 6, 0};
    const LoopcdSpec adaptive{LoopcdMode::Adaptive, 0.5};
    const Run chunked = run_chunked(model, adaptive, prompt);
    const Run page = run_page(model, adaptive, prompt, kChunk, 16);
    require_same_chunk(chunked, page);
    REQUIRE(!same_bits(page.reference, page.logits));
    REQUIRE(same_bits(page.reference, chunked.reference));
    REQUIRE(same_bits(page.logits, chunked.logits));
}
