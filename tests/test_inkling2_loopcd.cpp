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

std::vector<float> prefixed_logits(SyntheticModel& model, RuntimeDevice& device, RuntimeWeights& w,
                                   LoopcdSpec spec, std::span<const std::uint32_t> prompt,
                                   std::vector<float>* reference = nullptr, double* weight = nullptr) {
    std::string error;
    auto options = device_options(1);
    options.loopcd = spec;
    REQUIRE(device.initialize(options, model.upload_bytes(), error));
    model.upload(device, w, error);
    REQUIRE(error.empty());
    std::array<std::size_t, 2> slots{};
    REQUIRE(device.configure_experts(w, options, slots, error));
    std::vector<float> logits = append_chunked(device, w, 0, prompt, error);
    REQUIRE(logits.size() == kVocab);
    if (reference != nullptr) {
        const auto staged = device.first_loop_logits(1);
        REQUIRE(staged.size() == kVocab);
        reference->assign(staged.begin(), staged.end());
    }
    if (weight != nullptr) {
        const auto staged = device.loopcd_weights(1);
        REQUIRE(staged.size() == 1U);
        *weight = staged.front();
    }
    return logits;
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
    const auto run = [&](LoopcdSpec spec, std::vector<float>* reference, double* weight) {
        RuntimeDevice device;
        RuntimeWeights w{};
        std::string error;
        auto options = device_options(1);
        options.loopcd = spec;
        REQUIRE(device.initialize(options, model.upload_bytes(), error));
        model.upload(device, w, error);
        REQUIRE(error.empty());
        w.core_begin = 0;
        w.core_end = kAttentionVisits;
        w.core_loops = 1;
        w.residual_block_size = 12;
        std::array<std::size_t, 2> slots{};
        REQUIRE(device.configure_experts(w, options, slots, error));
        std::vector<float> logits = append_chunked(device, w, 0, prompt, error);
        REQUIRE(logits.size() == kVocab);
        if (reference != nullptr) {
            const auto staged = device.first_loop_logits(1);
            REQUIRE(staged.size() == kVocab);
            reference->assign(staged.begin(), staged.end());
        }
        if (weight != nullptr) *weight = device.loopcd_weights(1).front();
        return logits;
    };

    std::vector<float> unguided = run(LoopcdSpec{}, nullptr, nullptr);
    std::vector<float> reference;
    double weight = 0.0;
    std::vector<float> adaptive = run(LoopcdSpec{LoopcdMode::Adaptive, 0.5}, &reference, &weight);
    REQUIRE(reference.size() == unguided.size());
    REQUIRE(same_bits(reference, unguided));
    REQUIRE(same_bits(adaptive, unguided));
    REQUIRE_NEAR(weight, loopcd_weight(LoopcdSpec{LoopcdMode::Adaptive, 0.5}, unguided), 1e-5);
}

// The flag's identity gate: the capture and the combine run, and the logits are
// still the bits the off path produced. A combine of w == 0 is an exact fma, so
// anything that changes a bit here is the capture disturbing the forward.
TEST_CASE("Inkling 2 device: LoopCD with a zero weight keeps every logit bit") {
    if (RuntimeDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    SyntheticModel model;
    model.build_sources();
    const std::uint32_t prompt[] = {3, 1, 4, 1, 5, 9, 2, 6, 5};

    RuntimeDevice off;
    RuntimeWeights off_weights{};
    const auto off_logits = prefixed_logits(model, off, off_weights, LoopcdSpec{}, prompt);

    RuntimeDevice zero;
    RuntimeWeights zero_weights{};
    std::vector<float> reference;
    double weight = -1.0;
    const auto zero_logits = prefixed_logits(model, zero, zero_weights, LoopcdSpec{LoopcdMode::Fixed, 0.0},
                                             prompt, &reference, &weight);
    REQUIRE(same_bits(zero_logits, off_logits));
    REQUIRE(weight == 0.0);
    REQUIRE(reference.size() == off_logits.size());
    // The reference is not the final logits (the post block and the extra bank
    // stream change the state the output interface reads).
    REQUIRE(!same_bits(reference, off_logits));
}

// The guided logits the runtime reports must be exactly the combine of the two
// vocabularies it also reports, with the weight the kernel computed. The fma on
// the host repeats the kernel's one operation per element, so this is bitwise.
TEST_CASE("Inkling 2 device: the guided logits are the device weight applied to z3 and z1") {
    if (RuntimeDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    SyntheticModel model;
    model.build_sources();
    const std::uint32_t prompt[] = {2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5};

    RuntimeDevice plain;
    RuntimeWeights plain_weights{};
    const auto z3 = prefixed_logits(model, plain, plain_weights, LoopcdSpec{LoopcdMode::Fixed, 0.0}, prompt);

    const LoopcdSpec adaptive{LoopcdMode::Adaptive, 0.5};
    RuntimeDevice guided_device;
    RuntimeWeights guided_weights{};
    std::vector<float> z1;
    double weight = -1.0;
    const auto logits = prefixed_logits(model, guided_device, guided_weights, adaptive, prompt, &z1, &weight);
    REQUIRE(z1.size() == z3.size());
    REQUIRE(!same_bits(z1, z3));

    // The device's own weight reproduces the guided logits bit for bit...
    const auto expected = guided(z3, z1, static_cast<float>(weight));
    REQUIRE(same_bits(logits, expected));
    // ...and the weight is the host's formula on the same z3 (the device sums in
    // fp32, the host in double).
    const double host_weight = loopcd_weight(adaptive, z3);
    REQUIRE_NEAR(weight, host_weight, 1e-5);
    REQUIRE(weight > 0.0);
    REQUIRE(weight <= 0.5);
    // Guidance of a fixed strength is the constant.
    RuntimeDevice fixed_device;
    RuntimeWeights fixed_weights{};
    double fixed_weight = -1.0;
    prefixed_logits(model, fixed_device, fixed_weights, LoopcdSpec{LoopcdMode::Fixed, 0.25}, prompt, nullptr,
                    &fixed_weight);
    REQUIRE_NEAR(fixed_weight, 0.25, 1e-12);
}

// A batched decode step carries one (z3, z1) pair and one weight per row, through
// the same kernels as a single sequence: each row must be the token appended to
// that sequence alone, guided with that row's own weight.
TEST_CASE("Inkling 2 device: a batched decode step guides every row with its own weight") {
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

    const auto run = [&](LoopcdSpec spec, int rows, std::vector<float>* reference, std::vector<double>* weights) {
        RuntimeDevice device;
        RuntimeWeights w{};
        std::string error;
        auto options = device_options(kSequences);
        options.loopcd = spec;
        REQUIRE(device.initialize(options, model.upload_bytes(), error));
        model.upload(device, w, error);
        REQUIRE(error.empty());
        std::array<std::size_t, 2> slots{};
        REQUIRE(device.configure_experts(w, options, slots, error));
        for (int s = 0; s < rows; ++s) {
            const auto& prompt = prompts[static_cast<std::size_t>(s)];
            if (prompt.size() > 1U) {
                std::string step;
                REQUIRE(device.forward_sequence(w, s, device.position(s),
                                                std::span<const std::uint32_t>(prompt).first(prompt.size() - 1U),
                                                {}, {}, step));
            }
        }
        std::vector<int> positions(static_cast<std::size_t>(rows));
        std::vector<int> slot_rows(static_cast<std::size_t>(rows));
        std::vector<std::uint32_t> tokens(static_cast<std::size_t>(rows));
        for (int s = 0; s < rows; ++s) {
            positions[static_cast<std::size_t>(s)] = device.position(s);
            slot_rows[static_cast<std::size_t>(s)] = s;
            tokens[static_cast<std::size_t>(s)] =
                prompts[static_cast<std::size_t>(s)].back();
        }
        std::vector<float> logits(static_cast<std::size_t>(rows) * kVocab, 0.0F);
        REQUIRE(device.forward_batch(w, positions, slot_rows, tokens, logits, error));
        if (reference != nullptr) {
            const auto staged = device.first_loop_logits(rows);
            REQUIRE(staged.size() == logits.size());
            reference->assign(staged.begin(), staged.end());
        }
        if (weights != nullptr) {
            const auto staged = device.loopcd_weights(rows);
            REQUIRE(staged.size() == static_cast<std::size_t>(rows));
            weights->assign(staged.begin(), staged.end());
        }
        return logits;
    };

    std::vector<float> z3 = run(LoopcdSpec{LoopcdMode::Fixed, 0.0}, sequences, nullptr, nullptr);
    std::vector<float> z1;
    std::vector<double> weights;
    std::vector<float> logits = run(adaptive, sequences, &z1, &weights);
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
}

// The prefill path on a visit-major page goes through forward_span, which has its
// own visit loop: its capture must land on the same state, so the page's last row
// is guided by the same logits a chunked prefill of the same tokens produces.
TEST_CASE("Inkling 2 device: a visit-major page guides its last row like the chunked path") {
    if (RuntimeDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    SyntheticModel model;
    model.build_sources();
    const std::uint32_t prompt[] = {1, 3, 5, 7, 2, 4, 6, 0, 1, 3, 5, 7, 2, 4, 6, 0};
    const LoopcdSpec adaptive{LoopcdMode::Adaptive, 0.5};

    const auto run = [&](bool page, std::vector<float>* reference) {
        RuntimeDevice device;
        RuntimeWeights w{};
        std::string error;
        auto options = device_options(1);
        options.loopcd = adaptive;
        options.chunk = 4;
        options.prefill_span = page ? 16 : 0;
        REQUIRE(device.initialize(options, model.upload_bytes(), error));
        model.upload(device, w, error);
        REQUIRE(error.empty());
        std::array<std::size_t, 2> slots{};
        REQUIRE(device.configure_experts(w, options, slots, error));
        std::vector<float> logits(kVocab, 0.0F);
        if (page) {
            REQUIRE(device.forward_span(w, 0, prompt, logits, {}, error));
        } else {
            std::string chunk_error;
            REQUIRE(device.forward_sequence(w, 0, 0, std::span<const std::uint32_t>(prompt).first(4U), {}, {},
                                            chunk_error));
            REQUIRE(device.forward_sequence(w, 0, 4, std::span<const std::uint32_t>(prompt).subspan(4U, 4U), {}, {},
                                            chunk_error));
            REQUIRE(device.forward_sequence(w, 0, 8, std::span<const std::uint32_t>(prompt).subspan(8U, 4U), {}, {},
                                            chunk_error));
            REQUIRE(device.forward_sequence(w, 0, 12, std::span<const std::uint32_t>(prompt).subspan(12U, 4U),
                                            logits, {}, chunk_error));
        }
        if (reference != nullptr) {
            const auto staged = device.first_loop_logits(1);
            REQUIRE(staged.size() == kVocab);
            reference->assign(staged.begin(), staged.end());
        }
        return logits;
    };
    std::vector<float> page_reference;
    std::vector<float> page_logits = run(true, &page_reference);
    std::vector<float> chunk_reference;
    std::vector<float> chunk_logits = run(false, &chunk_reference);
    // The two partitions walk different tile lengths, which changes FP32
    // accumulation order (docs/models/inkling2.md measures the same effect on the
    // guided logits of the real checkpoint), so both visit logits and the
    // reference pair are compared within that envelope.
    for (std::size_t i = 0; i < page_logits.size(); ++i) {
        REQUIRE(std::fabs(page_logits[i] - chunk_logits[i]) <= 1e-3F * (1.0F + std::fabs(chunk_logits[i])));
        REQUIRE(std::fabs(page_reference[i] - chunk_reference[i]) <= 1e-3F * (1.0F + std::fabs(chunk_reference[i])));
    }
    REQUIRE(!same_bits(page_reference, page_logits));
}
