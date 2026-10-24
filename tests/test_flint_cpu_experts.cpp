// Coverage for the host NVFP4 expert FFN (flint_cpu_experts.hpp).
//
// The reference here is deliberately independent of the kernel: it decodes the
// GGML block layout a second time with doubles, from the documented bit layout
// (low nibble = value j of a 16-value sub-block, high nibble = value j + 8),
// and computes the FFN with dense double arithmetic. One fixture counts every
// UE4M3 scale code 0x00..0x7F through the record and every E2M1 nibble, so the
// extreme scales (0x00, 0x7F, subnormal exponents) and all sixteen codes are
// exercised rather than assumed.
//
// What the tests pin down:
//   * every ISA path against the double reference, at engineered small shapes
//     and at the model's real shapes;
//   * AVX2/AVX-512 against the scalar path (FP32 reordering tolerance);
//   * the output is bit-identical for 1, 2, 3 and 8 threads;
//   * count 0 writes zeros, count 8 works, a null expert contributes nothing;
//   * run() works inside and outside a burst and is repeatable.

#include "strata/models/flint/flint_cpu_experts.hpp"

#include "test.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace cpu = strata::flint::cpu;

constexpr int kBlockColumns = 64;
constexpr int kBlockBytes = 36;
constexpr int kRankLimit = 8;

constexpr int kModelHidden = 2048;
constexpr int kModelIntermediate = 512;
constexpr std::size_t kExpertRecordBytes = 1769472;  // 3 * 589824

[[nodiscard]] std::uint32_t next_random(std::uint32_t& state) noexcept {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

struct ExpertBlocks {
    std::vector<std::uint8_t> gate;
    std::vector<std::uint8_t> up;
    std::vector<std::uint8_t> down;
    float gate_scale{1.0F};
    float up_scale{1.0F};
    float down_scale{1.0F};
};

// Writes `rows` x `columns` NVFP4 values into a GGML block_nvfp4 record.
// `engineered` cycles the four scale bytes through every UE4M3 code
// 0x00..0x7F and makes each sub-block contain all sixteen E2M1 codes; the
// random variant is the realistic mixture the cross-checks use.
void fill_record(std::uint8_t* bytes, int rows, int columns, bool engineered,
                 std::uint32_t& state, int& code_cursor) {
    const int row_bytes = (columns / kBlockColumns) * kBlockBytes;
    static const std::uint8_t realistic_codes[8] = {0x30, 0x34, 0x38, 0x3C,
                                                    0x40, 0x01, 0x7E, 0x7F};
    for (int row = 0; row < rows; ++row) {
        std::uint8_t* row_bytes_ptr = bytes + static_cast<std::size_t>(row) * row_bytes;
        for (int b = 0; b < columns / kBlockColumns; ++b) {
            std::uint8_t* block = row_bytes_ptr + static_cast<std::size_t>(b) * kBlockBytes;
            for (int s = 0; s < 4; ++s) {
                block[s] = engineered ? static_cast<std::uint8_t>(code_cursor++ & 0x7F)
                                      : realistic_codes[next_random(state) & 7U];
                for (int j = 0; j < 8; ++j) {
                    const unsigned low = engineered
                                             ? static_cast<unsigned>((j + 3 * s) & 15)
                                             : (next_random(state) & 15U);
                    const unsigned high = engineered
                                              ? static_cast<unsigned>((j + 8 + 3 * s) & 15)
                                              : (next_random(state) & 15U);
                    block[4 + s * 8 + j] = static_cast<std::uint8_t>(low | (high << 4U));
                }
            }
        }
    }
}

[[nodiscard]] ExpertBlocks make_expert(int hidden, int intermediate, bool engineered,
                                       std::uint32_t& state, int& code_cursor,
                                       float scale_seed) {
    ExpertBlocks expert;
    const int up_row_bytes = (hidden / kBlockColumns) * kBlockBytes;
    const int down_row_bytes = (intermediate / kBlockColumns) * kBlockBytes;
    expert.gate.resize(static_cast<std::size_t>(intermediate) * up_row_bytes);
    expert.up.resize(static_cast<std::size_t>(intermediate) * up_row_bytes);
    expert.down.resize(static_cast<std::size_t>(hidden) * down_row_bytes);
    fill_record(expert.gate.data(), intermediate, hidden, engineered, state, code_cursor);
    fill_record(expert.up.data(), intermediate, hidden, engineered, state, code_cursor);
    fill_record(expert.down.data(), hidden, intermediate, engineered, state, code_cursor);
    expert.gate_scale = 0.5F + 0.25F * scale_seed;
    expert.up_scale = 1.0F + 0.5F * scale_seed;
    expert.down_scale = 0.25F + 0.125F * scale_seed;
    return expert;
}

[[nodiscard]] std::vector<cpu::ExpertView> views_of(const std::vector<ExpertBlocks>& experts) {
    std::vector<cpu::ExpertView> views;
    views.reserve(experts.size());
    for (const ExpertBlocks& expert : experts) {
        cpu::ExpertView view;
        view.gate = expert.gate.data();
        view.up = expert.up.data();
        view.down = expert.down.data();
        view.gate_scale = expert.gate_scale;
        view.up_scale = expert.up_scale;
        view.down_scale = expert.down_scale;
        views.push_back(view);
    }
    return views;
}

[[nodiscard]] std::vector<float> make_input(int width, std::uint32_t seed) {
    std::mt19937 generator(seed);
    std::normal_distribution<float> distribution(0.0F, 1.0F);
    std::vector<float> values(static_cast<std::size_t>(width));
    for (float& value : values) value = distribution(generator);
    return values;
}

[[nodiscard]] std::vector<double> widen(const std::vector<float>& values) {
    return std::vector<double>(values.begin(), values.end());
}

[[nodiscard]] std::vector<float> make_weights(std::size_t count) {
    std::vector<float> weights(count);
    for (std::size_t r = 0; r < count; ++r) {
        weights[r] = 0.15F + 0.05F * static_cast<float>(r % 5U) - 0.1F * static_cast<float>(r % 2U);
    }
    return weights;
}

// ------------------------------------------------------------- reference ----
// E2M1 (GGML's 4-bit float), replayed from the format description.
[[nodiscard]] double reference_e2m1(unsigned code) {
    switch (code & 15U) {
        case 0: return 0.0;
        case 1: return 0.5;
        case 2: return 1.0;
        case 3: return 1.5;
        case 4: return 2.0;
        case 5: return 3.0;
        case 6: return 4.0;
        case 7: return 6.0;
        case 8: return 0.0;
        case 9: return -0.5;
        case 10: return -1.0;
        case 11: return -1.5;
        case 12: return -2.0;
        case 13: return -3.0;
        case 14: return -4.0;
        default: return -6.0;
    }
}

// Raw UE4M3 (ggml_ue4m3_to_fp32 before the device's stored-scale doubling):
// 0x00 and 0x7F decode to zero, a zero exponent is subnormal (m * 2^-9), and a
// normal exponent e holds (1 + m/8) * 2^(e-7). `reference_e2m1` returns the
// plain E2M1 set, so value = E2M1 * raw is the dequantised weight; the kernel
// instead carries 2 * E2M1 and the halved scale, which is the same product.
[[nodiscard]] double reference_ue4m3(std::uint8_t code) {
    if (code == 0x7FU) return 0.0;
    const int exponent = static_cast<int>((code >> 3U) & 0xFU);
    const int mantissa = static_cast<int>(code & 0x7U);
    if (exponent == 0) return static_cast<double>(mantissa) * std::ldexp(1.0, -9);
    return (1.0 + static_cast<double>(mantissa) / 8.0) * std::ldexp(1.0, exponent - 7);
}

// The row dot in double, plus the sum of |weight * activation| the tolerance is
// scaled by (a forward-error bound that survives cancellation).
[[nodiscard]] double reference_row_dot(const std::uint8_t* row, const double* x, int columns,
                                       double& abs_sum) {
    double total = 0.0;
    abs_sum = 0.0;
    const int blocks = columns / kBlockColumns;
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* block = row + static_cast<std::size_t>(b) * kBlockBytes;
        const double* xb = x + static_cast<std::size_t>(b) * kBlockColumns;
        for (int s = 0; s < 4; ++s) {
            const double scale = reference_ue4m3(block[s]);
            const std::uint8_t* qs = block + 4 + s * 8;
            double sub = 0.0;
            double sub_abs = 0.0;
            for (int j = 0; j < 8; ++j) {
                const std::size_t base = static_cast<std::size_t>(s) * 16 +
                                         static_cast<std::size_t>(j);
                const double low = reference_e2m1(qs[j] & 0x0FU) * xb[base];
                const double high = reference_e2m1(qs[j] >> 4U) * xb[base + 8];
                sub += low + high;
                sub_abs += std::fabs(low) + std::fabs(high);
            }
            total += scale * sub;
            abs_sum += std::fabs(scale) * sub_abs;
        }
    }
    return total;
}

struct ReferenceOutput {
    std::vector<double> out;
    std::vector<double> abs_sum;
};

[[nodiscard]] ReferenceOutput reference_ffn(const std::vector<ExpertBlocks>& experts,
                                            const std::vector<double>& x,
                                            const std::vector<double>& weights, int hidden,
                                            int intermediate) {
    const std::size_t ranks = experts.size();
    const int gate_row_bytes = (hidden / kBlockColumns) * kBlockBytes;
    const int down_row_bytes = (intermediate / kBlockColumns) * kBlockBytes;
    std::vector<double> mid(ranks * static_cast<std::size_t>(intermediate), 0.0);
    for (std::size_t r = 0; r < ranks; ++r) {
        for (int i = 0; i < intermediate; ++i) {
            double gate_abs = 0.0;
            double up_abs = 0.0;
            const std::size_t offset = static_cast<std::size_t>(i) * gate_row_bytes;
            const double gate =
                reference_row_dot(experts[r].gate.data() + offset, x.data(), hidden, gate_abs) *
                experts[r].gate_scale;
            const double up =
                reference_row_dot(experts[r].up.data() + offset, x.data(), hidden, up_abs) *
                experts[r].up_scale;
            static_cast<void>(gate_abs);
            static_cast<void>(up_abs);
            mid[r * static_cast<std::size_t>(intermediate) + static_cast<std::size_t>(i)] =
                gate / (1.0 + std::exp(-gate)) * up;
        }
    }
    ReferenceOutput result;
    result.out.assign(static_cast<std::size_t>(hidden), 0.0);
    result.abs_sum.assign(static_cast<std::size_t>(hidden), 0.0);
    for (int j = 0; j < hidden; ++j) {
        double value = 0.0;
        double magnitude = 0.0;
        for (std::size_t r = 0; r < ranks; ++r) {
            double dot_abs = 0.0;
            const std::size_t offset = static_cast<std::size_t>(j) * down_row_bytes;
            const double dot = reference_row_dot(experts[r].down.data() + offset,
                                                 mid.data() + r * static_cast<std::size_t>(intermediate),
                                                 intermediate, dot_abs) *
                               experts[r].down_scale;
            value += weights[r] * dot;
            magnitude += std::fabs(weights[r]) * std::fabs(dot_abs);
        }
        result.out[static_cast<std::size_t>(j)] = value;
        result.abs_sum[static_cast<std::size_t>(j)] = magnitude;
    }
    return result;
}

void expect_close(float actual, double expected, double abs_sum, double relative,
                  double absolute, const char* what, int index) {
    const double difference = std::fabs(static_cast<double>(actual) - expected);
    const double tolerance = relative * abs_sum + absolute;
    if (difference <= tolerance) return;
    std::ostringstream message;
    message << what << '[' << index << "]: got " << actual << ", reference " << expected
            << ", difference " << difference << " > tolerance " << tolerance;
    throw std::runtime_error(message.str());
}

[[nodiscard]] bool supports(cpu::Isa isa) noexcept {
    return static_cast<int>(cpu::best_isa()) >= static_cast<int>(isa);
}

// Runs one layer's experts and returns the output vector.
[[nodiscard]] std::vector<float> run_pool(cpu::Isa isa, unsigned threads,
                                          const std::vector<ExpertBlocks>& experts,
                                          const std::vector<float>& x,
                                          const std::vector<float>& weights, int hidden,
                                          int intermediate) {
    cpu::ExpertPool pool(threads, hidden, intermediate, isa);
    std::vector<cpu::ExpertView> views = views_of(experts);
    std::vector<float> out(static_cast<std::size_t>(hidden));
    pool.run(x.data(), views.data(), weights.data(), static_cast<int>(views.size()), out.data());
    return out;
}

// ------------------------------------------------------------------ tests ----
TEST_CASE("flint cpu experts: isa dispatch and argument validation") {
    const cpu::Isa isa = cpu::best_isa();
    const std::string name = cpu::isa_name(isa);
    REQUIRE(name == "scalar" || name == "avx2" || name == "avx512");
    REQUIRE(std::string(cpu::isa_name(cpu::Isa::Scalar)) == "scalar");
    REQUIRE(std::string(cpu::isa_name(cpu::Isa::Avx2)) == "avx2");
    REQUIRE(std::string(cpu::isa_name(cpu::Isa::Avx512)) == "avx512");
    REQUIRE(std::string(cpu::isa_name(static_cast<cpu::Isa>(200))) == "unknown");

    bool threw = false;
    try {
        cpu::ExpertPool pool(0U, 128, 64);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    REQUIRE(threw);

    threw = false;
    try {
        cpu::ExpertPool pool(2U, 100, 64);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    REQUIRE(threw);

    threw = false;
    try {
        cpu::ExpertPool pool(2U, 128, 0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    REQUIRE(threw);

    if (isa != cpu::Isa::Avx512) {
        threw = false;
        try {
            cpu::ExpertPool pool(1U, 128, 64, cpu::Isa::Avx512);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        REQUIRE(threw);
    }

    cpu::ExpertPool pool(3U, 128, 64, cpu::Isa::Scalar);
    REQUIRE(pool.threads() == 3U);
    REQUIRE(pool.isa() == cpu::Isa::Scalar);
}

TEST_CASE("flint cpu experts: engineered blocks match the double reference") {
    constexpr int hidden = 128;
    constexpr int intermediate = 64;
    std::uint32_t state = 0x2545F491U;
    int code_cursor = 0;
    std::vector<ExpertBlocks> experts;
    for (int r = 0; r < 6; ++r) {
        experts.push_back(
            make_expert(hidden, intermediate, /*engineered=*/true, state, code_cursor,
                        static_cast<float>(r) * 0.2F));
    }
    // The fixture must actually contain every scale code and every nibble.
    REQUIRE(code_cursor >= 128);
    REQUIRE(std::any_of(experts[0].gate.begin(), experts[0].gate.end(),
                        [](std::uint8_t value) { return value != 0U; }));

    const std::vector<float> x = make_input(hidden, 11U);
    const std::vector<float> weights = make_weights(experts.size());
    const ReferenceOutput reference = reference_ffn(experts, widen(x), widen(weights), hidden,
                                                    intermediate);

    const std::vector<float> scalar =
        run_pool(cpu::Isa::Scalar, 3U, experts, x, weights, hidden, intermediate);
    for (int j = 0; j < hidden; ++j) {
        expect_close(scalar[static_cast<std::size_t>(j)],
                     reference.out[static_cast<std::size_t>(j)],
                     reference.abs_sum[static_cast<std::size_t>(j)], 1e-5, 1e-6, "scalar", j);
    }

    if (supports(cpu::Isa::Avx2)) {
        const std::vector<float> avx2 =
            run_pool(cpu::Isa::Avx2, 3U, experts, x, weights, hidden, intermediate);
        for (int j = 0; j < hidden; ++j) {
            expect_close(avx2[static_cast<std::size_t>(j)],
                         reference.out[static_cast<std::size_t>(j)],
                         reference.abs_sum[static_cast<std::size_t>(j)], 1e-5, 1e-6, "avx2", j);
            expect_close(avx2[static_cast<std::size_t>(j)], scalar[static_cast<std::size_t>(j)],
                         reference.abs_sum[static_cast<std::size_t>(j)], 3e-5, 1e-6,
                         "avx2 vs scalar", j);
        }
    }

    if (supports(cpu::Isa::Avx512)) {
        const std::vector<float> avx512 =
            run_pool(cpu::Isa::Avx512, 3U, experts, x, weights, hidden, intermediate);
        for (int j = 0; j < hidden; ++j) {
            expect_close(avx512[static_cast<std::size_t>(j)],
                         reference.out[static_cast<std::size_t>(j)],
                         reference.abs_sum[static_cast<std::size_t>(j)], 1e-5, 1e-6, "avx512",
                         j);
            expect_close(avx512[static_cast<std::size_t>(j)], scalar[static_cast<std::size_t>(j)],
                         reference.abs_sum[static_cast<std::size_t>(j)], 3e-5, 1e-6,
                         "avx512 vs scalar", j);
        }
    }
}

TEST_CASE("flint cpu experts: real shapes match the double reference") {
    std::uint32_t state = 0x9E3779B9U;
    int code_cursor = 0;
    std::vector<ExpertBlocks> experts;
    for (int r = 0; r < 3; ++r) {
        experts.push_back(make_expert(kModelHidden, kModelIntermediate, /*engineered=*/false,
                                      state, code_cursor, static_cast<float>(r) * 0.3F));
    }
    const std::vector<float> x = make_input(kModelHidden, 23U);
    const std::vector<float> weights = make_weights(experts.size());
    const ReferenceOutput reference = reference_ffn(experts, widen(x), widen(weights),
                                                    kModelHidden, kModelIntermediate);

    const std::vector<float> scalar = run_pool(cpu::Isa::Scalar, 4U, experts, x, weights,
                                               kModelHidden, kModelIntermediate);
    for (int j = 0; j < kModelHidden; ++j) {
        expect_close(scalar[static_cast<std::size_t>(j)],
                     reference.out[static_cast<std::size_t>(j)],
                     reference.abs_sum[static_cast<std::size_t>(j)], 1e-5, 1e-5, "scalar", j);
    }

    struct Candidate {
        cpu::Isa isa;
        const char* name;
    };
    const Candidate candidates[2] = {{cpu::Isa::Avx2, "avx2"}, {cpu::Isa::Avx512, "avx512"}};
    for (const Candidate& candidate : candidates) {
        if (!supports(candidate.isa)) continue;
        const std::vector<float> vectorized = run_pool(candidate.isa, 4U, experts, x, weights,
                                                       kModelHidden, kModelIntermediate);
        for (int j = 0; j < kModelHidden; ++j) {
            const std::size_t index = static_cast<std::size_t>(j);
            expect_close(vectorized[index], reference.out[index], reference.abs_sum[index],
                         1e-5, 1e-5, candidate.name, j);
            expect_close(vectorized[index], scalar[index], reference.abs_sum[index], 3e-5, 1e-5,
                         "vectorized vs scalar", j);
        }
    }
}

TEST_CASE("flint cpu experts: output is bit-identical across thread counts") {
    std::uint32_t state = 0xC001D00DU;
    int code_cursor = 0;
    std::vector<ExpertBlocks> experts;
    for (int r = 0; r < 6; ++r) {
        experts.push_back(make_expert(kModelHidden, kModelIntermediate, /*engineered=*/false,
                                      state, code_cursor, static_cast<float>(r) * 0.15F));
    }
    const std::vector<float> x = make_input(kModelHidden, 31U);
    const std::vector<float> weights = make_weights(experts.size());
    const cpu::Isa isa = cpu::best_isa();
    const std::vector<float> baseline =
        run_pool(isa, 1U, experts, x, weights, kModelHidden, kModelIntermediate);
    for (unsigned threads : {1U, 2U, 3U, 8U}) {
        const std::vector<float> candidate =
            run_pool(isa, threads, experts, x, weights, kModelHidden, kModelIntermediate);
        REQUIRE(candidate.size() == baseline.size());
        const bool identical =
            std::memcmp(candidate.data(), baseline.data(),
                        baseline.size() * sizeof(float)) == 0;
        if (!identical) {
            for (std::size_t j = 0; j < baseline.size(); ++j) {
                if (std::memcmp(&candidate[j], &baseline[j], sizeof(float)) != 0) {
                    std::ostringstream message;
                    message << "threads=" << threads << ": out[" << j << "] " << candidate[j]
                            << " != threads=1 " << baseline[j];
                    throw std::runtime_error(message.str());
                }
            }
            throw std::runtime_error("thread count changed the output");
        }
    }

    // The scalar ISA has to be thread-count invariant as well.
    const std::vector<float> scalar_base =
        run_pool(cpu::Isa::Scalar, 1U, experts, x, weights, kModelHidden, kModelIntermediate);
    const std::vector<float> scalar_three =
        run_pool(cpu::Isa::Scalar, 3U, experts, x, weights, kModelHidden, kModelIntermediate);
    REQUIRE(std::memcmp(scalar_base.data(), scalar_three.data(),
                        scalar_base.size() * sizeof(float)) == 0);
}

TEST_CASE("flint cpu experts: count bounds and skipped experts") {
    constexpr int hidden = 128;
    constexpr int intermediate = 64;
    std::uint32_t state = 0x1234ABCDU;
    int code_cursor = 0;
    std::vector<ExpertBlocks> experts;
    for (int r = 0; r < kRankLimit; ++r) {
        experts.push_back(make_expert(hidden, intermediate, /*engineered=*/false, state,
                                      code_cursor, static_cast<float>(r) * 0.1F));
    }
    const std::vector<float> x = make_input(hidden, 41U);
    const std::vector<float> weights = make_weights(experts.size());
    const cpu::Isa isa = cpu::best_isa();

    cpu::ExpertPool pool(4U, hidden, intermediate, isa);
    std::vector<cpu::ExpertView> views = views_of(experts);
    std::vector<float> out(static_cast<std::size_t>(hidden), 123.0F);
    pool.run(x.data(), views.data(), weights.data(), 0, out.data());
    for (float value : out) REQUIRE(value == 0.0F);

    // count 8 uses every rank and is fully written.
    std::vector<float> eight(static_cast<std::size_t>(hidden), 123.0F);
    pool.run(x.data(), views.data(), weights.data(), kRankLimit, eight.data());
    for (float value : eight) REQUIRE(std::isfinite(value));

    // A null expert contributes nothing: the result equals the same call with
    // that rank not present at all.
    std::vector<cpu::ExpertView> with_hole = views;
    with_hole[1].gate = nullptr;
    with_hole[1].up = nullptr;
    with_hole[1].down = nullptr;
    std::vector<float> holed(static_cast<std::size_t>(hidden));
    pool.run(x.data(), with_hole.data(), weights.data(), 2, holed.data());
    std::vector<cpu::ExpertView> single = {views[0]};
    std::vector<float> one(static_cast<std::size_t>(hidden));
    pool.run(x.data(), single.data(), weights.data(), 1, one.data());
    REQUIRE(std::memcmp(holed.data(), one.data(), holed.size() * sizeof(float)) == 0);

    // count 8 must differ from count 6 (the extra ranks are real work).
    std::vector<float> six(static_cast<std::size_t>(hidden));
    pool.run(x.data(), views.data(), weights.data(), 6, six.data());
    REQUIRE(std::memcmp(six.data(), eight.data(), six.size() * sizeof(float)) != 0);
}

TEST_CASE("flint cpu experts: bursts and repeated runs") {
    std::uint32_t state = 0xDEADBEEFU;
    int code_cursor = 0;
    std::vector<ExpertBlocks> experts;
    for (int r = 0; r < 5; ++r) {
        experts.push_back(make_expert(kModelHidden, kModelIntermediate, /*engineered=*/false,
                                      state, code_cursor, static_cast<float>(r) * 0.2F));
    }
    const std::vector<float> x = make_input(kModelHidden, 53U);
    const std::vector<float> weights = make_weights(experts.size());
    const cpu::Isa isa = cpu::best_isa();

    cpu::ExpertPool pool(4U, kModelHidden, kModelIntermediate, isa);
    std::vector<cpu::ExpertView> views = views_of(experts);
    std::vector<float> baseline(static_cast<std::size_t>(kModelHidden));
    pool.run(x.data(), views.data(), weights.data(), static_cast<int>(views.size()),
             baseline.data());
    std::vector<float> out(baseline.size());

    auto require_same = [&](const char* phase, int iteration) {
        pool.run(x.data(), views.data(), weights.data(), static_cast<int>(views.size()),
                 out.data());
        if (std::memcmp(out.data(), baseline.data(), out.size() * sizeof(float)) != 0) {
            std::ostringstream message;
            message << phase << " iteration " << iteration << " changed the output";
            throw std::runtime_error(message.str());
        }
    };

    for (int iteration = 0; iteration < 20; ++iteration) require_same("no burst", iteration);

    pool.begin_burst();
    for (int iteration = 0; iteration < 200; ++iteration) {
        require_same("burst", iteration);
    }
    pool.end_burst();
    for (int iteration = 0; iteration < 20; ++iteration) require_same("after burst", iteration);

    // A single-threaded pool (the calling thread is the only worker) takes the
    // same code path minus the hand-off, and must agree too.
    cpu::ExpertPool solo(1U, kModelHidden, kModelIntermediate, isa);
    std::vector<float> solo_out(baseline.size());
    for (int iteration = 0; iteration < 5; ++iteration) {
        solo.run(x.data(), views.data(), weights.data(), static_cast<int>(views.size()),
                 solo_out.data());
        REQUIRE(std::memcmp(solo_out.data(), baseline.data(), solo_out.size() * sizeof(float)) ==
                0);
    }

    // begin_burst / end_burst must be harmless without a run in between.
    pool.begin_burst();
    pool.end_burst();
    require_same("burst off", 0);
}

// ------------------------------------------------------- prefill batch ----
// The batch kernel is the prefill path: many activation rows share one weight
// decode. The reference is the same independent double FFN, one call per
// packed row, so a batch is checked row by row against the format description.
struct BatchFixture {
    std::vector<ExpertBlocks> experts;
    std::vector<int> rows;  // activation row per packed output row
    std::vector<float> x;   // [packed_rows, hidden]
    std::vector<cpu::BatchExpert> batch;
    std::size_t packed_rows{};
};

[[nodiscard]] BatchFixture make_batch_fixture(int hidden, int intermediate,
                                              const std::vector<int>& rows_per_expert,
                                              std::uint32_t seed, bool engineered,
                                              bool shuffle_rows) {
    BatchFixture fixture;
    std::uint32_t state = seed;
    int code_cursor = 0;
    for (std::size_t e = 0; e < rows_per_expert.size(); ++e) {
        fixture.experts.push_back(make_expert(hidden, intermediate, engineered, state,
                                              code_cursor,
                                              static_cast<float>(e) * 0.15F));
    }
    std::size_t total_rows = 0;
    for (const int rows : rows_per_expert) total_rows += static_cast<std::size_t>(rows);
    fixture.packed_rows = total_rows;
    fixture.rows.resize(total_rows);
    for (std::size_t index = 0; index < total_rows; ++index)
        fixture.rows[index] = static_cast<int>(index);
    if (shuffle_rows) {
        // Any permutation is legal: the caller names each packed row's source.
        for (std::size_t index = total_rows; index > 1; --index) {
            const std::size_t other = next_random(state) % index;
            std::swap(fixture.rows[index - 1], fixture.rows[other]);
        }
    }
    fixture.x = make_input(static_cast<int>(total_rows) * hidden, seed ^ 0x9E3779B9U);
    int offset = 0;
    for (std::size_t e = 0; e < rows_per_expert.size(); ++e) {
        cpu::BatchExpert expert;
        const ExpertBlocks& blocks = fixture.experts[e];
        expert.view.gate = blocks.gate.data();
        expert.view.up = blocks.up.data();
        expert.view.down = blocks.down.data();
        expert.view.gate_scale = blocks.gate_scale;
        expert.view.up_scale = blocks.up_scale;
        expert.view.down_scale = blocks.down_scale;
        expert.out_offset = offset;
        expert.rows = rows_per_expert[e];
        fixture.batch.push_back(expert);
        offset += rows_per_expert[e];
    }
    return fixture;
}

[[nodiscard]] std::vector<float> run_batch(cpu::Isa isa, unsigned threads,
                                           const BatchFixture& fixture, int hidden,
                                           int intermediate) {
    cpu::ExpertPool pool(threads, hidden, intermediate, isa);
    std::vector<float> out(fixture.packed_rows * static_cast<std::size_t>(hidden), 0.0F);
    pool.submit_batch(fixture.x.data(), fixture.rows.data(), fixture.batch.data(),
                      static_cast<int>(fixture.batch.size()), out.data());
    pool.wait_batch();
    return out;
}

void check_batch_against_reference(const BatchFixture& fixture, int hidden, int intermediate,
                                   cpu::Isa isa, const char* name) {
    const std::vector<float> actual = run_batch(isa, 3U, fixture, hidden, intermediate);
    const std::vector<double> unit(1, 1.0);
    for (const cpu::BatchExpert& expert : fixture.batch) {
        std::size_t index = 0;
        int base = 0;
        while (base != expert.out_offset) base += fixture.batch[index++].rows;
        for (int k = 0; k < expert.rows; ++k) {
            const std::size_t packed = static_cast<std::size_t>(expert.out_offset + k);
            const std::size_t source =
                static_cast<std::size_t>(fixture.rows[packed]) * static_cast<std::size_t>(hidden);
            const std::vector<double> x_row(fixture.x.begin() + static_cast<long>(source),
                                            fixture.x.begin() + static_cast<long>(source) +
                                                hidden);
            const ReferenceOutput reference =
                reference_ffn({fixture.experts[index]}, x_row, unit, hidden, intermediate);
            for (int j = 0; j < hidden; ++j) {
                const std::size_t offset =
                    packed * static_cast<std::size_t>(hidden) + static_cast<std::size_t>(j);
                expect_close(actual[offset], reference.out[static_cast<std::size_t>(j)],
                             reference.abs_sum[static_cast<std::size_t>(j)], 1e-5, 1e-6, name,
                             static_cast<int>(offset));
            }
        }
    }
}

TEST_CASE("flint cpu experts: prefill batch matches the double reference") {
    constexpr int hidden = 128;
    constexpr int intermediate = 64;
    const std::vector<int> rows_per_expert = {1, 2, 3, 4, 1, 2};
    const BatchFixture engineered =
        make_batch_fixture(hidden, intermediate, rows_per_expert, 0x1234ABCDU, true, true);
    const BatchFixture random =
        make_batch_fixture(hidden, intermediate, rows_per_expert, 0x5678EF01U, false, true);

    check_batch_against_reference(engineered, hidden, intermediate, cpu::Isa::Scalar, "scalar");
    check_batch_against_reference(random, hidden, intermediate, cpu::Isa::Scalar, "scalar");
    if (supports(cpu::Isa::Avx2)) {
        check_batch_against_reference(engineered, hidden, intermediate, cpu::Isa::Avx2, "avx2");
        check_batch_against_reference(random, hidden, intermediate, cpu::Isa::Avx2, "avx2");
    }
    if (supports(cpu::Isa::Avx512)) {
        check_batch_against_reference(engineered, hidden, intermediate, cpu::Isa::Avx512,
                                      "avx512");
        check_batch_against_reference(random, hidden, intermediate, cpu::Isa::Avx512, "avx512");
    }

    // The result must not depend on the thread count, and run() must still
    // work after a batch (the pool switches job kinds).
    const cpu::Isa isa = cpu::best_isa();
    const std::vector<float> single = run_batch(isa, 1U, engineered, hidden, intermediate);
    for (unsigned threads : {2U, 3U, 8U}) {
        const std::vector<float> many = run_batch(isa, threads, engineered, hidden, intermediate);
        REQUIRE(std::memcmp(single.data(), many.data(), single.size() * sizeof(float)) == 0);
    }
    {
        cpu::ExpertPool pool(3U, hidden, intermediate, isa);
        std::vector<float> out(static_cast<std::size_t>(hidden), 0.0F);
        std::vector<cpu::ExpertView> views = views_of(engineered.experts);
        const std::vector<float> weights = make_weights(views.size());
        pool.run(engineered.x.data(), views.data(), weights.data(),
                 static_cast<int>(views.size()), out.data());
        for (const float value : out) REQUIRE(std::isfinite(value));
        // And the batch after the single-row job.
        std::vector<float> batch_out(engineered.packed_rows * static_cast<std::size_t>(hidden));
        pool.submit_batch(engineered.x.data(), engineered.rows.data(), engineered.batch.data(),
                          static_cast<int>(engineered.batch.size()), batch_out.data());
        pool.wait_batch();
        REQUIRE(std::memcmp(batch_out.data(), single.data(),
                            batch_out.size() * sizeof(float)) == 0);
    }
}

TEST_CASE("flint cpu experts: prefill batch at model shapes") {
    const std::vector<int> rows_per_expert = {1, 2, 4, 8};
    const BatchFixture fixture =
        make_batch_fixture(kModelHidden, kModelIntermediate, rows_per_expert, 0x77AA33CCU, false,
                           true);
    for (cpu::Isa isa : {cpu::Isa::Scalar, cpu::Isa::Avx2, cpu::Isa::Avx512}) {
        if (!supports(isa)) continue;
        check_batch_against_reference(fixture, kModelHidden, kModelIntermediate, isa,
                                      cpu::isa_name(isa));
    }
}

TEST_CASE("flint cpu experts: prefill batch validates and handles null experts") {
    constexpr int hidden = 128;
    constexpr int intermediate = 64;
    const BatchFixture fixture =
        make_batch_fixture(hidden, intermediate, {1, 2, 2}, 0x0BADF00DU, false, false);
    cpu::ExpertPool pool(2U, hidden, intermediate, cpu::best_isa());

    // A null expert contributes zeros for every one of its rows.
    BatchFixture nulled = fixture;
    nulled.batch[1].view.gate = nullptr;
    nulled.batch[1].view.up = nullptr;
    nulled.batch[1].view.down = nullptr;
    std::vector<float> out(nulled.packed_rows * static_cast<std::size_t>(hidden), 1.0F);
    pool.submit_batch(nulled.x.data(), nulled.rows.data(), nulled.batch.data(),
                      static_cast<int>(nulled.batch.size()), out.data());
    pool.wait_batch();
    const std::size_t begin = static_cast<std::size_t>(nulled.batch[1].out_offset) * hidden;
    const std::size_t end = begin + static_cast<std::size_t>(nulled.batch[1].rows) * hidden;
    for (std::size_t index = begin; index < end; ++index) REQUIRE(out[index] == 0.0F);
    REQUIRE(out[begin - 1] != 0.0F);
    REQUIRE(out[end] != 0.0F);

    // Rows outside 1..kBatchRows and a negative count are rejected before any
    // work is queued.
    for (const int bad_rows : {0, cpu::kBatchRows + 1}) {
        BatchFixture bad = fixture;
        bad.batch[0].rows = bad_rows;
        bool threw = false;
        try {
            pool.submit_batch(bad.x.data(), bad.rows.data(), bad.batch.data(),
                              static_cast<int>(bad.batch.size()), out.data());
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        REQUIRE(threw);
    }
    bool threw = false;
    try {
        pool.submit_batch(fixture.x.data(), fixture.rows.data(), fixture.batch.data(), -1,
                          out.data());
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    REQUIRE(threw);
}

TEST_CASE("flint cpu experts: benchmark") {
    const char* enabled = std::getenv("STRATA_FLINT_CPU_BENCH");
    if (enabled == nullptr || std::string(enabled) != "1") {
        SKIP("set STRATA_FLINT_CPU_BENCH=1 to run the benchmark");
    }
    constexpr int kLayers = 47;
    constexpr int kExperts = 5;  // the routed experts that live in host RAM
    const std::size_t record_count = static_cast<std::size_t>(kLayers) * kExperts;

    std::vector<std::uint8_t> records(record_count * kExpertRecordBytes);
    std::uint32_t state = 0x5EED5EEDU;
    for (std::size_t offset = 0; offset + 8 <= records.size(); offset += 8) {
        const std::uint64_t value = (static_cast<std::uint64_t>(next_random(state)) << 32U) |
                                    next_random(state);
        std::memcpy(records.data() + offset, &value, sizeof(value));
    }
    // Keep the UE4M3 scales realistic (0x38..0x40) so the benchmark measures
    // the real kernel mix rather than overflowing activations.
    for (std::size_t record = 0; record < record_count; ++record) {
        std::uint8_t* base = records.data() + record * kExpertRecordBytes;
        for (std::size_t offset = 0; offset + kBlockBytes <= kExpertRecordBytes;
             offset += kBlockBytes) {
            const std::uint8_t code = static_cast<std::uint8_t>(0x38U + (offset / kBlockBytes) % 9U);
            for (int s = 0; s < 4; ++s) base[offset + static_cast<std::size_t>(s)] = code;
        }
    }

    struct Layer {
        cpu::ExpertView views[kExperts];
        std::vector<float> x;
    };
    std::vector<Layer> layers(static_cast<std::size_t>(kLayers));
    const std::size_t up_region = static_cast<std::size_t>(kModelIntermediate) * kModelHidden / 64 * 36;
    for (int layer = 0; layer < kLayers; ++layer) {
        Layer& entry = layers[static_cast<std::size_t>(layer)];
        entry.x = make_input(kModelHidden, static_cast<std::uint32_t>(100 + layer));
        for (int e = 0; e < kExperts; ++e) {
            const std::size_t record = static_cast<std::size_t>(layer) * kExperts +
                                       static_cast<std::size_t>(e);
            std::uint8_t* base = records.data() + record * kExpertRecordBytes;
            cpu::ExpertView& view = entry.views[e];
            view.gate = base;
            view.up = base + up_region;
            view.down = base + 2 * up_region;
            view.gate_scale = 0.75F;
            view.up_scale = 0.5F;
            view.down_scale = 1.25F;
        }
    }
    const std::vector<float> weights = make_weights(kExperts);
    const double bytes = static_cast<double>(record_count) * static_cast<double>(kExpertRecordBytes);

    for (unsigned threads : {1U, 2U, 4U, 6U, 8U}) {
        cpu::ExpertPool pool(threads, kModelHidden, kModelIntermediate, cpu::best_isa());
        std::vector<float> out(static_cast<std::size_t>(kModelHidden));
        pool.begin_burst();
        auto decode_token = [&]() {
            for (Layer& layer : layers) {
                pool.run(layer.x.data(), layer.views, weights.data(), kExperts, out.data());
            }
        };
        decode_token();  // warm-up (page faults, first-touch, caches)
        constexpr int kIterations = 5;
        const auto start = std::chrono::steady_clock::now();
        for (int iteration = 0; iteration < kIterations; ++iteration) decode_token();
        const auto end = std::chrono::steady_clock::now();
        pool.end_burst();
        const double seconds = std::chrono::duration<double>(end - start).count();
        const double milliseconds = seconds * 1000.0 / kIterations;
        const double gigabytes_per_second = bytes / (milliseconds / 1000.0) / 1e9;
        for (float value : out) REQUIRE(std::isfinite(value));
        std::cout << "BENCH isa=" << cpu::isa_name(pool.isa()) << " threads=" << threads << ": "
                  << milliseconds << " ms/token, " << gigabytes_per_second << " GB/s ("
                  << bytes / 1e6 << " MB of expert records per token)\n";
    }

    // Prefill batch: the same records with r route rows per expert. The cost
    // model the runtime's row cap comes from is ms/expert = read + r * compute;
    // this prints both so a cap change can be checked against the machine.
    for (const int rows_per_expert : {1, 2, 4, 8}) {
        const std::size_t expert_total = static_cast<std::size_t>(kLayers) * kExperts;
        const std::size_t total_rows = expert_total * static_cast<std::size_t>(rows_per_expert);
        std::vector<cpu::BatchExpert> batch(expert_total);
        std::vector<int> row_index(total_rows);
        for (std::size_t index = 0; index < total_rows; ++index)
            row_index[index] = static_cast<int>(index);
        const std::vector<float> filler = make_input(kModelHidden, 0xBEEF1234U);
        std::vector<float> batch_x(total_rows * kModelHidden);
        for (std::size_t index = 0; index < total_rows; ++index)
            std::copy(filler.begin(), filler.end(),
                      batch_x.begin() + static_cast<long>(index * kModelHidden));
        for (int layer = 0; layer < kLayers; ++layer) {
            for (int e = 0; e < kExperts; ++e) {
                const std::size_t index =
                    static_cast<std::size_t>(layer) * kExperts + static_cast<std::size_t>(e);
                batch[index].view = layers[static_cast<std::size_t>(layer)].views[e];
                batch[index].out_offset = static_cast<int>(index) * rows_per_expert;
                batch[index].rows = rows_per_expert;
            }
        }
        std::vector<float> batch_out(total_rows * kModelHidden);
        cpu::ExpertPool pool(8U, kModelHidden, kModelIntermediate, cpu::best_isa());
        auto batch_pass = [&]() {
            pool.submit_batch(batch_x.data(), row_index.data(), batch.data(),
                              static_cast<int>(batch.size()), batch_out.data());
            pool.wait_batch();
        };
        batch_pass();  // warm-up
        // Best of five: the first passes of a 400 MB record set also pay page
        // faults, and a kernel-cost check wants the steady state.
        constexpr int kBatchIterations = 5;
        double batch_ms = std::numeric_limits<double>::infinity();
        for (int iteration = 0; iteration < kBatchIterations; ++iteration) {
            const auto batch_start = std::chrono::steady_clock::now();
            batch_pass();
            const auto batch_end = std::chrono::steady_clock::now();
            batch_ms = std::min(batch_ms,
                                std::chrono::duration<double>(batch_end - batch_start).count() *
                                    1000.0);
        }
        for (const float value : batch_out) REQUIRE(std::isfinite(value));
        std::cout << "BENCH batch rows=" << rows_per_expert << " threads=8: "
                  << batch_ms * 1000.0 / static_cast<double>(expert_total) << " us/expert, "
                  << batch_ms * 1000.0 / static_cast<double>(total_rows) << " us/row, "
                  << bytes / (batch_ms / 1000.0) / 1e9 << " GB/s of records\n";
    }
}

}  // namespace
