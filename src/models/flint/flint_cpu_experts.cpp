// Host NVFP4 expert FFN for hybrid Flint decode. See
// include/strata/models/flint/flint_cpu_experts.hpp for the contract.
//
// Three kernels exist per phase: a scalar reference and AVX2/AVX-512 versions
// that differ only in vector width. Each output row is a whole dot product
// computed by one thread, and the accumulate order inside that dot is fixed by
// the instruction sequence, so the result does not depend on how rows are
// spread across threads. The phase-1 barrier makes every mid row visible
// before any thread starts the down combine.

#include "strata/models/flint/flint_cpu_experts.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define STRATA_FLINT_CPU_X86 1
#else
#define STRATA_FLINT_CPU_X86 0
#endif

namespace strata::flint::cpu {
namespace {

constexpr int kBlockColumns = 64;
constexpr int kBlockBytes = 36;
constexpr int kSubBlock = 16;
constexpr int kAccumulators = 2;
constexpr int kRankLimit = 8;  // dev::kRouteRankLimit; count is 0..8

// llama.cpp's kvalues_fp4 == 2 * E2M1, paired with a UE4M3 decode that returns
// raw * 0.5, so table[code] * scale is exactly the dequantised weight
// E2M1(code) * raw(d). Same table and reasoning as the device kernels.
alignas(64) constexpr float kNvfp4Values[16] = {
    0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 6.0F, 8.0F, 12.0F,
    0.0F, -1.0F, -2.0F, -3.0F, -4.0F, -6.0F, -8.0F, -12.0F};

// ggml_ue4m3_to_fp32: 0x7F is the NaN pattern and decodes to zero, a zero
// exponent is subnormal (m * 2^-10, i.e. m * 2^-9 halved), and the stored
// scale is doubled: 2^(e-7) * 0.5 == 2^(e-8) for a normal exponent. That power
// of two is built from its exponent field (e + 119 == e - 8 + 127, as on the
// device), which is exact and needs no ldexp call.
[[nodiscard]] constexpr float ue4m3_to_f32(std::uint8_t code) noexcept {
    if (code == 0x7FU) return 0.0F;
    const unsigned exponent = (code >> 3U) & 0xFU;
    const unsigned mantissa = code & 0x7U;
    if (exponent == 0U) return static_cast<float>(mantissa) * 0.0009765625F;
    return (1.0F + static_cast<float>(mantissa) * 0.125F) *
           std::bit_cast<float>(static_cast<std::uint32_t>(exponent + 119U) << 23U);
}

// Every byte value resolved once at compile time. The kernels read one scale
// per 16-value sub-block, so a lookup is a single broadcast load instead of a
// shift/mask/bit-cast sequence per row -- that sequence was a third of the
// kernel's time. Indexing all 256 values keeps the decode exact for any byte,
// including one with bit 7 set, which the device's formula ignores too.
struct Ue4m3Scales {
    float values[256];
    constexpr Ue4m3Scales() : values{} {
        for (unsigned code = 0; code < 256U; ++code) {
            values[code] = ue4m3_to_f32(static_cast<std::uint8_t>(code));
        }
    }
};
alignas(64) constexpr Ue4m3Scales kUe4m3{};

// dev::k_silu_mul: out = v / (1 + exp(-v)) * w, in FP32.
[[nodiscard]] inline float silu_mul_value(float gate, float up) noexcept {
    return gate / (1.0F + std::exp(-gate)) * up;
}

inline void cpu_pause() noexcept {
#if STRATA_FLINT_CPU_X86
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

// ---------------------------------------------------------------- scalar ----
// A transcription of the device's nvfp4_apply(): four 4-value partials per
// 16-value sub-block, added pairwise, then scaled once. Kept as the reference
// the vector paths are checked against and as the portable fallback.
[[nodiscard]] float row_dot_scalar(const std::uint8_t* row, const float* x,
                                   int columns) noexcept {
    float accumulator = 0.0F;
    const int blocks = columns / kBlockColumns;
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* block = row + static_cast<std::size_t>(b) * kBlockBytes;
        const float* xb = x + static_cast<std::size_t>(b) * kBlockColumns;
        for (int s = 0; s < 4; ++s) {
            std::uint32_t q0 = 0;
            std::uint32_t q1 = 0;
            std::memcpy(&q0, block + 4 + s * 8, sizeof(q0));
            std::memcpy(&q1, block + 8 + s * 8, sizeof(q1));
            const std::uint32_t codes[4] = {q0 & 0x0F0F0F0FU, q1 & 0x0F0F0F0FU,
                                            (q0 >> 4U) & 0x0F0F0F0FU,
                                            (q1 >> 4U) & 0x0F0F0F0FU};
            const float* xv = xb + s * kSubBlock;
            float partial[4];
            for (int c = 0; c < 4; ++c) {
                const std::uint32_t v = codes[c];
                float value = kNvfp4Values[v & 0xFU] * xv[4 * c + 0];
                value = std::fma(kNvfp4Values[(v >> 8U) & 0xFU], xv[4 * c + 1], value);
                value = std::fma(kNvfp4Values[(v >> 16U) & 0xFU], xv[4 * c + 2], value);
                value = std::fma(kNvfp4Values[v >> 24U], xv[4 * c + 3], value);
                partial[c] = value;
            }
            accumulator = std::fma((partial[0] + partial[1]) + (partial[2] + partial[3]),
                                   kUe4m3.values[block[s]], accumulator);
        }
    }
    return accumulator;
}

[[nodiscard]] float combine_scalar(float weight, float value, float accumulator) noexcept {
    return std::fma(weight, value, accumulator);
}

#if STRATA_FLINT_CPU_X86
// ---------------------------------------------------------------- AVX-512 ----
// A sub-block is 16 values behind 8 nibble-pair bytes: two 4-byte words sitting
// contiguously at offset 4 + 8*s..11 + 8*s. One 8-byte load, one byte split
// (low nibbles, high nibbles), one zero-extend to 16 dwords, one 16-entry
// permute: the 16 lanes are already in sub-block order, so the activations and
// the sub-block scale are used without a shuffle.
[[gnu::target("avx512f,fma")]]
inline __m512 nvfp4_decode16_avx512(const std::uint8_t* block, int sub, __m512 table) noexcept {
    std::uint64_t packed = 0;
    std::memcpy(&packed, block + 4 + sub * 8, sizeof(packed));
    const __m128i raw = _mm_cvtsi64_si128(static_cast<long long>(packed));
    const __m128i mask = _mm_set1_epi8(static_cast<char>(0x0F));
    const __m128i low = _mm_and_si128(raw, mask);
    const __m128i high = _mm_and_si128(_mm_srli_epi32(raw, 4), mask);
    const __m128i nibbles = _mm_unpacklo_epi64(low, high);
    return _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nibbles), table);
}

[[gnu::target("avx512f,fma")]]
inline __m512 nvfp4_apply16_avx512(const std::uint8_t* block, int sub, const float* x,
                                   __m512 table, __m512 accumulator) noexcept {
    const __m512 values = nvfp4_decode16_avx512(block, sub, table);
    const __m512 activations = _mm512_loadu_ps(x + sub * kSubBlock);
    return _mm512_fmadd_ps(_mm512_mul_ps(values, activations),
                           _mm512_set1_ps(kUe4m3.values[block[sub]]), accumulator);
}

// Fixed pairwise tree: one store per row, deterministic whatever the compiler
// does with the surrounding loop.
[[gnu::target("avx512f,fma")]]
inline float hsum_avx512(__m512 value) noexcept {
    alignas(64) float lanes[16];
    _mm512_store_ps(lanes, value);
    const float a = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    const float b = (lanes[4] + lanes[5]) + (lanes[6] + lanes[7]);
    const float c = (lanes[8] + lanes[9]) + (lanes[10] + lanes[11]);
    const float d = (lanes[12] + lanes[13]) + (lanes[14] + lanes[15]);
    return (a + b) + (c + d);
}

[[gnu::target("avx512f,fma")]]
[[nodiscard]] float row_dot_avx512(const std::uint8_t* row, const float* x,
                                   int columns) noexcept {
    const __m512 table = _mm512_loadu_ps(kNvfp4Values);
    __m512 accumulators[kAccumulators] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
    const int blocks = columns / kBlockColumns;
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* block = row + static_cast<std::size_t>(b) * kBlockBytes;
        const float* xb = x + static_cast<std::size_t>(b) * kBlockColumns;
        accumulators[0] = nvfp4_apply16_avx512(block, 0, xb, table, accumulators[0]);
        accumulators[1] = nvfp4_apply16_avx512(block, 1, xb, table, accumulators[1]);
        accumulators[0] = nvfp4_apply16_avx512(block, 2, xb, table, accumulators[0]);
        accumulators[1] = nvfp4_apply16_avx512(block, 3, xb, table, accumulators[1]);
    }
    return hsum_avx512(_mm512_add_ps(accumulators[0], accumulators[1]));
}

[[gnu::target("avx512f,fma")]]
[[nodiscard]] inline float combine_avx512(float weight, float value,
                                          float accumulator) noexcept {
    return _mm_cvtss_f32(
        _mm_fmadd_ss(_mm_set_ss(weight), _mm_set_ss(value), _mm_set_ss(accumulator)));
}

[[gnu::target("avx512f,fma")]]
void gate_up_avx512(const ExpertView* experts, const float* x, int hidden,
                    std::size_t row_bytes, int begin, int end, int count, int intermediate,
                    float* mid) noexcept {
    const __m512 table = _mm512_loadu_ps(kNvfp4Values);
    const int blocks = hidden / kBlockColumns;
    for (int r = 0; r < count; ++r) {
        const int base = r * intermediate;
        const int lo = begin > base ? begin : base;
        const int hi = end < base + intermediate ? end : base + intermediate;
        if (lo >= hi) continue;
        const ExpertView& expert = experts[r];
        if (expert.gate == nullptr || expert.up == nullptr) {
            std::fill(mid + lo, mid + hi, 0.0F);
            continue;
        }
        for (int i = lo; i < hi; ++i) {
            const std::size_t offset = static_cast<std::size_t>(i - base) * row_bytes;
            const std::uint8_t* gate_row = expert.gate + offset;
            const std::uint8_t* up_row = expert.up + offset;
            __m512 gate_acc[kAccumulators] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
            __m512 up_acc[kAccumulators] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
            for (int b = 0; b < blocks; ++b) {
                const std::uint8_t* gate_block =
                    gate_row + static_cast<std::size_t>(b) * kBlockBytes;
                const std::uint8_t* up_block = up_row + static_cast<std::size_t>(b) * kBlockBytes;
                const float* xb = x + static_cast<std::size_t>(b) * kBlockColumns;
                gate_acc[0] = nvfp4_apply16_avx512(gate_block, 0, xb, table, gate_acc[0]);
                up_acc[0] = nvfp4_apply16_avx512(up_block, 0, xb, table, up_acc[0]);
                gate_acc[1] = nvfp4_apply16_avx512(gate_block, 1, xb, table, gate_acc[1]);
                up_acc[1] = nvfp4_apply16_avx512(up_block, 1, xb, table, up_acc[1]);
                gate_acc[0] = nvfp4_apply16_avx512(gate_block, 2, xb, table, gate_acc[0]);
                up_acc[0] = nvfp4_apply16_avx512(up_block, 2, xb, table, up_acc[0]);
                gate_acc[1] = nvfp4_apply16_avx512(gate_block, 3, xb, table, gate_acc[1]);
                up_acc[1] = nvfp4_apply16_avx512(up_block, 3, xb, table, up_acc[1]);
            }
            const float gate_value =
                hsum_avx512(_mm512_add_ps(gate_acc[0], gate_acc[1])) * expert.gate_scale;
            const float up_value =
                hsum_avx512(_mm512_add_ps(up_acc[0], up_acc[1])) * expert.up_scale;
            mid[i] = silu_mul_value(gate_value, up_value);
        }
    }
}

[[gnu::target("avx512f,fma")]]
void down_avx512(const ExpertView* experts, const float* mid, const float* weights, int count,
                 int intermediate, std::size_t row_bytes, int begin, int end,
                 float* out) noexcept {
    for (int j = begin; j < end; ++j) {
        float accumulator = 0.0F;
        for (int r = 0; r < count; ++r) {
            const ExpertView& expert = experts[r];
            if (expert.down == nullptr) continue;
            const std::uint8_t* row = expert.down + static_cast<std::size_t>(j) * row_bytes;
            const float* mid_row = mid + static_cast<std::size_t>(r) * intermediate;
            const float value = row_dot_avx512(row, mid_row, intermediate) * expert.down_scale;
            const float weight = weights != nullptr ? weights[r] : 1.0F;
            accumulator = combine_avx512(weight, value, accumulator);
        }
        out[j] = accumulator;
    }
}

// ------------------------------------------------------ AVX-512 prefill batch ----
// The decode kernels read every weight row once for one activation row. A
// prefill batch has several activation rows per expert, so these kernels decode
// a weight row once and apply it to all R rows: R accumulators per projection,
// one pass over the record. The arithmetic order per row is the same as the
// decode kernel's (one accumulator per sub-block slot, added pairwise at the
// end), so a batch row and a run() row differ only by the accumulation split
// that the FP32 tolerance already covers.
// One accumulator chain per row is enough to hide the FMA latency for two or
// more rows; a single row would serialize on one 4-cycle chain per projection,
// so it alternates two (the decode kernels' arrangement).
template <int R>
[[nodiscard]] constexpr int batch_chains() noexcept {
    return R == 1 ? 2 : 1;
}

template <int R>
[[gnu::target("avx512f,fma")]]
void gate_up_rows_avx512(const std::uint8_t* gate_row, const std::uint8_t* up_row,
                         const float* const* xs, int hidden, float gate_scale, float up_scale,
                         float* mid, int mid_stride, int i) noexcept {
    static_assert(R >= 1 && R <= kBatchRows, "row count out of range");
    constexpr int kChains = batch_chains<R>();
    const __m512 table = _mm512_loadu_ps(kNvfp4Values);
    __m512 gate_acc[R][kChains];
    __m512 up_acc[R][kChains];
    for (int k = 0; k < R; ++k) {
        for (int c = 0; c < kChains; ++c) {
            gate_acc[k][c] = _mm512_setzero_ps();
            up_acc[k][c] = _mm512_setzero_ps();
        }
    }
    const int blocks = hidden / kBlockColumns;
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* gate_block = gate_row + static_cast<std::size_t>(b) * kBlockBytes;
        const std::uint8_t* up_block = up_row + static_cast<std::size_t>(b) * kBlockBytes;
        for (int s = 0; s < 4; ++s) {
            const __m512 gate_values = nvfp4_decode16_avx512(gate_block, s, table);
            const __m512 up_values = nvfp4_decode16_avx512(up_block, s, table);
            const __m512 gate_scale_block = _mm512_set1_ps(kUe4m3.values[gate_block[s]]);
            const __m512 up_scale_block = _mm512_set1_ps(kUe4m3.values[up_block[s]]);
            const int offset = b * kBlockColumns + s * kSubBlock;
            const int chain = s & (kChains - 1);
            for (int k = 0; k < R; ++k) {
                const __m512 activations = _mm512_loadu_ps(xs[k] + offset);
                gate_acc[k][chain] = _mm512_fmadd_ps(_mm512_mul_ps(gate_values, activations),
                                                     gate_scale_block, gate_acc[k][chain]);
                up_acc[k][chain] = _mm512_fmadd_ps(_mm512_mul_ps(up_values, activations),
                                                   up_scale_block, up_acc[k][chain]);
            }
        }
    }
    for (int k = 0; k < R; ++k) {
        __m512 gate_total = gate_acc[k][0];
        __m512 up_total = up_acc[k][0];
        for (int c = 1; c < kChains; ++c) {
            gate_total = _mm512_add_ps(gate_total, gate_acc[k][c]);
            up_total = _mm512_add_ps(up_total, up_acc[k][c]);
        }
        const float gate_value = hsum_avx512(gate_total) * gate_scale;
        const float up_value = hsum_avx512(up_total) * up_scale;
        mid[static_cast<std::size_t>(k) * static_cast<std::size_t>(mid_stride) +
            static_cast<std::size_t>(i)] = silu_mul_value(gate_value, up_value);
    }
}

template <int R>
[[gnu::target("avx512f,fma")]]
void down_rows_avx512(const std::uint8_t* row, const float* mid, int intermediate, float* out,
                      int out_stride, float down_scale, int j) noexcept {
    static_assert(R >= 1 && R <= kBatchRows, "row count out of range");
    constexpr int kChains = batch_chains<R>();
    const __m512 table = _mm512_loadu_ps(kNvfp4Values);
    __m512 accumulators[R][kChains];
    for (int k = 0; k < R; ++k)
        for (int c = 0; c < kChains; ++c) accumulators[k][c] = _mm512_setzero_ps();
    const int blocks = intermediate / kBlockColumns;
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* block = row + static_cast<std::size_t>(b) * kBlockBytes;
        for (int s = 0; s < 4; ++s) {
            const __m512 values = nvfp4_decode16_avx512(block, s, table);
            const __m512 scale = _mm512_set1_ps(kUe4m3.values[block[s]]);
            const int offset = b * kBlockColumns + s * kSubBlock;
            const int chain = s & (kChains - 1);
            for (int k = 0; k < R; ++k) {
                const __m512 activations =
                    _mm512_loadu_ps(mid + static_cast<std::size_t>(k) *
                                              static_cast<std::size_t>(intermediate) + offset);
                accumulators[k][chain] = _mm512_fmadd_ps(_mm512_mul_ps(values, activations),
                                                         scale, accumulators[k][chain]);
            }
        }
    }
    for (int k = 0; k < R; ++k) {
        __m512 total = accumulators[k][0];
        for (int c = 1; c < kChains; ++c) total = _mm512_add_ps(total, accumulators[k][c]);
        out[static_cast<std::size_t>(k) * static_cast<std::size_t>(out_stride) +
            static_cast<std::size_t>(j)] = hsum_avx512(total) * down_scale;
    }
}

// ------------------------------------------------------------------- AVX2 ----
// The same split, one 256-bit register per half of a sub-block. The 16-entry
// table does not fit an 8-lane permute, so the three magnitude bits index an
// 8-entry table and bit 3 becomes the sign bit of an XOR.
[[gnu::target("avx2,fma")]]
inline __m256 nvfp4_lookup_avx2(__m256i index, __m256 table) noexcept {
    const __m256 magnitudes = _mm256_permutevar8x32_ps(table, _mm256_and_si256(index,
                                                                              _mm256_set1_epi32(7)));
    const __m256i sign_bits =
        _mm256_slli_epi32(_mm256_and_si256(index, _mm256_set1_epi32(8)), 28);
    return _mm256_xor_ps(magnitudes, _mm256_castsi256_ps(sign_bits));
}

[[gnu::target("avx2,fma")]]
inline void nvfp4_decode16_avx2(const std::uint8_t* block, int sub, __m256 table, __m256& low,
                                __m256& high) noexcept {
    std::uint64_t packed = 0;
    std::memcpy(&packed, block + 4 + sub * 8, sizeof(packed));
    const __m128i raw = _mm_cvtsi64_si128(static_cast<long long>(packed));
    const __m256i bytes = _mm256_cvtepu8_epi32(raw);
    const __m256i low_index = _mm256_and_si256(bytes, _mm256_set1_epi32(0x0F));
    const __m256i high_index =
        _mm256_and_si256(_mm256_srli_epi32(bytes, 4), _mm256_set1_epi32(0x0F));
    low = nvfp4_lookup_avx2(low_index, table);
    high = nvfp4_lookup_avx2(high_index, table);
}

[[gnu::target("avx2,fma")]]
inline void nvfp4_apply16_avx2(const std::uint8_t* block, int sub, const float* x, __m256 table,
                               __m256& accumulator_low, __m256& accumulator_high) noexcept {
    __m256 values_low;
    __m256 values_high;
    nvfp4_decode16_avx2(block, sub, table, values_low, values_high);
    const float* activations = x + sub * kSubBlock;
    const __m256 scale = _mm256_set1_ps(kUe4m3.values[block[sub]]);
    accumulator_low = _mm256_fmadd_ps(_mm256_mul_ps(values_low, _mm256_loadu_ps(activations)),
                                      scale, accumulator_low);
    accumulator_high = _mm256_fmadd_ps(
        _mm256_mul_ps(values_high, _mm256_loadu_ps(activations + 8)), scale, accumulator_high);
}

[[gnu::target("avx2,fma")]]
inline float hsum_avx2(__m256 value) noexcept {
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, value);
    const float a = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    const float b = (lanes[4] + lanes[5]) + (lanes[6] + lanes[7]);
    return a + b;
}

// A 16-value sub-block is two 8-lane vectors: low lanes hold values 0..7 and
// high lanes values 8..15. They are independent accumulators, and alternating
// the two sub-block slots keeps four FMA chains in flight.
[[gnu::target("avx2,fma")]]
[[nodiscard]] float row_dot_avx2(const std::uint8_t* row, const float* x, int columns) noexcept {
    const __m256 table = _mm256_loadu_ps(kNvfp4Values);
    __m256 low0 = _mm256_setzero_ps();
    __m256 low1 = _mm256_setzero_ps();
    __m256 high0 = _mm256_setzero_ps();
    __m256 high1 = _mm256_setzero_ps();
    const int blocks = columns / kBlockColumns;
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* block = row + static_cast<std::size_t>(b) * kBlockBytes;
        const float* xb = x + static_cast<std::size_t>(b) * kBlockColumns;
        nvfp4_apply16_avx2(block, 0, xb, table, low0, high0);
        nvfp4_apply16_avx2(block, 1, xb, table, low1, high1);
        nvfp4_apply16_avx2(block, 2, xb, table, low0, high0);
        nvfp4_apply16_avx2(block, 3, xb, table, low1, high1);
    }
    return hsum_avx2(_mm256_add_ps(_mm256_add_ps(low0, low1), _mm256_add_ps(high0, high1)));
}

[[gnu::target("avx2,fma")]]
[[nodiscard]] inline float combine_avx2(float weight, float value, float accumulator) noexcept {
    return _mm_cvtss_f32(
        _mm_fmadd_ss(_mm_set_ss(weight), _mm_set_ss(value), _mm_set_ss(accumulator)));
}

[[gnu::target("avx2,fma")]]
void gate_up_avx2(const ExpertView* experts, const float* x, int hidden, std::size_t row_bytes,
                  int begin, int end, int count, int intermediate, float* mid) noexcept {
    const __m256 table = _mm256_loadu_ps(kNvfp4Values);
    const int blocks = hidden / kBlockColumns;
    for (int r = 0; r < count; ++r) {
        const int base = r * intermediate;
        const int lo = begin > base ? begin : base;
        const int hi = end < base + intermediate ? end : base + intermediate;
        if (lo >= hi) continue;
        const ExpertView& expert = experts[r];
        if (expert.gate == nullptr || expert.up == nullptr) {
            std::fill(mid + lo, mid + hi, 0.0F);
            continue;
        }
        for (int i = lo; i < hi; ++i) {
            const std::size_t offset = static_cast<std::size_t>(i - base) * row_bytes;
            const std::uint8_t* gate_row = expert.gate + offset;
            const std::uint8_t* up_row = expert.up + offset;
            __m256 gate_low0 = _mm256_setzero_ps();
            __m256 gate_low1 = _mm256_setzero_ps();
            __m256 gate_high0 = _mm256_setzero_ps();
            __m256 gate_high1 = _mm256_setzero_ps();
            __m256 up_low0 = _mm256_setzero_ps();
            __m256 up_low1 = _mm256_setzero_ps();
            __m256 up_high0 = _mm256_setzero_ps();
            __m256 up_high1 = _mm256_setzero_ps();
            for (int b = 0; b < blocks; ++b) {
                const std::uint8_t* gate_block =
                    gate_row + static_cast<std::size_t>(b) * kBlockBytes;
                const std::uint8_t* up_block = up_row + static_cast<std::size_t>(b) * kBlockBytes;
                const float* xb = x + static_cast<std::size_t>(b) * kBlockColumns;
                nvfp4_apply16_avx2(gate_block, 0, xb, table, gate_low0, gate_high0);
                nvfp4_apply16_avx2(up_block, 0, xb, table, up_low0, up_high0);
                nvfp4_apply16_avx2(gate_block, 1, xb, table, gate_low1, gate_high1);
                nvfp4_apply16_avx2(up_block, 1, xb, table, up_low1, up_high1);
                nvfp4_apply16_avx2(gate_block, 2, xb, table, gate_low0, gate_high0);
                nvfp4_apply16_avx2(up_block, 2, xb, table, up_low0, up_high0);
                nvfp4_apply16_avx2(gate_block, 3, xb, table, gate_low1, gate_high1);
                nvfp4_apply16_avx2(up_block, 3, xb, table, up_low1, up_high1);
            }
            const float gate_value =
                hsum_avx2(_mm256_add_ps(_mm256_add_ps(gate_low0, gate_low1),
                                        _mm256_add_ps(gate_high0, gate_high1))) *
                expert.gate_scale;
            const float up_value = hsum_avx2(_mm256_add_ps(_mm256_add_ps(up_low0, up_low1),
                                                           _mm256_add_ps(up_high0, up_high1))) *
                                   expert.up_scale;
            mid[i] = silu_mul_value(gate_value, up_value);
        }
    }
}

[[gnu::target("avx2,fma")]]
void down_avx2(const ExpertView* experts, const float* mid, const float* weights, int count,
               int intermediate, std::size_t row_bytes, int begin, int end, float* out) noexcept {
    for (int j = begin; j < end; ++j) {
        float accumulator = 0.0F;
        for (int r = 0; r < count; ++r) {
            const ExpertView& expert = experts[r];
            if (expert.down == nullptr) continue;
            const std::uint8_t* row = expert.down + static_cast<std::size_t>(j) * row_bytes;
            const float* mid_row = mid + static_cast<std::size_t>(r) * intermediate;
            const float value = row_dot_avx2(row, mid_row, intermediate) * expert.down_scale;
            const float weight = weights != nullptr ? weights[r] : 1.0F;
            accumulator = combine_avx2(weight, value, accumulator);
        }
        out[j] = accumulator;
    }
}
// ------------------------------------------------------- AVX2 prefill batch ----
// The AVX-512 batch shape with 256-bit halves: the low and high half of a
// sub-block are separate accumulators per row, exactly like down_avx2.
template <int R>
[[gnu::target("avx2,fma")]]
void gate_up_rows_avx2(const std::uint8_t* gate_row, const std::uint8_t* up_row,
                       const float* const* xs, int hidden, float gate_scale, float up_scale,
                       float* mid, int mid_stride, int i) noexcept {
    static_assert(R >= 1 && R <= kBatchRows, "row count out of range");
    constexpr int kChains = batch_chains<R>();
    const __m256 table = _mm256_loadu_ps(kNvfp4Values);
    __m256 gate_low[R][kChains];
    __m256 gate_high[R][kChains];
    __m256 up_low[R][kChains];
    __m256 up_high[R][kChains];
    for (int k = 0; k < R; ++k) {
        for (int c = 0; c < kChains; ++c) {
            gate_low[k][c] = gate_high[k][c] = _mm256_setzero_ps();
            up_low[k][c] = up_high[k][c] = _mm256_setzero_ps();
        }
    }
    const int blocks = hidden / kBlockColumns;
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* gate_block = gate_row + static_cast<std::size_t>(b) * kBlockBytes;
        const std::uint8_t* up_block = up_row + static_cast<std::size_t>(b) * kBlockBytes;
        for (int s = 0; s < 4; ++s) {
            __m256 gate_values_low;
            __m256 gate_values_high;
            __m256 up_values_low;
            __m256 up_values_high;
            nvfp4_decode16_avx2(gate_block, s, table, gate_values_low, gate_values_high);
            nvfp4_decode16_avx2(up_block, s, table, up_values_low, up_values_high);
            const __m256 gate_scale_block = _mm256_set1_ps(kUe4m3.values[gate_block[s]]);
            const __m256 up_scale_block = _mm256_set1_ps(kUe4m3.values[up_block[s]]);
            const int offset = b * kBlockColumns + s * kSubBlock;
            const int chain = s & (kChains - 1);
            for (int k = 0; k < R; ++k) {
                const float* activations = xs[k] + offset;
                gate_low[k][chain] = _mm256_fmadd_ps(
                    _mm256_mul_ps(gate_values_low, _mm256_loadu_ps(activations)),
                    gate_scale_block, gate_low[k][chain]);
                gate_high[k][chain] = _mm256_fmadd_ps(
                    _mm256_mul_ps(gate_values_high, _mm256_loadu_ps(activations + 8)),
                    gate_scale_block, gate_high[k][chain]);
                up_low[k][chain] = _mm256_fmadd_ps(
                    _mm256_mul_ps(up_values_low, _mm256_loadu_ps(activations)), up_scale_block,
                    up_low[k][chain]);
                up_high[k][chain] = _mm256_fmadd_ps(
                    _mm256_mul_ps(up_values_high, _mm256_loadu_ps(activations + 8)),
                    up_scale_block, up_high[k][chain]);
            }
        }
    }
    for (int k = 0; k < R; ++k) {
        __m256 gate_total = _mm256_setzero_ps();
        __m256 up_total = _mm256_setzero_ps();
        for (int c = 0; c < kChains; ++c) {
            gate_total = _mm256_add_ps(gate_total, _mm256_add_ps(gate_low[k][c],
                                                                  gate_high[k][c]));
            up_total = _mm256_add_ps(up_total, _mm256_add_ps(up_low[k][c], up_high[k][c]));
        }
        const float gate_value = hsum_avx2(gate_total) * gate_scale;
        const float up_value = hsum_avx2(up_total) * up_scale;
        mid[static_cast<std::size_t>(k) * static_cast<std::size_t>(mid_stride) +
            static_cast<std::size_t>(i)] = silu_mul_value(gate_value, up_value);
    }
}

template <int R>
[[gnu::target("avx2,fma")]]
void down_rows_avx2(const std::uint8_t* row, const float* mid, int intermediate, float* out,
                    int out_stride, float down_scale, int j) noexcept {
    static_assert(R >= 1 && R <= kBatchRows, "row count out of range");
    constexpr int kChains = batch_chains<R>();
    const __m256 table = _mm256_loadu_ps(kNvfp4Values);
    __m256 low[R][kChains];
    __m256 high[R][kChains];
    for (int k = 0; k < R; ++k)
        for (int c = 0; c < kChains; ++c) low[k][c] = high[k][c] = _mm256_setzero_ps();
    const int blocks = intermediate / kBlockColumns;
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* block = row + static_cast<std::size_t>(b) * kBlockBytes;
        for (int s = 0; s < 4; ++s) {
            __m256 values_low;
            __m256 values_high;
            nvfp4_decode16_avx2(block, s, table, values_low, values_high);
            const __m256 scale = _mm256_set1_ps(kUe4m3.values[block[s]]);
            const int offset = b * kBlockColumns + s * kSubBlock;
            const int chain = s & (kChains - 1);
            for (int k = 0; k < R; ++k) {
                const float* activations =
                    mid + static_cast<std::size_t>(k) * static_cast<std::size_t>(intermediate) +
                    offset;
                low[k][chain] = _mm256_fmadd_ps(
                    _mm256_mul_ps(values_low, _mm256_loadu_ps(activations)), scale,
                    low[k][chain]);
                high[k][chain] = _mm256_fmadd_ps(
                    _mm256_mul_ps(values_high, _mm256_loadu_ps(activations + 8)), scale,
                    high[k][chain]);
            }
        }
    }
    for (int k = 0; k < R; ++k) {
        __m256 total = _mm256_setzero_ps();
        for (int c = 0; c < kChains; ++c)
            total = _mm256_add_ps(total, _mm256_add_ps(low[k][c], high[k][c]));
        out[static_cast<std::size_t>(k) * static_cast<std::size_t>(out_stride) +
            static_cast<std::size_t>(j)] = hsum_avx2(total) * down_scale;
    }
}
#endif  // STRATA_FLINT_CPU_X86

// --------------------------------------------------------- portable kernels ----
void gate_up_scalar(const ExpertView* experts, const float* x, int hidden, std::size_t row_bytes,
                    int begin, int end, int count, int intermediate, float* mid) noexcept {
    for (int r = 0; r < count; ++r) {
        const int base = r * intermediate;
        const int lo = begin > base ? begin : base;
        const int hi = end < base + intermediate ? end : base + intermediate;
        if (lo >= hi) continue;
        const ExpertView& expert = experts[r];
        if (expert.gate == nullptr || expert.up == nullptr) {
            std::fill(mid + lo, mid + hi, 0.0F);
            continue;
        }
        for (int i = lo; i < hi; ++i) {
            const std::size_t offset = static_cast<std::size_t>(i - base) * row_bytes;
            const float gate_value =
                row_dot_scalar(expert.gate + offset, x, hidden) * expert.gate_scale;
            const float up_value =
                row_dot_scalar(expert.up + offset, x, hidden) * expert.up_scale;
            mid[i] = silu_mul_value(gate_value, up_value);
        }
    }
}

void down_scalar(const ExpertView* experts, const float* mid, const float* weights, int count,
                 int intermediate, std::size_t row_bytes, int begin, int end,
                 float* out) noexcept {
    for (int j = begin; j < end; ++j) {
        float accumulator = 0.0F;
        for (int r = 0; r < count; ++r) {
            const ExpertView& expert = experts[r];
            if (expert.down == nullptr) continue;
            const std::uint8_t* row = expert.down + static_cast<std::size_t>(j) * row_bytes;
            const float* mid_row = mid + static_cast<std::size_t>(r) * intermediate;
            const float value = row_dot_scalar(row, mid_row, intermediate) * expert.down_scale;
            const float weight = weights != nullptr ? weights[r] : 1.0F;
            accumulator = combine_scalar(weight, value, accumulator);
        }
        out[j] = accumulator;
    }
}

// The portable batch fallback: one row_dot_scalar per activation row, so it
// reads the weight row R times. Correctness is what this path owes; the vector
// paths decode once and are the reason the batch exists.
template <int R>
void gate_up_rows_scalar(const std::uint8_t* gate_row, const std::uint8_t* up_row,
                         const float* const* xs, int hidden, float gate_scale, float up_scale,
                         float* mid, int mid_stride, int i) noexcept {
    static_assert(R >= 1 && R <= kBatchRows, "row count out of range");
    for (int k = 0; k < R; ++k) {
        const float gate_value = row_dot_scalar(gate_row, xs[k], hidden) * gate_scale;
        const float up_value = row_dot_scalar(up_row, xs[k], hidden) * up_scale;
        mid[static_cast<std::size_t>(k) * static_cast<std::size_t>(mid_stride) +
            static_cast<std::size_t>(i)] = silu_mul_value(gate_value, up_value);
    }
}

template <int R>
void down_rows_scalar(const std::uint8_t* row, const float* mid, int intermediate, float* out,
                      int out_stride, float down_scale, int j) noexcept {
    static_assert(R >= 1 && R <= kBatchRows, "row count out of range");
    for (int k = 0; k < R; ++k) {
        const float value = row_dot_scalar(row,
                                           mid + static_cast<std::size_t>(k) *
                                                     static_cast<std::size_t>(intermediate),
                                           intermediate) *
                            down_scale;
        out[static_cast<std::size_t>(k) * static_cast<std::size_t>(out_stride) +
            static_cast<std::size_t>(j)] = value;
    }
}

using GateUpFn = void (*)(const ExpertView*, const float*, int, std::size_t, int, int, int, int,
                          float*) noexcept;
using DownFn = void (*)(const ExpertView*, const float*, const float*, int, int, std::size_t, int,
                        int, float*) noexcept;
using GateUpRowsFn = void (*)(const std::uint8_t*, const std::uint8_t*, const float* const*, int,
                              float, float, float*, int, int) noexcept;
using DownRowsFn = void (*)(const std::uint8_t*, const float*, int, float*, int, float,
                            int) noexcept;

}  // namespace

// -------------------------------------------------------------- dispatch ----
Isa best_isa() noexcept {
#if STRATA_FLINT_CPU_X86
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) return Isa::Avx512;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return Isa::Avx2;
#endif
    return Isa::Scalar;
}

const char* isa_name(Isa isa) noexcept {
    switch (isa) {
        case Isa::Scalar: return "scalar";
        case Isa::Avx2: return "avx2";
        case Isa::Avx512: return "avx512";
    }
    return "unknown";
}

// ------------------------------------------------------------------ pool ----
struct ExpertPool::Impl {
    unsigned thread_count;
    int hidden;
    int intermediate;
    Isa isa;
    GateUpFn gate_up;
    DownFn down;
    std::size_t gate_row_bytes;
    std::size_t down_row_bytes;
    std::vector<float> mid;

    std::mutex mutex;
    std::condition_variable idle;
    std::atomic<std::uint64_t> job{0};
    std::atomic<unsigned> completed{0};
    std::atomic<bool> burst{false};
    std::atomic<bool> stop{false};
    std::vector<std::thread> workers;

    // Sense-reversing barrier over every participant (the calling thread
    // included). A participant that arrives twice cannot happen: the barrier
    // only releases once every participant has arrived.
    struct SpinBarrier {
        std::atomic<unsigned> arrived{0};
        std::atomic<unsigned> sense{0};
        unsigned participants{1};

        void wait() noexcept {
            const unsigned observed = sense.load(std::memory_order_acquire);
            if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1U == participants) {
                arrived.store(0, std::memory_order_relaxed);
                sense.store(observed ^ 1U, std::memory_order_release);
            } else {
                while (sense.load(std::memory_order_acquire) == observed) cpu_pause();
            }
        }
    };
    SpinBarrier barrier;

    GateUpRowsFn gate_up_rows[kBatchRows + 1]{};
    DownRowsFn down_rows[kBatchRows + 1]{};

    const float* job_x{};
    const ExpertView* job_experts{};
    const float* job_weights{};
    int job_count{};
    float* job_out{};

    // Batch job state. `batch_mode` is written before the job counter is
    // published and read after it is observed, so a worker sees the matching
    // fields without another fence.
    bool batch_mode{};
    const int* job_rows{};
    const BatchExpert* job_batch{};
    int job_batch_count{};
    float* job_batch_out{};
    std::vector<int> batch_mid_offsets;  // rows per expert, cumulative
    std::vector<float> batch_mid;        // [sum rows, intermediate]

    Impl(unsigned thread_total, int hidden_columns, int intermediate_columns, Isa selected);
    ~Impl();
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    [[nodiscard]] int slice(int total, unsigned part) const noexcept {
        return static_cast<int>(static_cast<long long>(total) * part / thread_count);
    }
    void phase_one(unsigned index) noexcept;
    void phase_two(unsigned index) noexcept;
    void phase_one_batch(unsigned index) noexcept;
    void phase_two_batch(unsigned index) noexcept;
    void worker_loop(unsigned index) noexcept;
    void submit(const float* x, const ExpertView* experts, const float* weights, int count,
                float* out);
    void submit_batch(const float* x, const int* rows, const BatchExpert* experts, int count,
                      float* out);
    void wait_batch();
};

ExpertPool::Impl::Impl(unsigned thread_total, int hidden_columns, int intermediate_columns,
                       Isa selected)
    : thread_count(thread_total),
      hidden(hidden_columns),
      intermediate(intermediate_columns),
      isa(selected) {
    if (thread_total == 0U) {
        throw std::invalid_argument("strata::flint::cpu::ExpertPool: threads must be at least 1");
    }
    if (hidden_columns <= 0 || hidden_columns % kBlockColumns != 0) {
        throw std::invalid_argument(
            "strata::flint::cpu::ExpertPool: hidden must be a positive multiple of 64");
    }
    if (intermediate_columns <= 0 || intermediate_columns % kBlockColumns != 0) {
        throw std::invalid_argument(
            "strata::flint::cpu::ExpertPool: intermediate must be a positive multiple of 64");
    }
    if (static_cast<int>(selected) > static_cast<int>(best_isa())) {
        throw std::invalid_argument(
            "strata::flint::cpu::ExpertPool: requested ISA is not available on this CPU");
    }
#if STRATA_FLINT_CPU_X86
    if (selected == Isa::Avx512) {
        gate_up = &gate_up_avx512;
        down = &down_avx512;
    } else if (selected == Isa::Avx2) {
        gate_up = &gate_up_avx2;
        down = &down_avx2;
    } else {
        gate_up = &gate_up_scalar;
        down = &down_scalar;
    }
#else
    gate_up = &gate_up_scalar;
    down = &down_scalar;
#endif
    // One specialization per row count: a runtime row loop would spill the
    // accumulators the kernel keeps in registers.
#define STRATA_FLINT_INSTALL_ROWS(SUFFIX)                                      \
    gate_up_rows[1] = &gate_up_rows_##SUFFIX<1>;                               \
    gate_up_rows[2] = &gate_up_rows_##SUFFIX<2>;                               \
    gate_up_rows[3] = &gate_up_rows_##SUFFIX<3>;                               \
    gate_up_rows[4] = &gate_up_rows_##SUFFIX<4>;                               \
    gate_up_rows[5] = &gate_up_rows_##SUFFIX<5>;                               \
    gate_up_rows[6] = &gate_up_rows_##SUFFIX<6>;                               \
    gate_up_rows[7] = &gate_up_rows_##SUFFIX<7>;                               \
    gate_up_rows[8] = &gate_up_rows_##SUFFIX<8>;                               \
    down_rows[1] = &down_rows_##SUFFIX<1>;                                     \
    down_rows[2] = &down_rows_##SUFFIX<2>;                                     \
    down_rows[3] = &down_rows_##SUFFIX<3>;                                     \
    down_rows[4] = &down_rows_##SUFFIX<4>;                                     \
    down_rows[5] = &down_rows_##SUFFIX<5>;                                     \
    down_rows[6] = &down_rows_##SUFFIX<6>;                                     \
    down_rows[7] = &down_rows_##SUFFIX<7>;                                     \
    down_rows[8] = &down_rows_##SUFFIX<8>
#if STRATA_FLINT_CPU_X86
    if (selected == Isa::Avx512) {
        STRATA_FLINT_INSTALL_ROWS(avx512);
    } else if (selected == Isa::Avx2) {
        STRATA_FLINT_INSTALL_ROWS(avx2);
    } else {
        STRATA_FLINT_INSTALL_ROWS(scalar);
    }
#else
    STRATA_FLINT_INSTALL_ROWS(scalar);
#endif
#undef STRATA_FLINT_INSTALL_ROWS
    gate_row_bytes = static_cast<std::size_t>(hidden_columns / kBlockColumns) * kBlockBytes;
    down_row_bytes = static_cast<std::size_t>(intermediate_columns / kBlockColumns) * kBlockBytes;
    mid.resize(static_cast<std::size_t>(kRankLimit) * static_cast<std::size_t>(intermediate_columns));
    barrier.participants = thread_total;
    try {
        for (unsigned index = 1; index < thread_total; ++index) {
            workers.emplace_back(&Impl::worker_loop, this, index);
        }
    } catch (...) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop.store(true, std::memory_order_release);
        }
        idle.notify_all();
        for (auto& worker : workers) worker.join();
        throw;
    }
}

ExpertPool::Impl::~Impl() {
    {
        // Under the mutex: a worker that has just decided to block re-checks
        // its predicate while holding the lock, so it either sees `stop` or is
        // already registered when the notification arrives.
        std::lock_guard<std::mutex> lock(mutex);
        stop.store(true, std::memory_order_release);
    }
    idle.notify_all();
    for (auto& worker : workers) {
        if (worker.joinable()) worker.join();
    }
}

void ExpertPool::Impl::phase_one(unsigned index) noexcept {
    const int total = job_count * intermediate;
    gate_up(job_experts, job_x, hidden, gate_row_bytes, slice(total, index),
            slice(total, index + 1U), job_count, intermediate, mid.data());
}

void ExpertPool::Impl::phase_two(unsigned index) noexcept {
    down(job_experts, mid.data(), job_weights, job_count, intermediate, down_row_bytes,
         slice(hidden, index), slice(hidden, index + 1U), job_out);
}

void ExpertPool::Impl::phase_one_batch(unsigned index) noexcept {
    // One work item per (expert, intermediate row): every expert owns exactly
    // `intermediate` of them, so the flat index splits evenly without a
    // per-expert offset search.
    const int total = job_batch_count * intermediate;
    const int begin = slice(total, index);
    const int end = slice(total, index + 1U);
    for (int item = begin; item < end; ++item) {
        const int e = item / intermediate;
        const int i = item - e * intermediate;
        const BatchExpert& expert = job_batch[e];
        const ExpertView& view = expert.view;
        const int rows = expert.rows;
        float* mid_rows = batch_mid.data() + static_cast<std::size_t>(batch_mid_offsets[e]) *
                                                 static_cast<std::size_t>(intermediate);
        if (view.gate == nullptr || view.up == nullptr) {
            for (int k = 0; k < rows; ++k)
                mid_rows[static_cast<std::size_t>(k) * static_cast<std::size_t>(intermediate) +
                         static_cast<std::size_t>(i)] = 0.0F;
            continue;
        }
        const float* xs[kBatchRows];
        for (int k = 0; k < rows; ++k)
            xs[k] = job_x + static_cast<std::size_t>(job_rows[expert.out_offset + k]) *
                                static_cast<std::size_t>(hidden);
        const std::uint8_t* gate_row =
            view.gate + static_cast<std::size_t>(i) * gate_row_bytes;
        const std::uint8_t* up_row = view.up + static_cast<std::size_t>(i) * gate_row_bytes;
        gate_up_rows[rows](gate_row, up_row, xs, hidden, view.gate_scale, view.up_scale,
                           mid_rows, intermediate, i);
    }
}

void ExpertPool::Impl::phase_two_batch(unsigned index) noexcept {
    const int total = job_batch_count * hidden;
    const int begin = slice(total, index);
    const int end = slice(total, index + 1U);
    for (int item = begin; item < end; ++item) {
        const int e = item / hidden;
        const int j = item - e * hidden;
        const BatchExpert& expert = job_batch[e];
        const ExpertView& view = expert.view;
        const int rows = expert.rows;
        float* out = job_batch_out + static_cast<std::size_t>(expert.out_offset) *
                                         static_cast<std::size_t>(hidden);
        if (view.down == nullptr) {
            for (int k = 0; k < rows; ++k)
                out[static_cast<std::size_t>(k) * static_cast<std::size_t>(hidden) +
                    static_cast<std::size_t>(j)] = 0.0F;
            continue;
        }
        const float* mid_rows =
            batch_mid.data() + static_cast<std::size_t>(batch_mid_offsets[e]) *
                                   static_cast<std::size_t>(intermediate);
        const std::uint8_t* row = view.down + static_cast<std::size_t>(j) * down_row_bytes;
        down_rows[rows](row, mid_rows, intermediate, out, hidden, view.down_scale, j);
    }
}

void ExpertPool::Impl::worker_loop(unsigned index) noexcept {
    std::uint64_t seen = 0;
    for (;;) {
        // Burst mode spins (pause) so the next token pays no wake-up; outside a
        // burst the worker blocks on the condition variable and burns nothing.
        while (burst.load(std::memory_order_acquire)) {
            if (job.load(std::memory_order_acquire) != seen) break;
            if (stop.load(std::memory_order_relaxed)) return;
            cpu_pause();
        }
        if (job.load(std::memory_order_acquire) == seen) {
            if (stop.load(std::memory_order_relaxed)) return;
            std::unique_lock<std::mutex> lock(mutex);
            idle.wait(lock, [this, seen] {
                return stop.load(std::memory_order_relaxed) ||
                       burst.load(std::memory_order_acquire) ||
                       job.load(std::memory_order_acquire) != seen;
            });
            if (stop.load(std::memory_order_acquire)) return;
            if (job.load(std::memory_order_acquire) == seen) continue;
        }
        const std::uint64_t current = job.load(std::memory_order_acquire);
        if (current == seen) continue;
        seen = current;
        if (batch_mode) {
            phase_one_batch(index);
            barrier.wait();
            phase_two_batch(index);
        } else {
            phase_one(index);
            barrier.wait();
            phase_two(index);
        }
        completed.fetch_add(1, std::memory_order_acq_rel);
    }
}

void ExpertPool::Impl::submit(const float* x, const ExpertView* experts, const float* weights,
                              int count, float* out) {
    if (count <= 0) {
        std::fill(out, out + hidden, 0.0F);
        return;
    }
    job_x = x;
    job_experts = experts;
    job_weights = weights;
    job_count = count;
    job_out = out;
    batch_mode = false;
    if (thread_count == 1U) {
        phase_one(0);
        barrier.wait();
        phase_two(0);
        return;
    }
    completed.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(mutex);
        job.fetch_add(1, std::memory_order_release);
    }
    idle.notify_all();
    phase_one(0);
    barrier.wait();
    phase_two(0);
    while (completed.load(std::memory_order_acquire) != thread_count - 1U) cpu_pause();
}

void ExpertPool::Impl::submit_batch(const float* x, const int* rows, const BatchExpert* experts,
                                    int count, float* out) {
    int total_rows = 0;
    batch_mid_offsets.resize(static_cast<std::size_t>(count) + 1U);
    for (int e = 0; e < count; ++e) {
        batch_mid_offsets[static_cast<std::size_t>(e)] = total_rows;
        total_rows += experts[e].rows;
    }
    batch_mid_offsets[static_cast<std::size_t>(count)] = total_rows;
    batch_mid.resize(static_cast<std::size_t>(total_rows) *
                     static_cast<std::size_t>(intermediate));
    job_x = x;
    job_rows = rows;
    job_batch = experts;
    job_batch_count = count;
    job_batch_out = out;
    batch_mode = true;
    if (thread_count == 1U) return;
    completed.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(mutex);
        job.fetch_add(1, std::memory_order_release);
    }
    idle.notify_all();
}

void ExpertPool::Impl::wait_batch() {
    phase_one_batch(0);
    barrier.wait();
    phase_two_batch(0);
    if (thread_count == 1U) return;
    while (completed.load(std::memory_order_acquire) != thread_count - 1U) cpu_pause();
}

ExpertPool::ExpertPool(unsigned threads, int hidden, int intermediate, Isa isa)
    : impl_(std::make_unique<Impl>(threads, hidden, intermediate, isa)) {}

ExpertPool::~ExpertPool() = default;

void ExpertPool::begin_burst() {
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->burst.store(true, std::memory_order_release);
    }
    impl_->idle.notify_all();
}

void ExpertPool::end_burst() { impl_->burst.store(false, std::memory_order_release); }

void ExpertPool::run(const float* x, const ExpertView* experts, const float* weights, int count,
                     float* out) {
    impl_->submit(x, experts, weights, std::clamp(count, 0, kRankLimit), out);
}

void ExpertPool::submit_batch(const float* x, const int* rows, const BatchExpert* experts,
                              int count, float* out) {
    if (count < 0) throw std::invalid_argument("ExpertPool::submit_batch: negative count");
    for (int e = 0; e < count; ++e) {
        if (experts[e].rows < 1 || experts[e].rows > kBatchRows)
            throw std::invalid_argument(
                "ExpertPool::submit_batch: rows must be in 1..kBatchRows");
        if (experts[e].out_offset < 0)
            throw std::invalid_argument("ExpertPool::submit_batch: negative out_offset");
    }
    impl_->submit_batch(x, rows, experts, count, out);
}

void ExpertPool::wait_batch() { impl_->wait_batch(); }

unsigned ExpertPool::threads() const noexcept { return impl_->thread_count; }

Isa ExpertPool::isa() const noexcept { return impl_->isa; }

}  // namespace strata::flint::cpu

