#include "inkling2_cpu_experts.hpp"
#include "inkling2_situ.hpp"

#include "strata/kernels/ggml_half.hpp"
#include "strata/kernels/ggml_q5_k.hpp"
#include "strata/kernels/ggml_q8_0.hpp"

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <type_traits>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define STRATA_INKLING2_AVX512 1
#define STRATA_INKLING2_AVX2 1
#define INKLING2_TARGET __attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,f16c,fma")))
#define INKLING2_TARGET_AVX2 __attribute__((target("avx2,fma,f16c")))
#else
#define STRATA_INKLING2_AVX512 0
#define STRATA_INKLING2_AVX2 0
#endif

namespace strata::inkling2 {
namespace {

constexpr int kWarp = 32;
constexpr int kMaxTokens = 16;
constexpr int kNvBlock = 64;
constexpr int kNvBytes = 36;
constexpr int kNvSubblock = 16;
constexpr float kNvValues[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
// The 8-lane AVX2 lookup splits the 16-value E2M1 table into its low and high
// halves. Index 0 of the high half must stay +0.0F (kNvValues[8] == +0), not
// the negated -0.0F, so zero nibbles keep the scalar path's zero sign exactly.
alignas(32) constexpr float kNvValuesLo[8] = {0, 1, 2, 3, 4, 6, 8, 12};
alignas(32) constexpr float kNvValuesHi[8] = {0, -1, -2, -3, -4, -6, -8, -12};

using Byte = std::uint8_t;

enum class Quant { Nv, Q5, Q8 };

template <Quant Q, int K>
constexpr int row_bytes() {
    if constexpr (Q == Quant::Nv) return K / kNvBlock * kNvBytes;
    if constexpr (Q == Quant::Q5) return static_cast<int>(ggml_q5_k_row_bytes(K));
    if constexpr (Q == Quant::Q8) return static_cast<int>(ggml_q8_0_row_bytes(K));
}

constexpr auto kNvScales = [] {
    std::array<float, 256> scales{};
    for (unsigned i = 0; i < scales.size(); ++i) {
        const unsigned e = (i >> 3) & 15;
        const unsigned mantissa = i & 7;
        // Same as CUDA ue4m3_to_f32; its mantissa multiplication is exact.
        scales[i] = i == 0x7F ? 0.0F : e == 0 ? static_cast<float>(mantissa) * 0x1p-10F
            : std::bit_cast<float>(((e + 119) << 23) | (mantissa << 20));
    }
    return scales;
}();

template <typename T>
T read_block(const Byte* ptr) {
    T block;
    std::memcpy(&block, ptr, sizeof(block));
    return block;
}

float warp_sum(float* lane) {
    // Only the values carried into lane 0 are needed. Match the CUDA shfl
    // tree, not a serial sum or a CPU horizontal reduction of adjacent lanes.
    for (int offset = kWarp / 2; offset > 0; offset /= 2) {
        for (int l = 0; l < offset; ++l) lane[l] += lane[l + offset];
    }
    return lane[0];
}

template <int K>
void accumulate4(const float (&value)[4], const float* x, int m, int col, int lane,
                 float (&acc)[kMaxTokens][kWarp]) {
    for (int t = 0; t < m; ++t) {
        const float* input = x + t * K + col;
        float a = acc[t][lane];
        for (int j = 0; j < 4; ++j) a = std::fma(value[j], input[j], a);
        acc[t][lane] = a;
    }
}

template <Quant Q, int K>
void scalar_dot(const Byte* weight, const float* x, int m, float* dots) {
    float acc[kMaxTokens][kWarp]{};
    if constexpr (Q == Quant::Nv) {
        for (int g = 0; g < K / kNvSubblock; ++g) {
            const Byte* block = weight + (g / 4) * kNvBytes;
            const int sub = g % 4;
            const Byte* q = block + 4 + sub * 8;
            const float scale = kNvScales[block[sub]];
            float value[kNvSubblock];
            for (int j = 0; j < 8; ++j) {
                value[j] = kNvValues[q[j] & 15];
                value[j + 8] = kNvValues[q[j] >> 4];
            }
            const int lane = g % kWarp;
            for (int t = 0; t < m; ++t) {
                const float* input = x + t * K + g * kNvSubblock;
                float part[4];
                for (int c = 0; c < 4; ++c) {
                    const int j = 4 * c;
                    float a = value[j] * input[j];
                    a = std::fma(value[j + 1], input[j + 1], a);
                    a = std::fma(value[j + 2], input[j + 2], a);
                    part[c] = std::fma(value[j + 3], input[j + 3], a);
                }
                acc[t][lane] = std::fma((part[0] + part[1]) + (part[2] + part[3]), scale, acc[t][lane]);
            }
        }
    } else if constexpr (Q == Quant::Q5) {
        for (int b = 0; b < K / kQK_K; ++b) {
            const auto block = read_block<GgmlBlockQ5_K>(weight + b * kGgmlQ5_KBlockBytes);
            const float d = ggml_fp16_to_f32(block.d);
            const float dmin = ggml_fp16_to_f32(block.dmin);
            const Byte* s = block.scales;
            for (int g = 0; g < 8; ++g) {
                const int sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
                const int mn = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
                const float scale = d * static_cast<float>(sc);
                const float min = dmin * static_cast<float>(mn);
                for (int off = 0; off < 32; off += 4) {
                    float value[4];
                    for (int j = 0; j < 4; ++j) {
                        const int low = (block.qs[(g / 2) * 32 + off + j] >> ((g % 2) * 4)) & 15;
                        const int high = (block.qh[off + j] >> g) & 1;
                        value[j] = scale * static_cast<float>(low + 16 * high) - min;
                    }
                    accumulate4<K>(value, x, m, b * 256 + g * 32 + off, (g % 4) * 8 + off / 4, acc);
                }
            }
        }
    } else {
        for (int b = 0; b < K / kGgmlQ8_0BlockValues; ++b) {
            const auto block = read_block<GgmlBlockQ8_0>(weight + b * kGgmlQ8_0BlockBytes);
            const float d = ggml_fp16_to_f32(block.d);
            for (int off = 0; off < 32; off += 4) {
                float value[4];
                for (int j = 0; j < 4; ++j) value[j] = static_cast<float>(block.qs[off + j]) * d;
                accumulate4<K>(value, x, m, b * 32 + off, (b % 4) * 8 + off / 4, acc);
            }
        }
    }
    for (int t = 0; t < m; ++t) dots[t] = warp_sum(acc[t]);
}

template <Quant Q, bool Gate>
void scalar_project(const CpuExpertRecord& expert, const float* x, int m, float beta,
                    float linear_beta, float* out, int begin, int end) {
    constexpr int k = Gate ? kMoeHidden : kMoeIntermediate;
    constexpr int rows = Gate ? kMoeIntermediate : kMoeHidden;
    constexpr int stride = row_bytes<Q, k>();
    const auto* weight = static_cast<const Byte*>(Gate ? expert.gate_up : expert.down);
    const float scale = Q == Quant::Nv ? (Gate ? expert.gate_up_scale : expert.down_scale) : 1.0F;
    for (int row = begin; row < end; ++row) {
        const Byte* base = weight + row * stride;
        float dot[kMaxTokens], up[kMaxTokens];
        scalar_dot<Q, k>(base, x, m, dot);
        if constexpr (Gate) scalar_dot<Q, k>(base + rows * stride, x, m, up);
        for (int t = 0; t < m; ++t) {
            if constexpr (Gate) {
                out[t * rows + row] = portable::situ(dot[t] * scale, up[t] * scale, beta, linear_beta);
            } else {
                out[t * rows + row] = dot[t] * scale;
            }
        }
    }
}

#if STRATA_INKLING2_AVX512

// Each tile holds 16 consecutive chains of four products. One vector is the
// first activation in all chains, the next vector the second, and so on.
// Pack once for the entire row range; gate and up share the packed inputs.
template <int K, bool Single>
struct PackedInput {
    static constexpr int capacity = Single ? 1 : kMaxTokens;
    __m512 v[K / 64 * capacity][4];

    INKLING2_TARGET void pack(const float* x, int m) {
        const __m512i stride = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28,
                                                 32, 36, 40, 44, 48, 52, 56, 60);
        for (int tile = 0; tile < K / 64; ++tile) {
            for (int t = 0; t < m; ++t) {
                const float* in = x + t * K + tile * 64;
                for (int j = 0; j < 4; ++j) {
                    v[tile * m + t][j] = _mm512_i32gather_ps(stride, in + j, 4);
                }
            }
        }
    }
};

INKLING2_TARGET float avx_warp_sum(__m512 low, __m512 high) {
    const __m512 a = _mm512_add_ps(low, high);  // offset 16
    const __m128 b0 = _mm_add_ps(_mm512_castps512_ps128(a), _mm512_extractf32x4_ps(a, 2));
    const __m128 b1 = _mm_add_ps(_mm512_extractf32x4_ps(a, 1), _mm512_extractf32x4_ps(a, 3));
    const __m128 b = _mm_add_ps(b0, b1);  // offset 4 (b0/b1 used offset 8)
    const __m128 c = _mm_add_ps(b, _mm_movehl_ps(b, b));  // offset 2
    return _mm_cvtss_f32(_mm_add_ss(c, _mm_shuffle_ps(c, c, 0x55)));  // offset 1
}

// A SIMD lane is one CUDA sub-block here. Four GGML blocks are enough
// to fill a ZMM, with consecutive tiles corresponding to alternating halves
// of the CUDA warp. The packed activations are shared by all output rows.
constexpr int kNvTile = 16;
constexpr int kNvTileCols = kNvTile * kNvSubblock;
constexpr int kNvBlocksPerTile = kNvTileCols / kNvBlock;
constexpr int kNvTileBytes = kNvBlocksPerTile * kNvBytes;

template <int K, bool Single>
struct PackedNvInput {
    static constexpr int capacity = Single ? 1 : kMaxTokens;
    alignas(64) float v[(K + kNvTileCols - 1) / kNvTileCols * capacity][kNvSubblock][kNvTile];

    INKLING2_TARGET void pack(const float* x, int m) {
        for (int tile = 0; tile < (K + kNvTileCols - 1) / kNvTileCols; ++tile) {
            const int lanes = tile < K / kNvTileCols ? kNvTile : (K % kNvTileCols) / kNvSubblock;
            for (int t = 0; t < m; ++t) {
                const float* in = x + t * K + tile * kNvTileCols;
                auto& dst = v[tile * m + t];
                for (int j = 0; j < kNvSubblock; ++j) {
                    for (int lane = 0; lane < lanes; ++lane) dst[j][lane] = in[lane * kNvSubblock + j];
                    for (int lane = lanes; lane < kNvTile; ++lane) dst[j][lane] = 0.0F;
                }
            }
        }
    }
};

INKLING2_TARGET inline __attribute__((always_inline)) __m512 nv_scales(__m128i bits) {
    // Every UE4M3 scale (including subnormals, after the GGML factor of
    // one half) is exactly representable in binary16. Assemble its half
    // encoding and widen to FP32 before the one scale FMA. x == 0x7f is
    // the only sentinel; as on CUDA, the exponent ignores the top bit.
    const __m256i bytes = _mm256_cvtepu8_epi16(bits);
    const __m256i e_m = _mm256_and_si256(bytes, _mm256_set1_epi16(127));
    const __m256i normal = _mm256_add_epi16(_mm256_slli_epi16(e_m, 7), _mm256_set1_epi16(7 << 10));
    // Binary16 bits for the eight subnormal UE4M3 values m * 2^-10.
    const __m256i subnormal = _mm256_permutexvar_epi16(e_m, _mm256_setr_epi16(
        0, 0x1400, 0x1800, 0x1A00, 0x1C00, 0x1D00, 0x1E00, 0x1F00,
        0, 0x1400, 0x1800, 0x1A00, 0x1C00, 0x1D00, 0x1E00, 0x1F00));
    const auto small = _mm256_cmplt_epu16_mask(e_m, _mm256_set1_epi16(8));
    const auto valid = _mm256_cmpneq_epi16_mask(bytes, _mm256_set1_epi16(127));
    return _mm512_cvtph_ps(_mm256_maskz_mov_epi16(valid, _mm256_mask_mov_epi16(normal, small, subnormal)));
}

template <int Start, int Shift>
INKLING2_TARGET inline __attribute__((always_inline)) void nv_decode_chain(__m512i q, __m512 values,
                                                                            __m512 (&v)[16]) {
    // VPERMPS only uses the low four bits of each index.
    v[Start] = _mm512_permutexvar_ps(_mm512_srli_epi32(q, Shift), values);
    v[Start + 1] = _mm512_permutexvar_ps(_mm512_srli_epi32(q, Shift + 8), values);
    v[Start + 2] = _mm512_permutexvar_ps(_mm512_srli_epi32(q, Shift + 16), values);
    v[Start + 3] = _mm512_permutexvar_ps(_mm512_srli_epi32(q, Shift + 24), values);
}

template <bool Tail>
INKLING2_TARGET inline __attribute__((always_inline)) __m512 nv_decode_tile(const Byte* p, __m512 (&v)[16]) {
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 4));
    const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + kNvBytes + 4));
    const __m512i lo = _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1);
    __m512i hi = _mm512_setzero_si512();
    __m128i raw = _mm_cvtsi32_si128(read_block<int>(p));
    raw = _mm_insert_epi32(raw, read_block<int>(p + kNvBytes), 1);
    if constexpr (!Tail) {
        const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2 * kNvBytes + 4));
        const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 3 * kNvBytes + 4));
        hi = _mm512_inserti64x4(_mm512_castsi256_si512(c), d, 1);
        raw = _mm_insert_epi32(raw, read_block<int>(p + 2 * kNvBytes), 2);
        raw = _mm_insert_epi32(raw, read_block<int>(p + 3 * kNvBytes), 3);
    }
    // Each sub-block has two consecutive dwords. Gather the first and
    // second words into vectors to decode the four CUDA chains separately.
    const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i q0 = _mm512_permutex2var_epi32(lo, even, hi);
    const __m512i q1 = _mm512_permutex2var_epi32(lo, _mm512_add_epi32(even, _mm512_set1_epi32(1)), hi);
    const __m512 values = _mm512_loadu_ps(kNvValues);
    nv_decode_chain<0, 0>(q0, values, v);
    nv_decode_chain<4, 0>(q1, values, v);
    nv_decode_chain<8, 4>(q0, values, v);
    nv_decode_chain<12, 4>(q1, values, v);
    return nv_scales(raw);
}

template <int Start, int Rows>
INKLING2_TARGET inline __attribute__((always_inline)) void nv_part(const __m512 (&v)[Rows][16],
                                                     const float (&in)[16][16], __m512 (&part)[Rows]) {
    auto x = _mm512_load_ps(in[Start]);
#pragma GCC unroll 2
    for (int r = 0; r < Rows; ++r) part[r] = _mm512_mul_ps(v[r][Start], x);
#pragma GCC unroll 3
    for (int j = 1; j < 4; ++j) {
        x = _mm512_load_ps(in[Start + j]);
#pragma GCC unroll 2
        for (int r = 0; r < Rows; ++r) part[r] = _mm512_fmadd_ps(v[r][Start + j], x, part[r]);
    }
}

template <bool Tail, int Half, int K, bool Single, int Rows, int Capacity>
INKLING2_TARGET inline __attribute__((always_inline)) void
nv_step(const Byte* weight, int row_stride, const PackedNvInput<K, Single>& x, int tile,
        int m, __m512 (&acc)[Rows][2 * Capacity]) {
    __m512 v[Rows][16], scale[Rows];
#pragma GCC unroll 2
    for (int r = 0; r < Rows; ++r) {
        scale[r] = nv_decode_tile<Tail>(weight + r * row_stride + tile * kNvTileBytes, v[r]);
    }
    for (int t = 0; t < m; ++t) {
        const auto& in = x.v[tile * m + t];
        __m512 a[Rows], b[Rows], c[Rows], d[Rows];
        nv_part<0>(v, in, a);
        nv_part<4>(v, in, b);
        nv_part<8>(v, in, c);
        nv_part<12>(v, in, d);
#pragma GCC unroll 2
        for (int r = 0; r < Rows; ++r) {
            // CUDA nvfp4_apply: ((p0+p1)+(p2+p3)) then the scale FMA.
            const __m512 p = _mm512_add_ps(_mm512_add_ps(a[r], b[r]), _mm512_add_ps(c[r], d[r]));
            auto& lane = acc[r][2 * t + Half];
            if constexpr (Tail) lane = _mm512_mask3_fmadd_ps(p, scale[r], lane, 0x00FF);
            else lane = _mm512_fmadd_ps(p, scale[r], lane);
        }
    }
}

template <int Rows, int K, bool Single>
INKLING2_TARGET void avx_nv_dot(const Byte* weight, int row_stride, const PackedNvInput<K, Single>& x,
                               int m, float* dots0, float* dots1 = nullptr) {
    constexpr int capacity = PackedNvInput<K, Single>::capacity;
    __m512 acc[Rows][2 * capacity]{};
    constexpr int full = K / kNvTileCols;
    // Keep each warp half on its own dependency chain. The compile-time
    // half index lets the M=1 path hold both accumulators in registers.
    for (int tile = 0; tile < full / 2 * 2; tile += 2) {
        nv_step<false, 0, K, Single, Rows, capacity>(weight, row_stride, x, tile, m, acc);
        nv_step<false, 1, K, Single, Rows, capacity>(weight, row_stride, x, tile + 1, m, acc);
    }
    if constexpr (full % 2 != 0) {
        nv_step<false, 0, K, Single, Rows, capacity>(weight, row_stride, x, full - 1, m, acc);
    }
    if constexpr (K % kNvTileCols != 0) {
        static_assert(K % kNvTileCols == kNvTileCols / 2);
        nv_step<true, full % 2, K, Single, Rows, capacity>(weight, row_stride, x, full, m, acc);
    }
    for (int t = 0; t < m; ++t) {
        dots0[t] = avx_warp_sum(acc[0][2 * t], acc[0][2 * t + 1]);
        if constexpr (Rows == 2) dots1[t] = avx_warp_sum(acc[1][2 * t], acc[1][2 * t + 1]);
    }
}

// Transpose 64 consecutive bytes into 4 columns of 16 bytes. In the Q5_K
// and Q8_0 kernels each lane then receives its four values in input order.
alignas(64) constexpr auto kByteTranspose = [] {
    std::array<Byte, 64> index{};
    for (int j = 0; j < 4; ++j) {
        for (int lane = 0; lane < 16; ++lane) index[j * 16 + lane] = static_cast<Byte>(4 * lane + j);
    }
    return index;
}();

INKLING2_TARGET __m512i transpose_bytes(__m512i input) {
    return _mm512_permutexvar_epi8(_mm512_load_si512(kByteTranspose.data()), input);
}

INKLING2_TARGET __m512 split_broadcast(float low, float high) {
    return _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(low), _mm512_set1_ps(high));
}

INKLING2_TARGET inline __attribute__((always_inline)) void decode_q5(const Byte* block, __m512i high, float d, float dmin,
                               int pair, __m512 (&v)[4]) {
    const Byte* s = block + 4;  // scales[12], then qh[32], then qs[128]
    int sc[2], mn[2];
    for (int i = 0; i < 2; ++i) {
        const int g = pair * 2 + i;
        sc[i] = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
        mn[i] = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
    }
    const __m512 scale = split_broadcast(d * static_cast<float>(sc[0]), d * static_cast<float>(sc[1]));
    const __m512 min = split_broadcast(dmin * static_cast<float>(mn[0]), dmin * static_cast<float>(mn[1]));
    const __m512i packed = _mm512_broadcast_i64x4(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 48 + pair * 32)));
    const __m512i q4 = _mm512_and_si512(_mm512_mask_srli_epi16(packed, 0xFFFF0000, packed, 4),
                                       _mm512_set1_epi8(15));
    const int g = pair * 2;
    const __m512i shifts = _mm512_mask_blend_epi16(0xFFFF0000, _mm512_set1_epi16(static_cast<short>(g)),
                                                   _mm512_set1_epi16(static_cast<short>(g + 1)));
    const __m512i qh = _mm512_and_si512(_mm512_srlv_epi16(high, shifts), _mm512_set1_epi8(1));
    const __m512i q = transpose_bytes(_mm512_or_si512(q4, _mm512_slli_epi16(qh, 4)));
    v[0] = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(q)));
    v[1] = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(q, 1)));
    v[2] = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(q, 2)));
    v[3] = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(q, 3)));
    // CUDA q5_weight also rounds both the product and the subtraction.
    for (auto& a : v) a = _mm512_sub_ps(_mm512_mul_ps(scale, a), min);
}

INKLING2_TARGET void decode_q8(const Byte* block, __m512 (&v)[4]) {
    constexpr int bytes = kGgmlQ8_0BlockBytes;
    const __m512 scale = split_broadcast(_cvtsh_ss(read_block<std::uint16_t>(block)),
                                         _cvtsh_ss(read_block<std::uint16_t>(block + bytes)));
    const auto low = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 2));
    const auto high = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + bytes + 2));
    const __m512i q = transpose_bytes(_mm512_inserti64x4(_mm512_castsi256_si512(low), high, 1));
    v[0] = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(q)));
    v[1] = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(q, 1)));
    v[2] = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(q, 2)));
    v[3] = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(q, 3)));
    for (auto& a : v) a = _mm512_mul_ps(a, scale);
}

INKLING2_TARGET __m512 avx_accumulate4(__m512 a, const __m512 (&v)[4], const __m512 (&input)[4]) {
    a = _mm512_fmadd_ps(v[0], input[0], a);
    a = _mm512_fmadd_ps(v[1], input[1], a);
    a = _mm512_fmadd_ps(v[2], input[2], a);
    return _mm512_fmadd_ps(v[3], input[3], a);
}

template <Quant Q, int K, bool Single>
INKLING2_TARGET void avx_q_dot(const Byte* weight, const PackedInput<K, Single>& x, int m, float* dots) {
    __m512 acc[PackedInput<K, Single>::capacity][2]{};
    if constexpr (Q == Quant::Q5) {
        for (int b = 0; b < K / kQK_K; ++b) {
            const Byte* block = weight + b * kGgmlQ5_KBlockBytes;
            const float d = _cvtsh_ss(read_block<std::uint16_t>(block));
            const float dmin = _cvtsh_ss(read_block<std::uint16_t>(block + 2));
            const __m512i high = _mm512_broadcast_i64x4(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 16)));
            // Tile order: g=0,1 and g=2,3, followed by g=4,5 and g=6,7.
            // The two halves accumulate back into the same CUDA lanes.
#pragma GCC unroll 4
            for (int pair = 0; pair < 4; ++pair) {
                __m512 v[4];
                decode_q5(block, high, d, dmin, pair, v);
                for (int t = 0; t < m; ++t) {
                    auto& a = acc[t][pair % 2];
                    a = avx_accumulate4(a, v, x.v[(b * 4 + pair) * m + t]);
                }
            }
        }
    } else {
        for (int pair = 0; pair < K / 64; ++pair) {
            __m512 v[4];
            decode_q8(weight + pair * 2 * kGgmlQ8_0BlockBytes, v);
            for (int t = 0; t < m; ++t) {
                auto& a = acc[t][pair % 2];
                a = avx_accumulate4(a, v, x.v[pair * m + t]);
            }
        }
    }
    for (int t = 0; t < m; ++t) dots[t] = avx_warp_sum(acc[t][0], acc[t][1]);
}

template <Quant Q, bool Gate, bool Single>
INKLING2_TARGET void avx_project(const CpuExpertRecord& expert, const float* x, int m, float beta,
                                 float linear_beta, float* out, int begin, int end) {
    constexpr int k = Gate ? kMoeHidden : kMoeIntermediate;
    constexpr int rows = Gate ? kMoeIntermediate : kMoeHidden;
    constexpr int stride = row_bytes<Q, k>();
    const auto* weight = static_cast<const Byte*>(Gate ? expert.gate_up : expert.down);
    const float scale = Q == Quant::Nv ? (Gate ? expert.gate_up_scale : expert.down_scale) : 1.0F;
    if constexpr (Single) m = 1;
    using Input = std::conditional_t<Q == Quant::Nv, PackedNvInput<k, Single>, PackedInput<k, Single>>;
    Input input;
    input.pack(x, m);
    for (int row = begin; row < end; ++row) {
        const Byte* base = weight + row * stride;
        float dots[2][Input::capacity];
        if constexpr (Q == Quant::Nv) {
            if constexpr (Gate && !Single) {
                // For a multi-token batch, decode both rows once, then
                // apply them together to re-use each packed activation load.
                avx_nv_dot<2>(base, rows * stride, input, m, dots[0], dots[1]);
            } else {
                if constexpr (!Gate && !Single) {
                    if (m >= 8 && row + 1 < end) {
                        avx_nv_dot<2>(base, stride, input, m, dots[0], dots[1]);
                        for (int t = 0; t < m; ++t) {
                            out[t * rows + row] = dots[0][t] * scale;
                            out[t * rows + row + 1] = dots[1][t] * scale;
                        }
                        ++row;
                        continue;
                    }
                }
                avx_nv_dot<1>(base, 0, input, m, dots[0]);
                if constexpr (Gate) avx_nv_dot<1>(base + rows * stride, 0, input, m, dots[1]);
            }
        } else {
            avx_q_dot<Q>(base, input, m, dots[0]);
            if constexpr (Gate) avx_q_dot<Q>(base + rows * stride, input, m, dots[1]);
        }
        for (int t = 0; t < m; ++t) {
            if constexpr (Gate) {
                out[t * rows + row] = portable::situ(dots[0][t] * scale, dots[1][t] * scale, beta, linear_beta);
            } else {
                out[t * rows + row] = dots[0][t] * scale;
            }
        }
    }
}
#endif

#if STRATA_INKLING2_AVX2

// A SIMD lane is one CUDA chain; an 8-wide YMM covers warp lanes 0-7, 8-15,
// 16-23 or 24-31, so each token keeps four __m256 accumulators. The reduction
// reproduces the scalar shfl tree exactly: offset 16 adds the two warp halves
// (a0+=a2, a1+=a3), offset 8 adds them together (a0+=a1), then offsets 4, 2
// and 1 fold inside the 128-bit halves. FMAs are never reordered.
INKLING2_TARGET_AVX2 float avx2_warp_sum(__m256 a0, __m256 a1, __m256 a2, __m256 a3) {
    const __m256 b = _mm256_add_ps(_mm256_add_ps(a0, a2), _mm256_add_ps(a1, a3));
    const __m128 low = _mm256_castps256_ps128(b);
    const __m128 high = _mm256_extractf128_ps(b, 1);
    const __m128 c = _mm_add_ps(low, high);                        // offset 4
    const __m128 d = _mm_add_ps(c, _mm_movehl_ps(c, c));           // offset 2
    return _mm_cvtss_f32(_mm_add_ss(d, _mm_shuffle_ps(d, d, 0x55)));  // offset 1
}

// Each tile holds 8 consecutive chains of four products. One vector is the
// first activation in all chains, the next vector the second, and so on.
// Packed once for the entire row range; gate and up share the packed inputs.
template <int K, bool Single>
struct PackedInputAvx2 {
    static constexpr int capacity = Single ? 1 : kMaxTokens;
    __m256 v[K / 32 * capacity][4];

    INKLING2_TARGET_AVX2 void pack(const float* x, int m) {
        const __m256i stride = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
        for (int tile = 0; tile < K / 32; ++tile) {
            for (int t = 0; t < m; ++t) {
                const float* in = x + t * K + tile * 32;
                for (int j = 0; j < 4; ++j) {
                    v[tile * m + t][j] = _mm256_i32gather_ps(in + j, stride, 4);
                }
            }
        }
    }
};

// An 8-lane lookup into the 16-value E2M1 table: the low 4 bits index one of
// two 8-entry halves and bit 3 selects which. Index 0 of the high half is the
// +0 entry of kNvValuesHi, so nibble 8 keeps the scalar path's zero sign.
INKLING2_TARGET_AVX2 inline __attribute__((always_inline)) __m256
avx2_nibble(__m256i q, int shift, __m256 tbl_lo, __m256 tbl_hi) {
    const __m256i n = _mm256_and_si256(_mm256_srli_epi32(q, shift), _mm256_set1_epi32(15));
    const __m256i idx = _mm256_and_si256(n, _mm256_set1_epi32(7));
    const __m256 lo = _mm256_permutevar8x32_ps(tbl_lo, idx);
    const __m256 hi = _mm256_permutevar8x32_ps(tbl_hi, idx);
    const __m256i is_hi = _mm256_cmpgt_epi32(n, _mm256_set1_epi32(7));
    return _mm256_blendv_ps(lo, hi, _mm256_castsi256_ps(is_hi));
}

// Decode one tile of 8 sub-blocks (two 36-byte NVFP4 blocks) into 16 vectors
// v[0..15], where v[j][lane] is value j of sub-block lane. Returns the per-
// sub-block UE4M3 scales in the same lane order.
INKLING2_TARGET_AVX2 __m256 avx2_nv_decode(const Byte* p, __m256 (&v)[16]) {
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 4));
    const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 40));
    const __m256i even_idx = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    const __m256i odd_idx = _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7);
    const __m256i a_q0 = _mm256_permutevar8x32_epi32(a, even_idx);
    const __m256i b_q0 = _mm256_permutevar8x32_epi32(b, even_idx);
    const __m256i q0 = _mm256_blend_epi32(a_q0, b_q0, 0xF0);
    const __m256i a_q1 = _mm256_permutevar8x32_epi32(a, odd_idx);
    const __m256i b_q1 = _mm256_permutevar8x32_epi32(b, odd_idx);
    const __m256i q1 = _mm256_blend_epi32(a_q1, b_q1, 0xF0);

    const __m256i sbytes = _mm256_cvtepu8_epi32(
        _mm_setr_epi32(read_block<int>(p), read_block<int>(p + kNvBytes), 0, 0));
    const __m256 scale = _mm256_i32gather_ps(kNvScales.data(), sbytes, 4);

    const __m256 tbl_lo = _mm256_loadu_ps(kNvValuesLo);
    const __m256 tbl_hi = _mm256_loadu_ps(kNvValuesHi);
    v[0] = avx2_nibble(q0, 0, tbl_lo, tbl_hi);
    v[1] = avx2_nibble(q0, 8, tbl_lo, tbl_hi);
    v[2] = avx2_nibble(q0, 16, tbl_lo, tbl_hi);
    v[3] = avx2_nibble(q0, 24, tbl_lo, tbl_hi);
    v[4] = avx2_nibble(q1, 0, tbl_lo, tbl_hi);
    v[5] = avx2_nibble(q1, 8, tbl_lo, tbl_hi);
    v[6] = avx2_nibble(q1, 16, tbl_lo, tbl_hi);
    v[7] = avx2_nibble(q1, 24, tbl_lo, tbl_hi);
    v[8] = avx2_nibble(q0, 4, tbl_lo, tbl_hi);
    v[9] = avx2_nibble(q0, 12, tbl_lo, tbl_hi);
    v[10] = avx2_nibble(q0, 20, tbl_lo, tbl_hi);
    v[11] = avx2_nibble(q0, 28, tbl_lo, tbl_hi);
    v[12] = avx2_nibble(q1, 4, tbl_lo, tbl_hi);
    v[13] = avx2_nibble(q1, 12, tbl_lo, tbl_hi);
    v[14] = avx2_nibble(q1, 20, tbl_lo, tbl_hi);
    v[15] = avx2_nibble(q1, 28, tbl_lo, tbl_hi);
    return scale;
}

// Eight sub-blocks are enough to fill a YMM. The packed activations are shared
// by all output rows (and by the gate and up halves in a batched projection).
constexpr int kNvTileAvx2 = 8;
constexpr int kNvTileColsAvx2 = kNvTileAvx2 * kNvSubblock;
constexpr int kNvBlocksPerTileAvx2 = kNvTileColsAvx2 / kNvBlock;
constexpr int kNvTileBytesAvx2 = kNvBlocksPerTileAvx2 * kNvBytes;

template <int K, bool Single>
struct PackedNvInputAvx2 {
    static constexpr int capacity = Single ? 1 : kMaxTokens;
    alignas(32) float v[K / kNvTileColsAvx2 * capacity][kNvSubblock][kNvTileAvx2];

    INKLING2_TARGET_AVX2 void pack(const float* x, int m) {
        for (int tile = 0; tile < K / kNvTileColsAvx2; ++tile) {
            for (int t = 0; t < m; ++t) {
                const float* in = x + t * K + tile * kNvTileColsAvx2;
                auto& dst = v[tile * m + t];
                for (int lane = 0; lane < kNvTileAvx2; ++lane) {
                    for (int j = 0; j < kNvSubblock; ++j) dst[j][lane] = in[lane * kNvSubblock + j];
                }
            }
        }
    }
};

template <int Rows, int K, bool Single>
INKLING2_TARGET_AVX2 void avx2_nv_dot(const Byte* weight, int row_stride,
                                      const PackedNvInputAvx2<K, Single>& x, int m,
                                      float* dots0, float* dots1 = nullptr) {
    constexpr int capacity = PackedNvInputAvx2<K, Single>::capacity;
    static_assert(K % kNvTileColsAvx2 == 0);
    __m256 acc[Rows][capacity][4]{};
    constexpr int tiles = K / kNvTileColsAvx2;
    for (int tile = 0; tile < tiles; ++tile) {
        const Byte* p = weight + tile * kNvTileBytesAvx2;
        __m256 v[Rows][16], scale[Rows];
        for (int r = 0; r < Rows; ++r) {
            scale[r] = avx2_nv_decode(p + r * row_stride, v[r]);
        }
        const int a = tile % 4;
        for (int t = 0; t < m; ++t) {
            const auto& in = x.v[tile * m + t];
            for (int r = 0; r < Rows; ++r) {
                __m256 part[4];
                for (int c = 0; c < 4; ++c) {
                    const __m256 x0 = _mm256_load_ps(in[4 * c]);
                    const __m256 x1 = _mm256_load_ps(in[4 * c + 1]);
                    const __m256 x2 = _mm256_load_ps(in[4 * c + 2]);
                    const __m256 x3 = _mm256_load_ps(in[4 * c + 3]);
                    part[c] = _mm256_mul_ps(v[r][4 * c], x0);
                    part[c] = _mm256_fmadd_ps(v[r][4 * c + 1], x1, part[c]);
                    part[c] = _mm256_fmadd_ps(v[r][4 * c + 2], x2, part[c]);
                    part[c] = _mm256_fmadd_ps(v[r][4 * c + 3], x3, part[c]);
                }
                // CUDA nvfp4_apply: ((p0+p1)+(p2+p3)) then the scale FMA.
                const __m256 psum = _mm256_add_ps(_mm256_add_ps(part[0], part[1]),
                                                  _mm256_add_ps(part[2], part[3]));
                acc[r][t][a] = _mm256_fmadd_ps(psum, scale[r], acc[r][t][a]);
            }
        }
    }
    for (int t = 0; t < m; ++t) {
        dots0[t] = avx2_warp_sum(acc[0][t][0], acc[0][t][1], acc[0][t][2], acc[0][t][3]);
        if constexpr (Rows == 2) {
            dots1[t] = avx2_warp_sum(acc[1][t][0], acc[1][t][1], acc[1][t][2], acc[1][t][3]);
        }
    }
}

// Decode one Q5_K group (32 values, 8 chains of four) into v[0..3]. The group
// maps to accumulator g % 4 (lanes (g % 4) * 8 .. +7), exactly like scalar.
INKLING2_TARGET_AVX2 void avx2_decode_q5_group(const Byte* block, float d, float dmin, int g,
                                               __m256 (&v)[4]) {
    const Byte* s = block + 4;  // scales[12], then qh[32], then qs[128]
    const int sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
    const int mn = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
    const __m256 scale = _mm256_set1_ps(d * static_cast<float>(sc));
    const __m256 min = _mm256_set1_ps(dmin * static_cast<float>(mn));
    const __m256i qs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 48 + (g / 2) * 32));
    const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 16));
    const int nib_shift = (g % 2) * 4;
    for (int j = 0; j < 4; ++j) {
        const int shift = 8 * j;
        const __m256i qsb = _mm256_srli_epi32(qs, shift);
        const __m256i qhb = _mm256_srli_epi32(qh, shift);
        const __m256i nib = _mm256_and_si256(_mm256_srli_epi32(qsb, nib_shift), _mm256_set1_epi32(15));
        const __m256i bit = _mm256_and_si256(_mm256_srli_epi32(qhb, g), _mm256_set1_epi32(1));
        const __m256i q = _mm256_or_si256(nib, _mm256_slli_epi32(bit, 4));
        // CUDA q5_weight rounds both the product and the subtraction.
        v[j] = _mm256_sub_ps(_mm256_mul_ps(scale, _mm256_cvtepi32_ps(q)), min);
    }
}

// Decode one Q8_0 block (32 int8 values, 8 chains of four) into v[0..3].
INKLING2_TARGET_AVX2 void avx2_decode_q8(const Byte* block, __m256 (&v)[4]) {
    const float d = ggml_fp16_to_f32(read_block<std::uint16_t>(block));
    const __m256 scale = _mm256_set1_ps(d);
    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 2));
    for (int j = 0; j < 4; ++j) {
        const __m128i mask = _mm_setr_epi8(static_cast<char>(j), static_cast<char>(4 + j),
                                           static_cast<char>(8 + j), static_cast<char>(12 + j),
                                           -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        const __m128i lo = _mm_cvtepi8_epi32(_mm_shuffle_epi8(_mm256_castsi256_si128(q), mask));
        const __m128i hi = _mm_cvtepi8_epi32(_mm_shuffle_epi8(_mm256_extracti128_si256(q, 1), mask));
        v[j] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(hi, lo)), scale);
    }
}

INKLING2_TARGET_AVX2 __m256 avx2_accumulate4(__m256 a, const __m256 (&v)[4],
                                             const __m256 (&input)[4]) {
    a = _mm256_fmadd_ps(v[0], input[0], a);
    a = _mm256_fmadd_ps(v[1], input[1], a);
    a = _mm256_fmadd_ps(v[2], input[2], a);
    return _mm256_fmadd_ps(v[3], input[3], a);
}

template <Quant Q, int K, bool Single>
INKLING2_TARGET_AVX2 void avx2_q_dot(const Byte* weight, const PackedInputAvx2<K, Single>& x, int m,
                                     float* dots) {
    __m256 acc[PackedInputAvx2<K, Single>::capacity][4]{};
    if constexpr (Q == Quant::Q5) {
        for (int b = 0; b < K / kQK_K; ++b) {
            const Byte* block = weight + b * kGgmlQ5_KBlockBytes;
            const float d = ggml_fp16_to_f32(read_block<std::uint16_t>(block));
            const float dmin = ggml_fp16_to_f32(read_block<std::uint16_t>(block + 2));
            for (int g = 0; g < 8; ++g) {
                __m256 v[4];
                avx2_decode_q5_group(block, d, dmin, g, v);
                const int a = g % 4;
                for (int t = 0; t < m; ++t) {
                    acc[t][a] = avx2_accumulate4(acc[t][a], v, x.v[(b * 8 + g) * m + t]);
                }
            }
        }
    } else {
        for (int b = 0; b < K / kGgmlQ8_0BlockValues; ++b) {
            __m256 v[4];
            avx2_decode_q8(weight + b * kGgmlQ8_0BlockBytes, v);
            const int a = b % 4;
            for (int t = 0; t < m; ++t) {
                acc[t][a] = avx2_accumulate4(acc[t][a], v, x.v[b * m + t]);
            }
        }
    }
    for (int t = 0; t < m; ++t) dots[t] = avx2_warp_sum(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
}

template <Quant Q, bool Gate, bool Single>
INKLING2_TARGET_AVX2 void avx2_project(const CpuExpertRecord& expert, const float* x, int m,
                                       float beta, float linear_beta, float* out, int begin, int end) {
    constexpr int k = Gate ? kMoeHidden : kMoeIntermediate;
    constexpr int rows = Gate ? kMoeIntermediate : kMoeHidden;
    constexpr int stride = row_bytes<Q, k>();
    const auto* weight = static_cast<const Byte*>(Gate ? expert.gate_up : expert.down);
    const float scale = Q == Quant::Nv ? (Gate ? expert.gate_up_scale : expert.down_scale) : 1.0F;
    if constexpr (Single) m = 1;
    using Input = std::conditional_t<Q == Quant::Nv, PackedNvInputAvx2<k, Single>,
                                     PackedInputAvx2<k, Single>>;
    Input input;
    input.pack(x, m);
    for (int row = begin; row < end; ++row) {
        const Byte* base = weight + row * stride;
        float dots[2][Input::capacity];
        if constexpr (Q == Quant::Nv) {
            if constexpr (Gate && !Single) {
                avx2_nv_dot<2>(base, rows * stride, input, m, dots[0], dots[1]);
            } else {
                if constexpr (!Gate && !Single) {
                    if (m >= 8 && row + 1 < end) {
                        avx2_nv_dot<2>(base, stride, input, m, dots[0], dots[1]);
                        for (int t = 0; t < m; ++t) {
                            out[t * rows + row] = dots[0][t] * scale;
                            out[t * rows + row + 1] = dots[1][t] * scale;
                        }
                        ++row;
                        continue;
                    }
                }
                avx2_nv_dot<1>(base, 0, input, m, dots[0]);
                if constexpr (Gate) avx2_nv_dot<1>(base + rows * stride, 0, input, m, dots[1]);
            }
        } else {
            avx2_q_dot<Q, k, Single>(base, input, m, dots[0]);
            if constexpr (Gate) avx2_q_dot<Q, k, Single>(base + rows * stride, input, m, dots[1]);
        }
        for (int t = 0; t < m; ++t) {
            if constexpr (Gate) {
                out[t * rows + row] = portable::situ(dots[0][t] * scale, dots[1][t] * scale, beta, linear_beta);
            } else {
                out[t * rows + row] = dots[0][t] * scale;
            }
        }
    }
}
#endif

template <Quant Q, bool Gate>
void project(const CpuExpertRecord& expert, const float* x, int m, float beta, float linear_beta,
             float* out, int begin, int end, CpuExpertBackend backend) {
    assert(m >= 1 && m <= kMaxTokens);
    assert(begin >= 0 && end >= begin && end <= (Gate ? kMoeIntermediate : kMoeHidden));
    if (begin == end) return;
    const CpuExpertBackend effective = cpu_expert_resolve_backend(backend);
#if STRATA_INKLING2_AVX512
    if (effective == CpuExpertBackend::Avx512) {
        if (m == 1) avx_project<Q, Gate, true>(expert, x, m, beta, linear_beta, out, begin, end);
        else avx_project<Q, Gate, false>(expert, x, m, beta, linear_beta, out, begin, end);
        return;
    }
#endif
#if STRATA_INKLING2_AVX2
    if (effective == CpuExpertBackend::Avx2) {
        if (m == 1) avx2_project<Q, Gate, true>(expert, x, m, beta, linear_beta, out, begin, end);
        else avx2_project<Q, Gate, false>(expert, x, m, beta, linear_beta, out, begin, end);
        return;
    }
#endif
    scalar_project<Q, Gate>(expert, x, m, beta, linear_beta, out, begin, end);
}

}  // namespace

bool cpu_expert_avx512_available() noexcept {
#if STRATA_INKLING2_AVX512
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vbmi") &&
           __builtin_cpu_supports("f16c") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

bool cpu_expert_avx2_available() noexcept {
#if STRATA_INKLING2_AVX2
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c");
#else
    return false;
#endif
}

CpuExpertBackend cpu_expert_backend_from_env() noexcept {
    const char* env = std::getenv("STRATA_INKLING2_CPU_BACKEND");
    if (!env) return CpuExpertBackend::Auto;
    const std::string_view value{env};
    if (value == "scalar") return CpuExpertBackend::Scalar;
    if (value == "avx2") return CpuExpertBackend::Avx2;
    if (value == "avx512") return CpuExpertBackend::Avx512;
    return CpuExpertBackend::Auto;
}

CpuExpertBackend cpu_expert_resolve_backend(CpuExpertBackend requested) noexcept {
    if (requested == CpuExpertBackend::Auto) {
        const CpuExpertBackend env = cpu_expert_backend_from_env();
        if (env != CpuExpertBackend::Auto) return cpu_expert_resolve_backend(env);
        if (cpu_expert_avx512_available()) return CpuExpertBackend::Avx512;
        if (cpu_expert_avx2_available()) return CpuExpertBackend::Avx2;
        return CpuExpertBackend::Scalar;
    }
    if (requested == CpuExpertBackend::Avx512) {
        if (cpu_expert_avx512_available()) return CpuExpertBackend::Avx512;
        if (cpu_expert_avx2_available()) return CpuExpertBackend::Avx2;
        return CpuExpertBackend::Scalar;
    }
    if (requested == CpuExpertBackend::Avx2) {
        if (cpu_expert_avx2_available()) return CpuExpertBackend::Avx2;
        if (cpu_expert_avx512_available()) return CpuExpertBackend::Avx512;
        return CpuExpertBackend::Scalar;
    }
    return CpuExpertBackend::Scalar;
}

void cpu_expert_gate_up(const CpuExpertRecord& expert, const float* x, int m, float beta, float linear_beta,
                        float* situ, int row_begin, int row_end, CpuExpertBackend backend) {
    if (expert.format == MoeExpertFormat::Nvfp4) {
        project<Quant::Nv, true>(expert, x, m, beta, linear_beta, situ, row_begin, row_end, backend);
    } else {
        project<Quant::Q5, true>(expert, x, m, beta, linear_beta, situ, row_begin, row_end, backend);
    }
}

void cpu_expert_down(const CpuExpertRecord& expert, const float* situ, int m, float* out,
                     int row_begin, int row_end, CpuExpertBackend backend) {
    if (expert.format == MoeExpertFormat::Nvfp4) {
        project<Quant::Nv, false>(expert, situ, m, 0.0F, 0.0F, out, row_begin, row_end, backend);
    } else {
        project<Quant::Q8, false>(expert, situ, m, 0.0F, 0.0F, out, row_begin, row_end, backend);
    }
}

}  // namespace strata::inkling2
