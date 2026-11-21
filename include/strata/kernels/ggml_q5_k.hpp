#pragma once

// GGML Q5_K (GGML type 13) dequantization and f32-activation matvec for rows
// stored in llama.cpp's super-block format:
//
//   176 bytes per 256 values (QK_K): binary16 d, binary16 dmin, 12 bytes of
//   6-bit scales/mins, 32 bytes qh (the fifth bit of each quant), 128 bytes
//   qs (two 4-bit quants per byte).
//   dequant: y = d * sc[g] * (q4 + 16 * high_bit) - min[g] * m[g]
//
// The block definition, the 6-bit scale unpacking (get_scale_min_k4) and the
// dequantization are ggml's block_q5_K / dequantize_row_q5_K (llama.cpp @
// 29b52d398, ggml/src/ggml-common.h and ggml/src/ggml-quants.c). Like
// ggml_q8_0.hpp, the dequantize below is bit-exact against a straight
// transcription of the upstream loop, and the translation unit is compiled
// with -ffp-contract=off so the mul-then-sub stays two separate roundings on
// every compiler that builds this file.
//
// matvec takes f32 activations; see ggml_q8_0.hpp for the accumulated-order
// and thread-partition contract (identical here: one fixed order per output
// row, rows spreadable over a caller's worker pool without changing results).

#include <cstdint>

#include "strata/platform/result.hpp"

namespace strata {

inline constexpr std::uint32_t kGgmlTypeQ5_K = 13U;  // GGML_TYPE_Q5_K
inline constexpr int kQK_K = 256;                    // QK_K super-block values
inline constexpr int kQ5_KScaleBytes = 12;           // K_SCALE_SIZE
inline constexpr int kGgmlQ5_KBlockBytes = 176;      // 2 + 2 + 12 + 32 + 128

struct GgmlBlockQ5_K {
    std::uint16_t d;         // super-block scale for the quantized scales
    std::uint16_t dmin;      // super-block scale for the quantized mins
    std::uint8_t scales[12]; // quantized with 6 bits
    std::uint8_t qh[32];     // the fifth bit of each quant
    std::uint8_t qs[128];    // nibble pair per byte
};
static_assert(sizeof(GgmlBlockQ5_K) == 176, "ggml block_q5_K is 176 bytes");

[[nodiscard]] constexpr std::int64_t ggml_q5_k_row_bytes(int k) noexcept {
    return static_cast<std::int64_t>(k / kQK_K) * kGgmlQ5_KBlockBytes;
}

// ggml's 6-bit scale unpacking, in its exact branch order: for sub-block j
// (0..7) of a super-block, *scale and *min are the unquantized multipliers
// of the j-th sub-block. Exposed because the device fragment and the tests
// share this one transcription.
inline void ggml_get_scale_min_k4(int j, const std::uint8_t* q, std::uint8_t* scale,
                                  std::uint8_t* min) noexcept {
    if (j < 4) {
        *scale = q[j] & 63U;
        *min = q[j + 4] & 63U;
    } else {
        *scale = (q[j + 4] & 0xFU) | static_cast<std::uint8_t>((q[j - 4] >> 6) << 4);
        *min = (q[j + 4] >> 4U) | static_cast<std::uint8_t>((q[j] >> 6) << 4);
    }
}

// Bit-exact dequantization of `rows` rows of k values (k % 256 == 0); weights
// holds rows * k / 256 blocks; out receives rows * k f32 values.
[[nodiscard]] ValidationResult ggml_q5_k_dequantize_rows(const void* weights, int rows, int k,
                                                        float* out);

// y[r * rows + n] = sum_k W[n * k + k_index] * x[r * k + k_index] with f32
// activations (see ggml_q8_0.hpp for the layout contract; x is [m, k], y is
// [m, rows]).
[[nodiscard]] ValidationResult ggml_q5_k_matvec(const void* weights, int rows, int k,
                                                const float* x, int m, float* y);

}  // namespace strata
