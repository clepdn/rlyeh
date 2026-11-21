#pragma once

// GGML Q8_0 (GGML type 8) dequantization and f32-activation matvec for rows
// stored in llama.cpp's block format:
//
//   34 bytes per 32 values: binary16 scale d, then 32 int8 quants qs[i].
//   dequant: y[i] = qs[i] * fp16_to_f32(d)
//
// The block definition and the dequantization are ggml's block_q8_0 /
// dequantize_row_q8_0 (llama.cpp @ 29b52d398, ggml/src/ggml-common.h and
// ggml/src/ggml-quants.c). The CPU functions below are exact: the dequantize
// result is bit-identical to a straight transcription of the upstream loop,
// which is what the quant-kernel tests compare against (the translation unit
// is compiled with -ffp-contract=off for the same reason; Q8_0 dequant is one
// multiply per element and has nothing to contract, but the property is set
// for the whole ggml kernel family).
//
// matvec computes y[r][n] = sum_k W[n][k] * x[r][k] for f32 activations
// x[m][k] and y[m][rows]. The two block-format kernels of a row should
// reproduce the same dequantized weights; the matvec is tolerance-checked
// against an f32 reference rather than bit-exact, because the device kernel
// reorders the accumulation (fixed order per launch, but not this order).
//
// Row accumulation order is fixed by this file, so results do not depend on
// how many rows a caller spreads over how many worker threads -- the property
// the Flint host expert path relies on when its worker pool partitions rows.
// No allocation, no locking: the row loop is the parallel seam, and no
// existing kernels/cpu kernel is threaded by itself yet.

#include <cstdint>

#include "strata/platform/result.hpp"

namespace strata {

inline constexpr std::uint32_t kGgmlTypeQ8_0 = 8U;  // GGML_TYPE_Q8_0
inline constexpr int kGgmlQ8_0BlockValues = 32;     // QK8_0
inline constexpr int kGgmlQ8_0BlockBytes = 34;      // 2 (d, binary16) + 32 int8

struct GgmlBlockQ8_0 {
    std::uint16_t d;        // fp16 scale
    std::int8_t qs[32];     // quants
};
static_assert(sizeof(GgmlBlockQ8_0) == 34, "ggml block_q8_0 is 34 bytes");

[[nodiscard]] constexpr std::int64_t ggml_q8_0_row_bytes(int k) noexcept {
    return static_cast<std::int64_t>(k / kGgmlQ8_0BlockValues) * kGgmlQ8_0BlockBytes;
}

// Bit-exact dequantization of `rows` rows of k values (k % 32 == 0); weights
// holds rows * k / 32 blocks; out receives rows * k f32 values.
[[nodiscard]] ValidationResult ggml_q8_0_dequantize_rows(const void* weights, int rows, int k,
                                                        float* out);

// y[r * rows + n] = sum_k W[n * k + k_index] * x[r * k + k_index]. weights is
// `rows` block rows; x is [m, k]; y is [m, rows] (m >= 1, so the one-token
// call is the common y[n] case).
[[nodiscard]] ValidationResult ggml_q8_0_matvec(const void* weights, int rows, int k,
                                                const float* x, int m, float* y);

}  // namespace strata
