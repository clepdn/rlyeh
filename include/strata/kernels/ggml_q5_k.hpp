#pragma once

// GGML block layouts and dequantization follow llama.cpp at 29b52d398
// (ggml/src/ggml-common.h and ggml/src/ggml-quants.c). The scale fields
// are binary16, and the checkpoint encoding is little-endian.

#include <cstdint>

#include "strata/platform/result.hpp"

namespace strata {

class HostWorkerPool;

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

// Bit-exact dequantization of `rows` rows of k values (k % 256 == 0); weights
// holds rows * k / 256 blocks; out receives rows * k f32 values.
[[nodiscard]] ValidationResult ggml_q5_k_dequantize_rows(const void* weights, int rows, int k,
                                                        float* out);

// y[r * rows + n] = dot(W[n, :], x[r, :]); W is stored in block rows,
// x is [m, k], and y is [m, rows]. All buffers are nonoverlapping; weights
// may be unaligned. FP32 accumulation order per output is independent of
// thread count. Pass a caller-owned pool for parallel row ranges; pass
// nullptr for a synchronous serial call (e.g. from an existing worker).
[[nodiscard]] ValidationResult ggml_q5_k_matvec(const void* weights, int rows, int k,
                                                const float* x, int m, float* y,
                                               HostWorkerPool* workers = nullptr);

}  // namespace strata
