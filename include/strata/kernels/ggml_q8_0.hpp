#pragma once

// GGML block layouts and dequantization follow llama.cpp at 29b52d398
// (ggml/src/ggml-common.h and ggml/src/ggml-quants.c). The scale fields
// are binary16, and the checkpoint encoding is little-endian.

#include <cstdint>

#include "strata/platform/result.hpp"

namespace strata {

class HostWorkerPool;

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

// y[r * rows + n] = dot(W[n, :], x[r, :]); W is stored in block rows,
// x is [m, k], and y is [m, rows]. All buffers are nonoverlapping; weights
// may be unaligned. FP32 accumulation order per output is independent of
// thread count. Pass a caller-owned pool for parallel row ranges; pass
// nullptr for a synchronous serial call (e.g. from an existing worker).
[[nodiscard]] ValidationResult ggml_q8_0_matvec(const void* weights, int rows, int k,
                                                const float* x, int m, float* y,
                                               HostWorkerPool* workers = nullptr);

}  // namespace strata
