// GGML Q8_0 CPU kernels. The dequantization transcribes ggml's
// dequantize_row_q8_0 (llama.cpp @ 29b52d398, ggml/src/ggml-quants.c) over
// multiple rows; the matvec is the f32-activation host path for expert rows
// (weights stay Q8_0 in memory, one dot product per output row with a fixed
// accumulation order).

#include "strata/kernels/ggml_q8_0.hpp"
#include "strata/kernels/ggml_half.hpp"

#include <cmath>
#include <cstring>
#include <vector>

namespace strata {

namespace {

ValidationResult validate_common(const void* weights, int rows, int k, const float* y) noexcept {
    ValidationResult result;
    if (weights == nullptr || y == nullptr) {
        result.errors.emplace_back("Q8_0 kernel: null weights or output");
        return result;
    }
    if (rows <= 0 || k <= 0) {
        result.errors.emplace_back("Q8_0 kernel: rows and k must be positive");
        return result;
    }
    if (k % kGgmlQ8_0BlockValues != 0) {
        result.errors.emplace_back("Q8_0 kernel: k must be a multiple of 32");
    }
    return result;
}

}  // namespace

ValidationResult ggml_q8_0_dequantize_rows(const void* weights, int rows, int k, float* out) {
    ValidationResult result = validate_common(weights, rows, k, out);
    if (!result.ok()) return result;

    const auto* blocks = static_cast<const GgmlBlockQ8_0*>(weights);
    const int nb = k / kGgmlQ8_0BlockValues;
    for (int r = 0; r < rows; ++r) {
        const GgmlBlockQ8_0* row = blocks + static_cast<std::int64_t>(r) * nb;
        float* y = out + static_cast<std::int64_t>(r) * k;
        for (int i = 0; i < nb; ++i) {
            const float d = ggml_fp16_to_f32(row[i].d);
            for (int j = 0; j < kGgmlQ8_0BlockValues; ++j) {
                y[i * kGgmlQ8_0BlockValues + j] = row[i].qs[j] * d;
            }
        }
    }
    return result;
}

ValidationResult ggml_q8_0_matvec(const void* weights, int rows, int k, const float* x, int m,
                                  float* y) {
    ValidationResult result = validate_common(weights, rows, k, y);
    if (!result.ok()) return result;
    if (x == nullptr) {
        result.errors.emplace_back("Q8_0 matvec: null activations");
        return result;
    }
    if (m <= 0) {
        result.errors.emplace_back("Q8_0 matvec: m must be positive");
        return result;
    }

    const auto* blocks = static_cast<const GgmlBlockQ8_0*>(weights);
    const int nb = k / kGgmlQ8_0BlockValues;
    for (int r = 0; r < m; ++r) {
        const float* xr = x + static_cast<std::int64_t>(r) * k;
        float* yr = y + static_cast<std::int64_t>(r) * rows;
        for (int n = 0; n < rows; ++n) {
            const GgmlBlockQ8_0* row = blocks + static_cast<std::int64_t>(n) * nb;
            float acc = 0.0F;
            for (int i = 0; i < nb; ++i) {
                const float d = ggml_fp16_to_f32(row[i].d);
                const float* xb = xr + i * kGgmlQ8_0BlockValues;
                for (int j = 0; j < kGgmlQ8_0BlockValues; ++j) {
                    acc = std::fma(row[i].qs[j] * d, xb[j], acc);
                }
            }
            yr[n] = acc;
        }
    }
    return result;
}

}  // namespace strata
