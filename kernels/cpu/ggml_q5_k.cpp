// GGML Q5_K CPU kernels. The dequantization transcribes ggml's
// dequantize_row_q5_K and get_scale_min_k4 (llama.cpp @ 29b52d398,
// ggml/src/ggml-quants.c) over multiple rows; the matvec is the f32-activation
// host path paired with ggml_q8_0 for the expert layers. Like ggml_q8_0.cpp,
// every row is one fixed dot-product order, so results do not depend on how
// rows are spread over a caller's worker pool.
//
// Compiled with -ffp-contract=off (see CMakeLists.txt): the dequantized value
// is d1 * q - m1, which only stays bit-identical to ggml when the multiply and
// the subtract remain two separate roundings whatever the compiler.

#include "strata/kernels/ggml_q5_k.hpp"
#include "strata/kernels/ggml_half.hpp"

#include <cmath>
#include <cstring>
#include <vector>

namespace strata {

namespace {

ValidationResult validate_common(const void* weights, int rows, int k, const float* x, int m,
                                 const float* y) noexcept {
    ValidationResult result;
    if (weights == nullptr || x == nullptr || y == nullptr) {
        result.errors.emplace_back("Q5_K kernel: null weights, activations or output");
        return result;
    }
    if (rows <= 0 || k <= 0 || m <= 0) {
        result.errors.emplace_back("Q5_K kernel: rows, k and m must be positive");
        return result;
    }
    if (k % kQK_K != 0) {
        result.errors.emplace_back("Q5_K kernel: k must be a multiple of 256");
        return result;
    }
    return result;
}

}  // namespace

ValidationResult ggml_q5_k_dequantize_rows(const void* weights, int rows, int k, float* out) {
    ValidationResult result;
    if (weights == nullptr || out == nullptr) {
        result.errors.emplace_back("Q5_K kernel: null weights or output");
        return result;
    }
    if (rows <= 0 || k <= 0) {
        result.errors.emplace_back("Q5_K kernel: rows and k must be positive");
        return result;
    }
    if (k % kQK_K != 0) {
        result.errors.emplace_back("Q5_K kernel: k must be a multiple of 256");
        return result;
    }

    const auto* blocks = static_cast<const GgmlBlockQ5_K*>(weights);
    const int nb = k / kQK_K;
    for (int r = 0; r < rows; ++r) {
        const GgmlBlockQ5_K* row = blocks + static_cast<std::int64_t>(r) * nb;
        float* y = out + static_cast<std::int64_t>(r) * k;
        for (int j = 0; j < nb; ++j) {
            const GgmlBlockQ5_K& block = row[j];
            const float d = ggml_fp16_to_f32(block.d);
            const float min = ggml_fp16_to_f32(block.dmin);
            // ggml's loop: one 64-value chunk pairs sub-blocks (is, is + 1);
            // u1/u2 mask one bit of qh per value and move two bits per chunk.
            int is = 0;
            unsigned u1 = 1U;
            unsigned u2 = 2U;
            for (int j = 0; j < 8; j += 2) {  // 8 sub-blocks in 64-value chunks
                std::uint8_t sc = 0;
                std::uint8_t mc = 0;
                ggml_get_scale_min_k4(is + 0, block.scales, &sc, &mc);
                const float d1 = d * static_cast<float>(sc);
                const float m1 = min * static_cast<float>(mc);
                ggml_get_scale_min_k4(is + 1, block.scales, &sc, &mc);
                const float d2 = d * static_cast<float>(sc);
                const float m2 = min * static_cast<float>(mc);
                for (int l = 0; l < 32; ++l) {
                    const unsigned q4 = block.qs[j * 32 + l] & 0xFU;
                    const unsigned high = (block.qh[l] & u1) != 0U ? 16U : 0U;
                    y[j * 64 + l] = d1 * static_cast<float>(q4 + high) - m1;
                }
                for (int l = 0; l < 32; ++l) {
                    const unsigned q4 = block.qs[j * 32 + l] >> 4;
                    const unsigned high = (block.qh[l] & u2) != 0U ? 16U : 0U;
                    y[j * 64 + 32 + l] = d2 * static_cast<float>(q4 + high) - m1;
                }
                is += 2;
                u1 <<= 2U;
                u2 <<= 2U;
            }
        }
    }
    return result;
}

ValidationResult ggml_q5_k_matvec(const void* weights, int rows, int k, const float* x, int m,
                                  float* y) {
    ValidationResult result;
    if (weights == nullptr || x == nullptr || y == nullptr) {
        result.errors.emplace_back("Q5_K matvec: null weights, activations or output");
        return result;
    }
    if (rows <= 0 || k <= 0 || m <= 0) {
        result.errors.emplace_back("Q5_K matvec: rows, k and m must be positive");
        return result;
    }
    if (k % kQK_K != 0) {
        result.errors.emplace_back("Q5_K matvec: k must be a multiple of 256");
        return result;
    }

    const auto* blocks = static_cast<const GgmlBlockQ5_K*>(weights);
    const int nb = k / kQK_K;
    for (int r = 0; r < m; ++r) {
        const float* xr = x + static_cast<std::int64_t>(r) * k;
        float* yr = y + static_cast<std::int64_t>(r) * rows;
        for (int n = 0; n < rows; ++n) {
            const GgmlBlockQ5_K* row = blocks + static_cast<std::int64_t>(n) * nb;
            float acc = 0.0F;
            for (int i = 0; i < nb; ++i) {
                const float d = ggml_fp16_to_f32(row[i].d);
                const float min = ggml_fp16_to_f32(row[i].dmin);
                const float* xb = xr + i * kQK_K;
                int is = 0;
                unsigned u1 = 1U;
                unsigned u2 = 2U;
                for (int j = 0; j < 8; j += 2) {
                    std::uint8_t sc = 0;
                    std::uint8_t mc = 0;
                    ggml_get_scale_min_k4(is + 0, row[i].scales, &sc, &mc);
                    const float d1 = d * static_cast<float>(sc);
                    const float m1 = min * static_cast<float>(mc);
                    ggml_get_scale_min_k4(is + 1, row[i].scales, &sc, &mc);
                    const float d2 = d * static_cast<float>(sc);
                    const float m2 = min * static_cast<float>(mc);
                    for (int l = 0; l < 32; ++l) {
                        const float w1 = d1 * static_cast<float>(
                                                 (row[i].qs[j * 32 + l] & 0xFU) +
                                                 ((row[i].qh[l] & u1) != 0U ? 16U : 0U)) -
                                         m1;
                        acc = std::fma(w1, xb[j * 64 + l], acc);
                    }
                    for (int l = 0; l < 32; ++l) {
                        const float w2 = d2 * static_cast<float>(
                                                 (row[i].qs[j * 32 + l] >> 4U) +
                                                 ((row[i].qh[l] & u2) != 0U ? 16U : 0U)) -
                                         m2;
                        acc = std::fma(w2, xb[j * 64 + 32 + l], acc);
                    }
                }
                is += 2;
                u1 <<= 2U;
                u2 <<= 2U;
            }
            yr[n] = acc;
        }
    }
    return result;
}

}  // namespace strata
