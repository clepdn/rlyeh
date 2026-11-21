#include "strata/kernels/ggml_q5_k.hpp"

#include "detail/ggml_quant_cpu.hpp"
#include "strata/kernels/ggml_half.hpp"

#include <cstdint>

namespace strata {
namespace {

// GGML get_scale_min_k4 (llama.cpp at 29b52d398, ggml/src/ggml-quants.c).
void get_scale_min(int j, const std::uint8_t* q, int& scale, int& min) {
    if (j < 4) {
        scale = q[j] & 63;
        min = q[j + 4] & 63;
    } else {
        scale = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4);
        min = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

void decode_block(const GgmlBlockQ5_K& block, float* out) {
    const float d = ggml_fp16_to_f32(block.d);
    const float dmin = ggml_fp16_to_f32(block.dmin);
    for (int g = 0; g < 8; ++g) {
        int sc, mn;
        get_scale_min(g, block.scales, sc, mn);
        const float scale = d * static_cast<float>(sc);
        const float min = dmin * static_cast<float>(mn);
        const auto* low = block.qs + (g / 2) * 32;
        const int shift = (g % 2) * 4;
        for (int l = 0; l < 32; ++l) {
            const int q = ((low[l] >> shift) & 15) | (((block.qh[l] >> g) & 1) << 4);
            // Separately rounded multiplication and subtraction match GGML.
            out[g * 32 + l] = scale * static_cast<float>(q) - min;
        }
    }
}

}  // namespace

ValidationResult ggml_q5_k_dequantize_rows(const void* weights, int rows, int k, float* out) {
    auto result = ggml_quant_cpu::validate<kQK_K>("Q5_K dequant", weights, rows, k, out);
    if (result.ok()) ggml_quant_cpu::dequant<GgmlBlockQ5_K, kQK_K>(weights, rows, k, out, decode_block);
    return result;
}

ValidationResult ggml_q5_k_matvec(const void* weights, int rows, int k, const float* x, int m,
                                  float* y, HostWorkerPool* workers) {
    auto result = ggml_quant_cpu::validate<kQK_K>("Q5_K matvec", weights, rows, k, y);
    if (!result.ok()) return result;
    return ggml_quant_cpu::matvec<GgmlBlockQ5_K, kQK_K>(weights, rows, k, x, m, y, workers, decode_block);
}

}  // namespace strata
