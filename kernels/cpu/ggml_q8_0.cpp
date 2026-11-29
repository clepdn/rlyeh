#include "strata/kernels/ggml_q8_0.hpp"

#include "detail/ggml_quant_cpu.hpp"
#include "strata/kernels/ggml_half.hpp"

namespace strata {
namespace {
void decode_block(const GgmlBlockQ8_0& block, float* out) {
    const float d = ggml_fp16_to_f32(block.d);
    for (int j = 0; j < kGgmlQ8_0BlockValues; ++j) out[j] = block.qs[j] * d;
}
}  // namespace

ValidationResult ggml_q8_0_dequantize_rows(const void* weights, int rows, int k, float* out) {
    auto result = ggml_quant_cpu::validate<kGgmlQ8_0BlockValues>("Q8_0 dequant", weights, rows, k, out);
    if (result.ok()) {
        ggml_quant_cpu::dequant<GgmlBlockQ8_0, kGgmlQ8_0BlockValues>(weights, rows, k, out, decode_block);
    }
    return result;
}

ValidationResult ggml_q8_0_matvec(const void* weights, int rows, int k, const float* x, int m,
                                  float* y, HostWorkerPool* workers) {
    auto result = ggml_quant_cpu::validate<kGgmlQ8_0BlockValues>("Q8_0 matvec", weights, rows, k, y);
    if (!result.ok()) return result;
    return ggml_quant_cpu::matvec<GgmlBlockQ8_0, kGgmlQ8_0BlockValues>(weights, rows, k, x, m, y,
                                                                      workers, decode_block);
}

}  // namespace strata
