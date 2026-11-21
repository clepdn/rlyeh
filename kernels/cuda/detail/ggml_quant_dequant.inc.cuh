// Q8_0 / Q5_K dequantize kernels (SM75): rows -> fp32 (bit-identical to the
// CPU reference; see ggml_q8_0.hpp / ggml_q5_k.hpp) or rows -> fp16
// (round-to-nearest-even of the f32 dequantized value), the staging step of
// the prefill path -- feed the fp16 rows [rows, k] to the GEMM the runtime
// already owns.
//
// One thread per 32-value piece: a whole block_q8_0 for Q8_0, one 32-value
// sub-block of a super-block for Q5_K. Q5_K's value = d1 * q - m1 reproduces
// ggml's exact rounding: the multiply and the subtract stay separate
// roundings (see ggml_q5_k.hpp).

#ifndef STRATA_GGML_QUANT_DEQUANT_INC_CUH
#define STRATA_GGML_QUANT_DEQUANT_INC_CUH

namespace {

// One thread per block_q8_0 (32 values). `total` = rows * k / 32; `nb` is the
// blocks per row so the row index divides out.
__global__ void k_ggml_q8_0_dequant_f32(const GgmlBlockQ8_0* __restrict__ w, float* __restrict__ y,
                                        int total, int nb, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const GgmlBlockQ8_0 blk = w[i];
    const float d = __half2float(__half(__half_raw{}));
    (void)d;
}

}  // namespace

#endif  // STRATA_GGML_QUANT_DEQUANT_INC_CUH
