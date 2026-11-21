// Shared helpers of the ggml quant kernels: the device-side binary16
// conversion, a warp reduction, and ggml's 6-bit scale unpacking. Included
// from ggml_quant_device.cu ahead of the dequantize and matvec fragments;
// compiled as C++17 (the flint device target's standard).

#ifndef STRATA_GGML_QUANT_COMMON_INC_CUH
#define STRATA_GGML_QUANT_COMMON_INC_CUH

#include <cstdint>

#include "strata/kernels/ggml_q5_k.hpp"
#include "strata/kernels/ggml_q8_0.hpp"

namespace {

// Exact binary16 -> fp32, the same value ggml's scale decode produces (the
// host kernels use ggml_fp16_to_f32 from kernels/cpu/ggml_half.cpp; this is
// the same conversion expressed with CUDA's half type).
__device__ __forceinline__ float ggml_fp16_to_f32_device(unsigned short encoded) {
    return __half2float(__half(__half_raw{encoded}));
}

// Launch-stable warp reduction for one lane partial per activation row:
// five shuffle rounds in a fixed order, so results do not depend on
// scheduling or on the batch size m.
__device__ __forceinline__ float ggml_q5_k_warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

// ggml's 6-bit scale unpacking for sub-block j (0..7) of a Q5_K super-block,
// in its exact branch order (see ggml_q5_k.hpp for the host twin). The
// device copy is __host__ __device__ so both sides move through the same
// branches.
__host__ __device__ __forceinline__ void ggml_get_scale_min_k4_device(int j,
                                                                      const unsigned char* q,
                                                                      unsigned char* scale,
                                                                      unsigned char* min) {
    if (j < 4) {
        *scale = static_cast<unsigned char>(q[j] & 63);
        *min = static_cast<unsigned char>(q[j + 4] & 63);
    } else {
        *scale = static_cast<unsigned char>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *min = static_cast<unsigned char>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Sub-block g's scale and min as fp32, from a Q5_K super-block's 12 byte
// scales. d = d * sc[g], min = dmin * m[g] -- the products the dequant writes
// as d1/m1 in ggml's loop.
__host__ __device__ __forceinline__ void ggml_q5_k_sub_scale(const GgmlBlockQ5_K& block, int g,
                                                             float d, float min, float& d1,
                                                             float& m1) {
    unsigned char sc = 0;
    unsigned char mc = 0;
    ggml_get_scale_min_k4_device(g, block.scales, &sc, &mc);
    d1 = d * static_cast<float>(sc);
    m1 = min * static_cast<float>(mc);
}

}  // namespace

#endif  // STRATA_GGML_QUANT_COMMON_INC_CUH
