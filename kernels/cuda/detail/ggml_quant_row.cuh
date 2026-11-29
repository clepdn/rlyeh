#pragma once

#include "strata/kernels/ggml_q5_k.hpp"
#include "strata/kernels/ggml_q8_0.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// Shared between the standalone GGML projections and indirect MoE
// projections. A whole warp contributes to each dot; lane 0 of warp_sum
// holds the final result. Activations must be 16-byte aligned.
namespace strata::ggml_quant_detail {

__device__ __forceinline__ float scale_f32(std::uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffU, v, offset);
    }
    return v;
}

// GGML get_scale_min_k4: first four pairs occupy the low six bits of
// bytes 0..7; the other pairs borrow the high two bits of those bytes.
// Same 6-bit scale/min fields, addressed by the 12 scale bytes instead of the
// block, so a kernel that staged those bytes elsewhere (the tensor-core expert
// GEMM stages one K tile at a time) decodes identical values.
__device__ __forceinline__ void q5_scale_min_of(const std::uint8_t* p, int g,
                                                float d, float dmin, float& scale, float& min) {
    const int sc = g < 4 ? p[g] & 63 : (p[g + 4] & 15) | ((p[g - 4] >> 6) << 4);
    const int mn = g < 4 ? p[g + 4] & 63 : (p[g + 4] >> 4) | ((p[g] >> 6) << 4);
    scale = d * static_cast<float>(sc);
    min = dmin * static_cast<float>(mn);
}

__device__ __forceinline__ void q5_scale_min(const GgmlBlockQ5_K& b, int g,
                                             float d, float dmin, float& scale, float& min) {
    q5_scale_min_of(b.scales, g, d, dmin, scale, min);
}

__device__ __forceinline__ float q5_weight(float scale, float min, int q) {
    return __fsub_rn(__fmul_rn(scale, static_cast<float>(q)), min);
}

template <int M>
__device__ __forceinline__ void accumulate4(float (&acc)[M], const float (&v)[4],
                                            const float* x, int k, int col) {
#pragma unroll
    for (int r = 0; r < M; ++r) {
        const auto* input = x + static_cast<std::size_t>(r) * k + col;
        const float4 a = __ldg(reinterpret_cast<const float4*>(input));
        acc[r] = fmaf(v[0], a.x, acc[r]);
        acc[r] = fmaf(v[1], a.y, acc[r]);
        acc[r] = fmaf(v[2], a.z, acc[r]);
        acc[r] = fmaf(v[3], a.w, acc[r]);
    }
}

template <int M>
__device__ __forceinline__ void q8_row_partial(const GgmlBlockQ8_0* row_blocks,
                                                 const float* x, int k, int lane,
                                                 float (&acc)[M]) {
    const int nb = k / 32;
    for (int b = lane / 8; b < nb; b += 4) {
        const auto& blk = row_blocks[b];
        const float d = scale_f32(__ldcs(&blk.d));
        // Q8_0's 34-byte stride means we cannot vectorize with 32-bit loads.
        const int off = (lane & 7) * 4;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = static_cast<float>(__ldcs(blk.qs + off + j)) * d;
        accumulate4(acc, v, x, k, b * 32 + off);
    }
}
template <int M>
__device__ __forceinline__ void q5_row_partial(const GgmlBlockQ5_K* row_blocks,
                                                 const float* x, int k, int lane,
                                                 float (&acc)[M]) {
    const int nb = k / 256;
    const int off = (lane & 7) * 4;
    for (int b = 0; b < nb; ++b) {
        const auto& blk = row_blocks[b];
        const float d = scale_f32(__ldcs(&blk.d));
        const float dmin = scale_f32(__ldcs(&blk.dmin));
        const auto high = __ldcs(reinterpret_cast<const std::uint32_t*>(blk.qh + off));
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int g = half * 4 + lane / 8;
            float scale, min;
            q5_scale_min(blk, g, d, dmin, scale, min);
            const auto low = __ldcs(reinterpret_cast<const std::uint32_t*>(blk.qs + (g / 2) * 32 + off));
            const auto nibbles = (low >> ((g & 1) * 4)) & 0x0f0f0f0fU;
            const auto fifth = ((high >> g) & 0x01010101U) << 4;
            const auto codes = nibbles | fifth;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = q5_weight(scale, min, (codes >> (8 * j)) & 31U);
            accumulate4(acc, v, x, k, b * 256 + g * 32 + off);
        }
    }
}

}  // namespace strata::ggml_quant_detail
