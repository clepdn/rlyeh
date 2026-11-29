// One warp per block, one lane per value in each 32-value group, so writes
// are contiguous. Narrow only the final value on the FP16 prefill path.
namespace {

using ggml_quant_detail::q5_scale_min;
using ggml_quant_detail::q5_weight;
using ggml_quant_detail::scale_f32;

__device__ __forceinline__ void write_dequant(float* out, float v) { *out = v; }
__device__ __forceinline__ void write_dequant(std::uint16_t* out, float v) {
    *out = __half_as_ushort(__float2half_rn(v));
}

template <typename Output>
__global__ void q8_dequant(const GgmlBlockQ8_0* __restrict__ w, std::size_t blocks,
                           Output* __restrict__ y) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (i >= blocks) return;
    const int lane = threadIdx.x & 31;
    const auto& b = w[i];
    write_dequant(y + i * 32 + lane, scale_f32(b.d) * static_cast<float>(b.qs[lane]));
}

template <typename Output>
__global__ void q5_dequant(const GgmlBlockQ5_K* __restrict__ w, std::size_t blocks,
                           Output* __restrict__ y) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (i >= blocks) return;
    const int lane = threadIdx.x & 31;
    const auto& b = w[i];
    const float d = scale_f32(b.d);
    const float dmin = scale_f32(b.dmin);
    const int h = b.qh[lane];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        float scale, min;
        q5_scale_min(b, g, d, dmin, scale, min);
        const int ql = b.qs[(g / 2) * 32 + lane];
        const int q = ((ql >> ((g & 1) * 4)) & 15) | (((h >> g) & 1) << 4);
        write_dequant(y + i * 256 + g * 32 + lane, q5_weight(scale, min, q));
    }
}

}  // namespace
