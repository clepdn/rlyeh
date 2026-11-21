// Shared device helpers; included only by ggml_quant_device.cu.
namespace {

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
__device__ __forceinline__ void q5_scale_min(const GgmlBlockQ5_K& b, int g,
                                             float d, float dmin, float& scale, float& min) {
    const auto* p = b.scales;
    const int sc = g < 4 ? p[g] & 63 : (p[g + 4] & 15) | ((p[g - 4] >> 6) << 4);
    const int mn = g < 4 ? p[g + 4] & 63 : (p[g + 4] >> 4) | ((p[g] >> 6) << 4);
    scale = d * static_cast<float>(sc);
    min = dmin * static_cast<float>(mn);
}

__device__ __forceinline__ float q5_weight(float scale, float min, int q) {
    return __fsub_rn(__fmul_rn(scale, static_cast<float>(q)), min);
}

}  // namespace
