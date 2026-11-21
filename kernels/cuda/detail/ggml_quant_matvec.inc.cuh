// One warp per output row. Lanes decode four consecutive weights at a time
// and reuse them across all M activations; only the decoded values and the
// M FP32 partial sums live in registers. Activation loads are vectorized.
namespace {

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
__device__ __forceinline__ void write_matvec(float (&acc)[M], float* y,
                                             int rows, int row, int lane) {
#pragma unroll
    for (int r = 0; r < M; ++r) {
        const float v = warp_sum(acc[r]);
        if (lane == 0) y[static_cast<std::size_t>(r) * rows + row] = v;
    }
}

template <int M>
__global__ void q8_matvec(const GgmlBlockQ8_0* __restrict__ w, const float* __restrict__ x,
                          float* __restrict__ y, int rows, int k) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    const int nb = k / 32;
    const auto* row_blocks = w + static_cast<std::size_t>(row) * nb;
    float acc[M]{};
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
    write_matvec(acc, y, rows, row, lane);
}

template <int M>
__global__ void q5_matvec(const GgmlBlockQ5_K* __restrict__ w, const float* __restrict__ x,
                          float* __restrict__ y, int rows, int k) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    const int nb = k / 256;
    const auto* row_blocks = w + static_cast<std::size_t>(row) * nb;
    const int off = (lane & 7) * 4;
    float acc[M]{};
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
    write_matvec(acc, y, rows, row, lane);
}

}  // namespace
