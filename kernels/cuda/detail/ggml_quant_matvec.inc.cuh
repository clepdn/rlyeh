// Q8_0 / Q5_K decode matvec kernels (SM75). One warp per output row; lanes
// move over the row's columns four values at a time; activations are re-read
// for every activation row with fully coalesced loads and every weight byte is
// decoded from L1. Weight bytes carry evict-first hints: one expert matvec
// streams each weight once, while the same activation vector serves every
// output row of the launch, so only the weights should be marked transient.
//
// Accumulation: each lane multiplies its four-value chunk by the activations
// of every m row with fmaf, and a fixed warp shuffle tree folds the 32 lane
// partials per activation row. The order is launch-stable and independent of
// the batch size, so one row's result does not depend on m.
//
// Q8_0 quants sit at an odd byte offset (block_q8_0 keeps the binary16 scale
// first), so its four qs bytes read as scalar byte loads. Q5_K's qs/qh are
// 4-byte aligned inside their 176-byte blocks, so one lane reads both as a
// single 32-bit word.

// Included from ggml_quant_device.cu; sees the common fragment's helpers and
// the format headers through it.

namespace {
// warp_sum() and the device-side scale unpacking are in
// detail/ggml_quant_common.inc.cuh.

// Columns covered by one lane visit: 32 lanes * 4 values.
constexpr int kGgmlMatvecVisit = 128;

template <int M>
__global__ void k_q8_0_matvec(const GgmlBlockQ8_0* __restrict__ w, const float* __restrict__ x,
                              float* __restrict__ y, int rows, int nb, int k) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const GgmlBlockQ8_0* __restrict__ row_blocks =
        w + static_cast<std::int64_t>(row) * nb;

    float acc[M];
#pragma unroll
    for (int r = 0; r < M; ++r) acc[r] = 0.0F;

    for (int c = 0; c < k; c += kGgmlMatvecVisit) {
        // The 32-value block and this lane's offset inside it.
        const int col0 = c + lane * 4;
        const int b = col0 >> 5;
        const GgmlBlockQ8_0* __restrict__ blk = row_blocks + b;
        const float d = __half2float(__ldcs(reinterpret_cast<const __half*>(&blk->d)));
        const int off = col0 & 31;
        // Quants live at (blk + 1 + off): byte loads, the layout is odd-offset.
        float wv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = static_cast<int>(__ldcs(
                reinterpret_cast<const unsigned char*>(blk) + 1 + off + i));
            wv[i] = static_cast<float>(q) * d;
        }
#pragma unroll
        for (int r = 0; r < M; ++r) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(x) + (r * k + col0) / 4);
            acc[r] = fmaf(wv[0], xv.x, acc[r]);
            acc[r] = fmaf(wv[1], xv.y, acc[r]);
            acc[r] = fmaf(wv[2], xv.z, acc[r]);
            acc[r] = fmaf(wv[3], xv.w, acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < M; ++r) {
        const float v = warp_sum(acc[r]);
        if (lane == 0) y[r * rows + row] = v;
    }
}

template <int M>
__global__ void k_q5_k_matvec(const GgmlBlockQ5_K* __restrict__ w, const float* __restrict__ x,
                              float* __restrict__ y, int rows, int nb, int k) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const GgmlBlockQ5_K* __restrict__ row_blocks =
        w + static_cast<std::int64_t>(row) * nb;

    float acc[M];
#pragma unroll
    for (int r = 0; r < M; ++r) acc[r] = 0.0F;

    for (int c = 0; c < k; c += kGgmlMatvecVisit) {
        const int col0 = c + lane * 4;
        const int b = col0 >> 8;          // 256-value super-block
        const int sub = (col0 >> 5) & 7;  // its 32-value sub-block
        const GgmlBlockQ5_K* __restrict__ blk = row_blocks + b;
        const float d = __half2float(__ldcs(reinterpret_cast<const __half*>(&blk->d)));
        const float dmin = __half2float(__ldcs(reinterpret_cast<const __half*>(&blk->dmin)));
        std::uint8_t sc = 0;
        std::uint8_t mn = 0;
        ggml_get_scale_min_k4_device(sub, blk->scales, &sc, &mn);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = dmin * static_cast<float>(mn);
        // One 32-bit word: this sub-block's four nibble-pair bytes at offset
        // 48 + (sub/2)*32, and the four qh bytes at 16.
        const std::uint32_t word =
            __ldcs(reinterpret_cast<const std::uint32_t*>(reinterpret_cast<const unsigned char*>(blk) +
                                                          48 + (sub / 2) * 32 + (lane % 8) * 4));
        const std::uint32_t hword =
            __ldcs(reinterpret_cast<const std::uint32_t*>(reinterpret_cast<const unsigned char*>(blk) +
                                                          16 + (lane % 8) * 4));
        const std::uint32_t qword = (sub & 1) == 0 ? (word & 0x0F0F0F0FU)
                                                   : (word >> 4) & 0x0F0F0F0FU;
        float val[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t q = (qword >> (8 * j)) & 0xFU;
            const int bit = static_cast<int>((hword >> (8 * j)) & (1U << sub));
            const int qv = static_cast<int>(q) + (bit != 0 ? 16 : 0);
            // d1 * qv - m1 fused: the matvec is tolerance-checked, and one
            // rounding instead of two halves the error.
            val[j] = fmaf(d1, static_cast<float>(qv), -m1);
        }
#pragma unroll
        for (int r = 0; r < M; ++r) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(x) + (r * k + col0) / 4);
            acc[r] = fmaf(val[0], xv.x, acc[r]);
            acc[r] = fmaf(val[1], xv.y, acc[r]);
            acc[r] = fmaf(val[2], xv.z, acc[r]);
            acc[r] = fmaf(val[3], xv.w, acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < M; ++r) {
        const float v = warp_sum(acc[r]);
        if (lane == 0) y[r * rows + row] = v;
    }
}

}  // namespace
