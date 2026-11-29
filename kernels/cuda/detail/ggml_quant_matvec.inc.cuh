// One warp per output row. Reuse decoded weights across the M activations.
namespace {

using ggml_quant_detail::q5_row_partial;
using ggml_quant_detail::q8_row_partial;
using ggml_quant_detail::warp_sum;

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
    q8_row_partial(row_blocks, x, k, lane, acc);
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
    float acc[M]{};
    q5_row_partial(row_blocks, x, k, lane, acc);
    write_matvec(acc, y, rows, row, lane);
}

}  // namespace
