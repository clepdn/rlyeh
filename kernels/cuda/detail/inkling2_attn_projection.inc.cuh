// Wider prefill uses a tiled GEMM; weights remain in their native Q8_0
// format and are dequantized into FP32 shared memory for each K tile. No
// extra rounding of the FP32 activations, or persistent widened weights.
__global__ void prefill_q8(const GgmlBlockQ8_0* weights, int rows, int columns,
                           const float* input, int tokens, float* out) {
    constexpr int m = 32; // tokens per block
    constexpr int n = 64; // output channels per block
    constexpr int k = 32; // a whole Q8_0 block along the reduction axis
    constexpr int threads = 128;
    __shared__ float a[k][n], b[k][m];
    const int thread = threadIdx.x;
    const int row = blockIdx.x * n;
    const int token = blockIdx.y * m;
    const int col_lane = thread % 16;
    const int tok_lane = thread / 16;
    const int blocks = columns / k;
    float accum[4][4]{};
    for (int block = 0; block < blocks; ++block) {
        for (int i = thread; i < n * k; i += threads) {
            const int r = i / k;
            const int d = i % k;
            const auto& wb = weights[static_cast<std::size_t>(row + r) * blocks + block];
            const float scale = __half2float(__ushort_as_half(wb.d));
            a[d][r] = scale * static_cast<float>(wb.qs[d]);
        }
        for (int i = thread; i < m * k; i += threads) {
            const int t = i / k;
            const int d = i % k;
            b[d][t] = token + t < tokens ? input[static_cast<std::size_t>(token + t) * columns + block * k + d]
                                         : 0.0F;
        }
        __syncthreads();
        for (int d = 0; d < k; ++d) {
            float x[4], w[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[i] = b[d][tok_lane + 8 * i];
                w[i] = a[d][col_lane + 16 * i];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) accum[i][j] = fmaf(x[i], w[j], accum[i][j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = token + tok_lane + 8 * i;
        if (t >= tokens) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[static_cast<std::size_t>(t) * rows + row + col_lane + 16 * j] = accum[i][j];
        }
    }
}
