constexpr int kDecodeRowsPerBlock = kThreads / 32;

struct Q8Job {
    const void* weights;
    const float* input;
    float* output;
};

// Same lane partition and fmaf/warp_sum order as q8_row_partial<1> in
// ggml_quant_row.cuh: lane l accumulates blocks l/8, l/8+4, ... at offset
// (l%8)*4, in increasing block order, then the identical warp_sum tree.
template <int Columns>
__device__ __forceinline__ float decode_q8_dot(const GgmlBlockQ8_0* w, const float* x, int lane) {
    constexpr int blocks = Columns / 32;
    const int off = (lane & 7) * 4;
    float acc = 0;
#pragma unroll 6
    for (int b = lane / 8; b < blocks; b += 4) {
        const auto& block = w[b];
        const float d = __half2float(__ushort_as_half(__ldcs(&block.d)));
        // Native Q8_0 only guarantees two-byte alignment (34-byte blocks).
        const auto* q = reinterpret_cast<const std::uint16_t*>(block.qs + off);
        const unsigned lo = __ldcs(q);
        const unsigned hi = __ldcs(q + 1);
        const auto a = __ldg(reinterpret_cast<const float4*>(x + b * 32 + off));
        acc = fmaf(static_cast<float>(static_cast<std::int8_t>(lo)) * d, a.x, acc);
        acc = fmaf(static_cast<float>(static_cast<std::int8_t>(lo >> 8)) * d, a.y, acc);
        acc = fmaf(static_cast<float>(static_cast<std::int8_t>(hi)) * d, a.z, acc);
        acc = fmaf(static_cast<float>(static_cast<std::int8_t>(hi >> 8)) * d, a.w, acc);
    }
    return warp_sum(acc);
}

template <int Columns>
__device__ __forceinline__ float decode_q8_row(const void* weights, const float* x, int row, int lane) {
    const auto* w = static_cast<const GgmlBlockQ8_0*>(weights) + static_cast<std::size_t>(row) * (Columns / 32);
    return decode_q8_dot<Columns>(w, x, lane);
}

// CTA ranges are assigned to matrices, so no warp divergence between jobs.
// Q, relative and gate always use the Q norm; K/V may have distinct inputs.
constexpr int kDecodeQ8Rows = 2 * kQ + 2 * kKv + kHeads * kRel;

__global__ void decode_input_project(Q8Job q, Q8Job k, Q8Job v, Q8Job rel, Q8Job gate,
                                     Bf16Job sink, Bf16Job k_dyn, Bf16Job v_dyn) {
    int row = blockIdx.x * kDecodeRowsPerBlock + threadIdx.x / 32;
    if (row >= kDecodeQ8Rows) {
        row -= kDecodeQ8Rows;
        if (row < kHeads) bf16_project_row(sink, row, 0);
        else if (row < kHeads + kDyn) bf16_project_row(k_dyn, row - kHeads, 0);
        else bf16_project_row(v_dyn, row - kHeads - kDyn, 0);
        return;
    }
    Q8Job job;
    if (row < kQ) job = q;
    else if ((row -= kQ) < kKv) job = k;
    else if ((row -= kKv) < kKv) job = v;
    else if ((row -= kKv) < kHeads * kRel) job = rel;
    else {
        row -= kHeads * kRel;
        job = gate;
    }
    const int lane = threadIdx.x & 31;
    const float value = decode_q8_row<kEmb>(job.weights, job.input, row, lane);
    if (lane == 0) job.output[row] = value;
}

// Each projection row owns its convolution channel. Keep the original four
// fmaf operations and FP32 rounding, but avoid a scratch round-trip and launch.
__global__ void decode_output_project(const void* weights, const float* input, float* history,
                                      const float* taps, float* output, int* position) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kDecodeRowsPerBlock + threadIdx.x / 32;
    const float value = decode_q8_row<kQ>(weights, input, row, lane);
    if (lane != 0) return;
    float* state = history + 6 * kKv + 3 * row;
    float convolution = 0.0F;
#pragma unroll
    for (int i = 0; i < 3; ++i) convolution = fmaf(state[i], taps[4 * row + i], convolution);
    convolution = fmaf(value, taps[4 * row + 3], convolution);
    output[row] = (value + convolution) * 0.4472135954999579F;
    shift_history(state, value);
    // No other block in this kernel reads position. The following visit is
    // ordered after every channel finishes by the caller's stream.
    if (row == 0) ++*position;
}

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
