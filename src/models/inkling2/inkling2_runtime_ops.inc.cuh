// Included only by inkling2_runtime_device.cu.
constexpr int kHidden = kAttentionEmbedding;
constexpr int kReduction = 256;
constexpr int kMaxStreams = 5; // embedding, three saved blocks and current
constexpr int kRank = 64;

__device__ float warp_sum(float x) {
    for (int offset = 16; offset > 0; offset /= 2) x += __shfl_down_sync(0xffffffffU, x, offset);
    return x;
}

__device__ float block_sum(float x) {
    __shared__ float partial[kReduction / 32];
    const int tid = threadIdx.x;
    x = warp_sum(x);
    if (tid % 32 == 0) partial[tid / 32] = x;
    __syncthreads();
    return warp_sum(tid < kReduction / 32 ? partial[tid] : 0.0F);
}

__device__ float rms_scale(const float* x, float eps) {
    float ss = 0.0F;
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) ss = fmaf(x[i], x[i], ss);
    const float sum = block_sum(ss);
    __shared__ float scale;
    if (threadIdx.x == 0) scale = rsqrtf(sum / kHidden + eps);
    __syncthreads();
    return scale;
}

__global__ void embed_rows(const GgmlBlockQ8_0* w, const std::uint32_t* ids, float* x) {
    constexpr int blocks_per_row = kHidden / kGgmlQ8_0BlockValues;
    const auto* row = w + static_cast<std::size_t>(ids[blockIdx.x]) * blocks_per_row;
    float* dst = x + blockIdx.x * kHidden;
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
        const auto& b = row[i / kGgmlQ8_0BlockValues];
        dst[i] = __half2float(__ushort_as_half(b.d)) * b.qs[i % kGgmlQ8_0BlockValues];
    }
}

__global__ void rms_rows(const float* x, const float* weight, float* dest, float eps) {
    const float* row = x + blockIdx.x * kHidden;
    float* out = dest + blockIdx.x * kHidden;
    const float scale = rms_scale(row, eps);
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) out[i] = (row[i] * scale) * weight[i];
}

struct MixInputs {
    const float* ptr[kMaxStreams]{};
    int count{};
};

// Stream mix: per stream RMS-normalize, score against the query (softmax
// over streams, scale 1/sqrt(2304)) and blend; optional rms_rows epilogue.
// One block per (token, query row, problem). Grid (tokens, rows,
// problems); problem z uses queries[z] and writes result[z].
struct MixProblem {
    const float* queries{};
    float* result{};
};
struct MixProblems {
    MixProblem p[2];
};

__global__ void mix_fused(MixInputs src, MixProblems problems, int stride, float eps,
                          const float* norm_weight) {
    const int t = blockIdx.x;
    const int q = blockIdx.y;
    const auto& problem = problems.p[blockIdx.z];
    const float* w = problem.queries + q * kHidden;
    __shared__ float scales[kMaxStreams];
    __shared__ float scores[kMaxStreams];
    for (int s = 0; s < src.count; ++s) {
        const float* x = src.ptr[s] + t * kHidden;
        const float scale = rms_scale(x, eps);
        float dot = 0.0F;
        for (int i = threadIdx.x; i < kHidden; i += blockDim.x) dot = fmaf(__fmul_rn(x[i], scale), w[i], dot);
        const float sum = block_sum(dot);
        if (threadIdx.x == 0) {
            scales[s] = scale;
            scores[s] = sum / 48.0F;
        }
        __syncthreads();
    }
    __shared__ float prob[kMaxStreams];
    if (threadIdx.x == 0) {
        float mx = scores[0];
        for (int s = 1; s < src.count; ++s) mx = fmaxf(mx, scores[s]);
        float denom = 0.0F;
        for (int s = 0; s < src.count; ++s) {
            prob[s] = expf(scores[s] - mx);
            denom += prob[s];
        }
        for (int s = 0; s < src.count; ++s) prob[s] /= denom;
    }
    __syncthreads();
    float* out = problem.result + q * stride + t * kHidden;
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
        float value = 0.0F;
        for (int s = 0; s < src.count; ++s) {
            value = fmaf(prob[s], __fmul_rn(src.ptr[s][t * kHidden + i], scales[s]), value);
        }
        out[i] = value;
    }
    if (norm_weight) {
        // rms_rows(out, norm_weight, out): each thread rereads its own values.
        __syncthreads();
        const float scale = rms_scale(out, eps);
        for (int i = threadIdx.x; i < kHidden; i += blockDim.x) out[i] = (out[i] * scale) * norm_weight[i];
    }
}

// Up to three controllers at once (grid z): Q, K and V of a message visit.
struct ControlProblem {
    const float* x{};
    const float* msg{};
    const float* down{};
    const float* gain{};
    const float* forget{};
    float* out{};
};
struct ControlProblems {
    ControlProblem p[3];
};

__global__ void controller_down_multi(ControlProblems problems, float* h, int tokens, float eps) {
    const auto& c = problems.p[blockIdx.z];
    const int t = blockIdx.x;
    const int r = blockIdx.y;
    const float* x = c.x + t * kHidden;
    const float* m = c.msg + t * kHidden;
    const float* w = c.down + r * 2 * kHidden;
    float xx = 0.0F, mm = 0.0F, wx = 0.0F, wm = 0.0F;
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
        xx = fmaf(x[i], x[i], xx);
        mm = fmaf(m[i], m[i], mm);
        wx = fmaf(w[i], x[i], wx);
        wm = fmaf(w[kHidden + i], m[i], wm);
    }
    xx = block_sum(xx);
    __syncthreads();
    mm = block_sum(mm);
    __syncthreads();
    wx = block_sum(wx);
    __syncthreads();
    wm = block_sum(wm);
    if (threadIdx.x == 0) {
        h[(blockIdx.z * tokens + t) * kRank + r] =
            wx * rsqrtf(xx / kHidden + eps) + wm * rsqrtf(mm / kHidden + eps);
    }
}

__global__ void controller_apply_multi(ControlProblems problems, const float* h, int tokens) {
    const auto& c = problems.p[blockIdx.z];
    constexpr int lanes = 32;
    const int lane = threadIdx.x % lanes;
    const int channel = blockIdx.x * (kReduction / lanes) + threadIdx.x / lanes;
    const int t = blockIdx.y;
    h += (blockIdx.z * tokens + t) * kRank;
    const float* gain = c.gain + channel * kRank;
    const float* forget = c.forget + channel * kRank;
    float g = h[lane] * gain[lane];
    float f = h[lane] * forget[lane];
    g = warp_sum(fmaf(h[lane + lanes], gain[lane + lanes], g));
    f = warp_sum(fmaf(h[lane + lanes], forget[lane + lanes], f));
    if (lane == 0) {
        const int i = t * kHidden + channel;
        c.out[i] = (1.0F - tanhf(f)) * c.x[i] + tanhf(g) * c.msg[i];
    }
}

__global__ void add_residual(float* dst, const float* other, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += other[i];
}

__global__ void softcap_logits(float* logits, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) logits[i] = cap * tanhf(logits[i] / cap);
}
