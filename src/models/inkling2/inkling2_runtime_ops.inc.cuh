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

__global__ void normalize_streams(MixInputs src, float* rms, int tokens, float eps) {
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    const float* x = src.ptr[s] + t * kHidden;
    float* out = rms + (s * tokens + t) * kHidden;
    const float scale = rms_scale(x, eps);
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) out[i] = x[i] * scale;
}

__global__ void mix_scores(const float* rms, const float* queries, float* scores, int tokens) {
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    const int q = blockIdx.z;
    const float* x = rms + (s * tokens + t) * kHidden;
    const float* w = queries + q * kHidden;
    float dot = 0.0F;
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) dot = fmaf(x[i], w[i], dot);
    const float sum = block_sum(dot);
    // 48 = sqrt(2304). The softmax is across streams, not channels.
    if (threadIdx.x == 0) scores[(q * tokens + t) * kMaxStreams + s] = sum / 48.0F;
}

__global__ void mix_values(const float* rms, const float* scores, float* result,
                           int tokens, int streams, int stride) {
    const int t = blockIdx.x;
    const int q = blockIdx.y;
    __shared__ float prob[kMaxStreams];
    if (threadIdx.x == 0) {
        const float* logits = scores + (q * tokens + t) * kMaxStreams;
        float mx = logits[0];
        for (int s = 1; s < streams; ++s) mx = fmaxf(mx, logits[s]);
        float denom = 0.0F;
        for (int s = 0; s < streams; ++s) {
            prob[s] = expf(logits[s] - mx);
            denom += prob[s];
        }
        for (int s = 0; s < streams; ++s) prob[s] /= denom;
    }
    __syncthreads();
    float* out = result + q * stride + t * kHidden;
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
        float value = 0.0F;
        for (int s = 0; s < streams; ++s) value = fmaf(prob[s], rms[(s * tokens + t) * kHidden + i], value);
        out[i] = value;
    }
}

__global__ void controller_down(const float* x, const float* m, const float* w,
                                float* h, float eps) {
    const int t = blockIdx.x;
    const int r = blockIdx.y;
    x += t * kHidden;
    m += t * kHidden;
    w += r * 2 * kHidden;
    float xx = 0.0F, mm = 0.0F, wx = 0.0F, wm = 0.0F;
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
        xx = fmaf(x[i], x[i], xx);
        mm = fmaf(m[i], m[i], mm);
        wx = fmaf(w[i], x[i], wx);
        wm = fmaf(w[kHidden + i], m[i], wm);
    }
    // block_sum reuses shared storage; ensure each reduction has completed
    // its shared reads before the next invocation can replace that storage.
    xx = block_sum(xx);
    __syncthreads();
    mm = block_sum(mm);
    __syncthreads();
    wx = block_sum(wx);
    __syncthreads();
    wm = block_sum(wm);
    if (threadIdx.x == 0) h[t * kRank + r] = wx * rsqrtf(xx / kHidden + eps) + wm * rsqrtf(mm / kHidden + eps);
}

__global__ void controller_apply(const float* x, const float* m, const float* h,
                                 const float* gain, const float* forget, float* out) {
    constexpr int lanes = 32;
    const int lane = threadIdx.x % lanes;
    const int channel = blockIdx.x * (kReduction / lanes) + threadIdx.x / lanes;
    const int t = blockIdx.y;
    h += t * kRank;
    gain += channel * kRank;
    forget += channel * kRank;
    float g = h[lane] * gain[lane];
    float f = h[lane] * forget[lane];
    g = warp_sum(fmaf(h[lane + lanes], gain[lane + lanes], g));
    f = warp_sum(fmaf(h[lane + lanes], forget[lane + lanes], f));
    if (lane == 0) {
        const int i = t * kHidden + channel;
        out[i] = (1.0F - tanhf(f)) * x[i] + tanhf(g) * m[i];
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
