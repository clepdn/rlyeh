// Included only by inkling2_runtime_device.cu.
constexpr int kHidden = kAttentionEmbedding;
constexpr int kReduction = 256;
constexpr int kMaxStreams = 5; // embedding, three saved blocks and current
constexpr int kRank = 64;
// Logits buffers are sized before the weights are read, so they are planned for
// the Mini's unpadded vocabulary; a forward writes w.vocab of the rows.
constexpr int kLogitsVocabulary = 200058;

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

__device__ float warp_max(float x) {
    for (int offset = 16; offset > 0; offset /= 2) x = fmaxf(x, __shfl_down_sync(0xffffffffU, x, offset));
    return x;
}

__device__ float block_max(float x) {
    __shared__ float partial[kReduction / 32];
    const int tid = threadIdx.x;
    x = warp_max(x);
    if (tid % 32 == 0) partial[tid / 32] = x;
    __syncthreads();
    return warp_max(tid < kReduction / 32 ? partial[tid] : -INFINITY);
}

// LoopCD guidance weight per row (docs/models/inkling2-loopcd.md): the paper's
// Eq. (4), w = w_max (1 - (p1 - p2)) over p = softmax(z3) of that row, or the
// fixed constant. One block per row, three phases separated by explicit
// barriers, and every value that crosses one lives in this kernel's own shared
// arrays: a __shared__ array inside an inlined __device__ helper is not a safe
// place to keep a value across another helper's barrier (mixing block_max,
// block_sum and two kernel-scope arrays silently read the *same* top-1 twice,
// which pins the weight at w_max). `adaptive` 0 stores `strength`.
__global__ void loopcd_weight_rows(const float* logits, float* weight, int vocab, int adaptive,
                                   float strength) {
    constexpr int warps = kReduction / 32;
    __shared__ float per_warp[warps];      // the block maximum, then the block sum
    __shared__ float thread_first[kReduction];   // each thread's largest logit ...
    __shared__ float thread_second[kReduction];  // ... and its second largest
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    if (adaptive == 0) {
        if (threadIdx.x == 0) weight[blockIdx.x] = strength;
        return;
    }
    const float* z = logits + static_cast<std::size_t>(blockIdx.x) * vocab;
    float local_max = -INFINITY;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) local_max = fmaxf(local_max, z[i]);
    for (int offset = 16; offset > 0; offset /= 2) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffU, local_max, offset));
    }
    if (lane == 0) per_warp[warp] = local_max;
    __syncthreads();
    float mx = per_warp[0];
    for (int w = 1; w < warps; ++w) mx = fmaxf(mx, per_warp[w]);
    __syncthreads();  // per_warp is about to hold the sums instead
    float top1 = -INFINITY;
    float top2 = -INFINITY;
    float total = 0.0F;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float value = z[i];
        if (value > top1) {
            top2 = top1;
            top1 = value;
        } else if (value > top2) {
            top2 = value;
        }
        total += expf(value - mx);
    }
    float sum = total;
    for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_down_sync(0xffffffffU, sum, offset);
    thread_first[threadIdx.x] = top1;
    thread_second[threadIdx.x] = top2;
    if (lane == 0) per_warp[warp] = sum;
    __syncthreads();
    if (threadIdx.x != 0) return;
    float all = 0.0F;
    for (int w = 0; w < warps; ++w) all += per_warp[w];
    // Merge the per-thread candidates in thread 0. The top two of a *warp* are
    // not the top two of its lane 0, so the scan is over every thread.
    float best1 = -INFINITY;
    float best2 = -INFINITY;
    for (int t = 0; t < kReduction; ++t) {
        const float a = thread_first[t];
        const float b = thread_second[t];
        if (a > best1) {
            best2 = best1 > b ? best1 : b;
            best1 = a;
        } else if (a > best2) {
            best2 = a;
        }
        if (b > best2) best2 = b;
    }
    const float p1 = 1.0F / all;
    const float p2 = expf(best2 - mx) / all;
    const float w = strength * (1.0F - (p1 - p2));
    weight[blockIdx.x] = w < 0.0F ? 0.0F : (w > strength ? strength : w);
}

// z' = z3 + w (z3 - z1) per vocabulary entry, w taken per row. With w == 0 the
// fma returns the final logits bit for bit, which is the flag's identity gate.
__global__ void loopcd_combine_rows(float* logits, const float* reference, const float* weight, int vocab,
                                    int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float w = weight[i / vocab];
    logits[i] = fmaf(w, logits[i] - reference[i], logits[i]);
}
