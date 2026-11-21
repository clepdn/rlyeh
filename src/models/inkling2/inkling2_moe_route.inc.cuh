// One warp per router row. Keep both the weights and the input FP32.
__global__ void router_logits(const float* gate, const float* x, float* logits) {
    const int lane = threadIdx.x % kWarp;
    const int expert = blockIdx.x * kWarps + threadIdx.x / kWarp;
    const int token = blockIdx.y;
    gate += expert * kMoeHidden;
    x += token * kMoeHidden;
    float d = 0.0F;
#pragma unroll 4
    for (int col = lane; col < kMoeHidden; col += kWarp) {
        d = fmaf(gate[col], x[col], d);
    }
    const float logit = warp_sum(d);
    if (lane == 0) logits[token * kMoeExperts + expert] = logit;
}

__device__ float sigmoid(float x) { return 1.0F / (1.0F + expf(-x)); }

__device__ bool better(float p, int id, float q, int other) {
    return p > q || (p == q && id < other);
}

// One warp per token, four candidates per lane. Eight fixed warp reductions
// pick the ranks in descending order, with ties broken by smaller expert ID.
__global__ void router_select(MoeRouterWeights router, MoeWorkspace w, MoeTrace trace) {
    constexpr int per_lane = kMoeExperts / kWarp;
    const int token = blockIdx.x;
    const int lane = threadIdx.x;
    float biased[per_lane];
#pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        const int e = i * kWarp + lane;
        const int idx = token * kMoeExperts + e;
        const float p = sigmoid(w.logits[idx]);
        const float score = p + router.selection_bias[e];
        biased[i] = isnan(score) ? -CUDART_INF_F : score;
        if (trace.probs) trace.probs[idx] = p;
        if (trace.biased_probs) trace.biased_probs[idx] = score;
    }
    unsigned used = 0;
    float weights[kMoeTop];
#pragma unroll
    for (int rank = 0; rank < kMoeTop; ++rank) {
        float p = -CUDART_INF_F;
        int id = kMoeExperts;
#pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            const int expert = i * kWarp + lane;
            if (!(used & (1U << i)) && better(biased[i], expert, p, id)) {
                p = biased[i];
                id = expert;
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            const float q = __shfl_xor_sync(0xffffffffU, p, offset);
            const int other = __shfl_xor_sync(0xffffffffU, id, offset);
            if (better(q, other, p, id)) {
                p = q;
                id = other;
            }
        }
        if ((id % kWarp) == lane) used |= 1U << (id / kWarp);
        if (lane == 0) {
            w.ids[token * kMoeTop + rank] = id;
            const float raw = sigmoid(w.logits[token * kMoeExperts + id]);
            weights[rank] = raw;
            if (trace.raw_weights) trace.raw_weights[token * kMoeTop + rank] = raw;
        }
    }
    if (lane == 0) {
        // The CPU oracle's GGML sum_rows accumulates in GGML's wide type and
        // narrows before adding epsilon. No biased score enters the weights.
        double sum = 0.0;
#pragma unroll
        for (int r = 0; r < kMoeTop; ++r) sum += weights[r];
        const float denominator = static_cast<float>(sum) + 1e-20F;
#pragma unroll
        for (int r = 0; r < kMoeTop; ++r) {
            const float normalized = weights[r] / denominator;
            const int idx = token * kMoeTop + r;
            w.weights[idx] = normalized * router.weights_scale;
            if (trace.norm_weights) trace.norm_weights[idx] = normalized;
        }
    }
}
