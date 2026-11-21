// A tile reuses each K/V row across the three Q heads of its GQA group.
// Independently reduced splits keep full-context decode parallel. The maximum
// and denominator travel with every partial value sum for a stable merge.
constexpr int kGroup = kHeads / kKvHeads;
constexpr int kTileKeys = 64;
constexpr int kSplitStride = kDim + 2;
constexpr int kTargetSplitBlocks = 1024;

__device__ float warp_max(float x) {
    for (int step = 16; step > 0; step /= 2) x = fmaxf(x, __shfl_down_sync(0xffffffffU, x, step));
    return x;
}

__global__ void attention_splits(const float* q, const float* bias, const __half* keys,
                                 const __half* values, float* partials, int start,
                                 int slots, int splits, int keys_per_split, bool full) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const int kv_head = blockIdx.z;
    const int query = start + t;
    const int oldest = full ? 0 : max(0, query - kExtent + 1);
    const int first = oldest + s * keys_per_split;
    if (first > query) return;
    const int length = min(keys_per_split, query - first + 1);
    const int thread = threadIdx.x;
    const int lane = thread % 32;
    const int warp = thread / 32;
    const auto head_row = (static_cast<std::size_t>(t) * kHeads + kv_head * kGroup);
    const auto kv_offset = kv_head * kDim;

    // Per-warp dot product, each lane takes four head coordinates.
    float query_components[kGroup][4];
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        const float* row = q + (head_row + h) * kDim;
#pragma unroll
        for (int i = 0; i < 4; ++i) query_components[h][i] = row[2 * lane + (i / 2) * 64 + i % 2];
    }

    __shared__ float logits[kGroup][kTileKeys];
    __shared__ float tile_max[kGroup], tile_sum[kGroup];
    float acc[kGroup]{};
    float running_max[kGroup] = {-INFINITY, -INFINITY, -INFINITY};
    float running_sum[kGroup]{};
    for (int tile = 0; tile < length; tile += kTileKeys) {
        const int count = min(kTileKeys, length - tile);
        for (int i = warp; i < count; i += blockDim.x / 32) {
            const int key_pos = first + tile + i;
            const auto slot = static_cast<std::size_t>(key_pos % slots);
            const auto* k = reinterpret_cast<const __half2*>(keys + slot * kKv + kv_offset);
            const float2 a = __half22float2(k[lane]);
            const float2 b = __half22float2(k[32 + lane]);
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                const float* p = query_components[h];
                float dot = fmaf(p[0], a.x, fmaf(p[1], a.y, fmaf(p[2], b.x, p[3] * b.y)));
                dot = warp_sum(dot);
                if (lane == 0) {
                    const float relative = bias[(head_row + h) * kTable + min(query - key_pos, kExtent)];
                    logits[h][i] = fmaf(dot, 0.08838834764831845F, relative);
                }
            }
        }
        __syncthreads();
        if (warp < kGroup) {
            const float a = lane < count ? logits[warp][lane] : -INFINITY;
            const float b = lane + 32 < count ? logits[warp][lane + 32] : -INFINITY;
            const float maximum = __shfl_sync(0xffffffffU, warp_max(fmaxf(a, b)), 0);
            const float pa = expf(a - maximum);
            const float pb = expf(b - maximum);
            const float sum = warp_sum(pa + pb);
            logits[warp][lane] = pa;
            logits[warp][lane + 32] = pb;
            if (lane == 0) {
                tile_max[warp] = maximum;
                tile_sum[warp] = sum;
            }
        }
        __syncthreads();
        float tile_value[kGroup]{};
        for (int i = 0; i < count; ++i) {
            const auto slot = static_cast<std::size_t>((first + tile + i) % slots);
            const float v = __half2float(values[slot * kKv + kv_offset + thread]);
#pragma unroll
            for (int h = 0; h < kGroup; ++h) tile_value[h] = fmaf(v, logits[h][i], tile_value[h]);
        }
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            const float next = fmaxf(running_max[h], tile_max[h]);
            const float old = expf(running_max[h] - next);
            const float add = expf(tile_max[h] - next);
            acc[h] = fmaf(add, tile_value[h], old * acc[h]);
            running_sum[h] = fmaf(add, tile_sum[h], old * running_sum[h]);
            running_max[h] = next;
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        auto* row = partials + ((head_row + h) * splits + s) * kSplitStride;
        row[thread] = acc[h];
        if (thread == 0) {
            row[kDim] = running_max[h];
            row[kDim + 1] = running_sum[h];
        }
    }
}

__global__ void attention_merge(const float* partials, const float* gate, float* mix,
                                float* gated, int start, int splits, int keys_per_split, bool full) {
    const int t = blockIdx.y;
    const int query = start + t;
    const int length = full ? query + 1 : min(query + 1, kExtent);
    const int count = 1 + (length - 1) / keys_per_split;
    const auto head_row = static_cast<std::size_t>(t) * kHeads + blockIdx.x;
    const float* partial = partials + head_row * splits * kSplitStride;
    // At most 128 splits. A single thread computes each split's rescale; the
    // virtual sink of logit 0 is counted once, never during the partial pass.
    const int d = threadIdx.x;
    __shared__ float rescale[128];
    __shared__ float warp_maximum[4];
    const float best = d < count ? fmaxf(0.0F, partial[d * kSplitStride + kDim]) : 0.0F;
    const float m = warp_max(best);
    if (d % 32 == 0) warp_maximum[d / 32] = m;
    __syncthreads();
    const float mx = fmaxf(fmaxf(warp_maximum[0], warp_maximum[1]),
                           fmaxf(warp_maximum[2], warp_maximum[3]));
    float sum = 0.0F;
    if (d < count) {
        const auto* split = partial + d * kSplitStride;
        rescale[d] = expf(split[kDim] - mx);
        sum = split[kDim + 1] * rescale[d];
    }
    const float denom = block_sum_128(sum) + expf(-mx);
    float value = 0;
    for (int s = 0; s < count; ++s) value = fmaf(partial[s * kSplitStride + d], rescale[s], value);
    const auto i = head_row * kDim + d;
    mix[i] = value / denom;
    gated[i] = mix[i] / (1.0F + expf(-gate[i]));
}
