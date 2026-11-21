// Full-attention prefill: eight queries share each native FP16 K/V tile.
// Each query retains the scalar path's lane partition, dot/reduction trees,
// per-key value fmaf chain and online softmax order. No activation rounding.
constexpr int kPrefillQueries = 8;

__global__ __launch_bounds__(kThreads * kPrefillQueries) void full_prefill_splits(const float* q, const float* bias, const __half* keys,
                                   const __half* values, float* partials, int start, int tokens,
                                   int splits, int keys_per_split) {
    const int thread = threadIdx.x;
    const int local_query = thread / kThreads;
    const int d = thread % kThreads;
    const int lane = d % 32;
    const int warp = d / 32;
    const int t = blockIdx.y * kPrefillQueries + local_query;
    const int query = start + t;
    const int first = blockIdx.x * keys_per_split;
    const int last_query = start + min(tokens, static_cast<int>(blockIdx.y + 1) * kPrefillQueries) - 1;
    if (first > last_query) return;
    const int length = min(keys_per_split, last_query - first + 1);
    const int kv_offset = blockIdx.z * kDim;
    const auto head_row = static_cast<std::size_t>(t) * kHeads + blockIdx.z * kGroup;

    float qc[kGroup][4]{};
    if (t < tokens) {
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
#pragma unroll
            for (int i = 0; i < 4; ++i) qc[h][i] = q[(head_row + h) * kDim + 2 * lane + (i / 2) * 64 + i % 2];
        }
    }
    __shared__ __half tile_k[kTileKeys][kDim];
    __shared__ __half tile_v[kTileKeys][kDim];
    __shared__ float logits[kPrefillQueries][kGroup][kTileKeys];
    __shared__ float tile_max[kPrefillQueries][kGroup], tile_sum[kPrefillQueries][kGroup];
    float acc[kGroup]{};
    float running_max[kGroup] = {-INFINITY, -INFINITY, -INFINITY};
    float running_sum[kGroup]{};
    for (int tile = 0; tile < length; tile += kTileKeys) {
        const int loaded = min(kTileKeys, length - tile);
        for (int i = thread; i < loaded * (kDim / 2); i += blockDim.x) {
            const int row = i / (kDim / 2);
            const int column = 2 * (i % (kDim / 2));
            const auto offset = static_cast<std::size_t>(first + tile + row) * kKv + kv_offset + column;
            *reinterpret_cast<__half2*>(&tile_k[row][column]) = load_kv_packed(keys, offset);
            *reinterpret_cast<__half2*>(&tile_v[row][column]) = load_kv_packed(values, offset);
        }
        __syncthreads();
        const int count = t < tokens ? max(0, min(loaded, query - first - tile + 1)) : 0;
        for (int i = warp; i < count; i += kThreads / 32) {
            const auto* k = reinterpret_cast<const __half2*>(tile_k[i]);
            const float2 a = __half22float2(k[lane]);
            const float2 b = __half22float2(k[32 + lane]);
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                const float* p = qc[h];
                float dot = fmaf(p[0], a.x, fmaf(p[1], a.y, fmaf(p[2], b.x, p[3] * b.y)));
                dot = warp_sum(dot);
                if (lane == 0) {
                    const float relative = bias[(head_row + h) * kTable + min(query - first - tile - i, kExtent)];
                    logits[local_query][h][i] = fmaf(dot, 0.08838834764831845F, relative);
                }
            }
        }
        __syncthreads();
        if (count > 0 && warp < kGroup) {
            const float a = lane < count ? logits[local_query][warp][lane] : -INFINITY;
            const float b = lane + 32 < count ? logits[local_query][warp][lane + 32] : -INFINITY;
            const float maximum = __shfl_sync(0xffffffffU, warp_max(fmaxf(a, b)), 0);
            const float pa = expf(a - maximum);
            const float pb = expf(b - maximum);
            const float sum = warp_sum(pa + pb);
            logits[local_query][warp][lane] = pa;
            logits[local_query][warp][lane + 32] = pb;
            if (lane == 0) {
                tile_max[local_query][warp] = maximum;
                tile_sum[local_query][warp] = sum;
            }
        }
        __syncthreads();
        if (count > 0) {
            float tile_value[kGroup]{};
            for (int i = 0; i < count; ++i) {
                const float v = __half2float(tile_v[i][d]);
#pragma unroll
                for (int h = 0; h < kGroup; ++h) tile_value[h] = fmaf(v, logits[local_query][h][i], tile_value[h]);
            }
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                const float next = fmaxf(running_max[h], tile_max[local_query][h]);
                const float old = expf(running_max[h] - next);
                const float add = expf(tile_max[local_query][h] - next);
                acc[h] = fmaf(add, tile_value[h], old * acc[h]);
                running_sum[h] = fmaf(add, tile_sum[local_query][h], old * running_sum[h]);
                running_max[h] = next;
            }
        }
        __syncthreads();
    }
    if (t >= tokens || first > query) return;
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        auto* row = partials + ((head_row + h) * splits + blockIdx.x) * kSplitStride;
        row[d] = acc[h];
        if (d == 0) {
            row[kDim] = running_max[h];
            row[kDim + 1] = running_sum[h];
        }
    }
}
