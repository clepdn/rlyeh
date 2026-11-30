// A tile reuses each K/V row across the three Q heads of its GQA group.
// Independently reduced splits keep full-context decode parallel. The maximum
// and denominator travel with every partial value sum for a stable merge.
constexpr int kGroup = kHeads / kKvHeads;
constexpr int kTileKeys = 64;
constexpr int kSplitStride = kDim + 2;
constexpr int kTargetSplitBlocks = 1024;
constexpr int kMaxSplits = kTargetSplitBlocks / kKvHeads;
// Sliding spans are at most 1024 keys, i.e. at most 16 one-tile splits.
constexpr int kMaxSlidingSplits = kExtent / kTileKeys;

struct SplitShape {
    int splits;
    int keys_per_split;
};

// Split partition of the keys visible to `tokens` queries starting at
// `position`. Shared by the host (prefill) and device (decode) paths.
__host__ __device__ constexpr SplitShape split_shape(int position, int tokens, bool full) {
    const int span = full ? position + tokens : (position + tokens < kExtent ? position + tokens : kExtent);
    const int split_budget = kMaxSplits / tokens > 1 ? kMaxSplits / tokens : 1;
    const int tile_span = kTileKeys * split_budget;
    const int keys_per_split = (1 + (span - 1) / tile_span) * kTileKeys;
    return {1 + (span - 1) / keys_per_split, keys_per_split};
}

__device__ float warp_max(float x) {
    for (int step = 16; step > 0; step /= 2) x = fmaxf(x, __shfl_down_sync(0xffffffffU, x, step));
    return x;
}

__device__ __forceinline__ void attention_split(const float* q, const float* bias, const __half* keys,
                                                const __half* values, const std::uint8_t* keys4,
                                                const std::uint8_t* values4, float* partials, int start,
                                                int slots, int splits, int keys_per_split, bool full,
                                                int s, int t, int kv_head) {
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
            float2 a, b;
            if (keys4) {
                const std::uint8_t* row = keys4 + kv4_row(static_cast<int>(slot), kv_head);
                a = kv4_pair(row, lane);
                b = kv4_pair(row, 32 + lane);
            } else {
                const auto offset = slot * kKv + kv_offset;
                a = load_kv_pair(keys, offset + 2 * lane);
                b = load_kv_pair(keys, offset + 64 + 2 * lane);
            }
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
            const float v = values4
                                ? kv4_element(values4 + kv4_row(static_cast<int>(slot), kv_head), thread)
                                : load_kv_element(values, slot * kKv + kv_offset + thread);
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

__global__ void attention_splits(const float* q, const float* bias, const __half* keys,
                                 const __half* values, const std::uint8_t* keys4,
                                 const std::uint8_t* values4, float* partials, int start,
                                 int slots, int splits, int keys_per_split, bool full) {
    attention_split(q, bias, keys, values, keys4, values4, partials, start, slots, splits, keys_per_split,
                    full, blockIdx.x, blockIdx.y, blockIdx.z);
}

// Decode variant of attention_split with the same arithmetic per key and per
// output element (the same lane split, fmaf chains, warp_sum tree, tile
// order and running rescale); it only batches independent keys per warp so
// their loads and shuffle reductions overlap, and walks ring slots
// incrementally instead of with a modulo per key.
constexpr int kKeyBatch = 4;

// `slot` is the partials slot this split writes into; -1 means the split index,
// which is what every dense caller wants. The paged path passes its own slot
// because there the split index is a page number, not a position in the list.
__device__ __forceinline__ void attention_split_fast(const float* q, const float* bias, const __half* keys,
                                                     const __half* values, const std::uint8_t* keys4,
                                                     const std::uint8_t* values4, float* partials, int start,
                                                     int slots, int splits, int keys_per_split, bool full,
                                                     int s, int t, int kv_head, int slot = -1) {
    const int query = start + t;
    const int oldest = full ? 0 : max(0, query - kExtent + 1);
    const int first = oldest + s * keys_per_split;
    if (first > query) return;
    const int length = min(keys_per_split, query - first + 1);
    const int thread = threadIdx.x;
    const int lane = thread % 32;
    const int warp = thread / 32;
    constexpr int warps = kThreads / 32;
    const auto head_row = (static_cast<std::size_t>(t) * kHeads + kv_head * kGroup);
    const auto kv_offset = kv_head * kDim;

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
    int tile_slot = first % slots;
    for (int tile = 0; tile < length; tile += kTileKeys) {
        const int count = min(kTileKeys, length - tile);
        for (int base = warp; base < count; base += warps * kKeyBatch) {
            float2 a[kKeyBatch], b[kKeyBatch];
            float relative[kKeyBatch][kGroup];
#pragma unroll
            for (int u = 0; u < kKeyBatch; ++u) {
                const int i = base + u * warps;
                a[u] = b[u] = make_float2(0.0F, 0.0F);
                if (i < count) {
                    int slot = tile_slot + i;
                    if (slot >= slots) slot -= slots;
                    if (keys4) {
                        const std::uint8_t* row = keys4 + kv4_row(slot, kv_head);
                        a[u] = kv4_pair(row, lane);
                        b[u] = kv4_pair(row, 32 + lane);
                    } else {
                        const auto offset = static_cast<std::size_t>(slot) * kKv + kv_offset;
                        a[u] = load_kv_pair(keys, offset + 2 * lane);
                        b[u] = load_kv_pair(keys, offset + 64 + 2 * lane);
                    }
                    const int distance = min(query - (first + tile + i), kExtent);
#pragma unroll
                    for (int h = 0; h < kGroup; ++h) relative[u][h] = bias[(head_row + h) * kTable + distance];
                }
            }
            float dot[kKeyBatch][kGroup];
#pragma unroll
            for (int u = 0; u < kKeyBatch; ++u) {
#pragma unroll
                for (int h = 0; h < kGroup; ++h) {
                    const float* p = query_components[h];
                    dot[u][h] = fmaf(p[0], a[u].x, fmaf(p[1], a[u].y, fmaf(p[2], b[u].x, p[3] * b[u].y)));
                }
            }
#pragma unroll
            for (int step = 16; step > 0; step /= 2) {
#pragma unroll
                for (int u = 0; u < kKeyBatch; ++u) {
#pragma unroll
                    for (int h = 0; h < kGroup; ++h) dot[u][h] += __shfl_down_sync(0xffffffffU, dot[u][h], step);
                }
            }
            if (lane == 0) {
#pragma unroll
                for (int u = 0; u < kKeyBatch; ++u) {
                    const int i = base + u * warps;
                    if (i < count) {
#pragma unroll
                        for (int h = 0; h < kGroup; ++h) logits[h][i] = fmaf(dot[u][h], 0.08838834764831845F, relative[u][h]);
                    }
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
        const __half* column = values ? values + kv_offset + thread : nullptr;
        if (count == kTileKeys) {
            float v[kTileKeys];
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
                int slot = tile_slot + i;
                if (slot >= slots) slot -= slots;
                v[i] = values4 ? kv4_element(values4 + kv4_row(slot, kv_head), thread)
                               : load_kv_element(column, static_cast<std::size_t>(slot) * kKv);
            }
#pragma unroll
            for (int i = 0; i < kTileKeys; ++i) {
#pragma unroll
                for (int h = 0; h < kGroup; ++h) tile_value[h] = fmaf(v[i], logits[h][i], tile_value[h]);
            }
        } else {
            for (int i = 0; i < count; ++i) {
                int slot = tile_slot + i;
                if (slot >= slots) slot -= slots;
                const float v = values4 ? kv4_element(values4 + kv4_row(slot, kv_head), thread)
                                        : load_kv_element(column, static_cast<std::size_t>(slot) * kKv);
#pragma unroll
                for (int h = 0; h < kGroup; ++h) tile_value[h] = fmaf(v, logits[h][i], tile_value[h]);
            }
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
        tile_slot += kTileKeys;
        if (tile_slot >= slots) tile_slot -= slots;
        __syncthreads();
    }
    const int out = slot >= 0 ? slot : s;
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        auto* row = partials + ((head_row + h) * splits + out) * kSplitStride;
        row[thread] = acc[h];
        if (thread == 0) {
            row[kDim] = running_max[h];
            row[kDim + 1] = running_sum[h];
        }
    }
}

// Decode grid: (kMaxSplits or kMaxSlidingSplits, 1, kKvHeads); blocks past
// the position's split count exit.
__global__ void decode_attention_splits(const float* q, const float* bias, const __half* keys,
                                        const __half* values, const std::uint8_t* keys4,
                                        const std::uint8_t* values4, float* partials, const int* position,
                                        int slots, bool full) {
    const int start = *position;
    const auto shape = split_shape(start, 1, full);
    if (static_cast<int>(blockIdx.x) >= shape.splits) return;
    attention_split_fast(q, bias, keys, values, keys4, values4, partials, start, slots, shape.splits,
                    shape.keys_per_split, full, blockIdx.x, 0, blockIdx.z);
}

__device__ __forceinline__ void attention_merge_head(const float* partials, const float* gate, float* mix,
                                                     float* gated, int start, int splits, int keys_per_split,
                                                     bool full, bool unrotate, int head, int t) {
    const int query = start + t;
    const int length = full ? query + 1 : min(query + 1, kExtent);
    const int count = 1 + (length - 1) / keys_per_split;
    const auto head_row = static_cast<std::size_t>(t) * kHeads + head;
    const float* partial = partials + head_row * splits * kSplitStride;
    // At most 128 splits. A single thread computes each split's rescale; the
    // virtual sink of logit 0 is counted once, never during the partial pass.
    const int d = threadIdx.x;
    __shared__ float rescale[128];
    __shared__ float warp_maximum[4];
    __shared__ float wht[kDim];  // the compressed value mix rotates back through here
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
    // A compressed cache sums rotated values, so the mix rotates back here;
    // the transform is its own inverse.
    const float result = unrotate ? kv4_wht(value / denom, wht) : value / denom;
    mix[i] = result;
    gated[i] = result / (1.0F + expf(-gate[i]));
}

__global__ void attention_merge(const float* partials, const float* gate, float* mix,
                                float* gated, int start, int splits, int keys_per_split, bool full,
                                bool unrotate) {
    attention_merge_head(partials, gate, mix, gated, start, splits, keys_per_split, full, unrotate,
                         blockIdx.x, blockIdx.y);
}

__global__ void decode_attention_merge(const float* partials, const float* gate, float* mix,
                                       float* gated, const int* position, bool full, bool unrotate) {
    const int start = *position;
    const auto shape = split_shape(start, 1, full);
    attention_merge_head(partials, gate, mix, gated, start, shape.splits, shape.keys_per_split, full, unrotate,
                         blockIdx.x, 0);
}

// Decode row variants: blockIdx.y selects a row, and each row reads its own
// sequence's position from `positions` (indexed by sequence, stride
// kAttentionVisits) and its own KV ring. Every row runs the same
// attention_split_fast / attention_merge_head body as the single-row decode
// kernels, so the arithmetic per row is unchanged.
__global__ void decode_attention_splits_rows(const float* q, const float* bias, const __half* keys,
                                             const __half* values, const std::uint8_t* keys4,
                                             const std::uint8_t* values4, float* partials, const int* positions,
                                             DecodeRows rows, std::size_t cache_stride,
                                             std::size_t kv4_stride, int slots, bool full) {
    const auto row = static_cast<std::size_t>(blockIdx.y);
    const auto sequence = static_cast<std::size_t>(rows.ids[blockIdx.y]);
    const int start = positions[sequence * kAttentionVisits];
    const auto shape = split_shape(start, 1, full);
    if (static_cast<int>(blockIdx.x) >= shape.splits) return;
    const auto ring = sequence * cache_stride;
    const auto ring4 = sequence * kv4_stride;
    // A compressed visit keeps no FP16 ring, so both bases are null there.
    const auto* row_keys4 = keys4 ? keys4 + ring4 : nullptr;
    const auto* row_values4 = values4 ? values4 + ring4 : nullptr;
    attention_split_fast(q + row * kQ, bias + row * kHeads * kTable, keys ? keys + ring : nullptr,
                         values ? values + ring : nullptr, row_keys4, row_values4,
                         partials + row * (kHeads * kMaxSplits * kSplitStride),
                         start, slots, shape.splits, shape.keys_per_split, full, blockIdx.x, 0, blockIdx.z);
}

__global__ void decode_attention_merge_rows(const float* partials, const float* gate, float* mix, float* gated,
                                            const int* positions, DecodeRows rows, bool full, bool unrotate) {
    const auto row = static_cast<std::size_t>(blockIdx.y);
    const auto sequence = static_cast<std::size_t>(rows.ids[blockIdx.y]);
    const int start = positions[sequence * kAttentionVisits];
    const auto shape = split_shape(start, 1, full);
    attention_merge_head(partials + row * (kHeads * kMaxSplits * kSplitStride), gate + row * kQ, mix + row * kQ,
                         gated + row * kQ, start, shape.splits, shape.keys_per_split, full, unrotate,
                         blockIdx.x, 0);
}
