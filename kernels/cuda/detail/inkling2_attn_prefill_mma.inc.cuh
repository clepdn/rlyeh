#if defined(STRATA_HAS_INKLING2_TENSOR_CORES)
// Prefill attention on tensor cores (SM75 mma.sync m16n8k8, FP32
// accumulate). Q and probabilities are FP32; each is split into an FP16 high
// part and an FP16 residual, and both products are accumulated, so operands
// carry ~22 significant bits (K/V are already FP16 in the cache). Softmax,
// relative bias, masking and the running rescale stay FP32. The partial
// format (unnormalized sum, running max, denominator) matches the split merge.
// Turing MMA truncates its internal FP32 additions, so each instruction pair
// starts from zero (eight products) and partial sums are added with rounded
// FP32 adds; chaining C across the whole head dimension or tile measurably
// biased the result.
constexpr int kMmaTokens = 32;            // tokens per CTA, 16 per warp row group
constexpr int kMmaWarps = 2 * kGroup;     // 2 token groups x 3 heads of one KV head
constexpr int kMmaThreads = 32 * kMmaWarps;
constexpr int kKStride = kDim + 8;        // halves; conflict-free B loads
constexpr int kVStride = kTileKeys + 8;
constexpr int kMinMmaTokens = 8;

// A validation build for a card without tensor cores (SM61) never launches
// this kernel - the host falls back to attention_splits - but the translation
// unit still has to compile for that architecture, so the instruction itself
// and the body below are compiled only for SM75 and newer.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
__device__ __forceinline__ void mma_16808(float (&c)[4], unsigned, unsigned, unsigned) { (void)c; }
#else
__device__ __forceinline__ void mma_16808(float (&c)[4], unsigned a0, unsigned a1, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}
#endif

__device__ __forceinline__ void split_pair(float x, float y, unsigned& hi, unsigned& lo) {
    const __half2 h = __floats2half2_rn(x, y);
    const float2 back = __half22float2(h);
    const __half2 l = __floats2half2_rn(x - back.x, y - back.y);
    hi = *reinterpret_cast<const unsigned*>(&h);
    lo = *reinterpret_cast<const unsigned*>(&l);
}

// Full visits: grid.x splits the keys [0, last query] by keys_per_split.
// Sliding visits: one split; a CTA scans [oldest key of its first query, its
// last query] and each row masks keys 1024 or more positions back.
__global__ __launch_bounds__(kMmaThreads, 1) void prefill_mma(
    const float* q, const float* bias, const __half* keys, const __half* values, const std::uint8_t* keys4,
    const std::uint8_t* values4, float* partials, int start, int tokens, int slots, int splits,
    int keys_per_split, bool full) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
    // No tensor cores on this architecture; the host never launches this
    // kernel there (see initialize's tensor_cores flag).
#else
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int group = lane / 4, quad = lane % 4;
    const int kv_head = blockIdx.z;
    const int head = kv_head * kGroup + warp % kGroup;
    const int t0 = blockIdx.y * kMmaTokens;
    const int wt0 = t0 + (warp / kGroup) * 16;  // first token of this warp
    const int first = full ? static_cast<int>(blockIdx.x) * keys_per_split : max(0, start + t0 - kExtent + 1);
    const int cta_last = start + min(tokens, t0 + kMmaTokens) - 1;
    if (first > cta_last) return;
    const int length = full ? min(keys_per_split, cta_last - first + 1) : cta_last - first + 1;
    const int warp_last = start + min(tokens, wt0 + 16) - 1;  // < start+wt0 when warp is empty

    __shared__ __align__(16) __half k_tile[kTileKeys * kKStride];
    __shared__ __align__(16) __half v_tile[kDim * kVStride];   // transposed: [dim][key]

    const int rows[2] = {wt0 + group, wt0 + group + 8};
    unsigned qhi[16][2], qlo[16][2];
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float x = 0.0F, y = 0.0F;
            if (rows[r] < tokens) {
                const float* row = q + (static_cast<std::size_t>(rows[r]) * kHeads + head) * kDim + ks * 8 + 2 * quad;
                x = row[0];
                y = row[1];
            }
            split_pair(x, y, qhi[ks][r], qlo[ks][r]);
        }
    }
    float o[16][4]{};
    float row_max[2] = {-INFINITY, -INFINITY};
    float row_sum[2]{};
    const float* bias_row[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) bias_row[r] = bias + (static_cast<std::size_t>(min(rows[r], tokens - 1)) * kHeads + head) * kTable;

    for (int tile = 0; tile < length; tile += kTileKeys) {
        const int count = min(kTileKeys, length - tile);
        const int base = first + tile;
        int base_slot = base % slots;
        for (int i = threadIdx.x; i < kTileKeys * kDim / 2; i += kMmaThreads) {
            const int key = i / (kDim / 2), d = 2 * (i % (kDim / 2));
            __half2 kk = __float2half2_rn(0.0F), vv = kk;
            if (key < count) {
                int slot = base_slot + key;
                if (slot >= slots) slot -= slots;
                if (keys4) {
                    // A compressed row decodes into the same binary16 tile the
                    // exact cache fills, so the MMA sees one binary16 rounding
                    // of the dequantized value (the scalar paths keep F32).
                    const float2 pair = kv4_pair(keys4 + kv4_row(slot, kv_head), d >> 1);
                    const std::uint8_t* v_row = values4 + kv4_row(slot, kv_head);
                    kk = __floats2half2_rn(pair.x, pair.y);
                    vv = __floats2half2_rn(kv4_element(v_row, d), kv4_element(v_row, d + 1));
                } else {
                    const auto offset = static_cast<std::size_t>(slot) * kKv + kv_head * kDim + d;
                    kk = load_kv_packed(keys, offset);
                    vv = load_kv_packed(values, offset);
                }
            }
            *reinterpret_cast<__half2*>(&k_tile[key * kKStride + d]) = kk;
            v_tile[d * kVStride + key] = __low2half(vv);
            v_tile[(d + 1) * kVStride + key] = __high2half(vv);
        }
        __syncthreads();
        if (base <= warp_last) {
            float s[8][4]{};
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const unsigned b = *reinterpret_cast<const unsigned*>(&k_tile[(nt * 8 + group) * kKStride + ks * 8 + 2 * quad]);
                    float part[4]{};
                    mma_16808(part, qhi[ks][0], qhi[ks][1], b);
                    mma_16808(part, qlo[ks][0], qlo[ks][1], b);
#pragma unroll
                    for (int j = 0; j < 4; ++j) s[nt][j] += part[j];
                }
            }
            float tile_max[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r = j / 2;
                    const int key = nt * 8 + 2 * quad + j % 2;
                    const int query = start + rows[r];
                    const int distance = query - (base + key);
                    float logit = -INFINITY;
                    if (rows[r] < tokens && key < count && distance >= 0 && (full || distance < kExtent)) {
                        logit = fmaf(s[nt][j], 0.08838834764831845F, bias_row[r][min(distance, kExtent)]);
                    }
                    s[nt][j] = logit;
                    tile_max[r] = fmaxf(tile_max[r], logit);
                }
            }
            float scale[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                tile_max[r] = fmaxf(tile_max[r], __shfl_xor_sync(0xffffffffU, tile_max[r], 1));
                tile_max[r] = fmaxf(tile_max[r], __shfl_xor_sync(0xffffffffU, tile_max[r], 2));
                const float next = fmaxf(row_max[r], tile_max[r]);
                scale[r] = next == -INFINITY ? 1.0F : expf(row_max[r] - next);
                row_max[r] = next;
            }
            float tile_sum[2]{};
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r = j / 2;
                    const float p = row_max[r] == -INFINITY ? 0.0F : expf(s[nt][j] - row_max[r]);
                    s[nt][j] = p;
                    tile_sum[r] += p;
                }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                tile_sum[r] += __shfl_xor_sync(0xffffffffU, tile_sum[r], 1);
                tile_sum[r] += __shfl_xor_sync(0xffffffffU, tile_sum[r], 2);
                row_sum[r] = fmaf(scale[r], row_sum[r], tile_sum[r]);
            }
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o[nt][0] *= scale[0]; o[nt][1] *= scale[0];
                o[nt][2] *= scale[1]; o[nt][3] *= scale[1];
            }
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                unsigned phi0, plo0, phi1, plo1;
                split_pair(s[ks][0], s[ks][1], phi0, plo0);
                split_pair(s[ks][2], s[ks][3], phi1, plo1);
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    const unsigned b = *reinterpret_cast<const unsigned*>(&v_tile[(nt * 8 + group) * kVStride + ks * 8 + 2 * quad]);
                    float part[4]{};
                    mma_16808(part, phi0, phi1, b);
                    mma_16808(part, plo0, plo1, b);
#pragma unroll
                    for (int j = 0; j < 4; ++j) o[nt][j] += part[j];
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (rows[r] >= tokens || (full && first > start + rows[r])) continue;
        float* out = partials + ((static_cast<std::size_t>(rows[r]) * kHeads + head) * splits + blockIdx.x) * kSplitStride;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            out[nt * 8 + 2 * quad] = o[nt][2 * r];
            out[nt * 8 + 2 * quad + 1] = o[nt][2 * r + 1];
        }
        if (quad == 0) {
            out[kDim] = row_max[r];
            out[kDim + 1] = row_sum[r];
        }
    }
#endif  // __CUDA_ARCH__ < 750
}
#endif  // STRATA_HAS_INKLING2_TENSOR_CORES
