
// Tensor-core grouped expert GEMM (SM75 mma.sync m16n8k8, FP16 operands with
// FP32 accumulate). One CTA computes a 64-route x 64-output tile of one expert
// group: four warps each own 16 routes and share the staged weight tile, which
// is where the reuse over the CUDA-core path comes from. Weights are
// dequantized into FP16 shared tiles with the same per-value decoders the
// CUDA-core kernel uses; the CUDA-core path stays the reference and the only
// path on a device without tensor cores.
//
// docs/models/inkling2-moe-tensor-core.md is the design and the gates: routing,
// group bookkeeping and the combine order are unchanged, only the arithmetic
// inside one expert's products differs.
constexpr int kTcThreads = 128;
constexpr int kTcWarps = kTcThreads / 32;
constexpr int kTcRoutesPerWarp = 16;
constexpr int kTcRouteTile = kTcWarps * kTcRoutesPerWarp;  // 64 routes per CTA
constexpr int kTcOutTile = 64;                             // output columns per CTA
constexpr int kTcKStep = 8;                                // mma K
constexpr int kTcKTile = 32;                               // staged K per iteration
constexpr int kTcKPad = kTcKTile + 8;                      // halves; conflict-free B loads
static_assert(kMoeHidden == 2304 && kMoeIntermediate == 1152);
static_assert(kTcOutTile <= 64 && kTcKTile % kTcKStep == 0);

__device__ __forceinline__ void tc_mma_16808(float (&c)[4], unsigned a0, unsigned a1, unsigned b) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
#else
    (void)c, (void)a0, (void)a1, (void)b;
    __trap();
#endif
}

// Decode kTcKTile consecutive values of one stored output row starting at `k`
// (a multiple of kTcKTile) into FP16, reusing the CUDA-core decoders.
template <bool Nv, bool Gate>
__device__ __forceinline__ void tc_decode32(const void* row, int k, __half* dst) {
    if constexpr (Nv) {
        const auto* bytes = static_cast<const unsigned char*>(row);
#pragma unroll
        for (int g = 0; g < kTcKTile / kNvValues; ++g) {
            const NvSub w = nv_load(bytes, k / kNvValues + g);
            float v[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                nv_weights(w, c, kNvLut, v);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dst[g * kNvValues + 4 * c + j] = __float2half(__fmul_rn(v[j], w.scale));
                }
            }
        }
    } else if constexpr (Gate) {
        const auto* w = static_cast<const GgmlBlockQ5_K*>(row);
        const int block = k / kQK_K;
        const int g = (k % kQK_K) / 32;
#pragma unroll
        for (int off = 0; off < 32; off += 4) {
            const unsigned high = *reinterpret_cast<const unsigned*>(w[block].qh + off);
            float v[4];
            q5_load(w[block], g, off, high, v);
#pragma unroll
            for (int j = 0; j < 4; ++j) dst[off + j] = __float2half(v[j]);
        }
    } else {
        const auto* w = static_cast<const GgmlBlockQ8_0*>(row);
        const auto& blk = w[k / kGgmlQ8_0BlockValues];
        const float d = scale_f32(blk.d);
#pragma unroll
        for (int i = 0; i < 32; ++i) dst[i] = __float2half(__fmul_rn(d, static_cast<float>(blk.qs[i])));
    }
}

// Stage the K tile at `k0` of kTcOutTile stored rows into FP16 shared memory.
template <bool Nv, bool Gate>
__device__ __forceinline__ void tc_stage_weights(const void* base, int first, int k0, __half (*tile)[kTcKPad]) {
    constexpr std::size_t stride = row_bytes<Nv, Gate>();
    const int row = threadIdx.x;  // 64 of the 128 threads stage one row each
    if (row >= kTcOutTile) return;
    const auto* src = static_cast<const unsigned char*>(base) + static_cast<std::size_t>(first + row) * stride;
    tc_decode32<Nv, Gate>(src, k0, tile[row]);
}

// Gate and up for one expert group: situ[routes][I]. Grid: (I / 64, route
// tiles, groups).
template <bool Nv>
__global__ __launch_bounds__(kTcThreads) void tc_gate_up(const MoeGroup* groups, const int* route_list,
                                                         const float* x, float beta, float linear_beta,
                                                         MoeWorkspace ws) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
    __shared__ __align__(16) __half wg[kTcOutTile][kTcKPad];
    __shared__ __align__(16) __half wu[kTcOutTile][kTcKPad];
    __shared__ __align__(16) __half a[kTcWarps][kTcRoutesPerWarp][kTcKPad];
    const MoeGroup group = groups[blockIdx.z];
    if (group.count == 0) return;
    const auto& expert = group.expert;
    if (!expert.gate_up) return;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int group_id = lane / 4, quad = lane % 4;  // m16n8k8 lane map
    const int route_first = blockIdx.y * kTcRouteTile + warp * kTcRoutesPerWarp;
    if (route_first >= group.count) return;
    const int first = blockIdx.x * kTcOutTile;
    constexpr std::size_t stride = row_bytes<Nv, true>();
    int route[kTcRoutesPerWarp];
#pragma unroll
    for (int r = 0; r < kTcRoutesPerWarp; ++r) {
        const int i = route_first + r;
        route[r] = route_list[group.begin + (i < group.count ? i : 0)];
    }
    float gate[8][4]{}, up[8][4]{};
    for (int k0 = 0; k0 < kMoeHidden; k0 += kTcKTile) {
        __syncthreads();
        tc_stage_weights<Nv, true>(expert.gate_up, first, k0, wg);
        tc_stage_weights<Nv, true>(static_cast<const unsigned char*>(expert.gate_up) + kMoeIntermediate * stride,
                                   first, k0, wu);
        for (int r = 0; r < kTcRoutesPerWarp; ++r) {
            const float* src = x + static_cast<std::size_t>(route[r] / kMoeTop) * kMoeHidden + k0;
            for (int i = lane; i < kTcKTile; i += 32) a[warp][r][i] = __float2half(__ldg(src + i));
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < kTcKTile / kTcKStep; ++ks) {
            const int kk = ks * kTcKStep + 2 * quad;
            const unsigned a0 = *reinterpret_cast<const unsigned*>(&a[warp][group_id][kk]);
            const unsigned a1 = *reinterpret_cast<const unsigned*>(&a[warp][group_id + 8][kk]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int col = nt * kTcKStep + group_id;
                tc_mma_16808(gate[nt], a0, a1, *reinterpret_cast<const unsigned*>(&wg[col][kk]));
                tc_mma_16808(up[nt], a0, a1, *reinterpret_cast<const unsigned*>(&wu[col][kk]));
            }
        }
    }
    const float scale = Nv ? expert.gate_up_scale : 1.0F;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = group_id + (j / 2) * 8;
            const int col = first + nt * kTcKStep + 2 * quad + (j % 2);
            if (route_first + r >= group.count) continue;
            ws.situ[static_cast<std::size_t>(route[r]) * kMoeIntermediate + col] =
                portable::situ(__fmul_rn(gate[nt][j], scale), __fmul_rn(up[nt][j], scale), beta, linear_beta);
        }
    }
#else
    __trap();
#endif
}

// Down projection: down[routes][H], K = I. Grid: (H / 64, route tiles, groups).
template <bool Nv>
__global__ __launch_bounds__(kTcThreads) void tc_down(const MoeGroup* groups, const int* route_list,
                                                      MoeWorkspace ws) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
    __shared__ __align__(16) __half wd[kTcOutTile][kTcKPad];
    __shared__ __align__(16) __half a[kTcWarps][kTcRoutesPerWarp][kTcKPad];
    const MoeGroup group = groups[blockIdx.z];
    if (group.count == 0) return;
    const auto& expert = group.expert;
    if (!expert.down) return;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int group_id = lane / 4, quad = lane % 4;
    const int route_first = blockIdx.y * kTcRouteTile + warp * kTcRoutesPerWarp;
    if (route_first >= group.count) return;
    const int first = blockIdx.x * kTcOutTile;
    int route[kTcRoutesPerWarp];
#pragma unroll
    for (int r = 0; r < kTcRoutesPerWarp; ++r) {
        const int i = route_first + r;
        route[r] = route_list[group.begin + (i < group.count ? i : 0)];
    }
    float acc[8][4]{};
    for (int k0 = 0; k0 < kMoeIntermediate; k0 += kTcKTile) {
        __syncthreads();
        tc_stage_weights<Nv, false>(expert.down, first, k0, wd);
        for (int r = 0; r < kTcRoutesPerWarp; ++r) {
            const float* src = ws.situ + static_cast<std::size_t>(route[r]) * kMoeIntermediate + k0;
            for (int i = lane; i < kTcKTile; i += 32) a[warp][r][i] = __float2half(__ldg(src + i));
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < kTcKTile / kTcKStep; ++ks) {
            const int kk = ks * kTcKStep + 2 * quad;
            const unsigned a0 = *reinterpret_cast<const unsigned*>(&a[warp][group_id][kk]);
            const unsigned a1 = *reinterpret_cast<const unsigned*>(&a[warp][group_id + 8][kk]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int col = nt * kTcKStep + group_id;
                tc_mma_16808(acc[nt], a0, a1, *reinterpret_cast<const unsigned*>(&wd[col][kk]));
            }
        }
    }
    const float scale = Nv ? expert.down_scale : 1.0F;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = group_id + (j / 2) * 8;
            if (route_first + r >= group.count) continue;
            ws.down[static_cast<std::size_t>(route[r]) * kMoeHidden + first + nt * kTcKStep + 2 * quad + (j % 2)] =
                __fmul_rn(acc[nt][j], scale);
        }
    }
#else
    __trap();
#endif
}
