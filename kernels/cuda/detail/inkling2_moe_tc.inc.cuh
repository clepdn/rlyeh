
// Tensor-core grouped expert GEMM (SM75 mma.sync m16n8k8, FP16 operands with
// FP32 accumulate). One CTA computes a 128-route x 64-output tile of one expert
// group: eight warps each own 16 routes and share the staged weight tile, which
// is where the reuse over the CUDA-core path comes from. Weights are
// dequantized into FP16 shared tiles with the same per-value decoders the
// CUDA-core kernel uses; the CUDA-core path stays the reference and the only
// path on a device without tensor cores.
//
// docs/models/inkling2-moe-tensor-core.md is the design and the gates: routing,
// group bookkeeping and the combine order are unchanged, only the arithmetic
// inside one expert's products differs.
//
// Shapes were measured, not guessed (RTX 2080 SUPER, experts in VRAM): the
// route tile sets how many times one group's weight tile is read, so it is as
// wide as the register file allows (8 warps), and the K step is the widest
// mma.sync Turing has: sm_75 rejects the f16 m16n8k16 form ("requires
// .target sm_80 or higher"), so the K step stays 8.
constexpr int kTcThreads = 256;
constexpr int kTcWarps = kTcThreads / 32;
constexpr int kTcRoutesPerWarp = 16;
constexpr int kTcRouteTile = kTcWarps * kTcRoutesPerWarp;  // 128 routes per CTA
constexpr int kTcOutTile = 64;                             // output columns per CTA
constexpr int kTcKStep = 8;                                // mma K (m16n8k8, the widest sm_75 f16 form)
constexpr int kTcNStep = 8;                                // mma N
constexpr int kTcKTile = 32;                               // staged K per iteration
constexpr int kTcKPad = kTcKTile + 8;                      // halves; conflict-free B loads
static_assert(kMoeHidden == 2304 && kMoeIntermediate == 1152);
static_assert(kTcOutTile <= 64 && kTcKTile % kTcKStep == 0);
static_assert(kTcThreads == 4 * kTcOutTile, "a thread per weight row, twice the route tile");

// c += A(16x8, row) * B(8x8, col). Register a0/a1 are A rows {g, g+8} at
// k {2q, 2q+1}; b is row {2q, 2q+1} of column g. C stays the m16n8 lane map:
// rows {g, g+8}, columns {2q, 2q+1}.
__device__ __forceinline__ void tc_mma_16808(float (&c)[4], unsigned a0, unsigned a1, unsigned b) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(b));
#else
    (void) c, (void) a0, (void) a1, (void) b;
    __trap();
#endif
}

// The quantized bytes of one K tile of one stored row, staged in shared
// memory in the layout its decoder expects, so the decode reads shared memory
// instead of global. Reading the source per value (the first version) turned
// every tile into a scatter of 4-byte loads across rows, which cost 13x the
// CUDA-core path's time once the expert records were served from mapped host
// RAM: the copy below is 16-byte vectors within a row, which is what the
// CUDA-core staged path does too. 80 bytes holds a Q5_K half block (48 bytes
// of header plus the 32-byte qs window), two Q8_0 blocks (68) or one NVFP4
// block (36).
constexpr int kTcRawBytes = 80;

// Copy the kTcKTile-value source segment of one row into `staged`.
template <bool Nv, bool Gate>
__device__ __forceinline__ void tc_stage_raw(const unsigned char* row, int k0, unsigned char* staged) {
    if constexpr (Nv) {
        // One 36-byte NVFP4 block is 64 values: the second tile of a block
        // reads what the first one staged.
        if (k0 % 64 != 0) return;
        const auto* src = row + static_cast<std::size_t>(k0 / 64) * kNvBlockBytes;
#pragma unroll
        for (int i = 0; i < kNvBlockBytes / 4; ++i) {
            *reinterpret_cast<unsigned*>(staged + 4 * i) =
                __ldg(reinterpret_cast<const unsigned*>(src) + i);
        }
    } else if constexpr (Gate) {
        const auto* src = row + static_cast<std::size_t>(k0 / kQK_K) * kGgmlQ5_KBlockBytes;
        // Header (d, dmin, scales, qh) is shared by all eight 32-value groups of
        // a 256-value block, and the 32-byte qs window by two of them, so each
        // is staged once and the later tiles of the block read the same slot.
        // Re-staging them per tile read 3.6x the row's bytes.
        const bool header = k0 % kQK_K == 0;
        const bool window = k0 % 64 == 0;
        if (!header && !window) return;
        const auto* qs = src + 48 + ((k0 % kQK_K) / 32 / 2) * 32;
        const bool wide = reinterpret_cast<std::uintptr_t>(src) % 16 == 0;  // a mapped bank promises 4
        if (header) {
            if (wide) {
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    *reinterpret_cast<uint4*>(staged + 16 * i) = __ldg(reinterpret_cast<const uint4*>(src) + i);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 12; ++i) {
                    *reinterpret_cast<unsigned*>(staged + 4 * i) =
                        __ldg(reinterpret_cast<const unsigned*>(src) + i);
                }
            }
        }
        if (window) {
            if (wide) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    *reinterpret_cast<uint4*>(staged + 48 + 16 * i) =
                        __ldg(reinterpret_cast<const uint4*>(qs) + i);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    *reinterpret_cast<unsigned*>(staged + 48 + 4 * i) =
                        __ldg(reinterpret_cast<const unsigned*>(qs) + i);
                }
            }
        }
    } else {
        // 34-byte Q8_0 blocks are two-byte aligned at best, so the copy is in
        // halfwords; the sectors they touch are the same two.
        const auto* src = row + static_cast<std::size_t>(k0 / kGgmlQ8_0BlockValues) * kGgmlQ8_0BlockBytes;
        auto* dst = reinterpret_cast<unsigned short*>(staged);
        const auto* half = reinterpret_cast<const unsigned short*>(src);
#pragma unroll
        for (int i = 0; i < kGgmlQ8_0BlockBytes / 2; ++i) dst[i] = __ldg(half + i);
    }
}

// Decode the staged kTcKTile values of one row into FP16.
template <bool Nv, bool Gate>
__device__ __forceinline__ void tc_decode32(const unsigned char* staged, int k0, __half* dst) {
    if constexpr (Nv) {
        const int first = (k0 % 64) / kNvValues;  // sub-block of the staged block
#pragma unroll
        for (int i = 0; i < kTcKTile / kNvValues; ++i) {
            const NvSub w = nv_load(staged, first + i);
            float v[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                nv_weights(w, c, kNvLut, v);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dst[i * kNvValues + 4 * c + j] = __float2half(__fmul_rn(v[j], w.scale));
                }
            }
        }
    } else if constexpr (Gate) {
        const int g = (k0 % kQK_K) / 32;
        const float d = scale_f32(*reinterpret_cast<const std::uint16_t*>(staged));
        const float dmin = scale_f32(*reinterpret_cast<const std::uint16_t*>(staged + 2));
        float scale, min;
        q5_scale_min_of(staged + 4, g, d, dmin, scale, min);
#pragma unroll
        for (int off = 0; off < 32; off += 4) {
            const unsigned high = *reinterpret_cast<const unsigned*>(staged + 16 + off);
            const unsigned low = *reinterpret_cast<const unsigned*>(staged + 48 + off);
            const unsigned codes = ((low >> ((g & 1) * 4)) & 0x0f0f0f0fu) |
                                   (((high >> g) & 0x01010101u) << 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) dst[off + j] = __float2half(q5_weight(scale, min, (codes >> (8 * j)) & 31u));
        }
    } else {
        const float d = scale_f32(*reinterpret_cast<const std::uint16_t*>(staged));
        const auto* qs = reinterpret_cast<const std::int8_t*>(staged + 2);
#pragma unroll
        for (int i = 0; i < 32; ++i) dst[i] = __float2half(__fmul_rn(d, static_cast<float>(qs[i])));
    }
}

// Stage and decode the k0 tile of one stored output row: one thread per row of
// each matrix, all rows in parallel.
template <bool Nv, bool Gate>
__device__ __forceinline__ void tc_load_row(const void* base, int first, int row, int k0,
                                            unsigned char* staged, __half (*tile)[kTcKPad]) {
    constexpr std::size_t stride = row_bytes<Nv, Gate>();
    const auto* src = static_cast<const unsigned char*>(base) + static_cast<std::size_t>(first + row) * stride;
    tc_stage_raw<Nv, Gate>(src, k0, staged);
    tc_decode32<Nv, Gate>(staged, k0, tile[row]);
}

// Gate and up for one expert group: situ[routes][I]. Grid: (I / 64, groups):
// one CTA per (group, column tile) walks the group's route tiles itself, so a
// launch costs one CTA per live group and column tile instead of
// `group_count * ceil(max_count / 128)` of them. Deriving the grid from the
// caller's loose max_count launched 221k CTAs per visit at a 4k page; this
// walks 2-3 route tiles inside each of 128 * 18 CTAs, and a group with fewer
// routes than one tile simply does one pass with only its live warps doing mma.
template <bool Nv>
__global__ __launch_bounds__(kTcThreads) void tc_gate_up(const MoeGroup* groups, const int* route_list,
                                                         const float* x, float beta, float linear_beta,
                                                         MoeWorkspace ws) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
    __shared__ __align__(16) __half wg[kTcOutTile][kTcKPad];
    __shared__ __align__(16) __half wu[kTcOutTile][kTcKPad];
    __shared__ __align__(16) __half a[kTcWarps][kTcRoutesPerWarp][kTcKPad];
    __shared__ __align__(16) unsigned char raw[2 * kTcOutTile][kTcRawBytes];
    __shared__ int routes[kTcWarps][kTcRoutesPerWarp];
    const MoeGroup group = groups[blockIdx.y];
    if (group.count == 0) return;
    const auto& expert = group.expert;
    // moe_project_grouped's contract: a group with either matrix missing is
    // skipped whole, exactly like the CUDA-core kernel, so situ and down never
    // disagree about which routes this call produced.
    if (!expert.gate_up || !expert.down) return;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int group_id = lane / 4, quad = lane % 4;  // m16n8k8 lane map
    const int first = blockIdx.x * kTcOutTile;
    constexpr std::size_t stride = row_bytes<Nv, true>();
    const auto* up_base = static_cast<const unsigned char*>(expert.gate_up) + kMoeIntermediate * stride;
    // This lane's share of the activation tile: route lane/2, values 16 * (lane%2).
    const int arow = lane >> 1, apart = lane & 1;
    for (int route_first = 0; route_first < group.count; route_first += kTcRouteTile) {
        float gate[8][4]{}, up[8][4]{};
        // This warp's 16 routes; the tail pads with the group's first route, which
        // the CUDA-core kernel does too and which only live slots store.
        if (lane < kTcRoutesPerWarp) {
            const int i = route_first + warp * kTcRoutesPerWarp + lane;
            routes[warp][lane] = route_list[group.begin + (i < group.count ? i : 0)];
        }
        for (int k0 = 0; k0 < kMoeHidden; k0 += kTcKTile) {
            __syncthreads();
            // Half the CTA stages and decodes the gate rows, half the up rows.
            if (threadIdx.x < kTcOutTile) {
                tc_load_row<Nv, true>(expert.gate_up, first, threadIdx.x, k0, raw[threadIdx.x], wg);
            } else if (threadIdx.x < 2 * kTcOutTile) {
                const int row = threadIdx.x - kTcOutTile;
                tc_load_row<Nv, true>(up_base, first, row, k0, raw[threadIdx.x], wu);
            }
            {
                const float* src =
                    x + static_cast<std::size_t>(routes[warp][arow] / kMoeTop) * kMoeHidden + k0 + apart * 16;
                const float4 v0 = __ldg(reinterpret_cast<const float4*>(src));
                const float4 v1 = __ldg(reinterpret_cast<const float4*>(src) + 1);
                const float4 v2 = __ldg(reinterpret_cast<const float4*>(src) + 2);
                const float4 v3 = __ldg(reinterpret_cast<const float4*>(src) + 3);
                const __half2 h[8] = {__floats2half2_rn(v0.x, v0.y), __floats2half2_rn(v0.z, v0.w),
                                      __floats2half2_rn(v1.x, v1.y), __floats2half2_rn(v1.z, v1.w),
                                      __floats2half2_rn(v2.x, v2.y), __floats2half2_rn(v2.z, v2.w),
                                      __floats2half2_rn(v3.x, v3.y), __floats2half2_rn(v3.z, v3.w)};
                __half* dst = a[warp][arow] + apart * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) *reinterpret_cast<__half2*>(dst + 2 * i) = h[i];
            }
            __syncthreads();
            // A warp whose routes are all past the group's end skips its products.
            // It still takes part in the staging above and the barriers below:
            // an early return here would leave weight rows unstaged for the warps
            // that stay, which is exactly how the first version of this kernel
            // produced non-finite values on a group with fewer than 16 routes.
            if (route_first + warp * kTcRoutesPerWarp < group.count) {
#pragma unroll
                for (int ks = 0; ks < kTcKTile / kTcKStep; ++ks) {
                    const int kk = ks * kTcKStep + 2 * quad;
                    const unsigned ar0 = *reinterpret_cast<const unsigned*>(&a[warp][group_id][kk]);
                    const unsigned ar1 = *reinterpret_cast<const unsigned*>(&a[warp][group_id + 8][kk]);
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const int col = nt * kTcNStep + group_id;
                        tc_mma_16808(gate[nt], ar0, ar1, *reinterpret_cast<const unsigned*>(&wg[col][kk]));
                        tc_mma_16808(up[nt], ar0, ar1, *reinterpret_cast<const unsigned*>(&wu[col][kk]));
                    }
                }
            }
        }
        const float scale = Nv ? expert.gate_up_scale : 1.0F;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = warp * kTcRoutesPerWarp + group_id + (j / 2) * 8;
                if (route_first + r >= group.count) continue;
                const int col = first + nt * kTcNStep + 2 * quad + (j % 2);
                const int out = routes[warp][group_id + (j / 2) * 8];
                ws.situ[static_cast<std::size_t>(out) * kMoeIntermediate + col] =
                    portable::situ(__fmul_rn(gate[nt][j], scale), __fmul_rn(up[nt][j], scale), beta, linear_beta);
            }
        }
    }  // route tile
#else
    __trap();
#endif
}

// Down projection: down[routes][H], K = I. Grid: (H / 64, groups), the same
// one-CTA-per-(group, column tile) walk as tc_gate_up.
template <bool Nv>
__global__ __launch_bounds__(kTcThreads) void tc_down(const MoeGroup* groups, const int* route_list,
                                                      MoeWorkspace ws) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
    __shared__ __align__(16) __half wd[kTcOutTile][kTcKPad];
    __shared__ __align__(16) __half a[kTcWarps][kTcRoutesPerWarp][kTcKPad];
    __shared__ __align__(16) unsigned char raw[kTcOutTile][kTcRawBytes];
    __shared__ int routes[kTcWarps][kTcRoutesPerWarp];
    const MoeGroup group = groups[blockIdx.y];
    if (group.count == 0) return;
    const auto& expert = group.expert;
    if (!expert.gate_up || !expert.down) return;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int group_id = lane / 4, quad = lane % 4;
    const int first = blockIdx.x * kTcOutTile;
    const int arow = lane >> 1, apart = lane & 1;
    for (int route_first = 0; route_first < group.count; route_first += kTcRouteTile) {
        float acc[8][4]{};
        if (lane < kTcRoutesPerWarp) {
            const int i = route_first + warp * kTcRoutesPerWarp + lane;
            routes[warp][lane] = route_list[group.begin + (i < group.count ? i : 0)];
        }
        for (int k0 = 0; k0 < kMoeIntermediate; k0 += kTcKTile) {
            __syncthreads();
            if (threadIdx.x < kTcOutTile) tc_load_row<Nv, false>(expert.down, first, threadIdx.x, k0, raw[threadIdx.x], wd);
            {
                const float* src = ws.situ + static_cast<std::size_t>(routes[warp][arow]) * kMoeIntermediate + k0 +
                                   apart * 16;
                const float4 v0 = __ldg(reinterpret_cast<const float4*>(src));
                const float4 v1 = __ldg(reinterpret_cast<const float4*>(src) + 1);
                const float4 v2 = __ldg(reinterpret_cast<const float4*>(src) + 2);
                const float4 v3 = __ldg(reinterpret_cast<const float4*>(src) + 3);
                const __half2 h[8] = {__floats2half2_rn(v0.x, v0.y), __floats2half2_rn(v0.z, v0.w),
                                      __floats2half2_rn(v1.x, v1.y), __floats2half2_rn(v1.z, v1.w),
                                      __floats2half2_rn(v2.x, v2.y), __floats2half2_rn(v2.z, v2.w),
                                      __floats2half2_rn(v3.x, v3.y), __floats2half2_rn(v3.z, v3.w)};
                __half* dst = a[warp][arow] + apart * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) *reinterpret_cast<__half2*>(dst + 2 * i) = h[i];
            }
            __syncthreads();
            if (route_first + warp * kTcRoutesPerWarp < group.count) {
#pragma unroll
                for (int ks = 0; ks < kTcKTile / kTcKStep; ++ks) {
                    const int kk = ks * kTcKStep + 2 * quad;
                    const unsigned ar0 = *reinterpret_cast<const unsigned*>(&a[warp][group_id][kk]);
                    const unsigned ar1 = *reinterpret_cast<const unsigned*>(&a[warp][group_id + 8][kk]);
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const int col = nt * kTcNStep + group_id;
                        tc_mma_16808(acc[nt], ar0, ar1, *reinterpret_cast<const unsigned*>(&wd[col][kk]));
                    }
                }
            }
        }
        const float scale = Nv ? expert.down_scale : 1.0F;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = warp * kTcRoutesPerWarp + group_id + (j / 2) * 8;
                if (route_first + r >= group.count) continue;
                const int col = first + nt * kTcNStep + 2 * quad + (j % 2);
                ws.down[static_cast<std::size_t>(routes[warp][group_id + (j / 2) * 8]) * kMoeHidden + col] =
                    __fmul_rn(acc[nt][j], scale);
            }
        }
    }  // route tile
#else
    __trap();
#endif
}
