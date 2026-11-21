// GGML NVFP4 decode derived from src/models/flint/flint_device.cu
// (ue4m3_to_f32, nvfp4_apply). The indirect MoE schedule, shared-memory row
// staging and SiTU epilogue differ from Flint's fused expert kernels.
// Bit-exactness contract (the CPU experts in inkling2_cpu_experts.cpp and the
// grouped kernels reproduce it): one warp per output row; lane l handles
// NVFP4 sub-blocks l, l+32, ... (Q5_K/Q8_0: q5/q8_row_partial's lane map),
// each as four 4-term chains, ((p0+p1)+(p2+p3)), then fmaf with the UE4M3
// scale into its accumulator; warp_sum's shfl_down tree; the per-expert scale.
// How rows reach the lanes (staging, vector width, rows per warp) is free.
// GGML `block_nvfp4` packs 64 values into 36 bytes: `uint8 d[4]` holds one
// UE4M3 scale per 16 values and `uint8 qs[32]` holds nibble pairs. For
// sub-block s (0..3) and byte j (0..7) the low nibble is value s*16 + j and the
// high nibble value s*16 + j + 8.
constexpr int kNvfp4Block = 64;
constexpr int kNvfp4BlockBytes = 36;
constexpr int kNvfp4Sub = 16;

// llama.cpp's kvalues_fp4 == 2 * E2M1 == {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2,
// -3, -4, -6, -8, -12}. ue4m3_to_f32() returns raw * 0.5, so kvalues_fp4[nibble]
// * ue4m3_to_f32(d) is exactly the dequantised weight E2M1(nibble) * raw(d).

// ggml_ue4m3_to_fp32: 0x00 and 0x7F are zero (0x7F is the NaN pattern), a zero
// exponent is subnormal with an implicit 2^-9, and the stored scale is doubled.
__device__ __forceinline__ float ue4m3_to_f32(unsigned x) {
    if (x == 0x7Fu) return 0.0F;
    const unsigned e = (x >> 3) & 0xFu;
    const unsigned m = x & 0x7u;
    if (e == 0) return static_cast<float>(m) * 0.0009765625F;  // m * 2^-9 * 0.5
    // 2^(e-7) * 0.5 == 2^(e-8); e >= 1 keeps the exponent field normal.
    return (1.0F + static_cast<float>(m) * 0.125F) *
           __int_as_float(static_cast<int>((e + 119u) << 23));
}

// One lane's step over one NVFP4 sub-block (16 values) whose bytes are
// already loaded: q0/q1 are the two packed words, d the UE4M3 scale byte.
// Returns fmaf(partial dot, sub-block scale, acc).
__device__ __forceinline__ float nvfp4_apply_words(unsigned q0, unsigned q1, unsigned d,
                                                   const float (&xv)[kNvfp4Sub], float acc) {
    const float scale = ue4m3_to_f32(d);
    // E2M1 decode without a table load. PRMT selects magnitude bytes
    // {0,1,2,3,4,6,8,12} (kvalues_fp4[0..7]) by the low three bits of four
    // nibbles at once; a second PRMT places one byte under the exponent of
    // 2^23 and subtracting 2^23 yields the exact integer-valued float. The
    // nibble's sign bit is applied to the activation instead: fmaf(-v, x, a)
    // == fmaf(v, -x, a) bit for bit. Nibble 8 is +0 in the table and becomes a
    // zero product of the opposite sign here; a signed-zero product never
    // changes the result because every partial ends in fmaf(.., scale, acc)
    // with acc starting at +0, where +0 + -0 = +0 and x + +-0 = x for x != 0.
    // Word nibbles in order are values 0,8,1,9,2,10,3,11 (q0) and 4..7/12..15 (q1).
    const unsigned q[2] = {q0, q1};
    unsigned mag[2][2];
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        mag[w][0] = __byte_perm(0x03020100u, 0x0C080604u, q[w] & 0x7777u);
        mag[w][1] = __byte_perm(0x03020100u, 0x0C080604u, (q[w] >> 16) & 0x7777u);
    }
    float part[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int w = c & 1;
        float a = 0.0F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = 2 * i + (c >> 1);  // nibble position in q[w]
            const float v = __uint_as_float(__byte_perm(mag[w][p >> 2], 0x4B000000u, 0x7440u | (p & 3))) -
                            8388608.0F;
            const float x = __uint_as_float(__float_as_uint(xv[4 * c + i]) ^
                                            ((q[w] << (28 - 4 * p)) & 0x80000000u));
            a = i == 0 ? v * x : fmaf(v, x, a);
        }
        part[c] = a;
    }
    return fmaf((part[0] + part[1]) + (part[2] + part[3]), scale, acc);
}

// Sub-block g of an NVFP4 row staged in shared memory (4-byte aligned).
__device__ __forceinline__ float nvfp4_apply_staged(const unsigned char* r, int g,
                                                    const float (&xv)[kNvfp4Sub], float acc) {
    const unsigned char* blk = r + static_cast<std::size_t>(g >> 2) * kNvfp4BlockBytes;
    const int s = g & 3;
    const unsigned q0 = *reinterpret_cast<const unsigned*>(blk + 4 + s * 8);
    const unsigned q1 = *reinterpret_cast<const unsigned*>(blk + 8 + s * 8);
    return nvfp4_apply_words(q0, q1, blk[s], xv, acc);
}

template <bool Nvfp4, bool Gate>
__device__ constexpr int row_bytes() {
    if constexpr (Nvfp4) {
        return (Gate ? kMoeHidden : kMoeIntermediate) / kNvfp4Block * kNvfp4BlockBytes;
    } else if constexpr (Gate) {
        return kMoeHidden / kQK_K * kGgmlQ5_KBlockBytes;
    } else {
        return kMoeIntermediate / kGgmlQ8_0BlockValues * kGgmlQ8_0BlockBytes;
    }
}

template <bool Nvfp4>
__device__ MoeExpert expert_at(MoeExpertAccess access, const int* ids, int route) {
    if (access.selected) return access.selected[route];
    const int id = ids[route];
    MoeExpert result{
        static_cast<const unsigned char*>(access.gate_up) + id * (2 * kMoeIntermediate * row_bytes<Nvfp4, true>()),
        static_cast<const unsigned char*>(access.down) + id * (kMoeHidden * row_bytes<Nvfp4, false>())};
    if constexpr (Nvfp4) {
        result.gate_up_scale = access.gate_up_scales[id];
        result.down_scale = access.down_scales[id];
    }
    return result;
}

// Portable (host-reproducible) SiTU: CPU expert workers produce the same bits.
__device__ float situ(float gate, float up, float beta, float linear_beta) {
    return portable::situ(gate, up, beta, linear_beta);
}

// Staged copy of ggml_quant_detail::q8_row_partial with M=1: identical per-lane
// block order, weights and FMA sequence, but the row bytes come from shared
// memory instead of per-lane strided global loads.
__device__ __forceinline__ float q8_row_partial_staged(const unsigned char* row, const float* x, int lane,
                                                       float acc) {
    float a[1]{acc};
    const int off = (lane & 7) * 4;
    for (int b = lane / 8; b < kMoeIntermediate / 32; b += 4) {
        const unsigned char* blk = row + b * kGgmlQ8_0BlockBytes;
        const float d = ggml_quant_detail::scale_f32(*reinterpret_cast<const std::uint16_t*>(blk));
        const auto* qs = reinterpret_cast<const std::int8_t*>(blk + 2);
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = static_cast<float>(qs[off + j]) * d;
        ggml_quant_detail::accumulate4(a, v, x, kMoeIntermediate, b * 32 + off);
    }
    return a[0];
}

// Warp-cooperative row staging. Consecutive lanes load consecutive
// V-word vectors, so every warp load is coalesced; load() keeps the row in
// registers (in flight while the warp computes the previous row) and store()
// moves it to this warp's shared buffer.
template <int V> struct WordVec;
template <> struct WordVec<1> { using type = unsigned; };
template <> struct WordVec<2> { using type = uint2; };
template <> struct WordVec<4> { using type = uint4; };

template <int Bytes, int Rows, int V>
struct RowStage {
    static_assert(Bytes % (4 * V) == 0);
    using Vec = typename WordVec<V>::type;
    static constexpr int vecs = Bytes / (4 * V);
    static constexpr int per_lane = (vecs + kWarp - 1) / kWarp;
    Vec r[Rows][per_lane];

    // Every source must be aligned to the vector size.
    __device__ __forceinline__ void load(const unsigned char* const (&src)[Rows], int lane) {
#pragma unroll
        for (int row = 0; row < Rows; ++row) {
            const auto* s = reinterpret_cast<const Vec*>(src[row]);
#pragma unroll
            for (int i = 0; i < per_lane; ++i) {
                const int idx = i * kWarp + lane;
                if (idx < vecs) r[row][i] = __ldcs(s + idx);
            }
        }
    }
    __device__ __forceinline__ void store(unsigned* dst, int lane) const {
        auto* d = reinterpret_cast<Vec*>(dst);
#pragma unroll
        for (int row = 0; row < Rows; ++row) {
#pragma unroll
            for (int i = 0; i < per_lane; ++i) {
                const int idx = i * kWarp + lane;
                if (idx < vecs) d[row * vecs + idx] = r[row][i];
            }
        }
    }
};

// Q8_0 matrices need only 2-byte alignment; this rare layout falls back to
// halfword loads. The staged bytes are identical either way.
template <int Bytes>
__device__ __forceinline__ void stage_row_halves(const unsigned char* src, unsigned* dst, int lane) {
    const auto* s = reinterpret_cast<const unsigned short*>(src);
    auto* d = reinterpret_cast<unsigned short*>(dst);
    for (int i = lane; i < Bytes / 2; i += kWarp) d[i] = __ldcs(s + i);
}

// NVFP4 activations staged once per block. Lane l of every warp handles
// sub-blocks c = l + 32k; storing quad j4 of sub-block c at [(k*4 + j4)*32 + l]
// makes each warp-wide 16-byte read contiguous (no bank conflicts) instead of
// the 64-byte lane stride of a direct load. The values are the same floats.
template <int K>
struct Nvfp4StagedX {
    static constexpr int subs = K / kNvfp4Sub;
    static constexpr int rounds = (subs + kWarp - 1) / kWarp;
    float4 q[rounds * 4 * kWarp];
};

template <int K>
__device__ __forceinline__ void nvfp4_stage_x(const float* __restrict__ x, Nvfp4StagedX<K>& xs) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = threadIdx.x; i < K / 4; i += blockDim.x) {
        const int c = i / 4;
        const int j4 = i % 4;
        xs.q[((c / kWarp) * 4 + j4) * kWarp + c % kWarp] = __ldg(x4 + i);
    }
}

template <int K>
__device__ __forceinline__ void nvfp4_load_x_staged(const Nvfp4StagedX<K>& xs, int c, float (&xv)[kNvfp4Sub]) {
    const float4* p = xs.q + (c / kWarp) * 4 * kWarp + c % kWarp;
    const float4 a = p[0], b = p[kWarp], d0 = p[2 * kWarp], d1 = p[3 * kWarp];
    xv[0] = a.x;   xv[1] = a.y;   xv[2] = a.z;   xv[3] = a.w;
    xv[4] = b.x;   xv[5] = b.y;   xv[6] = b.z;   xv[7] = b.w;
    xv[8] = d0.x;  xv[9] = d0.y;  xv[10] = d0.z; xv[11] = d0.w;
    xv[12] = d1.x; xv[13] = d1.y; xv[14] = d1.z; xv[15] = d1.w;
}

// Launch geometry: each block has W warps, each warp R consecutive rows of
// one route. A row keeps exactly one warp and the same per-lane schedule.
template <bool Nvfp4, bool Gate> struct ProjectShape;
template <> struct ProjectShape<true, true> { static constexpr int warps = 4, rows = 8; };
template <> struct ProjectShape<true, false> { static constexpr int warps = 8, rows = 4; };
template <> struct ProjectShape<false, true> { static constexpr int warps = 4, rows = 1; };  // direct loads
template <> struct ProjectShape<false, false> { static constexpr int warps = 4, rows = 1; };

// SiTU epilogue of one gate/up row pair (lane 0).
__device__ __forceinline__ void gate_up_store(float gate_dot, float up_dot, float scale, float beta,
                                              float linear_beta, MoeWorkspace w, float* gate_up_trace,
                                              int route, int row) {
    const float g_scaled = gate_dot * scale;
    const float u_scaled = up_dot * scale;
    if (gate_up_trace) {
        float* trace = gate_up_trace + route * (2 * kMoeIntermediate) + row;
        trace[0] = g_scaled;
        trace[kMoeIntermediate] = u_scaled;
    }
    w.situ[route * kMoeIntermediate + row] = situ(g_scaled, u_scaled, beta, linear_beta);
}

// NVFP4: one warp computes rows [first, first + R) of one route in order. Row
// r + 1 is loaded into registers while row r is computed from shared memory.
template <bool Nvfp4, int W, int R, int V>
__device__ __forceinline__ void gate_up_rows(const MoeExpert& expert, const float* x, float beta,
                                             float linear_beta, MoeWorkspace w, float* gate_up_trace,
                                             int route, int first, int lane, unsigned* stage,
                                             const Nvfp4StagedX<Nvfp4 ? kMoeHidden : kNvfp4Sub>& xs) {
    constexpr int stride = row_bytes<Nvfp4, true>();
    constexpr int up_offset = kMoeIntermediate * stride;
    const auto* base = static_cast<const unsigned char*>(expert.gate_up);
    RowStage<stride, 2, V> next;
    {
        const unsigned char* const src[2] = {base + first * stride, base + first * stride + up_offset};
        next.load(src, lane);
    }
    if constexpr (Nvfp4) __syncthreads();  // xs (stored by the caller) is complete
    const auto* gate = reinterpret_cast<const unsigned char*>(stage);
    const auto* up = gate + stride;
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        const int row = first + r;
        next.store(stage, lane);
        __syncwarp();
        if (r + 1 < R) {
            const unsigned char* const src[2] = {base + (row + 1) * stride, base + (row + 1) * stride + up_offset};
            next.load(src, lane);
        }
        float g = 0.0F, u = 0.0F;
#pragma unroll 2
        for (int c = lane; c < kMoeHidden / kNvfp4Sub; c += kWarp) {
            float v[kNvfp4Sub];
            nvfp4_load_x_staged(xs, c, v);
            g = nvfp4_apply_staged(gate, c, v, g);
            u = nvfp4_apply_staged(up, c, v, u);
        }
        __syncwarp();  // the next store overwrites this row
        const float gate_dot = warp_sum(g);
        const float up_dot = warp_sum(u);
        if (lane == 0) gate_up_store(gate_dot, up_dot, expert.gate_up_scale, beta, linear_beta, w, gate_up_trace, route, row);
    }
}

template <bool Nvfp4, int W, int R>
__global__ void __launch_bounds__(W * kWarp)
project_gate_up(MoeExpertAccess access, const float* x, float beta, float linear_beta,
                MoeWorkspace w, float* gate_up_trace) {
    constexpr int stride = row_bytes<Nvfp4, true>();
    static_assert(stride % 16 == 0);
    __shared__ __align__(16) unsigned stage[Nvfp4 ? W : 1][Nvfp4 ? 2 * stride / 4 : 1];
    __shared__ Nvfp4StagedX<Nvfp4 ? kMoeHidden : kNvfp4Sub> xs;
    const int token = blockIdx.y;
    const int route = token * kMoeTop + blockIdx.z;
    const int warp = threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    const auto expert = expert_at<Nvfp4>(access, w.ids, route);
    if (access.selected && (!expert.gate_up || !expert.down)) return;
    x += token * kMoeHidden;
    const int first = (blockIdx.x * W + warp) * R;
    if constexpr (Nvfp4) {
        nvfp4_stage_x(x, xs);
        // Row strides are multiples of 16 bytes, so the base decides alignment.
        if (reinterpret_cast<std::uintptr_t>(expert.gate_up) % 16 == 0) {
            gate_up_rows<Nvfp4, W, R, 4>(expert, x, beta, linear_beta, w, gate_up_trace, route, first, lane, stage[warp], xs);
        } else {
            gate_up_rows<Nvfp4, W, R, 1>(expert, x, beta, linear_beta, w, gate_up_trace, route, first, lane, stage[warp], xs);
        }
    } else {
        // Q5_K: per-lane direct loads already stream near VRAM bandwidth;
        // staging measured slower here (see experiments).
#pragma unroll 1
        for (int r = 0; r < R; ++r) {
            const int row = first + r;
            const auto* gate = static_cast<const unsigned char*>(expert.gate_up) + row * stride;
            const auto* up = gate + kMoeIntermediate * stride;
            float g[1]{}, u[1]{};
            ggml_quant_detail::q5_row_partial(reinterpret_cast<const GgmlBlockQ5_K*>(gate), x, kMoeHidden, lane, g);
            ggml_quant_detail::q5_row_partial(reinterpret_cast<const GgmlBlockQ5_K*>(up), x, kMoeHidden, lane, u);
            const float gate_dot = warp_sum(g[0]);
            const float up_dot = warp_sum(u[0]);
            if (lane == 0) gate_up_store(gate_dot, up_dot, 1.0F, beta, linear_beta, w, gate_up_trace, route, row);
        }
    }
}

template <bool Nvfp4, int W, int R, int V>
__device__ __forceinline__ void down_rows(const MoeExpert& expert, MoeWorkspace w, const float* x, int route,
                                          int first, int lane, unsigned* stage,
                                          const Nvfp4StagedX<Nvfp4 ? kMoeIntermediate : kNvfp4Sub>& xs) {
    constexpr int stride = row_bytes<Nvfp4, false>();
    const auto* base = static_cast<const unsigned char*>(expert.down);
    RowStage<stride, 1, V == 0 ? 1 : V> next;
    if constexpr (V > 0) {
        const unsigned char* const src[1] = {base + first * stride};
        next.load(src, lane);
    }
    if constexpr (Nvfp4) __syncthreads();
    const auto* weight = reinterpret_cast<const unsigned char*>(stage);
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        const int row = first + r;
        if constexpr (V > 0) {
            next.store(stage, lane);
            if (r + 1 < R) {
                const unsigned char* const src[1] = {base + (row + 1) * stride};
                next.load(src, lane);
            }
        } else {
            stage_row_halves<stride>(base + row * stride, stage, lane);
        }
        __syncwarp();
        float acc = 0.0F;
        if constexpr (Nvfp4) {
#pragma unroll 2
            for (int c = lane; c < kMoeIntermediate / kNvfp4Sub; c += kWarp) {
                float v[kNvfp4Sub];
                nvfp4_load_x_staged(xs, c, v);
                acc = nvfp4_apply_staged(weight, c, v, acc);
            }
        } else {
            acc = q8_row_partial_staged(weight, x, lane, acc);
        }
        __syncwarp();
        const float dot = warp_sum(acc);
        if (lane == 0) w.down[route * kMoeHidden + row] = dot * (Nvfp4 ? expert.down_scale : 1.0F);
    }
}

template <bool Nvfp4, int W, int R>
__global__ void __launch_bounds__(W * kWarp)
project_down(MoeExpertAccess access, MoeWorkspace w) {
    constexpr int stride = row_bytes<Nvfp4, false>();
    static_assert(stride % 8 == 0);
    __shared__ __align__(16) unsigned stage[W][stride / 4];
    __shared__ Nvfp4StagedX<Nvfp4 ? kMoeIntermediate : kNvfp4Sub> xs;
    const int route = blockIdx.y * kMoeTop + blockIdx.z;
    const int warp = threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    const auto expert = expert_at<Nvfp4>(access, w.ids, route);
    if (access.selected && (!expert.gate_up || !expert.down)) return;
    const float* x = w.situ + route * kMoeIntermediate;
    if constexpr (Nvfp4) nvfp4_stage_x(x, xs);
    const int first = (blockIdx.x * W + warp) * R;
    // Row strides are multiples of 8 bytes; Q8_0 bases may be only 2-aligned.
    const auto align = reinterpret_cast<std::uintptr_t>(expert.down);
    if (align % 8 == 0) {
        down_rows<Nvfp4, W, R, 2>(expert, w, x, route, first, lane, stage[warp], xs);
    } else if (Nvfp4 || align % 4 == 0) {
        down_rows<Nvfp4, W, R, 1>(expert, w, x, route, first, lane, stage[warp], xs);
    } else {
        down_rows<Nvfp4, W, R, 0>(expert, w, x, route, first, lane, stage[warp], xs);
    }
}

// Launch both projections for `tokens` x top-k routes on stream s.
template <bool Nvfp4>
cudaError_t launch_project(const MoeExpertAccess& a, const float* x, int tokens, float beta,
                           float linear_beta, const MoeWorkspace& w, float* gate_up_trace,
                           cudaStream_t s, const char** failed) {
    using G = ProjectShape<Nvfp4, true>;
    using D = ProjectShape<Nvfp4, false>;
    static_assert(kMoeIntermediate % (G::warps * G::rows) == 0 && kMoeHidden % (D::warps * D::rows) == 0);
    project_gate_up<Nvfp4, G::warps, G::rows>
        <<<dim3(kMoeIntermediate / (G::warps * G::rows), tokens, kMoeTop), G::warps * kWarp, 0, s>>>(
            a, x, beta, linear_beta, w, gate_up_trace);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        *failed = Nvfp4 ? "Inkling 2 MoE NVFP4 gate_up" : "Inkling 2 MoE Q5_K gate_up";
        return status;
    }
    project_down<Nvfp4, D::warps, D::rows>
        <<<dim3(kMoeHidden / (D::warps * D::rows), tokens, kMoeTop), D::warps * kWarp, 0, s>>>(a, w);
    status = cudaGetLastError();
    if (status != cudaSuccess) *failed = Nvfp4 ? "Inkling 2 MoE NVFP4 down" : "Inkling 2 MoE Q8_0 down";
    return status;
}
