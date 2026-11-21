// Register-fed GGML NVFP4 decode from src/models/flint/flint_device.cu
// (ue4m3_to_f32, nvfp4_load_x, nvfp4_apply). The indirect MoE schedule and
// SiTU epilogue here differ from Flint's fused expert kernels.
// GGML `block_nvfp4` packs 64 values into 36 bytes: `uint8 d[4]` holds one
// UE4M3 scale per 16 values and `uint8 qs[32]` holds nibble pairs. For
// sub-block s (0..3) and byte j (0..7) the low nibble is value s*16 + j and the
// high nibble value s*16 + j + 8.
constexpr int kNvfp4Block = 64;
constexpr int kNvfp4BlockBytes = 36;
constexpr int kNvfp4Sub = 16;

// llama.cpp's kvalues_fp4 == 2 * E2M1. ue4m3_to_f32() returns raw * 0.5, so
// kvalues_fp4[nibble] * ue4m3_to_f32(d) is exactly the dequantised weight
// E2M1(nibble) * raw(d).
__constant__ float kNvfp4Values[16] = {0.0F,  1.0F,  2.0F,  3.0F,  4.0F,  6.0F,  8.0F,  12.0F,
                                       0.0F, -1.0F, -2.0F, -3.0F, -4.0F, -6.0F, -8.0F, -12.0F};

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

// The 16 activations of sub-block g.
template <bool Vectorized>
__device__ __forceinline__ void nvfp4_load_x(const float* __restrict__ x, int g,
                                             float (&xv)[kNvfp4Sub]) {
    const float* xp = x + (static_cast<std::size_t>(g) * kNvfp4Sub);
    if (Vectorized) {
        const float4* x4 = reinterpret_cast<const float4*>(xp);
        const float4 a = __ldg(x4 + 0), b = __ldg(x4 + 1);
        const float4 c = __ldg(x4 + 2), d = __ldg(x4 + 3);
        xv[0] = a.x;  xv[1] = a.y;  xv[2] = a.z;  xv[3] = a.w;
        xv[4] = b.x;  xv[5] = b.y;  xv[6] = b.z;  xv[7] = b.w;
        xv[8] = c.x;  xv[9] = c.y;  xv[10] = c.z; xv[11] = c.w;
        xv[12] = d.x; xv[13] = d.y; xv[14] = d.z; xv[15] = d.w;
    } else {
#pragma unroll
        for (int i = 0; i < kNvfp4Sub; ++i) xv[i] = __ldg(xp + i);
    }
}

// One lane's step over sub-block g (16 values) of an NVFP4 row with its
// activations already loaded: returns fmaf(partial dot, sub-block scale, acc).
__device__ __forceinline__ float nvfp4_apply(const unsigned char* __restrict__ r, int g,
                                             const float (&xv)[kNvfp4Sub], const float* values,
                                             float acc) {
    const unsigned char* __restrict__ blk = r + static_cast<std::size_t>(g >> 2) * kNvfp4BlockBytes;
    const int s = g & 3;
    const unsigned q0 = __ldcs(reinterpret_cast<const unsigned*>(blk + 4 + s * 8));
    const unsigned q1 = __ldcs(reinterpret_cast<const unsigned*>(blk + 8 + s * 8));
    const float scale = ue4m3_to_f32(__ldcs(blk + s));
    // One code per byte: the low nibbles of the first/second word are values
    // 0..3 / 4..7 and the high nibbles values 8..11 / 12..15.
    const unsigned codes[4] = {q0 & 0x0F0F0F0Fu, q1 & 0x0F0F0F0Fu,
                               (q0 >> 4) & 0x0F0F0F0Fu, (q1 >> 4) & 0x0F0F0F0Fu};
    float part[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const unsigned v = codes[c];
        float a = values[v & 0xFu] * xv[4 * c + 0];
        a = fmaf(values[(v >> 8) & 0xFu], xv[4 * c + 1], a);
        a = fmaf(values[(v >> 16) & 0xFu], xv[4 * c + 2], a);
        a = fmaf(values[v >> 24], xv[4 * c + 3], a);
        part[c] = a;
    }
    return fmaf((part[0] + part[1]) + (part[2] + part[3]), scale, acc);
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

__device__ float situ(float gate, float up, float beta, float linear_beta) {
    const float gate_cap = beta * tanhf(gate / beta);
    const float up_cap = linear_beta * tanhf(up / linear_beta);
    return (gate_cap * sigmoid(gate)) * up_cap;
}

template <bool Nvfp4>
__global__ void project_gate_up(MoeExpertAccess access, const float* x, float beta, float linear_beta,
                                MoeWorkspace w, float* gate_up_trace) {
    __shared__ float values[kNvfp4Sub];
    if constexpr (Nvfp4) {
        if (threadIdx.x < kNvfp4Sub) values[threadIdx.x] = kNvfp4Values[threadIdx.x];
        __syncthreads();
    }
    const int token = blockIdx.y;
    const int route = token * kMoeTop + blockIdx.z;
    const int row = blockIdx.x * kWarps + threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    const auto expert = expert_at<Nvfp4>(access, w.ids, route);
    if (access.selected && (!expert.gate_up || !expert.down)) return;
    x += token * kMoeHidden;
    constexpr int stride = row_bytes<Nvfp4, true>();
    const auto* gate = static_cast<const unsigned char*>(expert.gate_up) + row * stride;
    const auto* up = gate + kMoeIntermediate * stride;
    float g[1]{}, u[1]{};
    if constexpr (Nvfp4) {
#pragma unroll 2
        for (int c = lane; c < kMoeHidden / kNvfp4Sub; c += kWarp) {
            float v[kNvfp4Sub];
            nvfp4_load_x<true>(x, c, v);
            g[0] = nvfp4_apply(gate, c, v, values, g[0]);
            u[0] = nvfp4_apply(up, c, v, values, u[0]);
        }
    } else {
        q5_row_partial(reinterpret_cast<const GgmlBlockQ5_K*>(gate), x, kMoeHidden, lane, g);
        q5_row_partial(reinterpret_cast<const GgmlBlockQ5_K*>(up), x, kMoeHidden, lane, u);
    }
    const float gate_dot = warp_sum(g[0]);
    const float up_dot = warp_sum(u[0]);
    if (lane == 0) {
        const float scale = Nvfp4 ? expert.gate_up_scale : 1.0F;
        const float g_scaled = gate_dot * scale;
        const float u_scaled = up_dot * scale;
        if (gate_up_trace) {
            float* trace = gate_up_trace + route * (2 * kMoeIntermediate) + row;
            trace[0] = g_scaled;
            trace[kMoeIntermediate] = u_scaled;
        }
        w.situ[route * kMoeIntermediate + row] = situ(g_scaled, u_scaled, beta, linear_beta);
    }
}

template <bool Nvfp4>
__global__ void project_down(MoeExpertAccess access, MoeWorkspace w) {
    __shared__ float values[kNvfp4Sub];
    if constexpr (Nvfp4) {
        if (threadIdx.x < kNvfp4Sub) values[threadIdx.x] = kNvfp4Values[threadIdx.x];
        __syncthreads();
    }
    const int route = blockIdx.y * kMoeTop + blockIdx.z;
    const int row = blockIdx.x * kWarps + threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    const auto expert = expert_at<Nvfp4>(access, w.ids, route);
    if (access.selected && (!expert.gate_up || !expert.down)) return;
    const float* x = w.situ + route * kMoeIntermediate;
    const auto* weight = static_cast<const unsigned char*>(expert.down) + row * row_bytes<Nvfp4, false>();
    float acc[1]{};
    if constexpr (Nvfp4) {
#pragma unroll 2
        for (int c = lane; c < kMoeIntermediate / kNvfp4Sub; c += kWarp) {
            float v[kNvfp4Sub];
            nvfp4_load_x<true>(x, c, v);
            acc[0] = nvfp4_apply(weight, c, v, values, acc[0]);
        }
    } else {
        q8_row_partial(reinterpret_cast<const GgmlBlockQ8_0*>(weight), x, kMoeIntermediate, lane, acc);
    }
    const float dot = warp_sum(acc[0]);
    if (lane == 0) w.down[route * kMoeHidden + row] = dot * (Nvfp4 ? expert.down_scale : 1.0F);
}
