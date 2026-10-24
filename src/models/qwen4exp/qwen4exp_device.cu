// Qwen4-Exp device kernels (SM75+). See qwen4exp_device.hpp for contracts.
//
// Turing has no BF16/FP8/FP4 arithmetic, so every weight format is decoded
// in registers with exact bit manipulation into FP16 (all E4M3 and E2M1 values
// are exactly representable in FP16), converted to FP32, and accumulated in
// FP32. Activations stay FP32 end to end.

#include "strata/models/qwen4exp/qwen4exp_device.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <string>

namespace strata::qwen4exp::dev {
namespace {

thread_local std::string g_last_error;

inline cudaStream_t S(Stream s) { return static_cast<cudaStream_t>(s); }

bool ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    g_last_error = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

inline int ceil_div(long long a, long long b) { return static_cast<int>((a + b - 1) / b); }

// ------------------------------------------------------------- decoders --
__device__ __forceinline__ float bf16_to_f32(unsigned short b) {
    return __uint_as_float(static_cast<unsigned>(b) << 16);
}
__device__ __forceinline__ float2 half2_bits_to_float2(unsigned bits) {
    __half2 h = *reinterpret_cast<__half2*>(&bits);
    return __half22float2(h);
}
// Two E4M3 bytes (low byte -> .x) placed in the low 16 bits of v. Returns the
// values multiplied by 2^-8 (the FP16 exponent bias differs by 8).
__device__ __forceinline__ float2 e4m3x2_scaled(unsigned v) {
    const unsigned bits = ((v & 0x80u) << 8) | ((v & 0x7fu) << 7) |
                          ((v & 0x8000u) << 16) | ((v & 0x7f00u) << 15);
    return half2_bits_to_float2(bits);
}
__device__ __forceinline__ float e4m3_to_f32(unsigned char b) {
    const unsigned short bits = static_cast<unsigned short>(((b & 0x80u) << 8) | ((b & 0x7fu) << 7));
    return __half2float(__ushort_as_half(bits)) * 256.0f;
}
// Two E2M1 nibbles in the low byte of v (low nibble -> .x). Returns values
// multiplied by 2^-14.
__device__ __forceinline__ float2 e2m1x2_scaled(unsigned v) {
    const unsigned bits = ((v & 0x8u) << 12) | ((v & 0x7u) << 9) |
                          ((v & 0x80u) << 24) | ((v & 0x70u) << 21);
    return half2_bits_to_float2(bits);
}
__device__ __forceinline__ float e8m0_to_f32(unsigned char e) {
    return e == 0 ? 5.877471754111438e-39f : __uint_as_float(static_cast<unsigned>(e) << 23);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.0f + __expf(-x)); }

// Block-wide sum for blockDim.x <= 1024; `red` needs 32 floats.
__device__ float block_sum(float v, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float t = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0f;
    if (warp == 0) t = warp_sum(t);
    if (threadIdx.x == 0) red[0] = t;
    __syncthreads();
    const float r = red[0];
    __syncthreads();
    return r;
}

// Weight row decoders: each "chunk" is one 16-byte load (plus its scales).
// load() issues the global reads; decode() is pure ALU, so callers can issue
// several loads before consuming any (memory-level parallelism).
struct RawChunk { uint4 q; unsigned s; };
struct DecMxfp8 {
    static constexpr int kChunk = 16;
    const unsigned char* w; const unsigned char* s; int K;
    __device__ __forceinline__ RawChunk load(int n, int c) const {
        RawChunk r;
        r.q = __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(n) * K) + c);
        r.s = __ldg(s + static_cast<size_t>(n) * (K / 32) + (c >> 1));
        return r;
    }
    __device__ __forceinline__ void decode(const RawChunk& r, float* out) const {
        const float sc = e8m0_to_f32(static_cast<unsigned char>(r.s)) * 256.0f;
        const unsigned words[4] = {r.q.x, r.q.y, r.q.z, r.q.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 a = e4m3x2_scaled(words[i] & 0xffffu);
            const float2 b = e4m3x2_scaled(words[i] >> 16);
            out[4 * i + 0] = a.x * sc; out[4 * i + 1] = a.y * sc;
            out[4 * i + 2] = b.x * sc; out[4 * i + 3] = b.y * sc;
        }
    }
};
struct DecBf16 {
    static constexpr int kChunk = 8;
    const unsigned short* w; int K;
    __device__ __forceinline__ RawChunk load(int n, int c) const {
        RawChunk r;
        r.q = __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(n) * K) + c);
        r.s = 0;
        return r;
    }
    __device__ __forceinline__ void decode(const RawChunk& r, float* out) const {
        const unsigned words[4] = {r.q.x, r.q.y, r.q.z, r.q.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[2 * i] = __uint_as_float(words[i] << 16);
            out[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
        }
    }
};
// E2M1 -> FP32 without conversions: every E2M1 magnitude is an exact BF16
// whose low byte is 0, so two PRMT byte lookups (high byte, low byte of the
// BF16 pattern) per four codes, a PRMT interleave, and a sign OR give exact
// FP32 bit patterns. Values are unscaled; the group scale is applied to the
// partial dot product.
__device__ __forceinline__ void e2m1x8_to_f32(unsigned v, float* out) {
    // magnitude code -> BF16 high / low byte
    constexpr unsigned kHiLo = 0x3F3F3F00u, kHiHi = 0x40404040u;  // codes 0-3 | 4-7
    constexpr unsigned kLoLo = 0xC0800000u, kLoHi = 0xC0804000u;
    const unsigned mag = v & 0x77777777u;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const unsigned sel = (mag >> (16 * half)) & 0xffffu;
        const unsigned sg = (v >> (16 * half)) & 0x8888u;
        const unsigned hi = __byte_perm(kHiLo, kHiHi, sel);
        const unsigned lo = __byte_perm(kLoLo, kLoHi, sel);
        unsigned w01 = __byte_perm(lo, hi, 0x5140u);
        unsigned w23 = __byte_perm(lo, hi, 0x7362u);
        w01 |= ((sg & 0x8u) << 12) | ((sg & 0x80u) << 24);
        w23 |= ((sg & 0x800u) << 4) | ((sg & 0x8000u) << 16);
        out[4 * half + 0] = __uint_as_float(w01 << 16);
        out[4 * half + 1] = __uint_as_float(w01 & 0xffff0000u);
        out[4 * half + 2] = __uint_as_float(w23 << 16);
        out[4 * half + 3] = __uint_as_float(w23 & 0xffff0000u);
    }
}

struct DecNvfp4 {
    static constexpr int kChunk = 32;
    const unsigned char* w; const unsigned char* s; float g; int K;
    __device__ __forceinline__ RawChunk load(int n, int c) const {
        RawChunk r;
        r.q = __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(n) * (K / 2)) + c);
        r.s = __ldg(reinterpret_cast<const unsigned short*>(s + static_cast<size_t>(n) * (K / 16)) + c);
        return r;
    }
    __device__ __forceinline__ void scales(const RawChunk& r, float& s0, float& s1) const {
        const float2 sc2 = e4m3x2_scaled(r.s);
        s0 = sc2.x * g * 256.0f;
        s1 = sc2.y * g * 256.0f;
    }
    // Unscaled magnitudes for the 32 values of the chunk.
    __device__ __forceinline__ void decode_raw(const RawChunk& r, float* out) const {
        e2m1x8_to_f32(r.q.x, out);
        e2m1x8_to_f32(r.q.y, out + 8);
        e2m1x8_to_f32(r.q.z, out + 16);
        e2m1x8_to_f32(r.q.w, out + 24);
    }
    __device__ __forceinline__ void decode(const RawChunk& r, float* out) const {
        float s0, s1;
        scales(r, s0, s1);
        decode_raw(r, out);
#pragma unroll
        for (int i = 0; i < 16; ++i) { out[i] *= s0; out[16 + i] *= s1; }
    }
};

// Dot of one decoded chunk with x[base .. base+CH).
template <int CH>
__device__ __forceinline__ float chunk_dot(const float* wv, const float* __restrict__ xp) {
    const float4* x4 = reinterpret_cast<const float4*>(xp);
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < CH / 4; ++i) {
        const float4 xv = __ldg(x4 + i);
        a = fmaf(wv[4 * i], xv.x, a); a = fmaf(wv[4 * i + 1], xv.y, a);
        a = fmaf(wv[4 * i + 2], xv.z, a); a = fmaf(wv[4 * i + 3], xv.w, a);
    }
    return a;
}

// NVFP4 chunk dot: raw magnitudes against x, one scale per 16 values.
__device__ __forceinline__ float nvfp4_chunk_dot(const DecNvfp4& dec, const RawChunk& r, const float* wv,
                                                 const float* __restrict__ xp) {
    float s0, s1;
    dec.scales(r, s0, s1);
    const float4* x4 = reinterpret_cast<const float4*>(xp);
    float a = 0.0f, b = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 xv = __ldg(x4 + i);
        a = fmaf(wv[4 * i], xv.x, a); a = fmaf(wv[4 * i + 1], xv.y, a);
        a = fmaf(wv[4 * i + 2], xv.z, a); a = fmaf(wv[4 * i + 3], xv.w, a);
    }
#pragma unroll
    for (int i = 4; i < 8; ++i) {
        const float4 xv = __ldg(x4 + i);
        b = fmaf(wv[4 * i], xv.x, b); b = fmaf(wv[4 * i + 1], xv.y, b);
        b = fmaf(wv[4 * i + 2], xv.z, b); b = fmaf(wv[4 * i + 3], xv.w, b);
    }
    return a * s0 + b * s1;
}

template <int LPR>
__device__ __forceinline__ float group_sum(float v) {
#pragma unroll
    for (int o = LPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---------------------------------------------------------------- linear --
// A warp serves 32/LPR rows; the LPR lanes of a row stride its chunks, U
// chunk loads in flight per lane. MT tokens per pass.
template <class Dec, int LPR, int MT, int U>
__global__ void __launch_bounds__(256) k_gemv(Dec dec, const float* __restrict__ x, int ldx,
                                              float* __restrict__ y, int ldy, int N, int K,
                                              int M, int accumulate) {
    constexpr int CH = Dec::kChunk;
    constexpr int RPW = 32 / LPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sub = lane / LPR, gl = lane % LPR;
    const int n = (blockIdx.x * 8 + warp) * RPW + sub;
    const bool valid = n < N;
    const int nn = valid ? n : 0;
    const int chunks = K / CH;
    for (int m0 = 0; m0 < M; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[t] = 0.0f;
        for (int c0 = gl; c0 < chunks; c0 += LPR * U) {
            RawChunk raw[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int c = c0 + u * LPR;
                if (c < chunks) raw[u] = dec.load(nn, c);
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int c = c0 + u * LPR;
                if (c < chunks) {
                    float wv[CH];
                    dec.decode(raw[u], wv);
#pragma unroll
                    for (int t = 0; t < MT; ++t)
                        if (m0 + t < M)
                            acc[t] += chunk_dot<CH>(wv, x + static_cast<size_t>(m0 + t) * ldx + static_cast<size_t>(c) * CH);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            const float v = group_sum<LPR>(acc[t]);
            if (gl == 0 && valid && m0 + t < M) {
                float* dst = y + static_cast<size_t>(m0 + t) * ldy + n;
                *dst = accumulate ? *dst + v : v;
            }
        }
    }
}


// ---------------------------------------------------------------- tiled gemm --
// Y[m, n] (+)= sum_k X[m, k] W[n, k] for many tokens. Block tile 64 rows x 64
// tokens, K step 32; each weight chunk is decoded once per tile into shared
// memory (transposed, so the inner loop reads consecutive floats). 256 threads,
// 4 x 4 outputs each. FP32 accumulation.
template <class Dec>
__global__ void __launch_bounds__(256) k_gemm_tiled(Dec dec, const float* __restrict__ x, int ldx,
                                                    float* __restrict__ y, int ldy, int N, int K,
                                                    int M, int accumulate) {
    constexpr int TN = 64, TM = 64, TK = 32, CH = Dec::kChunk;
    constexpr int CPR = TK / CH > 0 ? TK / CH : 1;   // chunks per row per k-step (CH <= 32)
    __shared__ float ws[TK][TN + 4];
    __shared__ float xs[TK][TM + 4];
    const int n0 = blockIdx.x * TN, m0 = blockIdx.y * TM;
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TK) {
        // weights: TN rows x CPR chunks
        for (int t = threadIdx.x; t < TN * CPR; t += 256) {
            const int r = t / CPR, cc = t % CPR;
            const int n = n0 + r;
            float wv[CH];
            if (n < N) {
                dec.decode(dec.load(n, (k0 / CH) + cc), wv);
            } else {
#pragma unroll
                for (int i = 0; i < CH; ++i) wv[i] = 0.0f;
            }
#pragma unroll
            for (int i = 0; i < CH; ++i) ws[cc * CH + i][r] = wv[i];
        }
        // activations: TM tokens x TK values
        for (int t = threadIdx.x; t < TM * (TK / 4); t += 256) {
            const int mm = t / (TK / 4), q = t % (TK / 4);
            const int m = m0 + mm;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (m < M) v = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * ldx + k0) + q);
            xs[q * 4 + 0][mm] = v.x; xs[q * 4 + 1][mm] = v.y; xs[q * 4 + 2][mm] = v.z; xs[q * 4 + 3][mm] = v.w;
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < TK; ++k) {
            const float4 wa = *reinterpret_cast<const float4*>(&ws[k][ty * 4]);
            const float4 xa = *reinterpret_cast<const float4*>(&xs[k][tx * 4]);
            const float wr[4] = {wa.x, wa.y, wa.z, wa.w};
            const float xr[4] = {xa.x, xa.y, xa.z, xa.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(wr[i], xr[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int m = m0 + tx * 4 + j;
        if (m >= M) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int n = n0 + ty * 4 + i;
            if (n >= N) continue;
            float* dst = y + static_cast<size_t>(m) * ldy + n;
            *dst = accumulate ? *dst + acc[i][j] : acc[i][j];
        }
    }
}

template <class Dec>
void launch_gemm_tiled(const Dec& dec, const float* x, int ldx, float* y, int ldy, int N, int K, int M, bool acc,
                       cudaStream_t st) {
    const dim3 grid((N + 63) / 64, (M + 63) / 64);
    k_gemm_tiled<Dec><<<grid, 256, 0, st>>>(dec, x, ldx, y, ldy, N, K, M, acc ? 1 : 0);
}

template <class Dec, int LPR>
void launch_gemv_lpr(const Dec& dec, const float* x, int ldx, float* y, int ldy, int N, int K, int M,
                     bool acc, cudaStream_t st) {
    constexpr int RPB = 8 * (32 / LPR);
    const dim3 grid((N + RPB - 1) / RPB);
    const int a = acc ? 1 : 0;
    if (M == 1)
        k_gemv<Dec, LPR, 1, 4><<<grid, 256, 0, st>>>(dec, x, ldx, y, ldy, N, K, M, a);
    else if (M == 2)
        k_gemv<Dec, LPR, 2, 2><<<grid, 256, 0, st>>>(dec, x, ldx, y, ldy, N, K, M, a);
    else
        k_gemv<Dec, LPR, 4, 2><<<grid, 256, 0, st>>>(dec, x, ldx, y, ldy, N, K, M, a);
}

template <class Dec>
void launch_gemv(const Dec& dec, const float* x, int ldx, float* y, int ldy, int N, int K, int M,
                 bool acc, cudaStream_t st) {
    // Many tokens: tile so each weight is decoded once per 64 tokens. K must
    // be a multiple of the 32-wide k step (all model shapes are).
    if (M >= 16 && K % 32 == 0 && ((N + 63) / 64) * ((M + 63) / 64) >= 24) {
        launch_gemm_tiled(dec, x, ldx, y, ldy, N, K, M, acc, st);
        return;
    }
    const int chunks = K / Dec::kChunk;
    // Few chunks per row: share a warp between rows so lanes are not idle.
    if (chunks <= 24)
        launch_gemv_lpr<Dec, 8>(dec, x, ldx, y, ldy, N, K, M, acc, st);
    else if (chunks <= 64)
        launch_gemv_lpr<Dec, 16>(dec, x, ldx, y, ldy, N, K, M, acc, st);
    else
        launch_gemv_lpr<Dec, 32>(dec, x, ldx, y, ldy, N, K, M, acc, st);
}

}  // namespace

namespace {

// ---------------------------------------------------------- elementwise --
__global__ void k_bf16_rows(const unsigned short* __restrict__ src, float* __restrict__ dst, int M,
                            int D, int R) {
    const long long total = static_cast<long long>(M) * D;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int m = static_cast<int>(i / D), d = static_cast<int>(i % D);
        const float v = bf16_to_f32(src[i]);
        for (int r = 0; r < R; ++r) dst[static_cast<size_t>(m) * D * R + static_cast<size_t>(r) * D + d] = v;
    }
}

// grid (groups, tokens), block 256
__global__ void k_rms_norm(const float* __restrict__ x, int ldx, float* __restrict__ y, int ldy,
                           const void* __restrict__ w, int wkind, int one_plus, int D, float eps) {
    __shared__ float red[32];
    const int g = blockIdx.x, m = blockIdx.y;
    const float* xr = x + static_cast<size_t>(m) * ldx + static_cast<size_t>(g) * D;
    float* yr = y + static_cast<size_t>(m) * ldy + static_cast<size_t>(g) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { const float v = xr[d]; ss += v * v; }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const int wi = g * D + d;
        float wv = wkind == 0 ? static_cast<const float*>(w)[wi]
                              : bf16_to_f32(static_cast<const unsigned short*>(w)[wi]);
        if (one_plus) wv += 1.0f;
        yr[d] = xr[d] * inv * wv;
    }
}

__global__ void k_silu_scaled(float* x, int ld, int M, int W, float pre) {
    const long long total = static_cast<long long>(M) * W;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int m = static_cast<int>(i / W), j = static_cast<int>(i % W);
        float* p = x + static_cast<size_t>(m) * ld + j;
        *p = siluf_(*p * pre);
    }
}

__global__ void k_hc_mix(const float* __restrict__ up, const float* __restrict__ normed,
                         float* __restrict__ mixed, int M, int D, int HC) {
    const long long total = static_cast<long long>(M) * D;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int m = static_cast<int>(i / D), d = static_cast<int>(i % D);
        float acc = 0.0f;
        for (int s = 0; s < HC; ++s) {
            const size_t o = static_cast<size_t>(m) * HC * D + static_cast<size_t>(s) * D + d;
            acc += sigmoidf_(up[o]) * normed[o];
        }
        mixed[i] = acc / static_cast<float>(HC);
    }
}

__global__ void k_hc_injection(float* raw, int total, int HC) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) raw[i] = 2.0f * sigmoidf_(raw[i] / static_cast<float>(HC));
}

__global__ void k_hc_combine(float* __restrict__ hidden, const float* __restrict__ block,
                             const float* __restrict__ inj, int M, int D, int HC) {
    const long long total = static_cast<long long>(M) * HC * D;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int m = static_cast<int>(i / (static_cast<long long>(HC) * D));
        const int r = static_cast<int>(i % (static_cast<long long>(HC) * D));
        const int s = r / D, d = r % D;
        hidden[i] += block[static_cast<size_t>(m) * D + d] * inj[m * HC + s];
    }
}

// ------------------------------------------------------- gated deltanet --
// One thread per channel; sequential over tokens.
__global__ void k_gdn_conv(float* x, int ldx, float* state, const unsigned short* __restrict__ w,
                           int M, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = state[c * 3 + 0], s1 = state[c * 3 + 1], s2 = state[c * 3 + 2];
    const float w0 = bf16_to_f32(w[c * 4 + 0]), w1 = bf16_to_f32(w[c * 4 + 1]);
    const float w2 = bf16_to_f32(w[c * 4 + 2]), w3 = bf16_to_f32(w[c * 4 + 3]);
    for (int m = 0; m < M; ++m) {
        float* p = x + static_cast<size_t>(m) * ldx + c;
        const float v = *p;
        const float o = w0 * s0 + w1 * s1 + w2 * s2 + w3 * v;
        s0 = s1; s1 = s2; s2 = v;
        *p = siluf_(o);
    }
    state[c * 3 + 0] = s0; state[c * 3 + 1] = s1; state[c * 3 + 2] = s2;
}

// grid (tokens), block 256. Normalizes 2*Hk heads of q,k and computes g, beta.
__global__ void k_gdn_prepare(float* qkv, int ld, const float* __restrict__ a,
                              const float* __restrict__ b, int ldab,
                              const unsigned short* __restrict__ a_log,
                              const unsigned short* __restrict__ dt_bias, float* g, float* beta,
                              int Hk, int Hv, int dk) {
    const int m = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    float* row = qkv + static_cast<size_t>(m) * ld;
    const float qscale = rsqrtf(static_cast<float>(dk));
    for (int h = warp; h < 2 * Hk; h += nw) {
        float* p = row + static_cast<size_t>(h) * dk;
        float ss = 0.0f;
        for (int d = lane; d < dk; d += 32) ss += p[d] * p[d];
        ss = warp_sum(ss);
        float inv = rsqrtf(ss + 1e-6f);
        if (h < Hk) inv *= qscale;
        for (int d = lane; d < dk; d += 32) p[d] *= inv;
    }
    for (int h = threadIdx.x; h < Hv; h += blockDim.x) {
        const float av = a[static_cast<size_t>(m) * ldab + h] + bf16_to_f32(dt_bias[h]);
        const float sp = av > 20.0f ? av : log1pf(__expf(av));
        g[m * Hv + h] = -__expf(bf16_to_f32(a_log[h])) * sp;
        beta[m * Hv + h] = sigmoidf_(b[static_cast<size_t>(m) * ldab + h]);
    }
}

// grid (Hv, dv/32), block 128. Thread (v = t/4, g = t%4) keeps
// S[h][32g .. 32g+31][v0+v] in registers; the dot products over k reduce
// across the 4 g-lanes with two shuffles.
__global__ void __launch_bounds__(128) k_gdn_recurrence(const float* __restrict__ qkv, int ld,
                                                        const float* __restrict__ g,
                                                        const float* __restrict__ beta,
                                                        float* state, float* out, int ldo, int M,
                                                        int Hk, int Hv, int dk, int dv) {
    const int h = blockIdx.x, v0 = blockIdx.y * 32;
    const int vl = threadIdx.x >> 2, gi = threadIdx.x & 3;
    const int kh = h / (Hv / Hk);
    __shared__ float qs[2][128], ks[2][128];
    float s[32];
    float* sp = state + static_cast<size_t>(h) * dk * dv + v0 + vl;
#pragma unroll
    for (int i = 0; i < 32; ++i) s[i] = sp[static_cast<size_t>(gi * 32 + i) * dv];
    const int key_dim_total = Hk * dk;
    for (int m = 0; m < M; ++m) {
        const float* row = qkv + static_cast<size_t>(m) * ld;
        const int b = m & 1;
        qs[b][threadIdx.x] = row[kh * dk + threadIdx.x];
        ks[b][threadIdx.x] = row[key_dim_total + kh * dk + threadIdx.x];
        __syncthreads();
        const float decay = __expf(g[m * Hv + h]);
        const float bt = beta[m * Hv + h];
        const float vv = row[2 * key_dim_total + h * dv + v0 + vl];
        float kv = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) { s[i] *= decay; kv = fmaf(s[i], ks[b][gi * 32 + i], kv); }
        kv += __shfl_xor_sync(0xffffffffu, kv, 1);
        kv += __shfl_xor_sync(0xffffffffu, kv, 2);
        const float delta = (vv - kv) * bt;
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) { s[i] = fmaf(ks[b][gi * 32 + i], delta, s[i]); o = fmaf(s[i], qs[b][gi * 32 + i], o); }
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        if (gi == 0) out[static_cast<size_t>(m) * ldo + h * dv + v0 + vl] = o;
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) sp[static_cast<size_t>(gi * 32 + i) * dv] = s[i];
}

// grid (heads, tokens), block 128 (dimension <= 128*k)
__global__ void k_gdn_norm_gate(float* out, int ldo, const float* __restrict__ z, int ldz,
                                const unsigned short* __restrict__ w, int D, float eps,
                                int sigmoid_gate) {
    __shared__ float red[32];
    const int h = blockIdx.x, m = blockIdx.y;
    float* o = out + static_cast<size_t>(m) * ldo + static_cast<size_t>(h) * D;
    const float* zz = z + static_cast<size_t>(m) * ldz + static_cast<size_t>(h) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) ss += o[d] * o[d];
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float gv = sigmoid_gate ? sigmoidf_(zz[d]) : siluf_(zz[d]);
        o[d] = o[d] * inv * bf16_to_f32(w[d]) * gv;
    }
}

// -------------------------------------------------------------- attention --
__device__ __forceinline__ unsigned short f32_to_bf16_rn(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return static_cast<unsigned short>(u >> 16);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<unsigned short>(u >> 16);
}

// Applies NeoX rotate-half RoPE to p[0..rot) at `position` (inv_freq over rot dims).
__device__ void rope_inplace(float* p, int rot, int position, float theta) {
    const int half = rot / 2;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float inv_freq = powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rot));
        const float ang = static_cast<float>(position) * inv_freq;
        float sn, cs;
        sincosf(ang, &sn, &cs);
        const float x1 = p[i], x2 = p[i + half];
        p[i] = x1 * cs - x2 * sn;
        p[i + half] = x2 * cs + x1 * sn;
    }
}

// grid (Hq + Hkv, tokens), block 256 (hd 256)
__global__ void k_attention_prepare(const float* __restrict__ qg, const float* __restrict__ kin,
                                    const float* __restrict__ vin,
                                    const unsigned short* __restrict__ qn,
                                    const unsigned short* __restrict__ kn, int Hq, int Hkv,
                                    int hd, int rot, float theta, float eps, int position0,
                                    float* q_out, unsigned short* kc, unsigned short* vc) {
    __shared__ float buf[512];
    __shared__ float red[32];
    const int h = blockIdx.x, m = blockIdx.y;
    const int pos = position0 + m;
    const bool is_q = h < Hq;
    const float* src = is_q ? qg + static_cast<size_t>(m) * Hq * 2 * hd + static_cast<size_t>(h) * 2 * hd
                            : kin + static_cast<size_t>(m) * Hkv * hd + static_cast<size_t>(h - Hq) * hd;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) { const float v = src[d]; buf[d] = v; ss += v * v; }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / static_cast<float>(hd) + eps);
    const unsigned short* w = is_q ? qn : kn;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) buf[d] = buf[d] * inv * (1.0f + bf16_to_f32(w[d]));
    __syncthreads();
    rope_inplace(buf, rot, pos, theta);
    __syncthreads();
    if (is_q) {
        float* dst = q_out + static_cast<size_t>(m) * Hq * hd + static_cast<size_t>(h) * hd;
        for (int d = threadIdx.x; d < hd; d += blockDim.x) dst[d] = buf[d];
    } else {
        const int kh = h - Hq;
        unsigned short* kd = kc + (static_cast<size_t>(pos) * Hkv + kh) * hd;
        unsigned short* vd = vc + (static_cast<size_t>(pos) * Hkv + kh) * hd;
        const float* vs = vin + static_cast<size_t>(m) * Hkv * hd + static_cast<size_t>(kh) * hd;
        for (int d = threadIdx.x; d < hd; d += blockDim.x) {
            kd[d] = f32_to_bf16_rn(buf[d]);
            vd[d] = f32_to_bf16_rn(vs[d]);
        }
    }
}

// grid (Hq, tokens), block 256 = 8 warps; each lane owns 8 of hd=256 dims.
// Online softmax per warp over a strided subset of keys; merged at the end.
__global__ void __launch_bounds__(256) k_attention(const float* __restrict__ q,
                                                   const unsigned short* __restrict__ kc,
                                                   const unsigned short* __restrict__ vc,
                                                   const float* __restrict__ qg, int Hq, int Hkv,
                                                   int hd, int position0,
                                                   const int* __restrict__ selected, int sel_stride,
                                                   float* out) {
    const int h = blockIdx.x, m = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kvh = h / (Hq / Hkv);
    const int pos = position0 + m;
    const float scale = rsqrtf(static_cast<float>(hd));
    float qv[8];
    const float* qp = q + static_cast<size_t>(m) * Hq * hd + static_cast<size_t>(h) * hd + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = qp[i] * scale;
    float mx = -INFINITY, l = 0.0f, acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    const int count = selected ? sel_stride : pos + 1;
    const int* sel = selected ? selected + static_cast<size_t>(m) * sel_stride : nullptr;
    for (int j = warp; j < count; j += 8) {
        int row = j;
        if (sel) { row = sel[j]; if (row < 0) break; }
        const size_t off = (static_cast<size_t>(row) * Hkv + kvh) * hd + lane * 8;
        const uint4 kq = *reinterpret_cast<const uint4*>(kc + off);
        const unsigned kw[4] = {kq.x, kq.y, kq.z, kq.w};
        float d = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            d = fmaf(qv[2 * i], __uint_as_float(kw[i] << 16), d);
            d = fmaf(qv[2 * i + 1], __uint_as_float(kw[i] & 0xffff0000u), d);
        }
        d = warp_sum(d);
        const float nm = fmaxf(mx, d);
        const float corr = __expf(mx - nm);
        const float p = __expf(d - nm);
        l = l * corr + p;
        const uint4 vq = *reinterpret_cast<const uint4*>(vc + off);
        const unsigned vw[4] = {vq.x, vq.y, vq.z, vq.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[2 * i] = acc[2 * i] * corr + p * __uint_as_float(vw[i] << 16);
            acc[2 * i + 1] = acc[2 * i + 1] * corr + p * __uint_as_float(vw[i] & 0xffff0000u);
        }
        mx = nm;
    }
    __shared__ float s_m[8], s_l[8];
    __shared__ float s_acc[8][256];
    if (lane == 0) { s_m[warp] = mx; s_l[warp] = l; }
#pragma unroll
    for (int i = 0; i < 8; ++i) s_acc[warp][lane * 8 + i] = acc[i];
    __syncthreads();
    // merge: thread t handles dim t
    const int d = threadIdx.x;
    if (d < hd) {
        float gm = -INFINITY;
        for (int w = 0; w < 8; ++w) gm = fmaxf(gm, s_m[w]);
        float L = 0.0f, A = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (s_m[w] == -INFINITY) continue;
            const float c = __expf(s_m[w] - gm);
            L += s_l[w] * c;
            A += s_acc[w][d] * c;
        }
        const float gate = qg[static_cast<size_t>(m) * Hq * 2 * hd + static_cast<size_t>(h) * 2 * hd + hd + d];
        out[static_cast<size_t>(m) * Hq * hd + static_cast<size_t>(h) * hd + d] = (A / L) * sigmoidf_(gate);
    }
}

// ---------------------------------------------------------------- indexer --
// grid (tokens), block 128 (index_dim 128). Stores raw keys, and for every
// block completed by this token computes pooled -> k_layernorm -> rope.
// Must run with tokens processed in order: block b completes at token 4b+3
// whose raw key is written by the same launch; we serialize via a second pass.
__global__ void k_indexer_store_raw(const float* __restrict__ qk, int ld, int M, int position0,
                                    int nh, int dim, float* raw) {
    const int m = blockIdx.x;
    const float* src = qk + static_cast<size_t>(m) * ld + static_cast<size_t>(nh) * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x)
        raw[static_cast<size_t>(position0 + m) * dim + d] = src[d];
}
// grid (completed blocks), block 128
__global__ void k_indexer_pool(const float* __restrict__ raw, int first_block, int ratio, int dim,
                               int rot, float theta, const unsigned short* __restrict__ kn,
                               float eps, float* block_keys) {
    __shared__ float buf[256];
    __shared__ float red[32];
    const int b = first_block + blockIdx.x;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int r = 0; r < ratio; ++r) acc += raw[static_cast<size_t>(b * ratio + r) * dim + d];
        // the reference pools in F32 and rounds to the activation dtype (BF16)
        const float v = __uint_as_float(static_cast<unsigned>(f32_to_bf16_rn(acc / static_cast<float>(ratio))) << 16);
        buf[d] = v;
        ss += v * v;
    }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / static_cast<float>(dim) + eps);
    for (int d = threadIdx.x; d < dim; d += blockDim.x) buf[d] = buf[d] * inv * (1.0f + bf16_to_f32(kn[d]));
    __syncthreads();
    rope_inplace(buf, rot, b * ratio, theta);
    __syncthreads();
    for (int d = threadIdx.x; d < dim; d += blockDim.x) block_keys[static_cast<size_t>(b) * dim + d] = buf[d];
}

// grid (tokens), block 256. q heads normalized+roped in place, then scores
// for all complete blocks, then radix-style threshold select of the top
// block_topk and deterministic compaction in block order.
__device__ __forceinline__ unsigned float_key(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__global__ void __launch_bounds__(256) k_indexer_select(float* qk, int ld, int position0, int nh,
                                                        int dim, int ratio, int rot, float theta,
                                                        const unsigned short* __restrict__ qn,
                                                        float eps, const float* __restrict__ bk,
                                                        int topk, float* scores, int scores_stride,
                                                        int* selected, int sel_stride) {
    __shared__ float qs[4 * 128];
    __shared__ float red[32];
    __shared__ unsigned s_cnt;
    __shared__ int s_base;
    __shared__ int warp_tot[8];
    const int m = blockIdx.x;
    const int pos = position0 + m;
    const int n_visible = pos + 1;
    const int nb = n_visible / ratio;
    float* row = qk + static_cast<size_t>(m) * ld;
    // normalize + rope each query head (one at a time, whole block)
    for (int h = 0; h < nh; ++h) {
        float* p = qs + h * dim;
        float ss = 0.0f;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) { const float v = row[h * dim + d]; p[d] = v; ss += v * v; }
        ss = block_sum(ss, red);
        const float inv = rsqrtf(ss / static_cast<float>(dim) + eps);
        for (int d = threadIdx.x; d < dim; d += blockDim.x) p[d] = p[d] * inv * (1.0f + bf16_to_f32(qn[d]));
        __syncthreads();
        rope_inplace(p, rot, pos, theta);
        __syncthreads();
    }
    int* out = selected + static_cast<size_t>(m) * sel_stride;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float* sc = scores + static_cast<size_t>(m) * scores_stride;
    const float inv_sqrt = rsqrtf(static_cast<float>(dim));
    // scores: warp per block
    for (int b = warp; b < nb; b += 8) {
        const float* kb = bk + static_cast<size_t>(b) * dim;
        float tot = 0.0f;
        for (int h = 0; h < nh; ++h) {
            float d = 0.0f;
            for (int i = lane; i < dim; i += 32) d += qs[h * dim + i] * kb[i];
            d = warp_sum(d);
            tot += fmaxf(d, 0.0f);
        }
        if (lane == 0) sc[b] = tot * inv_sqrt;
    }
    __syncthreads();
    // threshold: largest T such that count(key >= T) >= topk (if nb > topk)
    unsigned thr = 0u;
    int need_eq = 0x7fffffff;
    if (nb > topk) {
        unsigned lo = 0u;  // count(key >= lo) >= topk holds
        for (int bit = 31; bit >= 0; --bit) {
            const unsigned cand = lo | (1u << bit);
            if (threadIdx.x == 0) s_cnt = 0u;
            __syncthreads();
            unsigned c = 0u;
            for (int b = threadIdx.x; b < nb; b += blockDim.x) c += float_key(sc[b]) >= cand ? 1u : 0u;
            atomicAdd(&s_cnt, c);
            __syncthreads();
            if (s_cnt >= static_cast<unsigned>(topk)) lo = cand;
            __syncthreads();
        }
        thr = lo;
        // count strictly greater
        if (threadIdx.x == 0) s_cnt = 0u;
        __syncthreads();
        unsigned c = 0u;
        for (int b = threadIdx.x; b < nb; b += blockDim.x) c += float_key(sc[b]) > thr ? 1u : 0u;
        atomicAdd(&s_cnt, c);
        __syncthreads();
        need_eq = topk - static_cast<int>(s_cnt);
        __syncthreads();
    }
    // deterministic compaction in block order; equal-to-threshold entries are
    // taken lowest index first until need_eq is met.
    if (threadIdx.x == 0) s_base = 0;
    int eq_taken_base = 0;
    __syncthreads();
    for (int b0 = 0; b0 < nb; b0 += blockDim.x) {
        const int b = b0 + threadIdx.x;
        int is_gt = 0, is_eq = 0;
        if (b < nb) {
            if (nb <= topk) is_gt = 1;
            else {
                const unsigned key = float_key(sc[b]);
                is_gt = key > thr;
                is_eq = key == thr;
            }
        }
        // exclusive scan of is_eq within the block
        unsigned eqmask = __ballot_sync(0xffffffffu, is_eq);
        int eq_rank_w = __popc(eqmask & ((1u << lane) - 1u));
        if (lane == 0) warp_tot[warp] = __popc(eqmask);
        __syncthreads();
        int eq_before = eq_taken_base;
        for (int w = 0; w < warp; ++w) eq_before += warp_tot[w];
        const int eq_rank = eq_before + eq_rank_w;
        int total_eq = 0;
        for (int w = 0; w < 8; ++w) total_eq += warp_tot[w];
        const int take = is_gt || (is_eq && eq_rank < need_eq);
        unsigned tmask = __ballot_sync(0xffffffffu, take);
        int t_rank_w = __popc(tmask & ((1u << lane) - 1u));
        __syncthreads();
        if (lane == 0) warp_tot[warp] = __popc(tmask);
        __syncthreads();
        int t_before = s_base;
        for (int w = 0; w < warp; ++w) t_before += warp_tot[w];
        int t_total = 0;
        for (int w = 0; w < 8; ++w) t_total += warp_tot[w];
        if (take) {
            const int slot = (t_before + t_rank_w) * ratio;
            for (int r = 0; r < ratio; ++r) out[slot + r] = b * ratio + r;
        }
        __syncthreads();
        if (threadIdx.x == 0) s_base += t_total;
        eq_taken_base += total_eq;
        __syncthreads();
    }
    const int base = s_base * ratio;
    // tail tokens (incomplete block), then -1 padding
    for (int i = threadIdx.x; i < sel_stride - base; i += blockDim.x) {
        const int t = nb * ratio + i;
        out[base + i] = t < n_visible ? t : -1;
    }
}

// -------------------------------------------------------------------- moe --
// One warp per token; each lane holds experts lane, lane+32, ... (E <= 1024).
// Softmax in FP32, then K rounds of warp argmax (lowest index wins ties).
__global__ void k_router_topk(const float* __restrict__ logits, int M, int E, int K, int* ids, float* wts) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= M) return;
    const float* lg = logits + static_cast<size_t>(warp) * E;
    float p[32];
    const int per = (E + 31) / 32;
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 32; ++i) if (i < per) { const int e = i * 32 + lane; p[i] = e < E ? lg[e] : -INFINITY; mx = fmaxf(mx, p[i]); }
    mx = warp_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) if (i < per) { const int e = i * 32 + lane; p[i] = e < E ? __expf(p[i] - mx) : 0.0f; sum += p[i]; }
    sum = warp_sum(sum);
    const float inv = 1.0f / sum;
    float chosen = 0.0f;
    float mine = 0.0f;
    for (int k = 0; k < K; ++k) {
        float best = -1.0f; int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 32; ++i)
            if (i < per) { const int e = i * 32 + lane; if (e < E && p[i] * inv > best) { best = p[i] * inv; bi = e; } }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        if ((bi & 31) == lane) {
#pragma unroll
            for (int i = 0; i < 32; ++i) if (i == (bi >> 5)) p[i] = -1.0f;
        }
        chosen += best;
        if (lane == k) mine = best;
        if (lane == 0) ids[warp * K + k] = bi;
    }
    if (lane < K) wts[warp * K + lane] = mine / chosen;
}

__global__ void k_silu_mul(const float* __restrict__ gu, int ldgu, float* __restrict__ h, int ldh,
                           int M, int I) {
    const long long total = static_cast<long long>(M) * I;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int m = static_cast<int>(i / I), j = static_cast<int>(i % I);
        const float g = gu[static_cast<size_t>(m) * ldgu + j];
        const float u = gu[static_cast<size_t>(m) * ldgu + I + j];
        h[static_cast<size_t>(m) * ldh + j] = siluf_(g) * u;
    }
}

__global__ void k_sigmoid_scale_rows(float* y, int ldy, const float* __restrict__ gate, int M, int W) {
    const long long total = static_cast<long long>(M) * W;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int m = static_cast<int>(i / W), j = static_cast<int>(i % W);
        y[static_cast<size_t>(m) * ldy + j] *= sigmoidf_(gate[m]);
    }
}

// Routed experts. A warp serves 32/LPR rows; for gate/up each row's gate and
// up chunks are fetched together. Entries of a group are processed MT at a
// time. grid (rows / (8 * 32/LPR), groups), block 256.
template <int LPR, int MT, int U>
__global__ void __launch_bounds__(256) k_moe_gate_up(const ExpertSlot* __restrict__ slots,
                                                     const int* __restrict__ gbeg,
                                                     const int* __restrict__ tok,
                                                     const float* __restrict__ x, int ldx,
                                                     float* __restrict__ h, int H, int I, int goff) {
    constexpr int RPW = 32 / LPR;
    const int grp = goff + blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sub = lane / LPR, gl = lane % LPR;
    const int j = (blockIdx.x * 8 + warp) * RPW + sub;
    const bool valid = j < I;
    const int jj = valid ? j : 0;
    const ExpertSlot sl = slots[grp];
    const DecNvfp4 dg{sl.gate_weight, sl.gate_scale, sl.gate_global, H};
    const DecNvfp4 du{sl.up_weight, sl.up_scale, sl.up_global, H};
    const int e0 = gbeg[grp], e1 = gbeg[grp + 1];
    const int chunks = H / 32;
    for (int eb = e0; eb < e1; eb += MT) {
        float ag[MT], au[MT];
        const float* xs[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            ag[t] = 0.0f; au[t] = 0.0f;
            xs[t] = x + static_cast<size_t>(eb + t < e1 ? tok[eb + t] : 0) * ldx;
        }
        const int nvalid = e1 - eb;
        for (int c0 = gl; c0 < chunks; c0 += U * LPR) {
            RawChunk rg[U], ru[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int c = c0 + u * LPR;
                if (c < chunks) { rg[u] = dg.load(jj, c); ru[u] = du.load(jj, c); }
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int c = c0 + u * LPR;
                if (c < chunks) {
                    float wv[32];
                    dg.decode_raw(rg[u], wv);
#pragma unroll
                    for (int t = 0; t < MT; ++t)
                        if (t < nvalid) ag[t] += nvfp4_chunk_dot(dg, rg[u], wv, xs[t] + c * 32);
                    du.decode_raw(ru[u], wv);
#pragma unroll
                    for (int t = 0; t < MT; ++t)
                        if (t < nvalid) au[t] += nvfp4_chunk_dot(du, ru[u], wv, xs[t] + c * 32);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            const float g = group_sum<LPR>(ag[t]);
            const float u = group_sum<LPR>(au[t]);
            if (gl == 0 && valid && eb + t < e1) h[static_cast<size_t>(eb + t) * I + j] = siluf_(g) * u;
        }
    }
}

template <int LPR, int MT>
__global__ void __launch_bounds__(256) k_moe_down(const ExpertSlot* __restrict__ slots,
                                                  const int* __restrict__ gbeg,
                                                  const float* __restrict__ rw,
                                                  const float* __restrict__ h,
                                                  float* __restrict__ partial, int H, int I, int goff) {
    constexpr int RPW = 32 / LPR;
    const int grp = goff + blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sub = lane / LPR, gl = lane % LPR;
    const int r = (blockIdx.x * 8 + warp) * RPW + sub;
    const bool valid = r < H;
    const int rr = valid ? r : 0;
    const ExpertSlot sl = slots[grp];
    const DecNvfp4 dd{sl.down_weight, sl.down_scale, sl.down_global, I};
    const int e0 = gbeg[grp], e1 = gbeg[grp + 1];
    const int chunks = I / 32;
    for (int eb = e0; eb < e1; eb += MT) {
        float acc[MT];
        const float* hs[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) { acc[t] = 0.0f; hs[t] = h + static_cast<size_t>(eb + t < e1 ? eb + t : eb) * I; }
        const int nvalid = e1 - eb;
        for (int c0 = gl; c0 < chunks; c0 += 2 * LPR) {
            RawChunk raw[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int c = c0 + u * LPR;
                if (c < chunks) raw[u] = dd.load(rr, c);
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int c = c0 + u * LPR;
                if (c < chunks) {
                    float wv[32];
                    dd.decode_raw(raw[u], wv);
#pragma unroll
                    for (int t = 0; t < MT; ++t)
                        if (t < nvalid) acc[t] += nvfp4_chunk_dot(dd, raw[u], wv, hs[t] + c * 32);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            const float v = group_sum<LPR>(acc[t]);
            if (gl == 0 && valid && eb + t < e1) partial[static_cast<size_t>(eb + t) * H + r] = v * rw[eb + t];
        }
    }
}


// Tiled routed experts for prefill: an expert's entries are processed 64 at a
// time with its weights decoded once per tile into shared memory.
// Gate/up: block tile 32 intermediate rows (gate and up) x 64 entries.
// grid (I/32, groups), block 256 (16 x 16 threads; 2 rows x 4 entries each).
__global__ void __launch_bounds__(256) k_moe_gate_up_tiled(const ExpertSlot* __restrict__ slots,
                                                           const int* __restrict__ gbeg,
                                                           const int* __restrict__ tok,
                                                           const float* __restrict__ x, int ldx,
                                                           float* __restrict__ h, int H, int I, int goff) {
    constexpr int TJ = 32, TE = 64, TK = 32;
    __shared__ float gs[TK][TJ + 4], us[TK][TJ + 4];
    __shared__ float xs[TK][TE + 4];
    __shared__ int trow[TE];
    const int grp = goff + blockIdx.y;
    const ExpertSlot sl = slots[grp];
    const DecNvfp4 dg{sl.gate_weight, sl.gate_scale, sl.gate_global, H};
    const DecNvfp4 du{sl.up_weight, sl.up_scale, sl.up_global, H};
    const int e0 = gbeg[grp], e1 = gbeg[grp + 1];
    const int j0 = blockIdx.x * TJ;
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;  // tx: entries (4 each), ty: rows (2 each)
    for (int eb = e0; eb < e1; eb += TE) {
        if (threadIdx.x < TE) trow[threadIdx.x] = eb + static_cast<int>(threadIdx.x) < e1 ? tok[eb + threadIdx.x] : -1;
        __syncthreads();
        float ag[2][4], au[2][4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int q = 0; q < 4; ++q) { ag[i][q] = 0.0f; au[i][q] = 0.0f; }
        for (int k0 = 0; k0 < H; k0 += TK) {
            if (threadIdx.x < 2 * TJ) {
                const int r = threadIdx.x % TJ;
                float wv[32];
                if (threadIdx.x >= TJ) {
                    du.decode(du.load(j0 + r, k0 / 32), wv);
#pragma unroll
                    for (int i = 0; i < 32; ++i) us[i][r] = wv[i];
                } else {
                    dg.decode(dg.load(j0 + r, k0 / 32), wv);
#pragma unroll
                    for (int i = 0; i < 32; ++i) gs[i][r] = wv[i];
                }
            }
            for (int t = threadIdx.x; t < TE * (TK / 4); t += 256) {
                const int ee = t / (TK / 4), qd = t % (TK / 4);
                const int row = trow[ee];
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (row >= 0) v = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * ldx + k0) + qd);
                xs[qd * 4 + 0][ee] = v.x; xs[qd * 4 + 1][ee] = v.y; xs[qd * 4 + 2][ee] = v.z; xs[qd * 4 + 3][ee] = v.w;
            }
            __syncthreads();
#pragma unroll 8
            for (int k = 0; k < TK; ++k) {
                const float4 xa = *reinterpret_cast<const float4*>(&xs[k][tx * 4]);
                const float xr[4] = {xa.x, xa.y, xa.z, xa.w};
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float g = gs[k][ty * 2 + i], u = us[k][ty * 2 + i];
#pragma unroll
                    for (int q = 0; q < 4; ++q) { ag[i][q] = fmaf(g, xr[q], ag[i][q]); au[i][q] = fmaf(u, xr[q], au[i][q]); }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int e = eb + tx * 4 + q;
            if (e >= e1) continue;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int j = j0 + ty * 2 + i;
                h[static_cast<size_t>(e) * I + j] = siluf_(ag[i][q]) * au[i][q];
            }
        }
        __syncthreads();
    }
}

// Down: block tile 64 hidden rows x 64 entries over K = I.
__global__ void __launch_bounds__(256) k_moe_down_tiled(const ExpertSlot* __restrict__ slots,
                                                        const int* __restrict__ gbeg,
                                                        const float* __restrict__ rw,
                                                        const float* __restrict__ h,
                                                        float* __restrict__ partial, int H, int I, int goff) {
    constexpr int TN = 64, TE = 64, TK = 32;
    __shared__ float ws[TK][TN + 4];
    __shared__ float xs[TK][TE + 4];
    const int grp = goff + blockIdx.y;
    const ExpertSlot sl = slots[grp];
    const DecNvfp4 dd{sl.down_weight, sl.down_scale, sl.down_global, I};
    const int e0 = gbeg[grp], e1 = gbeg[grp + 1];
    const int n0 = blockIdx.x * TN;
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    for (int eb = e0; eb < e1; eb += TE) {
        float acc[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][q] = 0.0f;
        for (int k0 = 0; k0 < I; k0 += TK) {
            if (threadIdx.x < TN) {
                float wv[32];
                dd.decode(dd.load(n0 + threadIdx.x, k0 / 32), wv);
#pragma unroll
                for (int i = 0; i < 32; ++i) ws[i][threadIdx.x] = wv[i];
            }
            for (int t = threadIdx.x; t < TE * (TK / 4); t += 256) {
                const int ee = t / (TK / 4), qd = t % (TK / 4);
                const int e = eb + ee;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (e < e1) v = *(reinterpret_cast<const float4*>(h + static_cast<size_t>(e) * I + k0) + qd);
                xs[qd * 4 + 0][ee] = v.x; xs[qd * 4 + 1][ee] = v.y; xs[qd * 4 + 2][ee] = v.z; xs[qd * 4 + 3][ee] = v.w;
            }
            __syncthreads();
#pragma unroll 8
            for (int k = 0; k < TK; ++k) {
                const float4 wa = *reinterpret_cast<const float4*>(&ws[k][ty * 4]);
                const float4 xa = *reinterpret_cast<const float4*>(&xs[k][tx * 4]);
                const float wr[4] = {wa.x, wa.y, wa.z, wa.w};
                const float xr[4] = {xa.x, xa.y, xa.z, xa.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int q = 0; q < 4; ++q) acc[i][q] = fmaf(wr[i], xr[q], acc[i][q]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int e = eb + tx * 4 + q;
            if (e >= e1) continue;
            const float w = rw[e];
#pragma unroll
            for (int i = 0; i < 4; ++i) partial[static_cast<size_t>(e) * H + n0 + ty * 4 + i] = acc[i][q] * w;
        }
    }
}

__global__ void k_moe_reduce(const float* __restrict__ partial, const int* __restrict__ entry_of,
                             int M, int K, int H, float* out) {
    const long long total = static_cast<long long>(M) * H;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int m = static_cast<int>(i / H), d = static_cast<int>(i % H);
        float acc = 0.0f;
        bool any = false;
        for (int k = 0; k < K; ++k) {
            const int e = entry_of[m * K + k];
            if (e >= 0) { acc += partial[static_cast<size_t>(e) * H + d]; any = true; }
        }
        if (any) out[i] += acc;
    }
}

struct Words { unsigned w[960]; };
__global__ void k_write_words(Words p, unsigned* dst, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = p.w[i];
}

// grid (rows/16 slabs), block 256
__global__ void k_csf_decode(const unsigned char* __restrict__ fixed, int R, int C,
                             unsigned char* __restrict__ out) {
    const int slab = blockIdx.x;
    const int W = 16 * (1 + C / 2);
    const unsigned char* sp = fixed + static_cast<size_t>(slab) * W;
    for (int i = threadIdx.x; i < 16 * C; i += blockDim.x) {
        const int rr = i / C, cc = i % C;
        const unsigned char byte = sp[16 + (i >> 1)];
        const int nib = (i & 1) ? (byte >> 4) : (byte & 15);
        out[static_cast<size_t>(slab * 16 + rr) * C + cc] = static_cast<unsigned char>(sp[rr] + nib);
    }
}
// Fused CSF expansion for one routed expert's three scale tensors.
// grid (slab groups, 3 projections), block 256. Each block expands its 16-row
// slabs, then applies the exceptions that fall in its rows (the exception list
// is sorted by position, validated at load).
struct CsfJob {
    const unsigned char* fixed[3];
    const unsigned* exc[3];
    unsigned char* out[3];
    int rows[3], cols[3], nexc[3];
};
__global__ void k_csf_expert(CsfJob job, int slabs_per_block) {
    const int p = blockIdx.y;
    const int R = job.rows[p], C = job.cols[p];
    const int slab0 = blockIdx.x * slabs_per_block;
    const int nslab = R / 16;
    if (slab0 >= nslab) return;
    const int slab1 = min(nslab, slab0 + slabs_per_block);
    const int W = 16 * (1 + C / 2);
    unsigned char* out = job.out[p];
    for (int sl = slab0; sl < slab1; ++sl) {
        const unsigned char* sp = job.fixed[p] + static_cast<size_t>(sl) * W;
        for (int i = threadIdx.x; i < 16 * C; i += blockDim.x) {
            const int rr = i / C, cc = i % C;
            const unsigned char byte = sp[16 + (i >> 1)];
            const int nib = (i & 1) ? (byte >> 4) : (byte & 15);
            out[static_cast<size_t>(sl * 16 + rr) * C + cc] = static_cast<unsigned char>(sp[rr] + nib);
        }
    }
    __syncthreads();
    const unsigned lo = static_cast<unsigned>(slab0 * 16 * C), hi = static_cast<unsigned>(slab1 * 16 * C);
    const unsigned* ex = job.exc[p];
    const int n = job.nexc[p];
    // lower bound of lo
    int a = 0, b = n;
    while (a < b) { const int mid = (a + b) >> 1; if ((ex[mid] & 0xffffffu) < lo) a = mid + 1; else b = mid; }
    for (int i = a + threadIdx.x; i < n; i += blockDim.x) {
        const unsigned e = ex[i];
        const unsigned pos = e & 0xffffffu;
        if (pos >= hi) break;
        out[pos] = static_cast<unsigned char>(e >> 24);
    }
}

__global__ void k_csf_exceptions(const unsigned* __restrict__ exc, int n, unsigned char* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[exc[i] & 0xffffffu] = static_cast<unsigned char>(exc[i] >> 24);
}

// -------------------------------------------------------------------- ple --
// grid (tokens*heads), block 64: row_bytes (80) bytes -> 2*row_bytes values
__global__ void k_ple_dequant(const unsigned char* __restrict__ rows, const unsigned char* __restrict__ sc,
                              float g, int RB, float* emb) {
    const int r = blockIdx.x;  // = m*heads + h, and emb is [m, heads*2RB] contiguous in r
    for (int b = threadIdx.x; b < RB; b += blockDim.x) {
        const unsigned v = rows[static_cast<size_t>(r) * RB + b];
        const float s = e4m3_to_f32(sc[static_cast<size_t>(r) * (RB / 8) + (b / 8)]) * g * 16384.0f;
        const float2 f = e2m1x2_scaled(v);
        emb[static_cast<size_t>(r) * 2 * RB + 2 * b] = f.x * s;
        emb[static_cast<size_t>(r) * 2 * RB + 2 * b + 1] = f.y * s;
    }
}

// grid (streams, tokens), block 256
__global__ void k_ple_gate(const float* __restrict__ kn, const float* __restrict__ qn,
                           const float* __restrict__ value, float* gated, int D, int HC) {
    __shared__ float red[32];
    const int s = blockIdx.x, m = blockIdx.y;
    const size_t base = static_cast<size_t>(m) * HC * D + static_cast<size_t>(s) * D;
    float acc = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) acc += kn[base + d] * qn[base + d];
    acc = block_sum(acc, red);
    float gt = acc / sqrtf(static_cast<float>(D));
    const float sgn = gt > 0.0f ? 1.0f : (gt < 0.0f ? -1.0f : 0.0f);
    gt = sqrtf(fmaxf(fabsf(gt), 1e-6f)) * sgn;
    const float sg = sigmoidf_(gt);
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        gated[base + d] = sg * value[static_cast<size_t>(m) * D + d];
}

// thread per channel, sequential over tokens; state [C][(K-1)*dil] oldest first
__global__ void k_ple_conv_add(const float* __restrict__ normed, const float* __restrict__ gated,
                               float* state, const unsigned short* __restrict__ w, int K, int dil,
                               int M, int C, float* hidden) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int L = (K - 1) * dil;  // 9
    float hist[16];
    for (int i = 0; i < L; ++i) hist[i] = state[static_cast<size_t>(c) * L + i];
    float wv[8];
    for (int j = 0; j < K; ++j) wv[j] = bf16_to_f32(w[c * K + j]);
    for (int m = 0; m < M; ++m) {
        const float x = normed[static_cast<size_t>(m) * C + c];
        // taps x[t - dil*(K-1-j)]; hist[L - dil*(K-1-j)] for j < K-1
        float o = wv[K - 1] * x;
        for (int j = 0; j < K - 1; ++j) o += wv[j] * hist[L - dil * (K - 1 - j)];
        for (int i = 0; i < L - 1; ++i) hist[i] = hist[i + 1];
        hist[L - 1] = x;
        hidden[static_cast<size_t>(m) * C + c] += gated[static_cast<size_t>(m) * C + c] + siluf_(o);
    }
    for (int i = 0; i < L; ++i) state[static_cast<size_t>(c) * L + i] = hist[i];
}

// ----------------------------------------------------------------- output --
__global__ void k_argmax(const float* __restrict__ logits, int V, int* out) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    const int m = blockIdx.x;
    const float* lg = logits + static_cast<size_t>(m) * V;
    float best = -INFINITY; int idx = 0x7fffffff;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float v = lg[i];
        if (v > best || (v == best && i < idx)) { best = v; idx = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = best; bi[threadIdx.x >> 5] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (blockDim.x >> 5); ++w)
            if (bv[w] > best || (bv[w] == best && bi[w] < idx)) { best = bv[w]; idx = bi[w]; }
        float b = bv[0]; int ix = bi[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w)
            if (bv[w] > b || (bv[w] == b && bi[w] < ix)) { b = bv[w]; ix = bi[w]; }
        out[m] = ix;
    }
}

inline int grid_for(long long n, int block = 256) {
    long long g = (n + block - 1) / block;
    if (g > 65535LL * 8) g = 65535LL * 8;
    if (g < 1) g = 1;
    return static_cast<int>(g);
}

}  // namespace

bool available() noexcept { return true; }
int device_count() noexcept {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

bool initialize(int device, std::string& error) {
    int count = 0;
    if (!ok(cudaGetDeviceCount(&count), "cudaGetDeviceCount")) { error = g_last_error; return false; }
    if (device < 0 || device >= count) { error = "CUDA device " + std::to_string(device) + " is not present"; return false; }
    if (!ok(cudaSetDevice(device), "cudaSetDevice")) { error = g_last_error; return false; }
    cudaDeviceProp p{};
    if (!ok(cudaGetDeviceProperties(&p, device), "cudaGetDeviceProperties")) { error = g_last_error; return false; }
    if (p.major * 10 + p.minor < 75) {
        error = std::string("Qwen4-Exp kernels require SM75 or newer; device is ") + p.name;
        return false;
    }
    // Probe that a kernel from this module can launch on this device (catches
    // an arch list that does not cover it).
    k_hc_injection<<<1, 32>>>(nullptr, 0, 1);
    if (!ok(cudaGetLastError(), "kernel image probe")) { error = g_last_error; return false; }
    if (!ok(cudaDeviceSynchronize(), "kernel image probe sync")) { error = g_last_error; return false; }
    return true;
}

std::string last_error() { return g_last_error; }

bool check(std::string& error) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { error = cudaGetErrorString(e); return false; }
    return true;
}

void* device_alloc(std::size_t bytes) {
    void* p = nullptr;
    if (!ok(cudaMalloc(&p, bytes == 0 ? 1 : bytes), "cudaMalloc")) return nullptr;
    return p;
}
void device_free(void* p) noexcept { if (p) cudaFree(p); }
void* host_alloc_pinned(std::size_t bytes) {
    void* p = nullptr;
    if (!ok(cudaHostAlloc(&p, bytes == 0 ? 1 : bytes, cudaHostAllocPortable), "cudaHostAlloc")) return nullptr;
    return p;
}
void host_free_pinned(void* p) noexcept { if (p) cudaFreeHost(p); }
void device_memory(std::size_t& f, std::size_t& t) noexcept {
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) { f = 0; t = 0; }
}

Stream stream_create() {
    cudaStream_t s = nullptr;
    if (!ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreate")) return nullptr;
    return s;
}
Stream stream_create_priority(int urgency) {
    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    int prio = least - urgency;
    if (prio < greatest) prio = greatest;
    cudaStream_t s = nullptr;
    if (!ok(cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, prio), "cudaStreamCreateWithPriority")) return nullptr;
    return s;
}
void stream_destroy(Stream s) noexcept { if (s) cudaStreamDestroy(S(s)); }
bool stream_synchronize(Stream s) { return ok(cudaStreamSynchronize(S(s)), "cudaStreamSynchronize"); }
Event event_create() {
    cudaEvent_t e = nullptr;
    if (!ok(cudaEventCreate(&e), "cudaEventCreate")) return nullptr;
    return e;
}
void event_destroy(Event e) noexcept { if (e) cudaEventDestroy(static_cast<cudaEvent_t>(e)); }
void event_record(Event e, Stream s) { cudaEventRecord(static_cast<cudaEvent_t>(e), S(s)); }
void stream_wait_event(Stream s, Event e) { cudaStreamWaitEvent(S(s), static_cast<cudaEvent_t>(e), 0); }
bool event_synchronize(Event e) { return ok(cudaEventSynchronize(static_cast<cudaEvent_t>(e)), "cudaEventSynchronize"); }
bool event_query(Event e) { return cudaEventQuery(static_cast<cudaEvent_t>(e)) == cudaSuccess; }
float event_elapsed_ms(Event a, Event b) {
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, static_cast<cudaEvent_t>(a), static_cast<cudaEvent_t>(b));
    return ms;
}
bool copy_h2d(void* d, const void* h, std::size_t n, Stream s) {
    return ok(cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, S(s)), "cudaMemcpyAsync H2D");
}
bool copy_d2h(void* h, const void* d, std::size_t n, Stream s) {
    return ok(cudaMemcpyAsync(h, d, n, cudaMemcpyDeviceToHost, S(s)), "cudaMemcpyAsync D2H");
}
bool copy_d2d(void* d, const void* src, std::size_t n, Stream s) {
    return ok(cudaMemcpyAsync(d, src, n, cudaMemcpyDeviceToDevice, S(s)), "cudaMemcpyAsync D2D");
}
bool memset_async(void* d, int v, std::size_t n, Stream s) {
    return ok(cudaMemsetAsync(d, v, n, S(s)), "cudaMemsetAsync");
}

void linear(const Linear& w, const float* x, int ldx, float* y, int ldy, int M, bool acc, Stream s) {
    if (M <= 0) return;
    switch (w.kind) {
    case WeightKind::Mxfp8:
        launch_gemv(DecMxfp8{w.weight, w.scale, w.columns}, x, ldx, y, ldy, w.rows, w.columns, M, acc, S(s));
        break;
    case WeightKind::Bf16:
        launch_gemv(DecBf16{reinterpret_cast<const unsigned short*>(w.weight), w.columns}, x, ldx, y, ldy,
                    w.rows, w.columns, M, acc, S(s));
        break;
    case WeightKind::Nvfp4:
        launch_gemv(DecNvfp4{w.weight, w.scale, w.global_scale, w.columns}, x, ldx, y, ldy, w.rows,
                    w.columns, M, acc, S(s));
        break;
    }
}

void bf16_rows_to_f32(const std::uint16_t* src, float* dst, int M, int D, int R, Stream s) {
    k_bf16_rows<<<grid_for(static_cast<long long>(M) * D), 256, 0, S(s)>>>(src, dst, M, D, R);
}
void rms_norm(const float* x, int ldx, float* y, int ldy, const void* w, NormWeight wk, bool one_plus,
              int M, int groups, int D, float eps, Stream s) {
    if (M <= 0) return;
    k_rms_norm<<<dim3(groups, M), 256, 0, S(s)>>>(x, ldx, y, ldy, w, wk == NormWeight::F32 ? 0 : 1,
                                                  one_plus ? 1 : 0, D, eps);
}
void silu_scaled(float* x, int ld, int M, int W, float pre, Stream s) {
    k_silu_scaled<<<grid_for(static_cast<long long>(M) * W), 256, 0, S(s)>>>(x, ld, M, W, pre);
}
void hc_mix(const float* up, const float* normed, float* mixed, int M, int D, int HC, Stream s) {
    k_hc_mix<<<grid_for(static_cast<long long>(M) * D), 256, 0, S(s)>>>(up, normed, mixed, M, D, HC);
}
void hc_injection(float* raw, int M, int HC, Stream s) {
    k_hc_injection<<<ceil_div(M * HC, 256), 256, 0, S(s)>>>(raw, M * HC, HC);
}
void hc_combine(float* hidden, const float* block, const float* inj, int M, int D, int HC, Stream s) {
    k_hc_combine<<<grid_for(static_cast<long long>(M) * D * HC), 256, 0, S(s)>>>(hidden, block, inj, M, D, HC);
}

void gdn_conv(float* x, int ldx, float* state, const std::uint16_t* w, int M, int C, Stream s) {
    k_gdn_conv<<<ceil_div(C, 128), 128, 0, S(s)>>>(x, ldx, state, w, M, C);
}
void gdn_prepare(float* qkv, int ld, const float* a, const float* b, int ldab, const std::uint16_t* a_log,
                 const std::uint16_t* dt_bias, float* g, float* beta, int M, int Hk, int Hv, int dk,
                 Stream s) {
    k_gdn_prepare<<<M, 256, 0, S(s)>>>(qkv, ld, a, b, ldab, a_log, dt_bias, g, beta, Hk, Hv, dk);
}
void gdn_recurrence(const float* qkv, int ld, const float* g, const float* beta, float* state, float* out,
                    int ldo, int M, int Hk, int Hv, int dk, int dv, Stream s) {
    k_gdn_recurrence<<<dim3(Hv, dv / 32), 128, 0, S(s)>>>(qkv, ld, g, beta, state, out, ldo, M, Hk, Hv, dk, dv);
}
void gdn_norm_gate(float* out, int ldo, const float* z, int ldz, const std::uint16_t* w, int M, int H, int D,
                   float eps, bool sig, Stream s) {
    k_gdn_norm_gate<<<dim3(H, M), 128, 0, S(s)>>>(out, ldo, z, ldz, w, D, eps, sig ? 1 : 0);
}

void attention_prepare(const float* qg, const float* k, const float* v, const std::uint16_t* qn,
                       const std::uint16_t* kn, const AttentionShape& sh, int M, int position0,
                       float* q_out, std::uint16_t* kc, std::uint16_t* vc, Stream s) {
    k_attention_prepare<<<dim3(sh.query_heads + sh.kv_heads, M), 256, 0, S(s)>>>(
        qg, k, v, qn, kn, sh.query_heads, sh.kv_heads, sh.head_dim, sh.rotary_dim, sh.rope_theta, sh.eps,
        position0, q_out, kc, vc);
}
void attention(const float* q, const std::uint16_t* kc, const std::uint16_t* vc, const float* qg,
               const AttentionShape& sh, int M, int position0, const int* selected, int sel_stride,
               float* out, Stream s) {
    k_attention<<<dim3(sh.query_heads, M), 256, 0, S(s)>>>(q, kc, vc, qg, sh.query_heads, sh.kv_heads,
                                                           sh.head_dim, position0, selected, sel_stride, out);
}
void indexer_append(const float* qk, int ld, int M, int position0, int nh, int dim, int ratio, int rot,
                    float theta, const std::uint16_t* kn, float eps, float* raw, float* block_keys,
                    Stream s) {
    k_indexer_store_raw<<<M, 128, 0, S(s)>>>(qk, ld, M, position0, nh, dim, raw);
    const int first = position0 / ratio;                         // first block not yet complete before
    const int end = (position0 + M) / ratio;                     // blocks complete after
    if (end > first)
        k_indexer_pool<<<end - first, 128, 0, S(s)>>>(raw, first, ratio, dim, rot, theta, kn, eps, block_keys);
}
void indexer_select(float* qk, int ld, int M, int position0, int nh, int dim, int ratio, int rot,
                    float theta, const std::uint16_t* qn, float eps, const float* block_keys, int topk,
                    float* scores, int* selected, int sel_stride, Stream s) {
    const int scores_stride = (position0 + M) / ratio + 1;
    k_indexer_select<<<M, 256, 0, S(s)>>>(qk, ld, position0, nh, dim, ratio, rot, theta, qn, eps, block_keys,
                                          topk, scores, scores_stride, selected, sel_stride);
}

void router_topk(const float* logits, int M, int E, int K, int* ids, float* w, Stream s) {
    k_router_topk<<<ceil_div(static_cast<long long>(M) * 32, 128), 128, 0, S(s)>>>(logits, M, E, K, ids, w);
}
void silu_mul(const float* gu, int ldgu, float* h, int ldh, int M, int I, Stream s) {
    k_silu_mul<<<grid_for(static_cast<long long>(M) * I), 256, 0, S(s)>>>(gu, ldgu, h, ldh, M, I);
}
void sigmoid_scale_rows(float* y, int ldy, const float* gate, int M, int W, Stream s) {
    k_sigmoid_scale_rows<<<grid_for(static_cast<long long>(M) * W), 256, 0, S(s)>>>(y, ldy, gate, M, W);
}
void moe_experts(const ExpertSlot* slots, const int* gbeg, int group_offset, int groups, const int* tok,
                 const float* rw, int entries, const float* x, int ldx, float* h, float* partial, int H, int I,
                 Stream s) {
    if (groups <= 0 || entries <= 0) return;
    // H/32 = 80 chunks per gate/up row, I/32 = 20 per down row. Few lanes per
    // row keeps a warp's activation loads on few cache lines.
    if (entries <= groups) {
        k_moe_gate_up<4, 1, 2><<<dim3(ceil_div(I, 64), groups), 256, 0, S(s)>>>(slots, gbeg, tok, x, ldx, h, H, I, group_offset);
        k_moe_down<2, 1><<<dim3(ceil_div(H, 128), groups), 256, 0, S(s)>>>(slots, gbeg, rw, h, partial, H, I, group_offset);
    } else if (entries < 8 * groups) {
        k_moe_gate_up<4, 4, 1><<<dim3(ceil_div(I, 64), groups), 256, 0, S(s)>>>(slots, gbeg, tok, x, ldx, h, H, I, group_offset);
        k_moe_down<2, 4><<<dim3(ceil_div(H, 128), groups), 256, 0, S(s)>>>(slots, gbeg, rw, h, partial, H, I, group_offset);
    } else {
        // Prefill: enough entries per expert to amortize a decoded tile.
        k_moe_gate_up_tiled<<<dim3(I / 32, groups), 256, 0, S(s)>>>(slots, gbeg, tok, x, ldx, h, H, I, group_offset);
        k_moe_down_tiled<<<dim3(H / 64, groups), 256, 0, S(s)>>>(slots, gbeg, rw, h, partial, H, I, group_offset);
    }
}
void write_words(const std::uint32_t* words, int n, void* dst, Stream s) {
    auto* out = static_cast<unsigned*>(dst);
    for (int at = 0; at < n; at += 960) {
        Words p;
        const int m = n - at < 960 ? n - at : 960;
        for (int i = 0; i < m; ++i) p.w[i] = words[at + i];
        k_write_words<<<1, 128, 0, S(s)>>>(p, out + at, m);
    }
}

void moe_reduce(const float* partial, const int* entry_of, int M, int K, int H, float* out, Stream s) {
    k_moe_reduce<<<grid_for(static_cast<long long>(M) * H), 256, 0, S(s)>>>(partial, entry_of, M, K, H, out);
}
void csf_decode(const std::uint8_t* fixed, int R, int C, const std::uint32_t* exc, int n, std::uint8_t* out,
                Stream s) {
    k_csf_decode<<<R / 16, 256, 0, S(s)>>>(fixed, R, C, out);
    if (n > 0) k_csf_exceptions<<<ceil_div(n, 256), 256, 0, S(s)>>>(exc, n, out);
}

void csf_decode_expert(const std::uint8_t* const fixed[3], const std::uint32_t* const exc[3], const int nexc[3],
                       std::uint8_t* const out[3], const int rows[3], const int cols[3], Stream s) {
    CsfJob job{};
    int max_slabs = 0;
    for (int p = 0; p < 3; ++p) {
        job.fixed[p] = fixed[p]; job.exc[p] = exc[p]; job.out[p] = out[p];
        job.rows[p] = rows[p]; job.cols[p] = cols[p]; job.nexc[p] = nexc[p];
        max_slabs = max(max_slabs, rows[p] / 16);
    }
    const int spb = 4;
    k_csf_expert<<<dim3(ceil_div(max_slabs, spb), 3), 256, 0, S(s)>>>(job, spb);
}

void ple_dequant(const std::uint8_t* rows, const std::uint8_t* scales, float g, int M, int heads, int RB,
                 float* emb, Stream s) {
    k_ple_dequant<<<M * heads, 64, 0, S(s)>>>(rows, scales, g, RB, emb);
}
void ple_gate(const float* kn, const float* qn, const float* value, float* gated, int M, int D, int HC,
              Stream s) {
    k_ple_gate<<<dim3(HC, M), 256, 0, S(s)>>>(kn, qn, value, gated, D, HC);
}
void ple_conv_add(const float* normed, const float* gated, float* state, const std::uint16_t* w, int K,
                  int dil, int M, int C, float* hidden, Stream s) {
    k_ple_conv_add<<<ceil_div(C, 128), 128, 0, S(s)>>>(normed, gated, state, w, K, dil, M, C, hidden);
}
void argmax_rows(const float* logits, int M, int V, int* out, Stream s) {
    k_argmax<<<M, 1024, 0, S(s)>>>(logits, V, out);
}

}  // namespace strata::qwen4exp::dev
