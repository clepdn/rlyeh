// Flint device kernels (SM75+). See flint_device.hpp for the contracts.
//
// Turing has no BF16 arithmetic, so BF16 weights and cache values are decoded
// in registers with exact bit manipulation (shift left 16 == widen) and every
// product/accumulation runs in FP32. The one exception is the chunked prefill
// projection: an NVFP4 weight dequantises exactly into FP16, so
// linear_batched() may feed it to Turing's m16n8k8 tensor core with FP32
// accumulators and per-row power-of-two activation scaling. Norm weights and
// the KV cache stay in their stored BF16 form; nothing allocates an FP32 copy
// of a weight, and no entry point allocates device memory.

#include "strata/models/flint/flint_device.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <new>
#include <utility>

namespace strata::flint::dev {
namespace {

thread_local std::string g_last_error;
// Wrapper argument rejections have their own pending slot: last_error() is
// diagnostic only and may hold a stale message from an allocation failure the
// caller has since recovered from, so check() must not report from it.
thread_local std::string g_argument_error;
thread_local bool g_argument_pending = false;
// Counts rejections so graph_capture_end() can tell that a call was skipped
// while the graph was being captured.
thread_local unsigned long long g_reject_count = 0;

inline cudaStream_t S(Stream s) { return static_cast<cudaStream_t>(s); }

bool ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    g_last_error = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

// cudaMalloc/cudaHostAlloc report an out-of-memory failure synchronously and
// also latch it as this thread's last error. Callers recover from an oversized
// request by shrinking it and retrying, so that expected latch is consumed
// here: g_last_error keeps the diagnostic while check() no longer resurrects a
// failure the caller already handled. Only the allocation failure is
// consumed; any other latched error (a launch or validation failure) stays
// pending for check().
bool ok_allocation(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    g_last_error = std::string(what) + ": " + cudaGetErrorString(e);
    if (e == cudaErrorMemoryAllocation && cudaPeekAtLastError() == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
    }
    return false;
}

// Rejects a call that cannot be launched. check() reports and clears this, so a
// runtime that probes after a batch sees a rejected argument exactly once.
void reject(std::string message) {
    g_last_error = message;
    g_argument_error = std::move(message);
    g_argument_pending = true;
    ++g_reject_count;
}

inline int ceil_div(long long a, long long b) { return static_cast<int>((a + b - 1) / b); }

// ------------------------------------------------------------- conversions --
__device__ __forceinline__ float bf16_to_f32(unsigned short b) {
    return __uint_as_float(static_cast<unsigned>(b) << 16);
}
// Round-to-nearest-even, NaN-preserving (the same rule torch's .to(bfloat16)
// uses, and the same one qwen4exp's host reference applies).
__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<unsigned short>((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<unsigned short>(u >> 16);
}

// ---------------------------------------------------------------- red ucers --
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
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
// Block-wide maximum of a packed key; `red` needs 32 entries.
__device__ unsigned long long block_max(unsigned long long v, unsigned long long* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long t = __shfl_xor_sync(0xffffffffu, v, o);
        v = v > t ? v : t;
    }
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? red[threadIdx.x] : 0ull;
    if (warp == 0) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const unsigned long long t = __shfl_xor_sync(0xffffffffu, v, o);
            v = v > t ? v : t;
        }
    }
    if (threadIdx.x == 0) red[0] = v;
    __syncthreads();
    const unsigned long long r = red[0];
    __syncthreads();
    return r;
}

// ----------------------------------------------------------------- linear ---
// One warp per output row. Each lane owns 8 contiguous columns per iteration
// (a 16-byte weight load), so a warp reads a row with fully coalesced 512-byte
// transactions while x is served from L1. Weighted columns are decoded to FP32
// in registers and accumulated in FP32.
// The per-row dot is shared by linear(), linear_group() and the fused expert
// kernels, so every caller accumulates in exactly the same order and their
// results are bit-identical. Returns the warp-reduced sum (lane 0's value is
// the one linear() stores).
//
// The column loops are unrolled so several iterations' weight loads are in
// flight at once (a decode GEMV is latency-bound otherwise); the accumulation
// order of every lane is unchanged.
template <bool Vectorized>
__device__ __forceinline__ float bf16_row_partial(const unsigned short* __restrict__ r,
                                                  const float* __restrict__ x, int columns,
                                                  int lane) {
    float acc = 0.0f;
    if (Vectorized) {
#pragma unroll 4
        for (int k = lane * 8; k < columns; k += 256) {
            const uint4 q = __ldg(reinterpret_cast<const uint4*>(r + k));
            const float4 xa = __ldg(reinterpret_cast<const float4*>(x + k));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(x + k + 4));
            const unsigned words[4] = {q.x, q.y, q.z, q.w};
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            unsigned short wv[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                wv[2 * i] = static_cast<unsigned short>(words[i] & 0xffffu);
                wv[2 * i + 1] = static_cast<unsigned short>(words[i] >> 16);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) acc = fmaf(bf16_to_f32(wv[i]), xs[i], acc);
        }
    } else {
#pragma unroll 4
        for (int k = lane; k < columns; k += 32) {
            acc = fmaf(bf16_to_f32(__ldg(r + k)), __ldg(x + k), acc);
        }
    }
    return acc;
}

template <bool Vectorized>
__device__ __forceinline__ float bf16_row_dot(const unsigned short* __restrict__ r,
                                              const float* __restrict__ x, int columns,
                                              int lane) {
    return warp_sum(bf16_row_partial<Vectorized>(r, x, columns, lane));
}

// linear()'s BF16 load-path rule, evaluated where the pointers are known.
__host__ __device__ __forceinline__ bool bf16_vectorized(const void* w, const float* x,
                                                         int columns) {
    return (columns % 8) == 0 && (reinterpret_cast<std::uintptr_t>(w) % 16) == 0 &&
           (reinterpret_cast<std::uintptr_t>(x) % 16) == 0;
}

template <bool Vectorized>
__global__ void k_linear(const unsigned short* __restrict__ w, const float* __restrict__ x,
                         float* __restrict__ y, int rows, int columns, float global_scale,
                         const float* __restrict__ add) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    const unsigned short* __restrict__ r = w + static_cast<std::size_t>(row) * columns;
    const float acc = bf16_row_dot<Vectorized>(r, x, columns, lane);
    if (lane == 0) {
        const float v = acc * global_scale;
        y[row] = add != nullptr ? v + __ldg(add + row) : v;
    }
}

// ------------------------------------------------------------ nvfp4 linear --
// GGML `block_nvfp4` packs 64 values into 36 bytes: `uint8 d[4]` holds one
// UE4M3 scale per 16 values and `uint8 qs[32]` holds nibble pairs. For
// sub-block s (0..3) and byte j (0..7) the low nibble is value s*16 + j and the
// high nibble value s*16 + j + 8.
constexpr int kNvfp4Block = 64;
constexpr int kNvfp4BlockBytes = 36;
constexpr int kNvfp4Sub = 16;

// The staged x copy gives every sub-block its own 16-float slot and pads it to
// 20 floats. The pad is what makes the per-lane float4 reads conflict-free: a
// 16-float (64-byte) slot stride maps lanes 0 and 2 onto the same bank group,
// so a warp's four-value shared load would serialize four ways; with 80 bytes
// per slot lanes land on (5 * lane) mod 8 distinct groups.
constexpr int kNvfp4StagedStride = 20;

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

// A lane owns one 16-value sub-block per iteration (lane, lane + 32, ...) and
// accumulates them in that order; a warp owns one row, or several rows sharing
// the lane's activations. Inside a 36-byte block the 8 nibble-pair bytes of a
// sub-block sit at offset 4 + 8*s, which is always 4-byte aligned, so they load
// as two u32 (the 36-byte row stride rules out wider vectors). E2M1 codes
// resolve through a 16-entry shared table: distinct codes live in distinct
// banks, equal codes broadcast, so a lookup never conflicts. The sub-block
// scale multiplies its partial dot once. Weight bytes are read with __ldcs():
// a decode token streams every weight once and never reuses it, so its lines
// are marked evict-first instead of displacing the activations and the table.
// Nothing is dequantised to memory and nothing is allocated per call.
//
// Measured on the RTX 2080 SUPER (48 SMs, 4 MiB L2, ~470 GB/s DRAM read peak),
// one token's projections in weight bytes, each shape rotating through >=
// 32 MiB so no iteration is served from L2:
//
//   linear 4096x2048    20.5 us  232 GB/s  ->  16.1 us  293 GB/s
//   linear 2048x4096    24.1 us  196 GB/s  ->  17.5 us  270 GB/s
//   linear 150144x2048   537 us  322 GB/s  ->   435 us  397 GB/s
//   linear 512x2048      6.8 us   87 GB/s  ->  4.86 us  122 GB/s
//   linear 1024x2048     8.9 us  132 GB/s  ->   6.7 us  177 GB/s
//   linear 2048x1024     8.0 us  147 GB/s  ->   6.1 us  193 GB/s
//   qkv group           27.3 us  216 GB/s  ->  19.6 us  301 GB/s
//
// A BF16 GEMV of the same value count streams coalesced 16-byte weight loads
// with no nibble decode and measures 439 GB/s: that is this card's ceiling for
// the shape. The small matrices are latency- and dispatch-bound instead (an
// empty kernel launch measures 1.3 us here). Two changes closed most of the
// gap: the per-block staged x copy below, and evict-first weight reads, which
// keep the 8 KiB activation vector in L1. Reading x straight from L1 cost four
// float4 loads per sub-block per lane, which for a tall matrix is more bytes
// than the weights themselves.
//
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

// nvfp4_load_x() from this block's staged copy of x. Shared memory serves 128
// bytes per cycle per SM without going through L1 or L2, and one copy per block
// replaces one read of x per row: on the 2080 SUPER that is 322 -> 397 GB/s of
// weight bandwidth on a 150144x2048 lm_head and 232 -> 293 GB/s on a
// 4096x2048 q projection, because the per-row x reads were otherwise the larger
// half of the launch's traffic.
__device__ __forceinline__ void nvfp4_load_x_shared(const float* __restrict__ sx, int g,
                                                    float (&xv)[kNvfp4Sub]) {
    const float4* x4 =
        reinterpret_cast<const float4*>(sx + static_cast<std::size_t>(g) * kNvfp4StagedStride);
    const float4 a = x4[0], b = x4[1], c = x4[2], d = x4[3];
    xv[0] = a.x;  xv[1] = a.y;  xv[2] = a.z;  xv[3] = a.w;
    xv[4] = b.x;  xv[5] = b.y;  xv[6] = b.z;  xv[7] = b.w;
    xv[8] = c.x;  xv[9] = c.y;  xv[10] = c.z; xv[11] = c.w;
    xv[12] = d.x; xv[13] = d.y; xv[14] = d.z; xv[15] = d.w;
}

// Stages this block's copy of x for nvfp4_load_x_shared(); sx must be 16-byte
// aligned and hold `columns` floats. The caller syncs once for both the table
// and this copy.
template <bool Vectorized>
__device__ __forceinline__ void nvfp4_stage_x(float* __restrict__ sx, const float* __restrict__ x,
                                              int columns) {
    if (Vectorized) {
        const float4* src = reinterpret_cast<const float4*>(x);
        for (int i = threadIdx.x; i < (columns >> 2); i += blockDim.x) {
            const float4 v = __ldcs(src + i);
            float* dst = sx + static_cast<std::size_t>(i >> 2) * kNvfp4StagedStride +
                         ((i & 3) << 2);
            dst[0] = v.x;
            dst[1] = v.y;
            dst[2] = v.z;
            dst[3] = v.w;
        }
    } else {
        for (int i = threadIdx.x; i < columns; i += blockDim.x)
            sx[static_cast<std::size_t>(i >> 4) * kNvfp4StagedStride + (i & 15)] = __ldcs(x + i);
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

__device__ __forceinline__ const unsigned char* nvfp4_row(const void* w, int row, int columns) {
    const std::size_t row_bytes =
        static_cast<std::size_t>(columns / kNvfp4Block) * kNvfp4BlockBytes;
    return static_cast<const unsigned char*>(w) + static_cast<std::size_t>(row) * row_bytes;
}

// Rows per warp for the fused expert kernels (linear() and linear_group() use
// nvfp4_linear_rows_per_warp() below, which is tuned for the staged-x copy).
// Several rows per warp reuse each lane's activations and keep more weight
// loads in flight, which only pays while the launch still has >= 512 warps
// (~11 per SM on the 48-SM 2080 SUPER). Measured on it: a top-6 fused expert
// layer 65 -> 44 us; the 512/256-row expert projections are fastest at one row
// per warp, and the expert kernels keep reading x per row.
int nvfp4_rows_per_warp(int rows) {
    if (rows >= 4 * 512) return 4;
    if (rows >= 2 * 512) return 2;
    return 1;
}

// linear()/linear_group()'s rule: the same shape, but tuned with the block's
// staged x copy, which removes the per-row activation traffic that used to
// make Rows pay off earlier. What is left is a trade between warp-level
// parallelism and bytes in flight per warp: ~1024 warps (21 per SM) is the
// measured sweet spot on the 2080 SUPER, and with more than 4x that many rows
// the launch always has enough warps, so it takes 4. Measured: q 4096x2048
// Rows 1/2/4 = 20.0/17.2/16.2 us, o 2048x4096 20.4/17.5/21.4 us.
int nvfp4_linear_rows_per_warp(int rows) {
    if (rows >= 4 * 1024) return 4;
    if (rows >= 2 * 1024) return 2;
    return 1;
}

// Every block stages the E2M1 table in shared memory before any warp leaves.
// The barrier also publishes a staged x copy written before this call.
__device__ __forceinline__ void load_nvfp4_values(float* values) {
    if (threadIdx.x < kNvfp4Sub) values[threadIdx.x] = kNvfp4Values[threadIdx.x];
    __syncthreads();
}

// Shared floats the staged-x decode GEMV needs: the E2M1 table, then one padded
// copy of x. 0 means the shape does not fit and the kernel must read x from
// memory.
std::size_t nvfp4_staged_shared_floats(int columns) {
    const std::size_t chunks = static_cast<std::size_t>(columns / kNvfp4Sub);
    const std::size_t floats = static_cast<std::size_t>(kNvfp4Sub) +
                               chunks * kNvfp4StagedStride;
    // 32 KiB keeps two blocks resident per SM on the 64 KiB-partitioned SM75.
    return floats * sizeof(float) <= 32U * 1024U ? floats : 0U;
}

// A warp owns Rows consecutive rows: each lane loads its activations once per
// sub-block and applies them to every row, so tall matrices need Rows times
// less traffic for x and keep Rows rows' weight loads in flight. Every row
// accumulates in the same order whatever Rows is, so linear(), linear_group()
// and the fused expert kernels agree bit for bit.
//
// StageX additionally serves the activations from one shared copy per block
// (see nvfp4_load_x_shared()); the per-lane accumulation order is the same, so
// both variants of this kernel and linear_group() stay bit-identical.
template <bool Vectorized, int Rows, bool StageX>
__global__ void k_linear_nvfp4(const unsigned char* __restrict__ w, const float* __restrict__ x,
                               float* __restrict__ y, int rows, int columns, float global_scale,
                               const float* __restrict__ add) {
    extern __shared__ __align__(16) float shared[];
    float* values = shared;
    float* sx = shared + kNvfp4Sub;
    if constexpr (StageX) nvfp4_stage_x<Vectorized>(sx, x, columns);
    load_nvfp4_values(values);  // barrier publishes both the table and the x copy

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp) * Rows;
    if (row0 >= rows) return;
    const int valid = rows - row0 < Rows ? rows - row0 : Rows;  // warp-uniform
    const std::size_t row_bytes =
        static_cast<std::size_t>(columns / kNvfp4Block) * kNvfp4BlockBytes;
    const unsigned char* __restrict__ base = w + static_cast<std::size_t>(row0) * row_bytes;
    const int chunks = columns >> 4;
    float acc[Rows];
#pragma unroll
    for (int i = 0; i < Rows; ++i) acc[i] = 0.0F;
#pragma unroll(Rows >= 4 ? 1 : (Rows == 2 ? 2 : 8))
    for (int g = lane; g < chunks; g += 32) {
        float xv[kNvfp4Sub];
        if constexpr (StageX) {
            nvfp4_load_x_shared(sx, g, xv);
        } else {
            nvfp4_load_x<Vectorized>(x, g, xv);
        }
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            if (i < valid) acc[i] = nvfp4_apply(base + i * row_bytes, g, xv, values, acc[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
        if (i < valid) {
            const float sum = warp_sum(acc[i]);
            if (lane == 0) {
                const float v = sum * global_scale;
                // linear_add(): one rounding, so bit-identical to a separate
                // add_scaled(v, y, 1.0F).
                y[row0 + i] = add != nullptr ? v + __ldg(add + row0 + i) : v;
            }
        }
    }
}

// ------------------------------------------------- batched linear (prefill) --
// A block computes one [BlockM x 64] tile of y. Each K slice of the weight
// tile is decoded once into shared FP32 memory -- BF16 widened, or an NVFP4
// block expanded through the E2M1 table -- and every row of the M tile reuses
// it, so a chunk of prompt tokens pays one weight pass instead of one per
// token. x is staged transposed as [K][BlockM] so the inner loop reads one
// shared value per output row and thread, and the accumulators are 8 FP32
// registers (4 columns x BlockM/16 rows). All products are FP32 FMA.
constexpr int kBatchTileN = 64;
constexpr int kBatchTileK = 64;
constexpr int kBatchWeightStride = kBatchTileN + 4;  // 16-byte aligned float4 rows
constexpr int kBatchThreads = 256;

template <bool Nvfp4>
__device__ __forceinline__ void load_weight_tile(const void* __restrict__ w, int n_base, int n_rows,
                                                 int k_base, int columns,
                                                 float (*sw)[kBatchWeightStride]) {
    if constexpr (Nvfp4) {
        static_assert(kBatchTileK == kNvfp4Block, "an NVFP4 tile slice is one 64-value block");
        // 256 threads == 64 rows x 4 sub-blocks of 16 values.
        const int n = threadIdx.x >> 2;
        const int s = threadIdx.x & 3;
        const int gn = n_base + n;
        float scale = 0.0F;
        unsigned q0 = 0, q1 = 0;
        if (gn < n_rows) {
            const unsigned char* base = static_cast<const unsigned char*>(w);
            const int row_bytes = (columns / kNvfp4Block) * kNvfp4BlockBytes;
            const unsigned char* blk =
                base + static_cast<std::size_t>(gn) * row_bytes +
                static_cast<std::size_t>(k_base / kNvfp4Block) * kNvfp4BlockBytes;
            q0 = __ldg(reinterpret_cast<const unsigned*>(blk + 4 + s * 8));
            q1 = __ldg(reinterpret_cast<const unsigned*>(blk + 8 + s * 8));
            scale = ue4m3_to_f32(__ldg(blk + s));
        }
        const unsigned codes[4] = {q0 & 0x0F0F0F0Fu, q1 & 0x0F0F0F0Fu,
                                   (q0 >> 4) & 0x0F0F0F0Fu, (q1 >> 4) & 0x0F0F0F0Fu};
        float v[kNvfp4Sub];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const unsigned code = codes[c];
            v[4 * c + 0] = kNvfp4Values[code & 0xFu] * scale;
            v[4 * c + 1] = kNvfp4Values[(code >> 8) & 0xFu] * scale;
            v[4 * c + 2] = kNvfp4Values[(code >> 16) & 0xFu] * scale;
            v[4 * c + 3] = kNvfp4Values[code >> 24] * scale;
        }
#pragma unroll
        for (int i = 0; i < kNvfp4Sub; ++i) sw[s * kNvfp4Sub + i][n] = v[i];
    } else {
        const unsigned short* weight = static_cast<const unsigned short*>(w);
        for (int idx = threadIdx.x; idx < kBatchTileN * kBatchTileK; idx += kBatchThreads) {
            const int n = idx >> 6;  // kBatchTileK == 64
            const int k = idx & 63;
            const int gn = n_base + n;
            const int gk = k_base + k;
            float v = 0.0F;
            if (gn < n_rows && gk < columns) {
                v = bf16_to_f32(__ldg(weight + static_cast<std::size_t>(gn) * columns + gk));
            }
            sw[k][n] = v;
        }
    }
}

template <int BlockM>
__device__ __forceinline__ void load_input_tile(const float* __restrict__ x, int m, int row_base,
                                                int k_base, int columns,
                                                float (*sx)[BlockM + 1]) {
    for (int idx = threadIdx.x; idx < BlockM * kBatchTileK; idx += kBatchThreads) {
        const int r = idx >> 6;  // kBatchTileK == 64
        const int k = idx & 63;
        const int gr = row_base + r;
        const int gk = k_base + k;
        sx[k][r] = (gr < m && gk < columns)
                       ? __ldg(x + static_cast<std::size_t>(gr) * columns + gk)
                       : 0.0F;
    }
}

template <int BlockM>
__device__ __forceinline__ void accumulate_tile(const float (*sw)[kBatchWeightStride],
                                                const float (*sx)[BlockM + 1], int k_end,
                                                float acc[BlockM / 16][4]) {
    const int tx = threadIdx.x & 15;   // 4 output columns
    const int ty = threadIdx.x >> 4;   // rows ty + 16*i
    for (int k = 0; k < k_end; ++k) {
        const float4 w4 = *reinterpret_cast<const float4*>(sw[k] + 4 * tx);
        const float* xk = sx[k];
#pragma unroll
        for (int i = 0; i < BlockM / 16; ++i) {
            const float a = xk[ty + 16 * i];
            acc[i][0] = fmaf(w4.x, a, acc[i][0]);
            acc[i][1] = fmaf(w4.y, a, acc[i][1]);
            acc[i][2] = fmaf(w4.z, a, acc[i][2]);
            acc[i][3] = fmaf(w4.w, a, acc[i][3]);
        }
    }
}

template <bool Nvfp4, int BlockM>
__global__ void k_linear_batched(const void* __restrict__ w, const float* __restrict__ x,
                                 float* __restrict__ y, int n_rows, int columns, int m,
                                 float global_scale) {
    __shared__ float sw[kBatchTileK][kBatchWeightStride];
    __shared__ float sx[kBatchTileK][BlockM + 1];
    const int n_base = blockIdx.x * kBatchTileN;
    const int row_base = blockIdx.y * BlockM;
    float acc[BlockM / 16][4] = {};
    for (int k_base = 0; k_base < columns; k_base += kBatchTileK) {
        const int k_end = columns - k_base < kBatchTileK ? columns - k_base : kBatchTileK;
        load_weight_tile<Nvfp4>(w, n_base, n_rows, k_base, columns, sw);
        load_input_tile<BlockM>(x, m, row_base, k_base, columns, sx);
        __syncthreads();
        accumulate_tile<BlockM>(sw, sx, k_end, acc);
        __syncthreads();
    }
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
#pragma unroll
    for (int i = 0; i < BlockM / 16; ++i) {
        const int row = row_base + ty + 16 * i;
        if (row >= m) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n_base + 4 * tx + j;
            if (col < n_rows) {
                y[static_cast<std::size_t>(row) * n_rows + col] = acc[i][j] * global_scale;
            }
        }
    }
}

// ------------------------------------- batched linear, FP16 tensor cores ----
// Turing's only usable tensor instruction is m16n8k8 f16 x f16 -> f32. NVFP4
// weights are reproduced exactly in FP16 (an E2M1 code has one mantissa bit
// and a UE4M3 sub-block scale three, so the dequantised value needs five
// significant bits and its exponent range fits FP16), so the tensor path
// changes only the accumulation order for NVFP4, not the operands.
//
// Activations are FP32 and can be huge (hidden norms around 2e4, unnormalised
// down-projection inputs), so each row of each K tile is scaled by a
// power-of-two factor that puts its largest magnitude near 2^10, inside FP16's
// normal range with room for the smallest useful values. Scaling by a power of
// two is exact, so the FP16 operand is the FP32 value rounded once; the FP32
// accumulators are rescaled by the ratio between consecutive tiles (exact) and
// the epilogue divides the final scale out before applying global_scale.
//
// Warp tile: 16 activation rows x one or more 8-feature blocks. The A
// fragment pairs columns 2t..2t+1 of rows g and g+8, the B fragment pairs the
// same weight columns of feature g, and D holds (row g, col 2t), (row g,
// col 2t+1), (row g+8, col 2t), (row g+8, col 2t+1).
constexpr int kF16Stride = kBatchTileK + 8;  // halves; 4-byte aligned, conflict-free

__device__ __forceinline__ void mma_m16n8k8_f16(float& d0, float& d1, float& d2, float& d3,
                                                std::uint32_t a0, std::uint32_t a1,
                                                std::uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}

template <int BlockM, int BlockN, int Warps>
__global__ void k_linear_batched_f16_nvfp4(const unsigned char* __restrict__ w,
                                           const float* __restrict__ x, float* __restrict__ y,
                                           int n_rows, int columns, int m, float global_scale) {
    constexpr int kWarpsM = BlockM / 16;
    constexpr int kWarpsN = Warps / kWarpsM;
    constexpr int kNTiles = BlockN / (8 * kWarpsN);
    static_assert(BlockM % 16 == 0 && kWarpsM >= 1, "M tile is a whole number of 16-row mma tiles");
    static_assert(Warps % kWarpsM == 0 && kWarpsN >= 1, "warps must tile M and N");
    static_assert(BlockN == kNTiles * 8 * kWarpsN, "N tile must split into 8-column mma tiles");
    static_assert(BlockM * 4 <= Warps * 32 && BlockN * 4 <= Warps * 32,
                  "block threads must cover the activation and weight tile decode");

    __shared__ __align__(16) __half sw[BlockN][kF16Stride];  // [feature, k] f16
    __shared__ __align__(16) __half sx[BlockM][kF16Stride];  // [row, k] f16, row-scaled
    __shared__ float s_scale[BlockM];          // per-row power-of-two scale of this tile

    const int n_base = blockIdx.x * BlockN;
    const int row_base = blockIdx.y * BlockM;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int lane_quad = lane & 3;
    const int group = lane >> 2;
    const int warp = tid >> 5;
    const int warp_m = warp / kWarpsN;
    const int warp_n = warp % kWarpsN;
    const int row0 = warp_m * 16 + group;
    const int row1 = row0 + 8;

    float acc[kNTiles][4] = {};
    float prev0 = 1.0F, prev1 = 1.0F;
    const int row_bytes = (columns / kNvfp4Block) * kNvfp4BlockBytes;
    const int subblocks = BlockN * 4;

    for (int k_base = 0; k_base < columns; k_base += kBatchTileK) {
        // Weight tile: one thread per (feature, sub-block), decoded once and
        // shared by every activation row of this block.
        if (tid < subblocks) {
            const int n = tid >> 2;
            const int s = tid & 3;
            const int gn = n_base + n;
            float scale = 0.0F;
            unsigned q0 = 0, q1 = 0;
            if (gn < n_rows) {
                const unsigned char* blk =
                    w + static_cast<std::size_t>(gn) * row_bytes +
                    static_cast<std::size_t>(k_base / kNvfp4Block) * kNvfp4BlockBytes;
                q0 = __ldg(reinterpret_cast<const unsigned*>(blk + 4 + s * 8));
                q1 = __ldg(reinterpret_cast<const unsigned*>(blk + 8 + s * 8));
                scale = ue4m3_to_f32(__ldg(blk + s));
            }
            const unsigned codes[4] = {q0 & 0x0F0F0F0Fu, q1 & 0x0F0F0F0Fu,
                                       (q0 >> 4) & 0x0F0F0F0Fu, (q1 >> 4) & 0x0F0F0F0Fu};
            __half* dst = sw[n] + s * kNvfp4Sub;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const unsigned code = codes[c];
                dst[4 * c + 0] = __float2half_rn(kNvfp4Values[code & 0xFu] * scale);
                dst[4 * c + 1] = __float2half_rn(kNvfp4Values[(code >> 8) & 0xFu] * scale);
                dst[4 * c + 2] = __float2half_rn(kNvfp4Values[(code >> 16) & 0xFu] * scale);
                dst[4 * c + 3] = __float2half_rn(kNvfp4Values[code >> 24] * scale);
            }
        }

        // Activation tile: four threads per row, 16 values each. The row's
        // absmax is reduced inside the 4-lane group before the power-of-two
        // scale is fixed, then the values are widened once into FP16.
        const int r = tid >> 2;
        const int chunk = tid & 3;
        const bool active = tid < BlockM * 4;
        float v[16];
        if (active) {
            const int gr = row_base + r;
            const int kk0 = k_base + chunk * kNvfp4Sub;
            float vmax = 0.0F;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                v[i] = (gr < m && kk0 + i < columns)
                           ? __ldg(x + static_cast<std::size_t>(gr) * columns + kk0 + i)
                           : 0.0F;
                vmax = fmaxf(vmax, fabsf(v[i]));
            }
            vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, 1));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, 2));
            if (chunk == 0) {  // thread lanes stay inside the 4-lane row group
                int exponent = 0;
                (void)frexpf(vmax, &exponent);  // vmax == fraction * 2^exponent
                int shift = vmax > 0.0F ? 10 - exponent : 0;
                shift = shift > 120 ? 120 : (shift < -120 ? -120 : shift);
                s_scale[r] = exp2f(static_cast<float>(shift));
            }
        }
        __syncthreads();
        if (active) {
            const float scale = s_scale[r];
            __half* dst = sx[r] + chunk * kNvfp4Sub;
#pragma unroll
            for (int i = 0; i < 16; ++i) dst[i] = __float2half_rn(v[i] * scale);
        }
        __syncthreads();

        // Merge this tile's scale into the FP32 accumulators (powers of two, so
        // the ratio is exact and the rescale loses nothing but exponent range).
        const float cur0 = s_scale[row0];
        const float cur1 = s_scale[row1];
        if (k_base != 0) {
            // acc currently holds sum(s_prev * dot); express it at this tile's
            // scale before adding sum(s_cur * dot_cur).
            const float ratio0 = cur0 / prev0;
            const float ratio1 = cur1 / prev1;
#pragma unroll
            for (int t = 0; t < kNTiles; ++t) {
                acc[t][0] *= ratio0;
                acc[t][1] *= ratio0;
                acc[t][2] *= ratio1;
                acc[t][3] *= ratio1;
            }
        }
        prev0 = cur0;
        prev1 = cur1;

        const int k_end = columns - k_base < kBatchTileK ? columns - k_base : kBatchTileK;
        const int col_step = 8 * kNTiles;
        for (int kk = 0; kk + 8 <= k_end; kk += 8) {
            const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(
                &sx[row0][kk + 2 * lane_quad]);
            const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(
                &sx[row1][kk + 2 * lane_quad]);
#pragma unroll
            for (int t = 0; t < kNTiles; ++t) {
                const int feature = warp_n * col_step + t * 8 + group;
                const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(
                    &sw[feature][kk + 2 * lane_quad]);
                mma_m16n8k8_f16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, b0);
            }
        }
        __syncthreads();
    }

    const int col_base = n_base + warp_n * (8 * kNTiles);
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = col_base + t * 8 + 2 * lane_quad + (j & 1);
            const int row = row_base + (j >= 2 ? row1 : row0);
            if (col < n_rows && row < m) {
                const float norm = 1.0F / (j >= 2 ? prev1 : prev0);
                y[static_cast<std::size_t>(row) * n_rows + col] =
                    acc[t][j] * norm * global_scale;
            }
        }
    }
}

// One launch over a list of experts with their own weights and row slices.
// The body is the fp16 NVFP4 tile machinery of k_linear_batched_f16_nvfp4; what
// changes is that blockIdx.z selects the expert, the weight pointer and global
// scale come from the descriptor, and the activation row is looked up in the
// grouped row map (null for the down projection, whose input is grouped-order
// contiguous). A block whose row tile starts past its expert's row count exits
// before touching any memory.
template <int BlockM, int BlockN, int Warps>
__global__ void k_linear_grouped_f16_nvfp4(const GroupedExpertWeights* __restrict__ experts,
                                           const float* __restrict__ x,
                                           const float* __restrict__ x2,
                                           const int* __restrict__ rows, int n_rows,
                                           int columns, int projection, float* __restrict__ y) {
    constexpr int kWarpsM = BlockM / 16;
    constexpr int kWarpsN = Warps / kWarpsM;
    constexpr int kNTiles = BlockN / (8 * kWarpsN);
    static_assert(BlockM % 16 == 0 && kWarpsM >= 1, "M tile is a whole number of 16-row mma tiles");
    static_assert(Warps % kWarpsM == 0 && kWarpsN >= 1, "warps must tile M and N");
    static_assert(BlockN == kNTiles * 8 * kWarpsN, "N tile must split into 8-column mma tiles");
    static_assert(BlockM * 4 <= Warps * 32 && BlockN * 4 <= Warps * 32,
                  "block threads must cover the activation and weight tile decode");

    const GroupedExpertWeights expert = experts[blockIdx.z];
    const int m = expert.rows;
    const int row_base = blockIdx.y * BlockM;
    if (row_base >= m) return;
    const float global_scale = projection == 0   ? expert.gate_scale
                               : projection == 1 ? expert.up_scale
                                                 : expert.down_scale;
    const unsigned char* __restrict__ w =
        static_cast<const unsigned char*>(projection == 0   ? expert.gate
                                          : projection == 1 ? expert.up
                                                            : expert.down);

    __shared__ __align__(16) __half sw[BlockN][kF16Stride];
    __shared__ __align__(16) __half sx[BlockM][kF16Stride];
    __shared__ float s_scale[BlockM];

    const int n_base = blockIdx.x * BlockN;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int lane_quad = lane & 3;
    const int group = lane >> 2;
    const int warp = tid >> 5;
    const int warp_m = warp / kWarpsN;
    const int warp_n = warp % kWarpsN;
    const int row0 = warp_m * 16 + group;
    const int row1 = row0 + 8;

    float acc[kNTiles][4] = {};
    float prev0 = 1.0F, prev1 = 1.0F;
    const int row_bytes = (columns / kNvfp4Block) * kNvfp4BlockBytes;
    const int subblocks = BlockN * 4;

    for (int k_base = 0; k_base < columns; k_base += kBatchTileK) {
        if (tid < subblocks) {
            const int n = tid >> 2;
            const int s = tid & 3;
            const int gn = n_base + n;
            float scale = 0.0F;
            unsigned q0 = 0, q1 = 0;
            if (gn < n_rows) {
                const unsigned char* blk =
                    w + static_cast<std::size_t>(gn) * row_bytes +
                    static_cast<std::size_t>(k_base / kNvfp4Block) * kNvfp4BlockBytes;
                q0 = __ldg(reinterpret_cast<const unsigned*>(blk + 4 + s * 8));
                q1 = __ldg(reinterpret_cast<const unsigned*>(blk + 8 + s * 8));
                scale = ue4m3_to_f32(__ldg(blk + s));
            }
            const unsigned codes[4] = {q0 & 0x0F0F0F0Fu, q1 & 0x0F0F0F0Fu,
                                       (q0 >> 4) & 0x0F0F0F0Fu, (q1 >> 4) & 0x0F0F0F0Fu};
            __half* dst = sw[n] + s * kNvfp4Sub;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const unsigned code = codes[c];
                dst[4 * c + 0] = __float2half_rn(kNvfp4Values[code & 0xFu] * scale);
                dst[4 * c + 1] = __float2half_rn(kNvfp4Values[(code >> 8) & 0xFu] * scale);
                dst[4 * c + 2] = __float2half_rn(kNvfp4Values[(code >> 16) & 0xFu] * scale);
                dst[4 * c + 3] = __float2half_rn(kNvfp4Values[code >> 24] * scale);
            }
        }

        const int r = tid >> 2;
        const int chunk = tid & 3;
        const bool active = tid < BlockM * 4;
        float v[16];
        if (active) {
            const int local = row_base + r;
            const int gr = expert.row_offset + local;
            const int src = rows != nullptr ? __ldg(rows + gr) : gr;
            const int kk0 = k_base + chunk * kNvfp4Sub;
            float vmax = 0.0F;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (local < m && kk0 + i < columns) {
                    const std::size_t at =
                        static_cast<std::size_t>(src) * columns + kk0 + i;
                    const float gate = __ldg(x + at);
                    // The down projection folds silu(gate) * up into its
                    // activation load, which is exactly what materialising the
                    // intermediate and reading it back would compute.
                    v[i] = x2 != nullptr ? gate / (1.0f + __expf(-gate)) * __ldg(x2 + at)
                                         : gate;
                } else {
                    v[i] = 0.0F;
                }
                vmax = fmaxf(vmax, fabsf(v[i]));
            }
            vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, 1));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, 2));
            if (chunk == 0) {
                int exponent = 0;
                (void)frexpf(vmax, &exponent);
                int shift = vmax > 0.0F ? 10 - exponent : 0;
                shift = shift > 120 ? 120 : (shift < -120 ? -120 : shift);
                s_scale[r] = exp2f(static_cast<float>(shift));
            }
        }
        __syncthreads();
        if (active) {
            const float scale = s_scale[r];
            __half* dst = sx[r] + chunk * kNvfp4Sub;
#pragma unroll
            for (int i = 0; i < 16; ++i) dst[i] = __float2half_rn(v[i] * scale);
        }
        __syncthreads();

        const float cur0 = s_scale[row0];
        const float cur1 = s_scale[row1];
        if (k_base != 0) {
            const float ratio0 = cur0 / prev0;
            const float ratio1 = cur1 / prev1;
#pragma unroll
            for (int t = 0; t < kNTiles; ++t) {
                acc[t][0] *= ratio0;
                acc[t][1] *= ratio0;
                acc[t][2] *= ratio1;
                acc[t][3] *= ratio1;
            }
        }
        prev0 = cur0;
        prev1 = cur1;

        const int k_end = columns - k_base < kBatchTileK ? columns - k_base : kBatchTileK;
        const int col_step = 8 * kNTiles;
        for (int kk = 0; kk + 8 <= k_end; kk += 8) {
            const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(
                &sx[row0][kk + 2 * lane_quad]);
            const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(
                &sx[row1][kk + 2 * lane_quad]);
#pragma unroll
            for (int t = 0; t < kNTiles; ++t) {
                const int feature = warp_n * col_step + t * 8 + group;
                const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(
                    &sw[feature][kk + 2 * lane_quad]);
                mma_m16n8k8_f16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, b0);
            }
        }
        __syncthreads();
    }

    const int col_base = n_base + warp_n * (8 * kNTiles);
#pragma unroll
    for (int t = 0; t < kNTiles; ++t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = col_base + t * 8 + 2 * lane_quad + (j & 1);
            const int local = row_base + (j >= 2 ? row1 : row0);
            if (col < n_rows && local < m) {
                const float norm = 1.0F / (j >= 2 ? prev1 : prev0);
                y[(static_cast<std::size_t>(expert.row_offset + local)) * n_rows + col] =
                    acc[t][j] * norm * global_scale;
            }
        }
    }
}

// FP32-math variant of the grouped expert GEMM (STRATA_FLINT_PREFILL_MATH=fp32),
// for the serial-reference comparison: the same NVFP4 decode, FP32 activation
// load, accumulation order and epilogue as k_linear_batched<Nvfp4>, with the
// grouped row map and the down projection's folded silu(gate) * up. One block
// per (expert, N tile, M tile); the row of each tile is looked up in the
// grouped map exactly like the FP16 variant.
template <int BlockM>
__global__ void k_linear_grouped_f32_nvfp4(const GroupedExpertWeights* __restrict__ experts,
                                           const float* __restrict__ x,
                                           const float* __restrict__ x2,
                                           const int* __restrict__ rows, int n_rows,
                                           int columns, int projection, float* __restrict__ y) {
    const GroupedExpertWeights expert = experts[blockIdx.z];
    const int m = expert.rows;
    const int row_base = blockIdx.y * BlockM;
    if (row_base >= m) return;
    const float global_scale = projection == 0   ? expert.gate_scale
                               : projection == 1 ? expert.up_scale
                                                 : expert.down_scale;
    const void* w = projection == 0   ? expert.gate
                    : projection == 1 ? expert.up
                                      : expert.down;

    __shared__ float sw[kBatchTileK][kBatchWeightStride];
    __shared__ float sx[kBatchTileK][BlockM + 1];
    const int n_base = blockIdx.x * kBatchTileN;
    float acc[BlockM / 16][4] = {};
    for (int k_base = 0; k_base < columns; k_base += kBatchTileK) {
        const int k_end = columns - k_base < kBatchTileK ? columns - k_base : kBatchTileK;
        load_weight_tile<true>(w, n_base, n_rows, k_base, columns, sw);
        // Grouped input tile: row r of the tile is the expert's grouped row
        // row_base + r, whose source is the row map (null for the down
        // projection, which reads grouped-order contiguously).
        for (int idx = threadIdx.x; idx < BlockM * kBatchTileK; idx += kBatchThreads) {
            const int r = idx >> 6;  // kBatchTileK == 64
            const int k = idx & 63;
            const int local = row_base + r;
            const int grouped = expert.row_offset + local;
            const int source = rows != nullptr ? __ldg(rows + grouped) : grouped;
            const int gk = k_base + k;
            float value = 0.0F;
            if (local < m && gk < columns) {
                const std::size_t at = static_cast<std::size_t>(source) * columns + gk;
                value = __ldg(x + at);
                // The down projection folds silu(gate) * up into the load,
                // exactly like the FP16 grouped kernel and k_silu_mul.
                if (x2 != nullptr)
                    value = value / (1.0f + __expf(-value)) * __ldg(x2 + at);
            }
            sx[k][r] = value;
        }
        __syncthreads();
        accumulate_tile<BlockM>(sw, sx, k_end, acc);
        __syncthreads();
    }
    const int tx = threadIdx.x & 15;  // 4 output columns
    const int ty = threadIdx.x >> 4;  // rows ty + 16*i
#pragma unroll
    for (int i = 0; i < BlockM / 16; ++i) {
        const int local = row_base + ty + 16 * i;
        if (local >= m) continue;
        const int grouped = expert.row_offset + local;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n_base + 4 * tx + j;
            if (col < n_rows) {
                y[static_cast<std::size_t>(grouped) * static_cast<std::size_t>(n_rows) + col] =
                    acc[i][j] * global_scale;
            }
        }
    }
}

// One block per routed row: the sum over its ranks, in ascending rank order,
// which is deterministic and independent of expert completion order.
__global__ void k_scatter_add_grouped(const float* __restrict__ expert_out,
                                      const int* __restrict__ slots,
                                      const float* __restrict__ weights, int ranks, int hidden,
                                      float* __restrict__ routed_out) {
    const int row = blockIdx.x;
    const std::size_t base = static_cast<std::size_t>(row) * static_cast<std::size_t>(ranks);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        float acc = 0.0F;
        for (int r = 0; r < ranks; ++r) {
            const std::size_t slot = static_cast<std::size_t>(__ldg(slots + base + r));
            acc = fmaf(__ldg(weights + slot),
                       __ldg(expert_out + slot * static_cast<std::size_t>(hidden) + d), acc);
        }
        routed_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden) + d] = acc;
    }
}

// --------------------------------------------------------------- embedding --
__global__ void k_embedding(const unsigned short* __restrict__ table, int token, int hidden,
                            float* __restrict__ out) {
    const unsigned short* row = table + static_cast<std::size_t>(token) * hidden;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += blockDim.x * gridDim.x) {
        out[i] = bf16_to_f32(row[i]);
    }
}

// One row per blockIdx.y. The host wrapper has already rejected an out-of-range
// id; the guard here only keeps a stale id from reading outside the table.
__global__ void k_embedding_batched(const unsigned short* __restrict__ table, int vocabulary,
                                    const int* __restrict__ tokens, int hidden,
                                    float* __restrict__ out) {
    const int r = blockIdx.y;
    const int token = tokens[r];
    if (token < 0 || token >= vocabulary) return;
    const unsigned short* row = table + static_cast<std::size_t>(token) * hidden;
    float* dst = out + static_cast<std::size_t>(r) * hidden;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += blockDim.x * gridDim.x) {
        dst[i] = bf16_to_f32(row[i]);
    }
}

// ---------------------------------------------------------------- rms norm --
// One block per group; the group is re-read after the reduction (L1 resident),
// so x == y is safe.
__global__ void k_rms_norm(const float* __restrict__ x, float* __restrict__ y,
                           const unsigned short* __restrict__ w, int dimension, float eps) {
    __shared__ float red[32];
    const int g = blockIdx.x;
    const float* xg = x + static_cast<std::size_t>(g) * dimension;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < dimension; i += blockDim.x) {
        const float v = xg[i];
        sum = fmaf(v, v, sum);
    }
    const float rstd = rsqrtf(block_sum(sum, red) / static_cast<float>(dimension) + eps);
    float* yg = y + static_cast<std::size_t>(g) * dimension;
    for (int i = threadIdx.x; i < dimension; i += blockDim.x) {
        const float scale = w ? bf16_to_f32(w[i]) : 1.0f;
        yg[i] = xg[i] * rstd * scale;
    }
}

// -------------------------------------------------------------------- rope --
// One thread per (head, rotary pair). The angle is formed in double: inv_freq
// only takes head_dim/2 distinct values per call but doubles as cheaply as a
// precomputed table would need a cache, and this keeps absolute positions up to
// the checkpoint's 262144 faithful.
__device__ __forceinline__ void rope_apply(float* __restrict__ q, float* __restrict__ k,
                                           int q_heads, int head_dim, int position, float theta,
                                           int idx) {
    const int pairs = head_dim >> 1;
    const int head = idx / pairs;
    const int i = idx - head * pairs;
    float* base = head < q_heads ? q + static_cast<std::size_t>(head) * head_dim
                                 : k + static_cast<std::size_t>(head - q_heads) * head_dim;
    const double inv = pow(static_cast<double>(theta), -2.0 * static_cast<double>(i) / head_dim);
    double s = 0.0, c = 0.0;
    sincos(static_cast<double>(position) * inv, &s, &c);
    const float a = base[i], b = base[i + pairs];
    base[i] = static_cast<float>(static_cast<double>(a) * c - static_cast<double>(b) * s);
    base[i + pairs] = static_cast<float>(static_cast<double>(b) * c + static_cast<double>(a) * s);
}

// position_ptr, when set, replaces `position` with a value read at execution
// time (graph replay); a negative one leaves q and k untouched.
__global__ void k_rope(float* __restrict__ q, float* __restrict__ k, int q_heads, int kv_heads,
                       int head_dim, int position, const int* __restrict__ position_ptr,
                       float theta) {
    const int total = (q_heads + kv_heads) * (head_dim >> 1);
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    if (position_ptr != nullptr) position = *position_ptr;
    if (position < 0) return;
    rope_apply(q, k, q_heads, head_dim, position, theta, idx);
}

// One row per blockIdx.y; the element index inside a row is blockIdx.x * blockDim.x + threadIdx.x.
__global__ void k_rope_batched(float* __restrict__ q, float* __restrict__ k, int q_heads,
                               int kv_heads, int head_dim, int position0, float theta) {
    const int per_row = (q_heads + kv_heads) * (head_dim >> 1);
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= per_row) return;
    const int r = blockIdx.y;
    const std::size_t q_row = static_cast<std::size_t>(r) * q_heads * head_dim;
    const std::size_t k_row = static_cast<std::size_t>(r) * kv_heads * head_dim;
    rope_apply(q + q_row, k + k_row, q_heads, head_dim, position0 + r, theta, idx);
}

// --------------------------------------------------------------- attention --
constexpr int kAttnWarps = 8;
constexpr int kAttnThreads = kAttnWarps * 32;

__global__ void k_kv_append(const float* __restrict__ k, const float* __restrict__ v,
                            unsigned short* __restrict__ kc, unsigned short* __restrict__ vc,
                            int capacity, int head_dim, int position,
                            const int* __restrict__ position_ptr) {
    if (position_ptr != nullptr) position = *position_ptr;
    if (position < 0) return;
    const int kvh = blockIdx.x;
    const int row = position % capacity;
    unsigned short* krow = kc + (static_cast<std::size_t>(kvh) * capacity + row) * head_dim;
    unsigned short* vrow = vc + (static_cast<std::size_t>(kvh) * capacity + row) * head_dim;
    const float* ksrc = k + static_cast<std::size_t>(kvh) * head_dim;
    const float* vsrc = v + static_cast<std::size_t>(kvh) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        krow[d] = f32_to_bf16(ksrc[d]);
        vrow[d] = f32_to_bf16(vsrc[d]);
    }
}

// One block per (KV head, chunk row). The whole chunk is written before any
// attention block reads, and attention_batched's ring precondition guarantees
// the m rows land on distinct ring rows.
__global__ void k_kv_append_batched(const float* __restrict__ k, const float* __restrict__ v,
                                    unsigned short* __restrict__ kc,
                                    unsigned short* __restrict__ vc, int kv_heads, int capacity,
                                    int head_dim, int position0, int m) {
    const int kvh = blockIdx.x;
    const int r = blockIdx.y;
    if (r >= m) return;
    const int row = (position0 + r) % capacity;
    const std::size_t q_row = (static_cast<std::size_t>(r) * kv_heads + kvh) * head_dim;
    unsigned short* krow = kc + (static_cast<std::size_t>(kvh) * capacity + row) * head_dim;
    unsigned short* vrow = vc + (static_cast<std::size_t>(kvh) * capacity + row) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        krow[d] = f32_to_bf16(k[q_row + d]);
        vrow[d] = f32_to_bf16(v[q_row + d]);
    }
}

// One block per query head. The 8 warps split the visible position range into
// contiguous slices, run an independent online-softmax accumulation per slice
// (warp shuffles only, no per-position block sync), and merge once at the end.
// The learned sink is a single extra logit in warp 0 with no value term.
//
// blockIdx.y selects the chunk row: row r is the token at position0 + r and
// reads/writes its own slice of q/out. A single-token launch uses y == 0.
//
// This is the prefill kernel (attention_batched) and the decode fallback for
// shapes the split-KV kernel below does not cover (head_dim != 128, or more
// query heads per KV head than a block has warps). It re-reads the whole cache
// once per query head, which is why decode prefers the GQA-aware kernel.
__global__ void k_attention(const float* __restrict__ q, const unsigned short* __restrict__ sinks,
                            const unsigned short* __restrict__ kc,
                            const unsigned short* __restrict__ vc, float* __restrict__ out,
                            int q_heads, int kv_heads, int head_dim, int position0,
                            const int* __restrict__ position_ptr, int capacity, int window) {
    // A device-side position (graph replay) replaces position0; the whole
    // block reads the same value, so the early exit is block-uniform.
    if (position_ptr != nullptr) position0 = *position_ptr;
    if (position0 < 0) return;
    const int h = blockIdx.x;
    const int r = blockIdx.y;
    const int position = position0 + r;
    const std::size_t row_offset =
        static_cast<std::size_t>(r) * q_heads * head_dim;
    const float* qrow = q + row_offset;
    float* orow = out + row_offset;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group = q_heads / kv_heads;
    const int kvh = h / group;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    int start = 0;
    if (window > 0) start = position - window + 1 > 0 ? position - window + 1 : 0;
    if (position - start + 1 > capacity) start = position - capacity + 1;  // caller overran its ring
    const int n = position - start + 1;

    extern __shared__ float smem[];  // warps*(head_dim + 3): acc, m, l, corr
    float* sacc = smem;
    float* sm_ = sacc + static_cast<std::size_t>(kAttnWarps) * head_dim;
    float* sl = sm_ + kAttnWarps;
    float* scorr = sl + kAttnWarps;

    const float* qh = qrow + static_cast<std::size_t>(h) * head_dim;
    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + 32 * i;
        qv[i] = d < head_dim ? qh[d] : 0.0f;
    }

    float m = -1.0e30f, l = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (warp == 0 && sinks != nullptr) {
        m = bf16_to_f32(sinks[h]);
        l = 1.0f;  // exp(sink - sink)
    }

    const int per = (n + kAttnWarps - 1) / kAttnWarps;
    const int wbegin = start + warp * per;
    const int wend = wbegin + per < position + 1 ? wbegin + per : position + 1;
    if (wend > wbegin) {
        int row = wbegin % capacity;
        const unsigned short* __restrict__ kbase =
            kc + static_cast<std::size_t>(kvh) * capacity * head_dim;
        const unsigned short* __restrict__ vbase =
            vc + static_cast<std::size_t>(kvh) * capacity * head_dim;
        for (int p = wbegin; p < wend; ++p) {
            const unsigned short* krow = kbase + static_cast<std::size_t>(row) * head_dim;
            float part = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + 32 * i;
                if (d < head_dim) part = fmaf(qv[i], bf16_to_f32(krow[d]), part);
            }
            const float score = warp_sum(part) * scale;
            const float mnew = fmaxf(m, score);
            const float corr = __expf(m - mnew);
            const float pscore = __expf(score - mnew);
            l = l * corr + pscore;
            const unsigned short* vrow = vbase + static_cast<std::size_t>(row) * head_dim;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + 32 * i;
                if (d < head_dim) {
                    acc[i] = fmaf(pscore, bf16_to_f32(vrow[d]), acc[i] * corr);
                }
            }
            m = mnew;
            if (++row == capacity) row = 0;
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + 32 * i;
        if (d < head_dim) sacc[static_cast<std::size_t>(warp) * head_dim + d] = acc[i];
    }
    if (lane == 0) {
        sm_[warp] = m;
        sl[warp] = l;
    }
    __syncthreads();

    if (warp != 0) return;
    float gm = -1.0e30f;
#pragma unroll
    for (int w = 0; w < kAttnWarps; ++w) gm = fmaxf(gm, sm_[w]);
    if (lane < kAttnWarps) {
        const float wm = sm_[lane];
        scorr[lane] = wm > -1.0e29f ? __expf(wm - gm) : 0.0f;
    }
    __syncwarp();
    float gl = 0.0f;
#pragma unroll
    for (int w = 0; w < kAttnWarps; ++w) gl = fmaf(sl[w], scorr[w], gl);
    const float inv = gl > 0.0f ? 1.0f / gl : 0.0f;
    float* oh = orow + static_cast<std::size_t>(h) * head_dim;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + 32 * i;
        if (d < head_dim) {
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < kAttnWarps; ++w) {
                a = fmaf(sacc[static_cast<std::size_t>(w) * head_dim + d], scorr[w], a);
            }
            oh[d] = a * inv;
        }
    }
}


// ------------------------------------------- prefill (chunked) attention --
// One block per (KV head, tile of query rows). All query heads of a KV head's
// GQA group run in the same block (one warp per head), and the K/V rows of the
// tile's whole visible span are staged in shared memory once, so each KV row
// crosses DRAM once per block instead of once per query head. That is the
// model's 8x GQA ratio on the read side; the shared tile also serves every
// query row of the tile.
//
// Each lane owns four of the 128 head dimensions, so a QK dot is 4 FMAs plus a
// 5-step butterfly and the PV update is 4 FMAs straight into the row's FP32
// accumulator. Rows inside the tile keep their own online-softmax state
// (m, l, acc[4]) in registers, which is what lets one K/V tile serve them all.
// Causal masking and the inclusive sliding window are applied per row (the
// tile range is the union of the rows' visible ranges); the learned sink is the
// initial m/l of each head exactly like k_attention's first warp. Ring rows are
// resolved while staging (position % capacity), so the kernel never assumes a
// contiguous cache.
constexpr int kPrefillTile = 64;   // staged K/V rows per iteration
constexpr int kPrefillRows = 16;   // query rows (and warps) per block

__device__ __forceinline__ void widen_bf16x4(const uint2 raw, float* f) {
    f[0] = __uint_as_float(raw.x << 16);
    f[1] = __uint_as_float(raw.x & 0xffff0000u);
    f[2] = __uint_as_float(raw.y << 16);
    f[3] = __uint_as_float(raw.y & 0xffff0000u);
}

__global__ void __launch_bounds__(32 * kPrefillRows, 1) k_attention_prefill(
    const float* __restrict__ q, const unsigned short* __restrict__ sinks,
    const unsigned short* __restrict__ kc, const unsigned short* __restrict__ vc,
    float* __restrict__ out, int q_heads, int kv_heads, int position0, int m, int capacity,
    int window) {
    __shared__ unsigned short sk[kPrefillTile][128];
    __shared__ unsigned short sv[kPrefillTile][128];

    const int kvh = blockIdx.x;
    const int r0 = blockIdx.y * kPrefillRows;
    if (r0 >= m) return;
    const int group = q_heads / kv_heads;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nrows = min(kPrefillRows, m - r0);
    const int row = warp;
    const bool active = row < nrows;
    const float scale = rsqrtf(128.0f);

    // One warp per query row; its eight group heads' q, online-softmax max and
    // denominator, and FP32 accumulator live in registers (four dims a lane).
    float qreg[8][4];
    float acc[8][4];
    float head_max[8];
    float head_sum[8];
    for (int h = 0; h < 8; ++h) {
        head_max[h] = -1.0e30f;
        head_sum[h] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qreg[h][i] = 0.0f;
            acc[h][i] = 0.0f;
        }
    }
    if (active) {
        // A compile-time head bound keeps the per-head arrays in registers;
        // the predicate is warp-uniform and group <= 8.
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            if (h >= group) continue;
            const int head = kvh * group + h;
            const std::size_t offset =
                (static_cast<std::size_t>(r0 + row) * q_heads + head) * 128U +
                static_cast<std::size_t>(lane) * 4U;
            const float4 qv = *reinterpret_cast<const float4*>(q + offset);
            qreg[h][0] = qv.x;
            qreg[h][1] = qv.y;
            qreg[h][2] = qv.z;
            qreg[h][3] = qv.w;
            if (sinks != nullptr) {
                head_max[h] = bf16_to_f32(sinks[head]);
                head_sum[h] = 1.0f;
            }
        }
    }

    const int position = position0 + r0 + row;
    int row_start = 0;
    if (window > 0) row_start = position - window + 1 > 0 ? position - window + 1 : 0;
    if (position - row_start + 1 > capacity) row_start = position - capacity + 1;
    // The tile's rows are consecutive positions, so the union range is the
    // first row's start through the last row's position.
    const int first_position = position0 + r0;
    const int union_begin = window > 0 ? max(0, first_position - window + 1) : 0;
    const int union_end = position0 + r0 + nrows;
    const unsigned short* __restrict__ kbase =
        kc + static_cast<std::size_t>(kvh) * static_cast<std::size_t>(capacity) * 128U;
    const unsigned short* __restrict__ vbase =
        vc + static_cast<std::size_t>(kvh) * static_cast<std::size_t>(capacity) * 128U;

    for (int tile = union_begin; tile < union_end; tile += kPrefillTile) {
        const int count = min(kPrefillTile, union_end - tile);
        // 16-byte loads: one uint4 per 8 BF16 values, 16 chunks per row.
        for (int index = tid; index < count * 16; index += 32 * kPrefillRows) {
            const int local = index >> 4;
            const int chunk = index & 15;
            const int ring = (tile + local) % capacity;
            const std::size_t offset = static_cast<std::size_t>(ring) * 128U +
                                        static_cast<std::size_t>(chunk) * 8U;
            *reinterpret_cast<uint4*>(&sk[local][chunk * 8]) =
                *reinterpret_cast<const uint4*>(kbase + offset);
            *reinterpret_cast<uint4*>(&sv[local][chunk * 8]) =
                *reinterpret_cast<const uint4*>(vbase + offset);
        }
        __syncthreads();
        if (active) {
            const int lo = max(tile, row_start) - tile;
            const int hi = min(tile + count, position + 1) - tile;
            float mm[8], ll[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                mm[h] = head_max[h];
                ll[h] = head_sum[h];
            }
            for (int local = lo; local < hi; ++local) {
                float kv[4];
                widen_bf16x4(*reinterpret_cast<const uint2*>(&sk[local][lane * 4]), kv);
                float vv[4];
                widen_bf16x4(*reinterpret_cast<const uint2*>(&sv[local][lane * 4]), vv);
                // One butterfly for all eight heads: the same 40 shuffles as
                // eight separate warp_sum() calls but only five dependent
                // steps, which is what keeps the per-position loop issue-bound
                // instead of shuffle-latency-bound.
                float part[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    part[h] = qreg[h][0] * kv[0] + qreg[h][1] * kv[1] + qreg[h][2] * kv[2] +
                              qreg[h][3] * kv[3];
                }
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        part[h] += __shfl_xor_sync(0xffffffffu, part[h], offset);
                    }
                }
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    if (h >= group) continue;
                    const float score = part[h] * scale;
                    const float mnew = fmaxf(mm[h], score);
                    const float corr = __expf(mm[h] - mnew);
                    const float pscore = __expf(score - mnew);
                    ll[h] = ll[h] * corr + pscore;
                    acc[h][0] = fmaf(pscore, vv[0], acc[h][0] * corr);
                    acc[h][1] = fmaf(pscore, vv[1], acc[h][1] * corr);
                    acc[h][2] = fmaf(pscore, vv[2], acc[h][2] * corr);
                    acc[h][3] = fmaf(pscore, vv[3], acc[h][3] * corr);
                    mm[h] = mnew;
                }
            }
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                head_max[h] = mm[h];
                head_sum[h] = ll[h];
            }
        }
        __syncthreads();
    }

    if (active) {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            if (h >= group) continue;
            const float inv = head_sum[h] > 0.0f ? 1.0f / head_sum[h] : 0.0f;
            const int head = kvh * group + h;
            const std::size_t offset =
                (static_cast<std::size_t>(r0 + row) * q_heads + head) * 128U +
                static_cast<std::size_t>(lane) * 4U;
            const float4 value = make_float4(acc[h][0] * inv, acc[h][1] * inv, acc[h][2] * inv,
                                             acc[h][3] * inv);
            *reinterpret_cast<float4*>(out + offset) = value;
        }
    }
}

// ---------------------------------------------------- split-KV decode ------
// The single-token fast path. One block per (KV head, position split) and one
// warp per query head of that KV head's group, so a K/V row crosses DRAM once
// and the other `group - 1` warps read it from the SM's L1 instead of fetching
// their own copy (the old k_attention above re-reads the whole cache once per
// query head, i.e. 8x for this model's GQA ratio).
//
// A warp iteration covers two positions, one per half-warp, each lane holding
// dims [8*(lane&15), 8*(lane&15)+8) of its position's K and V rows: exactly one
// 16-byte (8 x BF16) load per row, so the QK dot is an 8-term FMA chain plus a
// 16-lane butterfly and the PV update stays in registers.
//
// Each (split, head) writes its online-softmax partial (m, l, acc[head_dim]) to
// the workspace. The last block of a KV head to finish (completion counter)
// folds every partial of that head's group in ascending split order, adds the
// learned sink logit exactly once (no value term) and writes `out`. The launch
// grid is fixed by capacity/window (graph replay), but the visible length at
// execution time decides how many splits run, so a short context neither pays
// for idle splits' partials nor their fold.
constexpr int kDecodeWarps = 8;
constexpr int kDecodeThreads = kDecodeWarps * 32;
constexpr int kDecodeHeadDim = kAttentionSplitHeadDim;
constexpr int kDecodeStride = kDecodeHeadDim + 4;  // m, l, pad, acc[head_dim]
constexpr int kDecodeChunk = 256;     // target positions per split at full range
constexpr int kDecodeMinSplits = 12;  // floor for short rings, launch and run time
constexpr int kDecodeMinChunk = 64;   // fewest positions worth a split

// Split `split` of the visible range [start, start + n), computed identically by
// the accumulation blocks and by the fold.
__device__ __forceinline__ void attention_split_bounds(int start, int n, int splits, int split,
                                                       int* begin, int* end) {
    const int per = n > 0 ? (n + splits - 1) / splits : 0;
    const int stop = start + n;
    int lo = start + split * per;
    if (lo > stop) lo = stop;
    int hi = lo + per;
    if (hi > stop) hi = stop;
    *begin = lo;
    *end = hi;
}

// A split whose slice is shorter than kDecodeMinChunk positions writes more
// partial state than the K/V it reads, so the run-time length caps how many
// splits do work. The launch grid stays fixed (graph replay), but at a short
// position only the first few splits run and the fold reads only those. Derived
// from the position like the split bounds, so both sides agree.
__device__ __forceinline__ int attention_effective_splits(int n, int splits) {
    int used = (n + kDecodeMinChunk - 1) / kDecodeMinChunk;
    // A range shorter than one chunk is only a handful of row pairs: four
    // splits keep the chain short without paying for a 12-way fold.
    const int floor_splits = n >= kDecodeMinChunk ? kDecodeMinSplits : 4;
    if (used < floor_splits) used = floor_splits;
    if (used > splits) used = splits;
    return used < 1 ? 1 : used;
}

// How many of those splits own at least one position (the rest are no-ops that
// write no partial and must not be read by the fold).
__device__ __forceinline__ int attention_used_splits(int n, int splits) {
    const int per = n > 0 ? (n + splits - 1) / splits : 0;
    if (per == 0) return 0;
    const int used = (n + per - 1) / per;
    return used < splits ? used : splits;
}

__device__ __forceinline__ int ring_wrap(int row, int capacity) {
    while (row >= capacity) row -= capacity;
    return row;
}

__device__ __forceinline__ uint4 load_bf16x8(const unsigned short* base, int row) {
    return *reinterpret_cast<const uint4*>(base + static_cast<std::size_t>(row) * kDecodeHeadDim);
}

// Eight values of a 16-byte BF16 load, widened exactly like bf16_to_f32().
__device__ __forceinline__ void widen_bf16x8(const uint4 raw, float* f) {
    f[0] = __uint_as_float(raw.x << 16);
    f[1] = __uint_as_float(raw.x & 0xffff0000u);
    f[2] = __uint_as_float(raw.y << 16);
    f[3] = __uint_as_float(raw.y & 0xffff0000u);
    f[4] = __uint_as_float(raw.z << 16);
    f[5] = __uint_as_float(raw.z & 0xffff0000u);
    f[6] = __uint_as_float(raw.w << 16);
    f[7] = __uint_as_float(raw.w & 0xffff0000u);
}

__device__ __forceinline__ float half_warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 4, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8, 16);
    return v;
}

__global__ void __launch_bounds__(kDecodeThreads, 4) k_attention_decode(
    const float* __restrict__ q, const unsigned short* __restrict__ sinks,
    const unsigned short* __restrict__ kc, const unsigned short* __restrict__ vc,
    float* __restrict__ out, float* __restrict__ scratch, int q_heads, int kv_heads,
    int capacity, int window, int position0, const int* __restrict__ position_ptr,
    int splits) {
    // A device-side position (graph replay) replaces position0; block-uniform.
    if (position_ptr != nullptr) position0 = *position_ptr;
    if (position0 < 0) return;  // nothing appended, nothing attended, out untouched
    const int kvh = blockIdx.x;
    const int split = blockIdx.y;
    const int group = q_heads / kv_heads;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int half = lane >> 4;  // 0 = first position of the pair, 1 = second
    const int d0 = (lane & 15) * 8;
    const float scale = rsqrtf(static_cast<float>(kDecodeHeadDim));

    int start = 0;
    if (window > 0) start = position0 - window + 1 > 0 ? position0 - window + 1 : 0;
    if (position0 - start + 1 > capacity) start = position0 - capacity + 1;
    const int n = position0 - start + 1;
    const int active = attention_effective_splits(n, splits);
    int begin = 0, end = 0;
    attention_split_bounds(start, n, active, split, &begin, &end);

    if (warp < group && begin < end) {
        const int h = kvh * group + warp;
        const float* qh = q + static_cast<std::size_t>(h) * kDecodeHeadDim + d0;
        const float4 qlo = *reinterpret_cast<const float4*>(qh);
        const float4 qhi = *reinterpret_cast<const float4*>(qh + 4);
        float qv[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
        const unsigned short* krow =
            kc + static_cast<std::size_t>(kvh) * capacity * kDecodeHeadDim + d0;
        const unsigned short* vrow =
            vc + static_cast<std::size_t>(kvh) * capacity * kDecodeHeadDim + d0;
        float m = -1.0e30f, l = 0.0f;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        // One pair of positions per iteration, one per half-warp, with two pairs
        // of rows in flight: the pair after this one is already in registers and
        // the one after that is issued at the top of the body, so the softmax
        // update runs under two DRAM latencies instead of one.
        int row = begin % capacity;
        uint4 k0 = load_bf16x8(krow, ring_wrap(row + half, capacity));
        uint4 v0 = load_bf16x8(vrow, ring_wrap(row + half, capacity));
        int pre = ring_wrap(row + 2, capacity);
        uint4 k1 = load_bf16x8(krow, ring_wrap(pre + half, capacity));
        uint4 v1 = load_bf16x8(vrow, ring_wrap(pre + half, capacity));
        for (int p = begin; p < end; p += 2) {
            const uint4 kcur = k0, vcur = v0;
            // The odd position of the last pair may not exist; its ring row still
            // points into the cache, so the load is safe and simply unused.
            const bool live = half == 0 || p + 1 < end;
            k0 = k1;
            v0 = v1;
            row = ring_wrap(row + 2, capacity);
            const int ahead = ring_wrap(row + 2, capacity);
            k1 = load_bf16x8(krow, ring_wrap(ahead + half, capacity));
            v1 = load_bf16x8(vrow, ring_wrap(ahead + half, capacity));
            float kv[8], vv[8];
            widen_bf16x8(kcur, kv);
            widen_bf16x8(vcur, vv);
            float part = qv[0] * kv[0];
#pragma unroll
            for (int i = 1; i < 8; ++i) part = fmaf(qv[i], kv[i], part);
            part = half_warp_sum(part);
            if (live) {
                const float score = part * scale;
                const float mnew = fmaxf(m, score);
                const float corr = __expf(m - mnew);
                const float pscore = __expf(score - mnew);
                l = l * corr + pscore;
                m = mnew;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = fmaf(pscore, vv[i], acc[i] * corr);
            }
        }
        // Fold the two position streams this warp ran (one per half-warp).
        const float mo = __shfl_down_sync(0xffffffffu, m, 16);
        const float lo = __shfl_down_sync(0xffffffffu, l, 16);
        float ao[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) ao[i] = __shfl_down_sync(0xffffffffu, acc[i], 16);
        if (half == 0) {
            const float gm = fmaxf(m, mo);
            const float w0 = m > -1.0e29f ? __expf(m - gm) : 0.0f;
            const float w1 = mo > -1.0e29f ? __expf(mo - gm) : 0.0f;
            float* rec =
                scratch + (static_cast<std::size_t>(split) * q_heads + h) * kDecodeStride;
            if (lane == 0) {
                rec[0] = gm;
                rec[1] = l * w0 + lo * w1;
            }
            float4 olo, ohi;
            olo.x = fmaf(acc[0], w0, ao[0] * w1);
            olo.y = fmaf(acc[1], w0, ao[1] * w1);
            olo.z = fmaf(acc[2], w0, ao[2] * w1);
            olo.w = fmaf(acc[3], w0, ao[3] * w1);
            ohi.x = fmaf(acc[4], w0, ao[4] * w1);
            ohi.y = fmaf(acc[5], w0, ao[5] * w1);
            ohi.z = fmaf(acc[6], w0, ao[6] * w1);
            ohi.w = fmaf(acc[7], w0, ao[7] * w1);
            *reinterpret_cast<float4*>(rec + 4 + d0) = olo;
            *reinterpret_cast<float4*>(rec + 4 + d0 + 4) = ohi;
        }
    }

    // The last block of this KV head folds the group's partials. The counter
    // lives past the partials and is left zeroed for the next launch.
    if (begin < end) __threadfence();  // partial writes visible before the increment
    __shared__ bool s_last;
    __shared__ float s_weight[kDecodeWarps * kAttentionSplitLimit];
    if (threadIdx.x == 0) {
        unsigned* counters = reinterpret_cast<unsigned*>(
            scratch + static_cast<std::size_t>(kAttentionSplitLimit) * q_heads * kDecodeStride);
        const unsigned done = atomicAdd(counters + kvh, 1u);
        s_last = done + 1u == static_cast<unsigned>(splits);
        if (s_last) counters[kvh] = 0u;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();  // pairs with the writers' fences before their increments
    if (warp >= group) return;
    const int h = kvh * group + warp;
    // Partials are read through the L2 (__ldcg): they were written by other SMs
    // and this SM may still hold lines from an earlier launch. The per-split
    // (m, l) pair goes one-per-lane so the fold pays one memory latency rather
    // than `active` of them.
    const float* rec = scratch + static_cast<std::size_t>(h) * kDecodeStride;
    const std::size_t sstride = static_cast<std::size_t>(q_heads) * kDecodeStride;
    const int used = attention_used_splits(n, active);
    float m0 = -1.0e30f, l0 = 0.0f, m1 = -1.0e30f, l1 = 0.0f;
    if (lane < used) {
        const float2 ml = __ldcg(reinterpret_cast<const float2*>(rec + lane * sstride));
        m0 = ml.x;
        l0 = ml.y;
    }
    if (lane + 32 < used) {
        const float2 ml = __ldcg(reinterpret_cast<const float2*>(rec + (lane + 32) * sstride));
        m1 = ml.x;
        l1 = ml.y;
    }
    // The sink logit has no value term: its whole contribution is one
    // denominator weight, counted once for the token.
    const float sink = sinks != nullptr ? bf16_to_f32(sinks[h]) : -1.0e30f;
    float gm = fmaxf(fmaxf(sink, m0), m1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, o));
    float* weight = &s_weight[warp * kAttentionSplitLimit];
    float gl = 0.0f;
    if (lane < used) {
        weight[lane] = __expf(m0 - gm);
        gl = fmaf(l0, weight[lane], gl);
    }
    if (lane + 32 < used) {
        weight[lane + 32] = __expf(m1 - gm);
        gl = fmaf(l1, weight[lane + 32], gl);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) gl += __shfl_xor_sync(0xffffffffu, gl, o);
    // The sink logit has no value term: its whole contribution is this one
    // denominator weight, added once per lane *after* the warp sum.
    if (sinks != nullptr) gl += __expf(sink - gm);
    __syncwarp();
    const float inv_scale = gl > 0.0f ? 1.0f / gl : 0.0f;
    const int dim = lane * 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    // Four splits per step keeps four partial loads in flight instead of
    // serialising one DRAM latency per split.
    int s = 0;
    for (; s + 4 <= used; s += 4) {
        const float4 p0 = __ldcg(reinterpret_cast<const float4*>(rec + s * sstride + 4 + dim));
        const float4 p1 =
            __ldcg(reinterpret_cast<const float4*>(rec + (s + 1) * sstride + 4 + dim));
        const float4 p2 =
            __ldcg(reinterpret_cast<const float4*>(rec + (s + 2) * sstride + 4 + dim));
        const float4 p3 =
            __ldcg(reinterpret_cast<const float4*>(rec + (s + 3) * sstride + 4 + dim));
        a0 = fmaf(p0.x, weight[s], a0);
        a1 = fmaf(p0.y, weight[s], a1);
        a2 = fmaf(p0.z, weight[s], a2);
        a3 = fmaf(p0.w, weight[s], a3);
        a0 = fmaf(p1.x, weight[s + 1], a0);
        a1 = fmaf(p1.y, weight[s + 1], a1);
        a2 = fmaf(p1.z, weight[s + 1], a2);
        a3 = fmaf(p1.w, weight[s + 1], a3);
        a0 = fmaf(p2.x, weight[s + 2], a0);
        a1 = fmaf(p2.y, weight[s + 2], a1);
        a2 = fmaf(p2.z, weight[s + 2], a2);
        a3 = fmaf(p2.w, weight[s + 2], a3);
        a0 = fmaf(p3.x, weight[s + 3], a0);
        a1 = fmaf(p3.y, weight[s + 3], a1);
        a2 = fmaf(p3.z, weight[s + 3], a2);
        a3 = fmaf(p3.w, weight[s + 3], a3);
    }
    for (; s < used; ++s) {
        const float4 p = __ldcg(reinterpret_cast<const float4*>(rec + s * sstride + 4 + dim));
        const float w = weight[s];
        a0 = fmaf(p.x, w, a0);
        a1 = fmaf(p.y, w, a1);
        a2 = fmaf(p.z, w, a2);
        a3 = fmaf(p.w, w, a3);
    }
    float4 o;
    o.x = a0 * inv_scale;
    o.y = a1 * inv_scale;
    o.z = a2 * inv_scale;
    o.w = a3 * inv_scale;
    *reinterpret_cast<float4*>(out + static_cast<std::size_t>(h) * kDecodeHeadDim + dim) = o;
}

// --------------------------------------------------------------------- moe --
// One block per routing vector. Each round finds the best (score, lowest id)
// key with a packed 64-bit block maximum: the high half holds the monotone
// bit pattern of the non-negative sigmoid score, the low half the complement of
// the expert id, so equal scores fall to the lower id for free.
// One block per row (blockIdx.x); the single-token call launches one block.
__global__ void k_router_topk(const float* __restrict__ logits, int experts, int candidates,
                              int* __restrict__ ids, float* __restrict__ scores) {
    __shared__ float sscore[256];
    __shared__ unsigned char chosen[256];
    __shared__ unsigned long long red[32];
    __shared__ int sidx;
    const int r = blockIdx.x;
    const float* row_logits = logits + static_cast<std::size_t>(r) * experts;
    int* row_ids = ids + static_cast<std::size_t>(r) * candidates;
    float* row_scores = scores + static_cast<std::size_t>(r) * candidates;
    const int i = threadIdx.x;
    if (i < experts) {
        sscore[i] = 1.0f / (1.0f + expf(-row_logits[i]));
        chosen[i] = 0;
    }
    __syncthreads();
    for (int c = 0; c < candidates; ++c) {
        unsigned long long key = 0ull;
        if (i < experts && !chosen[i]) {
            key = (static_cast<unsigned long long>(__float_as_uint(sscore[i])) << 32) |
                  (0xffffffffu - static_cast<unsigned>(i));
        }
        key = block_max(key, red);
        if (i == 0) {
            const int sel = static_cast<int>(0xffffffffu - static_cast<unsigned>(key & 0xffffffffu));
            sidx = sel;
            row_ids[c] = sel;
            row_scores[c] = sscore[sel];
        }
        __syncthreads();
        if (i == sidx) chosen[i] = 1;
        __syncthreads();
    }
}

// dst[i, :] = src[rows[i], :]
__global__ void k_gather_rows(const float* __restrict__ src, const int* __restrict__ rows,
                              float* __restrict__ dst, int hidden) {
    const int i = blockIdx.y;
    const float* from = src + static_cast<std::size_t>(__ldg(rows + i)) * hidden;
    float* to = dst + static_cast<std::size_t>(i) * hidden;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < hidden; j += blockDim.x * gridDim.x) {
        to[j] = from[j];
    }
}

// dst[rows[i], :] += weights[i] * src[i, :]; rows are unique within the call.
__global__ void k_scatter_add_rows(const float* __restrict__ src, const int* __restrict__ rows,
                                   const float* __restrict__ weights, float* __restrict__ dst,
                                   int hidden) {
    const int i = blockIdx.y;
    const float* from = src + static_cast<std::size_t>(i) * hidden;
    float* to = dst + static_cast<std::size_t>(__ldg(rows + i)) * hidden;
    const float w = __ldg(weights + i);
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < hidden; j += blockDim.x * gridDim.x) {
        to[j] = fmaf(w, from[j], to[j]);
    }
}

__global__ void k_silu_mul(const float* __restrict__ gate, const float* __restrict__ up,
                           float* __restrict__ out, int width) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += blockDim.x * gridDim.x) {
        const float v = gate[i];
        out[i] = v / (1.0f + __expf(-v)) * up[i];
    }
}

__global__ void k_add_scaled(const float* __restrict__ x, float* __restrict__ y, float scale,
                             int width) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += blockDim.x * gridDim.x) {
        y[i] = fmaf(scale, x[i], y[i]);
    }
}

// ------------------------------------------------------- device-side token --
__global__ void k_embedding_token(const unsigned short* __restrict__ table, int vocabulary,
                                  const int* __restrict__ token, int hidden,
                                  float* __restrict__ out) {
    const int id = *token;
    const bool valid = id >= 0 && id < vocabulary;
    const unsigned short* row = table + static_cast<std::size_t>(valid ? id : 0) * hidden;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += blockDim.x * gridDim.x) {
        out[i] = valid ? bf16_to_f32(row[i]) : __int_as_float(0x7fc00000);
    }
}

// ------------------------------------------------------------ linear group --
// Several linear() launches sharing x, concatenated along the block index:
// entry g owns blocks [block_end[g-1], block_end[g]) with linear()'s 8 warps
// per block and linear()'s rows per warp, and each row runs the same row dot
// linear() would choose.
constexpr int kLinearWarps = 8;

struct LinearGroupArgs {
    const void* weight[kLinearGroupLimit];
    float* y[kLinearGroupLimit];
    int rows[kLinearGroupLimit];
    int columns[kLinearGroupLimit];
    float scale[kLinearGroupLimit];
    int block_end[kLinearGroupLimit];
    unsigned char rows_per_warp[kLinearGroupLimit];  // NVFP4: 1, 2 or 4
    unsigned char nvfp4[kLinearGroupLimit];
    unsigned char vectorized[kLinearGroupLimit];  // BF16 load path
    int count;
    int columns_max;  // widest entry's columns: the staged x copy's length
};

template <bool XVectorized, bool StageX>
__global__ void k_linear_group(const float* __restrict__ x, LinearGroupArgs a) {
    extern __shared__ __align__(16) float shared[];
    float* values = shared;
    float* sx = shared + kNvfp4Sub;
    if constexpr (StageX) nvfp4_stage_x<XVectorized>(sx, x, a.columns_max);
    load_nvfp4_values(values);  // barrier publishes both the table and the x copy
    int g = 0;
    while (g + 1 < a.count && static_cast<int>(blockIdx.x) >= a.block_end[g]) ++g;
    const int first_block = g == 0 ? 0 : a.block_end[g - 1];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int per_warp = a.rows_per_warp[g];
    const int row = ((static_cast<int>(blockIdx.x) - first_block) * kLinearWarps + warp) * per_warp;
    if (row >= a.rows[g]) return;
    const int columns = a.columns[g];
    if (a.nvfp4[g]) {
        // k_linear_nvfp4's multi-row warp with a runtime row count.
        const int valid = a.rows[g] - row < per_warp ? a.rows[g] - row : per_warp;
        const std::size_t row_bytes =
            static_cast<std::size_t>(columns / kNvfp4Block) * kNvfp4BlockBytes;
        const unsigned char* base = nvfp4_row(a.weight[g], row, columns);
        float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        for (int c = lane; c < (columns >> 4); c += 32) {
            float xv[kNvfp4Sub];
            if constexpr (StageX) {
                nvfp4_load_x_shared(sx, c, xv);
            } else {
                nvfp4_load_x<XVectorized>(x, c, xv);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (i < valid) acc[i] = nvfp4_apply(base + i * row_bytes, c, xv, values, acc[i]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < valid) {
                const float sum = warp_sum(acc[i]);
                if (lane == 0) a.y[g][row + i] = sum * a.scale[g];
            }
        }
        return;
    }
    const unsigned short* r =
        static_cast<const unsigned short*>(a.weight[g]) + static_cast<std::size_t>(row) * columns;
    const float acc = a.vectorized[g] ? bf16_row_dot<true>(r, x, columns, lane)
                                      : bf16_row_dot<false>(r, x, columns, lane);
    if (lane == 0) a.y[g][row] = acc * a.scale[g];
}

// ------------------------------------------------- fused attention prep ----
// One block per head row of the decode token: q heads, then k heads, then v
// heads. A q/k block is k_rms_norm's block for that group (same thread count,
// same block_sum order, same y = x * rstd * w), then -- when theta > 0 --
// k_rope's per-pair rotation of that head, and a k/v block finally writes the
// head to its ring row exactly as k_kv_append does.
__global__ void k_attention_prep(float* __restrict__ q, float* __restrict__ k,
                                 const float* __restrict__ v,
                                 const unsigned short* __restrict__ q_norm,
                                 const unsigned short* __restrict__ k_norm, float eps,
                                 float theta, unsigned short* __restrict__ kc,
                                 unsigned short* __restrict__ vc, int q_heads, int kv_heads,
                                 int head_dim, const int* __restrict__ position_ptr,
                                 int capacity) {
    __shared__ float red[32];
    const int position = *position_ptr;
    if (position < 0) return;
    const int head = blockIdx.x;
    const int ring_row = position % capacity;
    if (head >= q_heads + kv_heads) {  // v head: append only
        const int kvh = head - q_heads - kv_heads;
        const float* src = v + static_cast<std::size_t>(kvh) * head_dim;
        unsigned short* dst = vc + (static_cast<std::size_t>(kvh) * capacity + ring_row) * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) dst[d] = f32_to_bf16(src[d]);
        return;
    }
    const bool is_q = head < q_heads;
    float* xg = is_q ? q + static_cast<std::size_t>(head) * head_dim
                     : k + static_cast<std::size_t>(head - q_heads) * head_dim;
    const unsigned short* w = is_q ? q_norm : k_norm;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float value = xg[i];
        sum = fmaf(value, value, sum);
    }
    const float rstd = rsqrtf(block_sum(sum, red) / static_cast<float>(head_dim) + eps);
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float scale = w ? bf16_to_f32(w[i]) : 1.0f;
        xg[i] = xg[i] * rstd * scale;
    }
    if (theta > 0.0f) {
        __syncthreads();
        const int pairs = head_dim >> 1;
        // k_rope's (head, pair) index: q heads first, then k heads.
        for (int i = threadIdx.x; i < pairs; i += blockDim.x)
            rope_apply(q, k, q_heads, head_dim, position, theta, head * pairs + i);
    }
    if (is_q) return;
    __syncthreads();
    const int kvh = head - q_heads;
    unsigned short* dst = kc + (static_cast<std::size_t>(kvh) * capacity + ring_row) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) dst[d] = f32_to_bf16(xg[d]);
}

// ---------------------------------------------------------- device routing --
// One block of 256 threads per token. Every expert's packed key (monotone
// score bits high, complemented id low -- router_topk's key) is unique, so its
// rank is the number of larger keys: one pass sorts the candidates exactly as
// router_topk's repeated block maximum would. Thread 0 then runs
// flint::select_routes() verbatim over at most 256 candidates.
__device__ __forceinline__ bool route_eligible(unsigned char mode, unsigned char tier) {
    return mode == kSubstituteVram ? tier == kTierVram
                                   : (tier == kTierRam || tier == kTierVram);
}

__global__ void k_route_experts(const float* __restrict__ logits, RoutePlan p) {
    __shared__ unsigned long long keys[256];
    __shared__ int cand_id[256];
    __shared__ float cand_score[256];
    __shared__ unsigned char used[256];
    const int i = threadIdx.x;
    unsigned long long key = 0ull;
    float score = 0.0f;
    if (i < p.experts) {
        // The expression router_topk uses, so the scores are bit-identical.
        score = 1.0f / (1.0f + expf(-logits[i]));
        key = (static_cast<unsigned long long>(__float_as_uint(score)) << 32) |
              (0xffffffffu - static_cast<unsigned>(i));
    }
    keys[i] = key;
    used[i] = 0;
    __syncthreads();
    if (i < p.experts) {
        int rank = 0;
        for (int j = 0; j < p.experts; ++j) rank += keys[j] > key ? 1 : 0;
        if (rank < p.candidates) {
            cand_id[rank] = i;
            cand_score[rank] = score;
        }
    }
    __syncthreads();
    if (i != 0) return;

    const int top_k = p.top_k;
    int chosen[kRouteRankLimit];
    for (int r = 0; r < top_k; ++r) {
        chosen[r] = r;
        used[r] = 1;
    }
    unsigned substitutions = 0;
    const bool exact = p.substitution == kSubstituteOff || p.protect_ranks >= top_k ||
                       p.candidates <= top_k;
    if (!exact) {
        // Candidates are in descending order, so the first eligible unused one
        // is the best replacement; `next` only moves forward.
        int next = top_k;
        for (int r = p.protect_ranks; r < top_k; ++r) {
            if (route_eligible(p.substitution, p.tiers[cand_id[chosen[r]]])) continue;
            while (next < p.candidates &&
                   (used[next] != 0 || !route_eligible(p.substitution, p.tiers[cand_id[next]])))
                ++next;
            if (next >= p.candidates) break;
            used[chosen[r]] = 0;
            chosen[r] = next;
            used[next] = 1;
            ++next;
            ++substitutions;
        }
    }
    float sum = 0.0f;
    for (int r = 0; r < top_k; ++r) sum += cand_score[chosen[r]];
    const float denominator = sum + 1e-20f;
    for (int r = 0; r < top_k; ++r) {
        const int id = cand_id[chosen[r]];
        p.ids[r] = id;
        p.weights[r] = cand_score[chosen[r]] / denominator;
        if (p.table != nullptr) p.selected[r] = p.table[id];
        if (p.usage != nullptr) atomicAdd(p.usage + id, 1u);
    }
    if (p.substitutions != nullptr && substitutions != 0) atomicAdd(p.substitutions, substitutions);
}

// ---------------------------------------------------------- fused expert FFN --
// moe_gate_up: a warp owns Rows consecutive intermediate rows of one rank
// (Rows divides intermediate). Each lane loads its activations once per
// sub-block and feeds them to the gate and up rows; every dot is linear()'s
// row dot, and the result is scaled and combined exactly like silu_mul.
template <bool Nvfp4, bool XVectorized, int Rows>
__global__ void k_moe_gate_up(const float* __restrict__ x, const ExpertWeights* __restrict__ sel,
                              int columns, int intermediate, int total_rows,
                              float* __restrict__ mid) {
    __shared__ float values[kNvfp4Sub];
    if (Nvfp4) load_nvfp4_values(values);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp) * Rows;
    if (row0 >= total_rows) return;
    const int rank = row0 / intermediate;
    const int i0 = row0 - rank * intermediate;
    const ExpertWeights e = sel[rank];
    if (e.gate == nullptr) return;  // hybrid decode: the CPU owns this rank
    float gate[Rows], up[Rows];
    if (Nvfp4) {
        const std::size_t row_bytes =
            static_cast<std::size_t>(columns / kNvfp4Block) * kNvfp4BlockBytes;
        const unsigned char* gr = nvfp4_row(e.gate, i0, columns);
        const unsigned char* ur = nvfp4_row(e.up, i0, columns);
        const int chunks = columns >> 4;
        float ga[Rows], ua[Rows];
#pragma unroll
        for (int i = 0; i < Rows; ++i) ga[i] = ua[i] = 0.0F;
#pragma unroll(Rows >= 2 ? 1 : 2)
        for (int g = lane; g < chunks; g += 32) {
            float xv[kNvfp4Sub];
            nvfp4_load_x<XVectorized>(x, g, xv);
#pragma unroll
            for (int i = 0; i < Rows; ++i) {
                ga[i] = nvfp4_apply(gr + i * row_bytes, g, xv, values, ga[i]);
                ua[i] = nvfp4_apply(ur + i * row_bytes, g, xv, values, ua[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            gate[i] = warp_sum(ga[i]);
            up[i] = warp_sum(ua[i]);
        }
    } else {
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            const auto* g = static_cast<const unsigned short*>(e.gate) +
                            static_cast<std::size_t>(i0 + i) * columns;
            const auto* u = static_cast<const unsigned short*>(e.up) +
                            static_cast<std::size_t>(i0 + i) * columns;
            gate[i] = bf16_vectorized(e.gate, x, columns) ? bf16_row_dot<true>(g, x, columns, lane)
                                                          : bf16_row_dot<false>(g, x, columns, lane);
            up[i] = bf16_vectorized(e.up, x, columns) ? bf16_row_dot<true>(u, x, columns, lane)
                                                      : bf16_row_dot<false>(u, x, columns, lane);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            const float v = gate[i] * e.gate_scale;  // linear(gate) output
            const float w = up[i] * e.up_scale;      // linear(up) output
            mid[row0 + i] = v / (1.0f + __expf(-v)) * w;  // silu_mul
        }
    }
}

// moe_down_combine: a warp owns Rows consecutive hidden rows (Rows divides
// hidden). Phase 1 gathers every rank's per-lane partials so all ranks' weight
// loads are in flight together and each activation sub-block is loaded once
// for all Rows; phase 2 is linear(down)'s reduction and scale, accumulated in
// rank order exactly like add_scaled into a zeroed buffer, then the shared
// expert and the residual are added as the two add_scaled(.., 1) calls would.
template <bool Nvfp4, bool XVectorized, int Rows>
__global__ void k_moe_down_combine(const float* __restrict__ mid,
                                   const ExpertWeights* __restrict__ sel,
                                   const float* __restrict__ weights, int ranks, int intermediate,
                                   int hidden, const float* __restrict__ shared,
                                   float* __restrict__ residual) {
    __shared__ float values[kNvfp4Sub];
    if (Nvfp4) load_nvfp4_values(values);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int j0 = (blockIdx.x * (blockDim.x >> 5) + warp) * Rows;
    if (j0 >= hidden) return;
    float part[kRouteRankLimit][Rows];
#pragma unroll
    for (int r = 0; r < kRouteRankLimit; ++r) {
#pragma unroll
        for (int i = 0; i < Rows; ++i) part[r][i] = 0.0f;
        if (r < ranks && sel[r].gate != nullptr) {
            const void* down = sel[r].down;
            const float* xr = mid + static_cast<std::size_t>(r) * intermediate;
            if (Nvfp4) {
                const std::size_t row_bytes =
                    static_cast<std::size_t>(intermediate / kNvfp4Block) * kNvfp4BlockBytes;
                const unsigned char* row = nvfp4_row(down, j0, intermediate);
                const int chunks = intermediate >> 4;
                if (chunks <= 32) {
                    // One sub-block per lane (moe_intermediate 512): straight-line
                    // code, so every rank's loads are issued before any reduction.
                    if (lane < chunks) {
                        float xv[kNvfp4Sub];
                        nvfp4_load_x<XVectorized>(xr, lane, xv);
#pragma unroll
                        for (int i = 0; i < Rows; ++i)
                            part[r][i] = nvfp4_apply(row + i * row_bytes, lane, xv, values, 0.0f);
                    }
                } else {
                    for (int g = lane; g < chunks; g += 32) {
                        float xv[kNvfp4Sub];
                        nvfp4_load_x<XVectorized>(xr, g, xv);
#pragma unroll
                        for (int i = 0; i < Rows; ++i)
                            part[r][i] =
                                nvfp4_apply(row + i * row_bytes, g, xv, values, part[r][i]);
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < Rows; ++i) {
                    const auto* d = static_cast<const unsigned short*>(down) +
                                    static_cast<std::size_t>(j0 + i) * intermediate;
                    part[r][i] = bf16_vectorized(down, xr, intermediate)
                                     ? bf16_row_partial<true>(d, xr, intermediate, lane)
                                     : bf16_row_partial<false>(d, xr, intermediate, lane);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
        float routed = 0.0f;
#pragma unroll
        for (int r = 0; r < kRouteRankLimit; ++r) {
            if (r < ranks && sel[r].gate != nullptr) {
                const float out = warp_sum(part[r][i]) * sel[r].down_scale;  // linear(down)
                const float w = weights != nullptr ? weights[r] : 1.0f;
                routed = fmaf(w, out, routed);
            }
        }
        if (lane == 0) {
            const int j = j0 + i;
            if (shared != nullptr) routed = fmaf(1.0f, shared[j], routed);
            residual[j] = fmaf(1.0f, routed, residual[j]);
        }
    }
}

// ------------------------------------------------------ hybrid decode seam --
// The host responder polls `ready` in mapped memory, so both kernels read
// every per-token scalar (epoch, done, out) at execution time: a captured
// decode graph replays them for each new token with no host scalar baked in.
// Mapped host reads go through volatile loads (or __ldcv for the response),
// which bypass the caches: a replay must never reuse a previous token's data.
__device__ __forceinline__ unsigned long long globaltimer_ns() {
    unsigned long long ticks = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ticks));
    return ticks;
}

// The CPU takes far less than this per layer; a responder that never answers
// must not wedge the decode stream forever.
constexpr unsigned long long kHybridTimeoutNs = 2000000000ull;

__device__ __forceinline__ unsigned hybrid_seq(const unsigned* epoch, unsigned tag) {
    return *reinterpret_cast<const volatile unsigned*>(epoch) * kHybridTagStride + tag;
}

__global__ void k_hybrid_publish(const float* __restrict__ x, int hidden,
                                 const int* __restrict__ ids, const float* __restrict__ weights,
                                 const ExpertWeights* __restrict__ selected,
                                 const std::uint8_t* __restrict__ tiers, int top_k,
                                 ExpertWeights* __restrict__ gpu_selected, HybridSlot* slot,
                                 float* __restrict__ x_out, const unsigned* epoch, unsigned tag) {
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) x_out[i] = x[i];
    if (threadIdx.x == 0) {
        int count = 0;
        for (int r = 0; r < kRouteRankLimit; ++r) {
            if (r < top_k) {
                const int id = __ldg(ids + r);
                const bool on_host = __ldg(tiers + id) == kTierRam;
                slot->ids[r] = id;
                slot->weights[r] = __ldg(weights + r);
                slot->on_host[r] = static_cast<std::uint8_t>(on_host ? 1 : 0);
                // A rank the CPU computes has no GPU weight location; the
                // fused expert kernels skip exactly this null gate.
                gpu_selected[r] = on_host ? ExpertWeights{} : selected[r];
                count += on_host ? 1 : 0;
            } else {
                slot->ids[r] = 0;
                slot->weights[r] = 0.0f;
                slot->on_host[r] = 0;
            }
        }
        slot->count = count;
    }
    // Every thread's x_out stores must be system-visible before `ready` goes
    // out; thread 0 then publishes the sequence last.
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *reinterpret_cast<volatile unsigned*>(&slot->ready) = hybrid_seq(epoch, tag);
    }
}

__global__ void k_hybrid_await_add(HybridSlot* slot, const float* __restrict__ out,
                                   const unsigned* epoch, unsigned tag,
                                   float* __restrict__ residual, int hidden,
                                   unsigned* timeout_flag) {
    __shared__ int answered;
    if (threadIdx.x == 0) {
        const unsigned seq = hybrid_seq(epoch, tag);
        const unsigned long long start = globaltimer_ns();
        bool matched = false;
        for (;;) {
            if (*reinterpret_cast<volatile unsigned*>(&slot->done) == seq) {
                matched = true;
                break;
            }
            if (globaltimer_ns() - start >= kHybridTimeoutNs) break;
        }
        answered = matched ? 1 : 0;
        if (!matched) *reinterpret_cast<volatile unsigned*>(timeout_flag) = 1U;
    }
    __syncthreads();
    if (answered == 0) return;  // the CPU never answered: residual stays untouched
    // Order the response's body after the flag and read it past the caches.
    __threadfence_system();
    for (int j = threadIdx.x; j < hidden; j += blockDim.x) {
        residual[j] = fmaf(1.0f, __ldcv(out + j), residual[j]);
    }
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
    if (!ok(cudaGetDeviceCount(&count), "cudaGetDeviceCount")) {
        error = g_last_error;
        return false;
    }
    if (device < 0 || device >= count) {
        error = "CUDA device " + std::to_string(device) + " is not present";
        return false;
    }
    if (!ok(cudaSetDevice(device), "cudaSetDevice")) {
        error = g_last_error;
        return false;
    }
    cudaDeviceProp properties{};
    if (!ok(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties")) {
        error = g_last_error;
        return false;
    }
    if (properties.major * 10 + properties.minor < 75) {
        error = std::string("Flint kernels require SM75 or newer; device is ") + properties.name;
        return false;
    }
    // Probe that a kernel image from this module can launch here (catches a
    // CUDA_ARCHITECTURES list that does not cover the device).
    k_silu_mul<<<1, 32>>>(nullptr, nullptr, nullptr, 0);
    if (!ok(cudaGetLastError(), "kernel image probe")) {
        error = g_last_error;
        return false;
    }
    if (!ok(cudaDeviceSynchronize(), "kernel image probe sync")) {
        error = g_last_error;
        return false;
    }
    return true;
}

std::string last_error() { return g_last_error; }

bool check(std::string& error) {
    // A rejected argument is a definite failure of the call the runtime just
    // made; report it before any pending CUDA/launch error.
    if (g_argument_pending) {
        g_argument_pending = false;
        error = g_argument_error;
        return false;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        error = cudaGetErrorString(e);
        return false;
    }
    return true;
}

void* device_alloc(std::size_t bytes) {
    void* p = nullptr;
    if (!ok_allocation(cudaMalloc(&p, bytes == 0 ? 1 : bytes), "cudaMalloc")) return nullptr;
    return p;
}
void device_free(void* p) noexcept {
    if (p) cudaFree(p);
}
void* host_alloc_pinned(std::size_t bytes) {
    void* p = nullptr;
    if (!ok_allocation(cudaHostAlloc(&p, bytes == 0 ? 1 : bytes, cudaHostAllocPortable),
                       "cudaHostAlloc")) {
        return nullptr;
    }
    return p;
}
void host_free_pinned(void* p) noexcept {
    if (p) cudaFreeHost(p);
}
void* host_device_pointer(void* host) {
    void* device = nullptr;
    const cudaError_t e = cudaHostGetDevicePointer(&device, host, 0);
    if (e != cudaSuccess) {
        // An unpinned pointer is an answer (nullptr), not a pending failure.
        g_last_error = std::string("cudaHostGetDevicePointer: ") + cudaGetErrorString(e);
        if (cudaPeekAtLastError() == e) (void)cudaGetLastError();
        return nullptr;
    }
    return device;
}
void device_memory(std::size_t& free_bytes, std::size_t& total_bytes) noexcept {
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        free_bytes = 0;
        total_bytes = 0;
    }
}

Stream stream_create() {
    cudaStream_t s = nullptr;
    if (!ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreate")) return nullptr;
    return s;
}
void stream_destroy(Stream s) noexcept {
    if (s) cudaStreamDestroy(S(s));
}
bool stream_synchronize(Stream s) { return ok(cudaStreamSynchronize(S(s)), "cudaStreamSynchronize"); }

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

Event event_create(bool timing) {
    cudaEvent_t e = nullptr;
    if (!ok(cudaEventCreateWithFlags(&e, timing ? cudaEventDefault : cudaEventDisableTiming),
            "cudaEventCreate"))
        return nullptr;
    return e;
}
void event_destroy(Event e) noexcept {
    if (e) cudaEventDestroy(static_cast<cudaEvent_t>(e));
}
bool event_record(Event e, Stream s) {
    return ok(cudaEventRecord(static_cast<cudaEvent_t>(e), S(s)), "cudaEventRecord");
}
bool stream_wait_event(Stream s, Event e) {
    return ok(cudaStreamWaitEvent(S(s), static_cast<cudaEvent_t>(e), 0), "cudaStreamWaitEvent");
}
bool event_synchronize(Event e) {
    return ok(cudaEventSynchronize(static_cast<cudaEvent_t>(e)), "cudaEventSynchronize");
}
bool event_query(Event e) {
    const cudaError_t status = cudaEventQuery(static_cast<cudaEvent_t>(e));
    if (status == cudaErrorNotReady) {
        // Pending is a state, not an error; never leave it latched for check().
        if (cudaPeekAtLastError() == cudaErrorNotReady) (void)cudaGetLastError();
        return false;
    }
    return ok(status, "cudaEventQuery");
}
float event_elapsed_ms(Event start, Event end) {
    float ms = 0.0F;
    if (!ok(cudaEventElapsedTime(&ms, static_cast<cudaEvent_t>(start),
                                 static_cast<cudaEvent_t>(end)),
            "cudaEventElapsedTime"))
        return -1.0F;
    return ms;
}

namespace {
struct GraphState {
    cudaStream_t stream{};
    cudaGraphExec_t exec{};
    unsigned long long rejects_at_begin{};
    bool capturing{};
};
}  // namespace

Graph graph_capture_begin(Stream s) {
    auto* state = new (std::nothrow) GraphState;
    if (state == nullptr) {
        g_last_error = "graph_capture_begin: out of host memory";
        return nullptr;
    }
    state->stream = S(s);
    state->rejects_at_begin = g_reject_count;
    if (!ok(cudaStreamBeginCapture(state->stream, cudaStreamCaptureModeThreadLocal),
            "cudaStreamBeginCapture")) {
        delete state;
        return nullptr;
    }
    state->capturing = true;
    return state;
}

bool graph_capture_end(Graph g) {
    auto* state = static_cast<GraphState*>(g);
    if (state == nullptr || !state->capturing) {
        g_last_error = "graph_capture_end: no capture in progress";
        return false;
    }
    state->capturing = false;
    cudaGraph_t graph = nullptr;
    const cudaError_t ended = cudaStreamEndCapture(state->stream, &graph);
    if (!ok(ended, "cudaStreamEndCapture")) {
        if (graph != nullptr) cudaGraphDestroy(graph);
        // An invalidated capture is reported here; do not leave it latched.
        if (cudaPeekAtLastError() == ended) (void)cudaGetLastError();
        return false;
    }
    if (g_reject_count != state->rejects_at_begin) {
        cudaGraphDestroy(graph);
        g_last_error = "graph_capture_end: a call was rejected during capture: " + g_argument_error;
        return false;
    }
    const bool instantiated =
        ok(cudaGraphInstantiate(&state->exec, graph, 0), "cudaGraphInstantiate");
    cudaGraphDestroy(graph);
    if (!instantiated) state->exec = nullptr;
    return instantiated;
}

bool graph_launch(Graph g, Stream s) {
    auto* state = static_cast<GraphState*>(g);
    if (state == nullptr || state->exec == nullptr) {
        g_last_error = "graph_launch: graph was not instantiated";
        return false;
    }
    return ok(cudaGraphLaunch(state->exec, S(s)), "cudaGraphLaunch");
}

void graph_destroy(Graph g) noexcept {
    auto* state = static_cast<GraphState*>(g);
    if (state == nullptr) return;
    if (state->capturing) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamEndCapture(state->stream, &graph) == cudaSuccess && graph != nullptr)
            cudaGraphDestroy(graph);
        (void)cudaGetLastError();
    }
    if (state->exec != nullptr) cudaGraphExecDestroy(state->exec);
    delete state;
}

namespace {

template <int Rows>
void launch_linear_nvfp4(const unsigned char* w, const float* x, float* y, int rows, int columns,
                         float global_scale, const float* add, int grid, int threads,
                         cudaStream_t stream) {
    const bool aligned = (reinterpret_cast<std::uintptr_t>(x) % 16) == 0;
    const std::size_t stage = nvfp4_staged_shared_floats(columns);
    const std::size_t bytes = stage != 0U ? stage * sizeof(float) : kNvfp4Sub * sizeof(float);
    if (stage != 0U) {
        if (aligned) {
            k_linear_nvfp4<true, Rows, true><<<grid, threads, bytes, stream>>>(
                w, x, y, rows, columns, global_scale, add);
        } else {
            k_linear_nvfp4<false, Rows, true><<<grid, threads, bytes, stream>>>(
                w, x, y, rows, columns, global_scale, add);
        }
    } else if (aligned) {
        k_linear_nvfp4<true, Rows, false><<<grid, threads, bytes, stream>>>(
            w, x, y, rows, columns, global_scale, add);
    } else {
        k_linear_nvfp4<false, Rows, false><<<grid, threads, bytes, stream>>>(
            w, x, y, rows, columns, global_scale, add);
    }
}
}  // namespace

namespace {
void linear_impl(const Linear& w, const float* x, float* y, const float* add, Stream s) {
    if (w.rows <= 0 || w.columns <= 0) return;
    if (w.weight == nullptr || x == nullptr || y == nullptr) {
        reject("linear: null weight, input or output buffer");
        return;
    }
    constexpr int kWarpsPerBlock = 8;
    const int blocks = (w.rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const int threads = kWarpsPerBlock * 32;
    switch (w.kind) {
    case WeightKind::Bf16: {
        const std::uint16_t* weight = static_cast<const std::uint16_t*>(w.weight);
        const bool vectorized =
            (w.columns % 8) == 0 &&
            (reinterpret_cast<std::uintptr_t>(weight) % 16) == 0 &&
            (reinterpret_cast<std::uintptr_t>(x) % 16) == 0;
        if (vectorized) {
            k_linear<true><<<blocks, threads, 0, S(s)>>>(weight, x, y, w.rows, w.columns,
                                                        w.global_scale, add);
        } else {
            k_linear<false><<<blocks, threads, 0, S(s)>>>(weight, x, y, w.rows, w.columns,
                                                         w.global_scale, add);
        }
        break;
    }
    case WeightKind::Nvfp4: {
        if ((w.columns % kNvfp4Block) != 0) {
            reject("linear: NVFP4 columns " + std::to_string(w.columns) +
                   " must be a multiple of " + std::to_string(kNvfp4Block));
            return;
        }
        // Sub-block nibble bytes are read as u32; the row stride of 36 bytes
        // cannot be realigned without a copy, so the base must be 4-byte
        // aligned (every device allocation is).
        if ((reinterpret_cast<std::uintptr_t>(w.weight) % 4) != 0) {
            reject("linear: NVFP4 weight must be 4-byte aligned");
            return;
        }
        const unsigned char* weight = static_cast<const unsigned char*>(w.weight);
        const int rows_per_warp = nvfp4_linear_rows_per_warp(w.rows);
        const int grid = ceil_div(w.rows, static_cast<long long>(kWarpsPerBlock) * rows_per_warp);
        if (rows_per_warp == 4) {
            launch_linear_nvfp4<4>(weight, x, y, w.rows, w.columns, w.global_scale, add, grid,
                                   threads, S(s));
        } else if (rows_per_warp == 2) {
            launch_linear_nvfp4<2>(weight, x, y, w.rows, w.columns, w.global_scale, add, grid,
                                   threads, S(s));
        } else {
            launch_linear_nvfp4<1>(weight, x, y, w.rows, w.columns, w.global_scale, add, grid,
                                   threads, S(s));
        }
        break;
    }
    default:
        reject("linear: unknown weight kind");
        return;
    }
}
}  // namespace

void linear(const Linear& w, const float* x, float* y, Stream s) {
    linear_impl(w, x, y, nullptr, s);
}

void linear_add(const Linear& w, const float* x, float* y, Stream s) {
    linear_impl(w, x, y, y, s);
}

void linear_group(const Linear* weights, float* const* outputs, int count, const float* x,
                  Stream s) {
    if (count <= 0) return;
    if (count > kLinearGroupLimit || weights == nullptr || outputs == nullptr || x == nullptr) {
        reject("linear_group: need 1..4 entries, non-null arrays and a non-null input");
        return;
    }
    LinearGroupArgs a{};
    a.count = count;
    int blocks = 0;
    for (int i = 0; i < count; ++i) {
        const Linear& w = weights[i];
        if (w.rows <= 0 || w.columns <= 0 || w.weight == nullptr || outputs[i] == nullptr) {
            reject("linear_group: entry " + std::to_string(i) +
                   " needs positive rows/columns and non-null weight/output");
            return;
        }
        if (w.kind == WeightKind::Nvfp4) {
            if ((w.columns % kNvfp4Block) != 0 ||
                (reinterpret_cast<std::uintptr_t>(w.weight) % 4) != 0) {
                reject("linear_group: NVFP4 entry " + std::to_string(i) +
                       " needs columns % 64 == 0 and a 4-byte aligned weight");
                return;
            }
        } else if (w.kind != WeightKind::Bf16) {
            reject("linear_group: unknown weight kind");
            return;
        }
        a.weight[i] = w.weight;
        a.y[i] = outputs[i];
        a.rows[i] = w.rows;
        a.columns[i] = w.columns;
        a.scale[i] = w.global_scale;
        a.nvfp4[i] = w.kind == WeightKind::Nvfp4 ? 1 : 0;
        a.vectorized[i] = bf16_vectorized(w.weight, x, w.columns) ? 1 : 0;
        const int per_warp = w.kind == WeightKind::Nvfp4 ? nvfp4_linear_rows_per_warp(w.rows) : 1;
        a.rows_per_warp[i] = static_cast<unsigned char>(per_warp);
        blocks += ceil_div(w.rows, static_cast<long long>(kLinearWarps) * per_warp);
        a.block_end[i] = blocks;
        // Only an NVFP4 entry reads the staged x copy; a BF16 entry's (possibly
        // unaligned) width must not enlarge it.
        if (w.kind == WeightKind::Nvfp4 && w.columns > a.columns_max) a.columns_max = w.columns;
    }
    const int threads = kLinearWarps * 32;
    const std::size_t stage = nvfp4_staged_shared_floats(a.columns_max);
    const std::size_t bytes = stage != 0U ? stage * sizeof(float) : kNvfp4Sub * sizeof(float);
    const bool aligned = (reinterpret_cast<std::uintptr_t>(x) % 16) == 0;
    if (stage != 0U) {
        if (aligned) {
            k_linear_group<true, true><<<blocks, threads, bytes, S(s)>>>(x, a);
        } else {
            k_linear_group<false, true><<<blocks, threads, bytes, S(s)>>>(x, a);
        }
    } else if (aligned) {
        k_linear_group<true, false><<<blocks, threads, bytes, S(s)>>>(x, a);
    } else {
        k_linear_group<false, false><<<blocks, threads, bytes, S(s)>>>(x, a);
    }
}

void linear_batched(const Linear& w, const float* x, float* y, int m, Stream s) {
    if (w.rows <= 0 || w.columns <= 0 || m <= 0) return;
    if (w.weight == nullptr || x == nullptr || y == nullptr) {
        reject("linear_batched: null weight, input or output buffer");
        return;
    }
    if (m == 1) {  // a single row has no weight tile to share
        linear(w, x, y, s);
        return;
    }
    switch (w.kind) {
    case WeightKind::Bf16:
        break;
    case WeightKind::Nvfp4:
        if ((w.columns % kNvfp4Block) != 0) {
            reject("linear_batched: NVFP4 columns " + std::to_string(w.columns) +
                   " must be a multiple of " + std::to_string(kNvfp4Block));
            return;
        }
        if ((reinterpret_cast<std::uintptr_t>(w.weight) % 4) != 0) {
            reject("linear_batched: NVFP4 weight must be 4-byte aligned");
            return;
        }
        break;
    default:
        reject("linear_batched: unknown weight kind");
        return;
    }
    // A narrow M tile keeps small expert token lists from leaving the SMs idle;
    // the wide tile halves the number of weight tile decodes for real chunks.
    const bool nvfp4 = w.kind == WeightKind::Nvfp4;
    if (nvfp4) {
        const char* value = std::getenv("STRATA_FLINT_PREFILL_MATH");
        const std::string math = value != nullptr ? std::string(value) : std::string();
        if (math.empty() || math == "fp16") {
            // NVFP4 dequantises exactly into FP16, so the tensor path changes
            // only the accumulation order; see the kernel comment. Small
            // expert token lists use a narrow tile so the launch still fills
            // the SMs; a real chunk uses the 64-row tile.
            const auto* weight = static_cast<const unsigned char*>(w.weight);
            if (m <= 16) {
                const dim3 grid((w.rows + 15) / 16, (m + 15) / 16);
                k_linear_batched_f16_nvfp4<16, 16, 2><<<grid, 64, 0, S(s)>>>(
                    weight, x, y, w.rows, w.columns, m, w.global_scale);
            } else if (m <= 64) {
                const dim3 grid((w.rows + 31) / 32, (m + 31) / 32);
                k_linear_batched_f16_nvfp4<32, 32, 8><<<grid, 256, 0, S(s)>>>(
                    weight, x, y, w.rows, w.columns, m, w.global_scale);
            } else {
                const dim3 grid((w.rows + 31) / 32, (m + 63) / 64);
                k_linear_batched_f16_nvfp4<64, 32, 8><<<grid, 256, 0, S(s)>>>(
                    weight, x, y, w.rows, w.columns, m, w.global_scale);
            }
            return;
        }
        if (math != "fp32") {
            reject("linear_batched: STRATA_FLINT_PREFILL_MATH must be fp16 or fp32");
            return;
        }
    }
    const int blocks_n = (w.rows + kBatchTileN - 1) / kBatchTileN;
    if (m <= 16) {
        const dim3 grid(blocks_n, (m + 15) / 16);
        if (nvfp4) {
            k_linear_batched<true, 16><<<grid, kBatchThreads, 0, S(s)>>>(
                w.weight, x, y, w.rows, w.columns, m, w.global_scale);
        } else {
            k_linear_batched<false, 16><<<grid, kBatchThreads, 0, S(s)>>>(
                w.weight, x, y, w.rows, w.columns, m, w.global_scale);
        }
    } else {
        const dim3 grid(blocks_n, (m + 31) / 32);
        if (nvfp4) {
            k_linear_batched<true, 32><<<grid, kBatchThreads, 0, S(s)>>>(
                w.weight, x, y, w.rows, w.columns, m, w.global_scale);
        } else {
            k_linear_batched<false, 32><<<grid, kBatchThreads, 0, S(s)>>>(
                w.weight, x, y, w.rows, w.columns, m, w.global_scale);
        }
    }
}

void linear_batched_grouped(const GroupedExpertWeights* experts, int count, int projection,
                            const float* x, const float* x2, const int* rows, int columns,
                            int n_rows, int max_rows, float* y, Stream s) {
    if (count <= 0 || max_rows <= 0 || columns <= 0 || n_rows <= 0) return;
    if (experts == nullptr || x == nullptr || y == nullptr) {
        reject("linear_batched_grouped: null expert list, input or output buffer");
        return;
    }
    if (projection < 0 || projection > 2) {
        reject("linear_batched_grouped: projection must be 0 (gate), 1 (up) or 2 (down)");
        return;
    }
    if ((columns % kNvfp4Block) != 0) {
        reject("linear_batched_grouped: NVFP4 columns " + std::to_string(columns) +
               " must be a multiple of " + std::to_string(kNvfp4Block));
        return;
    }
    const char* value = std::getenv("STRATA_FLINT_PREFILL_MATH");
    const std::string math = value != nullptr ? std::string(value) : std::string();
    if (!math.empty() && math != "fp16" && math != "fp32") {
        reject("linear_batched_grouped: STRATA_FLINT_PREFILL_MATH must be fp16 or fp32");
        return;
    }
    if (math == "fp32") {
        // The FP32-math variant keeps k_linear_batched's decode and
        // accumulation order, so it is the reference the fp16 tensor path is
        // checked against (and the mode STRATA_FLINT_PREFILL_MATH=fp32 asks
        // for). A narrow M tile for short expert lists, the wide one otherwise,
        // mirroring linear_batched()'s choice.
        const int blocks_n = (n_rows + kBatchTileN - 1) / kBatchTileN;
        if (max_rows <= 16) {
            const dim3 grid(blocks_n, (max_rows + 15) / 16, count);
            k_linear_grouped_f32_nvfp4<16><<<grid, kBatchThreads, 0, S(s)>>>(
                experts, x, x2, rows, n_rows, columns, projection, y);
        } else {
            const dim3 grid(blocks_n, (max_rows + 31) / 32, count);
            k_linear_grouped_f32_nvfp4<32><<<grid, kBatchThreads, 0, S(s)>>>(
                experts, x, x2, rows, n_rows, columns, projection, y);
        }
        return;
    }
    const dim3 grid((n_rows + 31) / 32, (max_rows + 31) / 32, count);
    k_linear_grouped_f16_nvfp4<32, 32, 8><<<grid, 256, 0, S(s)>>>(
        experts, x, x2, rows, n_rows, columns, projection, y);
}

void scatter_add_grouped(const float* expert_out, const int* slots, const float* weights,
                         int rows, int ranks, int hidden, float* routed_out, Stream s) {
    if (rows <= 0 || ranks <= 0 || hidden <= 0) return;
    if (expert_out == nullptr || slots == nullptr || weights == nullptr || routed_out == nullptr) {
        reject("scatter_add_grouped: null input, slot, weight or output buffer");
        return;
    }
    k_scatter_add_grouped<<<rows, 256, 0, S(s)>>>(expert_out, slots, weights, ranks, hidden,
                                                   routed_out);
}

void embedding(const std::uint16_t* table, int vocabulary, int token, int hidden, float* out,
               Stream s) {
    if (hidden <= 0) return;
    if (table == nullptr || out == nullptr) {
        reject("embedding: null table or output buffer");
        return;
    }
    // The table is [vocabulary, hidden]; any other id would read outside it.
    if (token < 0 || token >= vocabulary) {
        reject("embedding: token " + std::to_string(token) + " outside vocabulary " +
               std::to_string(vocabulary));
        return;
    }
    k_embedding<<<ceil_div(hidden, 256), 256, 0, S(s)>>>(table, token, hidden, out);
}

void embedding_batched(const std::uint16_t* table, int vocabulary, const int* tokens, int m,
                       int hidden, float* out, Stream s) {
    if (m <= 0 || hidden <= 0) return;
    if (table == nullptr || tokens == nullptr || out == nullptr) {
        reject("embedding_batched: null table, token or output buffer");
        return;
    }
    if (vocabulary <= 0) {
        reject("embedding_batched: vocabulary must be positive");
        return;
    }
    // The ids are device memory, so read them back in bounded slices (stack
    // staging, no allocation) and reject a bad id before any kernel launches.
    // The readback is stream-ordered and small: once per chunk it costs one
    // stream sync, and a rejected call leaves every output untouched.
    constexpr int kReadback = 1024;
    int host_ids[kReadback];
    for (int base = 0; base < m; base += kReadback) {
        const int count = m - base < kReadback ? m - base : kReadback;
        const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(int);
        if (!ok(cudaMemcpyAsync(host_ids, tokens + base, bytes, cudaMemcpyDeviceToHost, S(s)),
                "cudaMemcpyAsync token readback")) {
            return;
        }
        if (!ok(cudaStreamSynchronize(S(s)), "cudaStreamSynchronize token readback")) return;
        for (int i = 0; i < count; ++i) {
            if (host_ids[i] < 0 || host_ids[i] >= vocabulary) {
                reject("embedding_batched: token " + std::to_string(host_ids[i]) +
                       " outside vocabulary " + std::to_string(vocabulary));
                return;
            }
        }
    }
    const dim3 grid(ceil_div(hidden, 256), m);
    k_embedding_batched<<<grid, 256, 0, S(s)>>>(table, vocabulary, tokens, hidden, out);
}

void embedding_token(const std::uint16_t* table, int vocabulary, const int* token, int hidden,
                     float* out, Stream s) {
    if (hidden <= 0) return;
    if (table == nullptr || token == nullptr || out == nullptr) {
        reject("embedding_token: null table, token or output buffer");
        return;
    }
    if (vocabulary <= 0) {
        reject("embedding_token: vocabulary must be positive");
        return;
    }
    k_embedding_token<<<ceil_div(hidden, 256), 256, 0, S(s)>>>(table, vocabulary, token, hidden,
                                                               out);
}

void rms_norm(const float* x, float* y, const std::uint16_t* weight, int groups, int dimension,
              float eps, Stream s) {
    if (groups <= 0 || dimension <= 0) return;
    if (x == nullptr || y == nullptr) {
        reject("rms_norm: null input or output buffer");
        return;
    }
    const int threads = dimension >= 256 ? 256 : 128;
    k_rms_norm<<<groups, threads, 0, S(s)>>>(x, y, weight, dimension, eps);
}

void rope(float* q, float* k, int q_heads, int kv_heads, int head_dim, int position, float theta,
          Stream s) {
    if (head_dim <= 0 || (head_dim & 1) != 0 || position < 0) {
        reject("rope: head_dim must be even and position non-negative");
        return;
    }
    const int total = (q_heads + kv_heads) * (head_dim >> 1);
    if (total <= 0) return;
    if (q == nullptr || k == nullptr) {
        reject("rope: null q or k buffer");
        return;
    }
    k_rope<<<ceil_div(total, 256), 256, 0, S(s)>>>(q, k, q_heads, kv_heads, head_dim, position,
                                                   nullptr, theta);
}

void rope_batched(float* q, float* k, int m, int q_heads, int kv_heads, int head_dim,
                  int position0, float theta, Stream s) {
    if (m <= 0) return;
    if (head_dim <= 0 || (head_dim & 1) != 0 || position0 < 0) {
        reject("rope_batched: head_dim must be even and position0 non-negative");
        return;
    }
    if (q_heads <= 0 || kv_heads < 0) {
        reject("rope_batched: q_heads must be positive and kv_heads non-negative");
        return;
    }
    const int per_row = (q_heads + kv_heads) * (head_dim >> 1);
    if (per_row <= 0) return;
    if (q == nullptr || k == nullptr) {
        reject("rope_batched: null q or k buffer");
        return;
    }
    k_rope_batched<<<dim3(ceil_div(per_row, 256), m), 256, 0, S(s)>>>(
        q, k, q_heads, kv_heads, head_dim, position0, theta);
}

void rope_position(float* q, float* k, int q_heads, int kv_heads, int head_dim,
                   const int* position, float theta, Stream s) {
    if (head_dim <= 0 || (head_dim & 1) != 0) {
        reject("rope_position: head_dim must be even");
        return;
    }
    const int total = (q_heads + kv_heads) * (head_dim >> 1);
    if (total <= 0) return;
    if (q == nullptr || k == nullptr || position == nullptr) {
        reject("rope_position: null q, k or position buffer");
        return;
    }
    k_rope<<<ceil_div(total, 256), 256, 0, S(s)>>>(q, k, q_heads, kv_heads, head_dim, 0, position,
                                                   theta);
}

namespace {

// How many position splits the decode kernel uses for a ring: a function of
// capacity and window only (never of the run-time position), so a graph-captured
// launch stays valid while the position advances. kDecodeChunk positions per
// split keeps the partial traffic well under the K/V traffic at long range;
// kDecodeMinSplits keeps short ranges spread over enough SMs, and the split
// count never exceeds the visible bound so no split is idle at full range.
int attention_decode_splits(int capacity, int window) {
    const int bound = window > 0 ? (window < capacity ? window : capacity) : capacity;
    int splits = (bound + kDecodeChunk - 1) / kDecodeChunk;
    if (splits < kDecodeMinSplits) splits = kDecodeMinSplits;
    if (splits > kAttentionSplitLimit) splits = kAttentionSplitLimit;
    if (splits > bound) splits = bound;
    return splits < 1 ? 1 : splits;
}

// The single-token attention body shared by attention(), attention_position()
// and attention_cached_position(), so the host path and the graph path are the
// same kernel with the same grid. position_ptr takes precedence over position0.
void launch_attention(const float* q, const std::uint16_t* sinks, const std::uint16_t* k_cache,
                      const std::uint16_t* v_cache, float* out, float* scratch, int q_heads,
                      int kv_heads, int head_dim, int position0, const int* position_ptr,
                      int capacity, int window, Stream s) {
    if (head_dim == kDecodeHeadDim && q_heads / kv_heads <= kDecodeWarps) {
        const int splits = attention_decode_splits(capacity, window);
        k_attention_decode<<<dim3(kv_heads, splits), kDecodeThreads, 0, S(s)>>>(
            q, sinks, k_cache, v_cache, out, scratch, q_heads, kv_heads, capacity, window,
            position0, position_ptr, splits);
        return;
    }
    // Other shapes keep the original one-block-per-query-head kernel.
    const std::size_t shared = static_cast<std::size_t>(kAttnWarps) * (head_dim + 3) * sizeof(float);
    k_attention<<<q_heads, kAttnThreads, shared, S(s)>>>(q, sinks, k_cache, v_cache, out, q_heads,
                                                         kv_heads, head_dim, position0,
                                                         position_ptr, capacity, window);
}

}  // namespace

void attention_position(const float* q, const float* k, const float* v,
                        const std::uint16_t* sinks, std::uint16_t* k_cache,
                        std::uint16_t* v_cache, int q_heads, int kv_heads, int head_dim,
                        const int* position, int capacity, int window, float* out,
                        float* scratch, Stream s) {
    if (q_heads <= 0 || kv_heads <= 0) return;
    if (q_heads % kv_heads != 0) {
        reject("attention_position: q_heads must be a multiple of kv_heads");
        return;
    }
    if (head_dim <= 0 || head_dim > 256 || (head_dim & 1) != 0) {
        reject("attention_position: head_dim must be even and at most 256");
        return;
    }
    if (capacity <= 0 || window < 0) {
        reject("attention_position: capacity/window outside the ring contract");
        return;
    }
    if (q == nullptr || k == nullptr || v == nullptr || k_cache == nullptr || v_cache == nullptr ||
        out == nullptr || position == nullptr) {
        reject("attention_position: null q/k/v, cache, output or position buffer");
        return;
    }
    if (scratch == nullptr) {
        reject("attention_position: null attention workspace (see attention_scratch_floats)");
        return;
    }
    k_kv_append<<<kv_heads, 128, 0, S(s)>>>(k, v, k_cache, v_cache, capacity, head_dim, 0,
                                            position);
    launch_attention(q, sinks, k_cache, v_cache, out, scratch, q_heads, kv_heads, head_dim, 0,
                     position, capacity, window, s);
}

void attention_prep_position(float* q, float* k, const float* v, const std::uint16_t* q_norm,
                             const std::uint16_t* k_norm, float eps, float theta,
                             std::uint16_t* k_cache, std::uint16_t* v_cache, int q_heads,
                             int kv_heads, int head_dim, const int* position, int capacity,
                             Stream s) {
    if (q_heads <= 0 || kv_heads <= 0) return;
    if (head_dim <= 0 || head_dim > 256 || (head_dim & 1) != 0 || capacity <= 0) {
        reject("attention_prep_position: head_dim must be even and at most 256, capacity positive");
        return;
    }
    if (q == nullptr || k == nullptr || v == nullptr || k_cache == nullptr ||
        v_cache == nullptr || position == nullptr) {
        reject("attention_prep_position: null q/k/v, cache or position buffer");
        return;
    }
    const int threads = head_dim >= 256 ? 256 : 128;  // rms_norm()'s block for one group
    k_attention_prep<<<q_heads + 2 * kv_heads, threads, 0, S(s)>>>(
        q, k, v, q_norm, k_norm, eps, theta, k_cache, v_cache, q_heads, kv_heads, head_dim,
        position, capacity);
}

void attention_cached_position(const float* q, const std::uint16_t* sinks,
                               const std::uint16_t* k_cache, const std::uint16_t* v_cache,
                               int q_heads, int kv_heads, int head_dim, const int* position,
                               int capacity, int window, float* out, float* scratch, Stream s) {
    if (q_heads <= 0 || kv_heads <= 0) return;
    if (q_heads % kv_heads != 0) {
        reject("attention_cached_position: q_heads must be a multiple of kv_heads");
        return;
    }
    if (head_dim <= 0 || head_dim > 256 || (head_dim & 1) != 0) {
        reject("attention_cached_position: head_dim must be even and at most 256");
        return;
    }
    if (capacity <= 0 || window < 0) {
        reject("attention_cached_position: capacity/window outside the ring contract");
        return;
    }
    if (q == nullptr || k_cache == nullptr || v_cache == nullptr || out == nullptr ||
        position == nullptr) {
        reject("attention_cached_position: null q, cache, output or position buffer");
        return;
    }
    if (scratch == nullptr) {
        reject("attention_cached_position: null attention workspace (see attention_scratch_floats)");
        return;
    }
    launch_attention(q, sinks, k_cache, v_cache, out, scratch, q_heads, kv_heads, head_dim, 0,
                     position, capacity, window, s);
}

void attention(const float* q, const float* k, const float* v, const std::uint16_t* sinks,
               std::uint16_t* k_cache, std::uint16_t* v_cache, int q_heads, int kv_heads,
               int head_dim, int position, int capacity, int window, float* out, float* scratch,
               Stream s) {
    if (q_heads <= 0 || kv_heads <= 0) return;
    if (q_heads % kv_heads != 0) {
        reject("attention: q_heads must be a multiple of kv_heads");
        return;
    }
    if (head_dim <= 0 || head_dim > 256 || (head_dim & 1) != 0) {
        reject("attention: head_dim must be even and at most 256");
        return;
    }
    if (position < 0 || capacity <= 0 || window < 0) {
        reject("attention: position/capacity/window outside the ring contract");
        return;
    }
    if (q == nullptr || k == nullptr || v == nullptr || k_cache == nullptr || v_cache == nullptr ||
        out == nullptr) {
        reject("attention: null q/k/v or cache/output buffer");
        return;
    }
    if (scratch == nullptr) {
        reject("attention: null attention workspace (see attention_scratch_floats)");
        return;
    }
    k_kv_append<<<kv_heads, 128, 0, S(s)>>>(k, v, k_cache, v_cache, capacity, head_dim, position,
                                            nullptr);
    launch_attention(q, sinks, k_cache, v_cache, out, scratch, q_heads, kv_heads, head_dim,
                     position, nullptr, capacity, window, s);
}

namespace {

// Validates and launches the chunked attention. `flash` selects the tiled
// prefill kernel (head_dim 128, at most eight query heads per KV head);
// otherwise the original one-block-per-(head, row) kernel runs, which is the
// reference the tests compare against and the fallback for other shapes.
void attention_batched_impl(const float* q, const float* k, const float* v,
                            const std::uint16_t* sinks, std::uint16_t* k_cache,
                            std::uint16_t* v_cache, int q_heads, int kv_heads, int head_dim,
                            int position0, int m, int capacity, int window, float* out,
                            bool flash, Stream s) {
    if (q_heads <= 0 || kv_heads <= 0) return;
    if (m <= 0) return;
    if (q_heads % kv_heads != 0) {
        reject("attention_batched: q_heads must be a multiple of kv_heads");
        return;
    }
    if (head_dim <= 0 || head_dim > 256 || (head_dim & 1) != 0) {
        reject("attention_batched: head_dim must be even and at most 256");
        return;
    }
    if (position0 < 0 || capacity <= 0 || window < 0) {
        reject("attention_batched: position/capacity/window outside the ring contract");
        return;
    }
    // The chunk's m ring rows must be distinct and must not overwrite a key a
    // query of this chunk still needs: the oldest position row m-1 reads is
    // position0 + m - 1 - window + 1, and the farthest row the chunk writes is
    // position0 + m - 1.
    const long long reach = window == 0 ? static_cast<long long>(position0) + m
                                        : static_cast<long long>(window) + m - 1;
    if (reach > capacity) {
        reject("attention_batched: capacity " + std::to_string(capacity) + " cannot hold " +
               std::to_string(m) + " rows at position " + std::to_string(position0) +
               (window == 0 ? " (window 0)" : " (window " + std::to_string(window) + ")"));
        return;
    }
    if (q == nullptr || k == nullptr || v == nullptr || k_cache == nullptr || v_cache == nullptr ||
        out == nullptr) {
        reject("attention_batched: null q/k/v or cache/output buffer");
        return;
    }
    // Append the whole chunk first so every row sees the same cache state.
    k_kv_append_batched<<<dim3(kv_heads, m), 128, 0, S(s)>>>(k, v, k_cache, v_cache, kv_heads,
                                                             capacity, head_dim, position0, m);
    if (flash && head_dim == 128 && q_heads / kv_heads <= kPrefillRows) {
        k_attention_prefill<<<dim3(kv_heads, (m + kPrefillRows - 1) / kPrefillRows),
                              32 * kPrefillRows, 0, S(s)>>>(
            q, sinks, k_cache, v_cache, out, q_heads, kv_heads, position0, m, capacity, window);
        return;
    }
    // Other shapes keep the original one-block-per-query-head kernel.
    const std::size_t shared = static_cast<std::size_t>(kAttnWarps) * (head_dim + 3) * sizeof(float);
    k_attention<<<dim3(q_heads, m), kAttnThreads, shared, S(s)>>>(
        q, sinks, k_cache, v_cache, out, q_heads, kv_heads, head_dim, position0, nullptr, capacity,
        window);
}

}  // namespace

void attention_batched(const float* q, const float* k, const float* v,
                       const std::uint16_t* sinks, std::uint16_t* k_cache,
                       std::uint16_t* v_cache, int q_heads, int kv_heads, int head_dim,
                       int position0, int m, int capacity, int window, float* out, Stream s) {
    attention_batched_impl(q, k, v, sinks, k_cache, v_cache, q_heads, kv_heads, head_dim, position0,
                           m, capacity, window, out, true, s);
}

void attention_batched_legacy(const float* q, const float* k, const float* v,
                              const std::uint16_t* sinks, std::uint16_t* k_cache,
                              std::uint16_t* v_cache, int q_heads, int kv_heads, int head_dim,
                              int position0, int m, int capacity, int window, float* out,
                              Stream s) {
    attention_batched_impl(q, k, v, sinks, k_cache, v_cache, q_heads, kv_heads, head_dim, position0,
                           m, capacity, window, out, false, s);
}

void router_topk(const float* logits, int experts, int candidates, int* ids, float* scores,
                 Stream s) {
    if (experts <= 0 || experts > 256 || candidates < 0 || candidates > experts) {
        reject("router_topk: need 0 < experts <= 256 and 0 <= candidates <= experts");
        return;
    }
    if (candidates == 0) return;
    if (logits == nullptr || ids == nullptr || scores == nullptr) {
        reject("router_topk: null logits, ids or scores buffer");
        return;
    }
    k_router_topk<<<1, 256, 0, S(s)>>>(logits, experts, candidates, ids, scores);
}

void router_topk_batched(const float* logits, int m, int experts, int candidates, int* ids,
                         float* scores, Stream s) {
    if (experts <= 0 || experts > 256 || candidates < 0 || candidates > experts) {
        reject("router_topk_batched: need 0 < experts <= 256 and 0 <= candidates <= experts");
        return;
    }
    if (m <= 0 || candidates == 0) return;
    if (logits == nullptr || ids == nullptr || scores == nullptr) {
        reject("router_topk_batched: null logits, ids or scores buffer");
        return;
    }
    k_router_topk<<<m, 256, 0, S(s)>>>(logits, experts, candidates, ids, scores);
}

void gather_rows(const float* src, const int* rows, int r, int hidden, float* dst, Stream s) {
    if (r <= 0 || hidden <= 0) return;
    if (src == nullptr || rows == nullptr || dst == nullptr) {
        reject("gather_rows: null source, row list or destination buffer");
        return;
    }
    const dim3 grid(ceil_div(hidden, 256), r);
    k_gather_rows<<<grid, 256, 0, S(s)>>>(src, rows, dst, hidden);
}

void scatter_add_rows(const float* src, const int* rows, const float* weights, int r, int hidden,
                      float* dst, Stream s) {
    if (r <= 0 || hidden <= 0) return;
    if (src == nullptr || rows == nullptr || weights == nullptr || dst == nullptr) {
        reject("scatter_add_rows: null source, row list, weight or destination buffer");
        return;
    }
    const dim3 grid(ceil_div(hidden, 256), r);
    k_scatter_add_rows<<<grid, 256, 0, S(s)>>>(src, rows, weights, dst, hidden);
}

void silu_mul(const float* gate, const float* up, float* out, int width, Stream s) {
    if (width <= 0) return;
    if (gate == nullptr || up == nullptr || out == nullptr) {
        reject("silu_mul: null gate, up or output buffer");
        return;
    }
    k_silu_mul<<<ceil_div(width, 256), 256, 0, S(s)>>>(gate, up, out, width);
}

void add_scaled(const float* x, float* y, float scale, int width, Stream s) {
    if (width <= 0) return;
    if (x == nullptr || y == nullptr) {
        reject("add_scaled: null input or accumulator buffer");
        return;
    }
    k_add_scaled<<<ceil_div(width, 256), 256, 0, S(s)>>>(x, y, scale, width);
}

void route_experts(const float* logits, const RoutePlan& plan, Stream s) {
    if (plan.experts <= 0 || plan.experts > 256 || plan.top_k <= 0 ||
        plan.top_k > kRouteRankLimit || plan.candidates < plan.top_k ||
        plan.candidates > plan.experts || plan.protect_ranks < 0 ||
        plan.substitution > kSubstituteVram) {
        reject("route_experts: need 0 < top_k <= 8, top_k <= candidates <= experts <= 256, "
               "protect_ranks >= 0 and a known substitution mode");
        return;
    }
    if (logits == nullptr || plan.ids == nullptr || plan.weights == nullptr) {
        reject("route_experts: null logits, ids or weights buffer");
        return;
    }
    if (plan.substitution != kSubstituteOff && plan.tiers == nullptr) {
        reject("route_experts: substitution needs the residency tiers");
        return;
    }
    if ((plan.table == nullptr) != (plan.selected == nullptr)) {
        reject("route_experts: table and selected must be given together");
        return;
    }
    k_route_experts<<<1, 256, 0, S(s)>>>(logits, plan);
}

namespace {
bool check_moe(const char* what, const void* in, const ExpertWeights* selected, int ranks,
               int columns, WeightKind kind, const void* out) {
    if (in == nullptr || selected == nullptr || out == nullptr) {
        reject(std::string(what) + ": null input, expert table or output buffer");
        return false;
    }
    if (ranks > kRouteRankLimit) {
        reject(std::string(what) + ": at most 8 ranks");
        return false;
    }
    if (kind == WeightKind::Nvfp4) {
        if ((columns % kNvfp4Block) != 0) {
            reject(std::string(what) + ": NVFP4 input features " + std::to_string(columns) +
                   " must be a multiple of 64");
            return false;
        }
    } else if (kind != WeightKind::Bf16) {
        reject(std::string(what) + ": unknown weight kind");
        return false;
    }
    return true;
}
}  // namespace

namespace {
// Rows per warp for the fused expert kernels: nvfp4_rows_per_warp() of the
// launch's warp rows, lowered until it divides the per-rank row count (a warp
// never straddles two ranks' rows). BF16 keeps one row per warp.
int moe_rows_per_warp(int rows, int total_rows, WeightKind kind) {
    if (kind != WeightKind::Nvfp4) return 1;
    int chosen = nvfp4_rows_per_warp(total_rows);
    while (chosen > 1 && (rows % chosen) != 0) chosen >>= 1;
    return chosen;
}

template <bool Nvfp4, bool XVectorized>
void launch_moe_gate_up(int rows_per_warp, const float* x, const ExpertWeights* selected,
                        int columns, int intermediate, int total_rows, float* mid,
                        cudaStream_t stream) {
    const int threads = kLinearWarps * 32;
    const int grid = ceil_div(total_rows, static_cast<long long>(kLinearWarps) * rows_per_warp);
    switch (rows_per_warp) {
    case 4:
        k_moe_gate_up<Nvfp4, XVectorized, 4><<<grid, threads, 0, stream>>>(
            x, selected, columns, intermediate, total_rows, mid);
        break;
    case 2:
        k_moe_gate_up<Nvfp4, XVectorized, 2><<<grid, threads, 0, stream>>>(
            x, selected, columns, intermediate, total_rows, mid);
        break;
    default:
        k_moe_gate_up<Nvfp4, XVectorized, 1><<<grid, threads, 0, stream>>>(
            x, selected, columns, intermediate, total_rows, mid);
        break;
    }
}

template <bool Nvfp4, bool XVectorized>
void launch_moe_down_combine(int rows_per_warp, const float* mid, const ExpertWeights* selected,
                             const float* weights, int ranks, int intermediate, int hidden,
                             const float* shared, float* residual, cudaStream_t stream) {
    const int threads = kLinearWarps * 32;
    const int grid = ceil_div(hidden, static_cast<long long>(kLinearWarps) * rows_per_warp);
    switch (rows_per_warp) {
    case 4:
        k_moe_down_combine<Nvfp4, XVectorized, 4><<<grid, threads, 0, stream>>>(
            mid, selected, weights, ranks, intermediate, hidden, shared, residual);
        break;
    case 2:
        k_moe_down_combine<Nvfp4, XVectorized, 2><<<grid, threads, 0, stream>>>(
            mid, selected, weights, ranks, intermediate, hidden, shared, residual);
        break;
    default:
        k_moe_down_combine<Nvfp4, XVectorized, 1><<<grid, threads, 0, stream>>>(
            mid, selected, weights, ranks, intermediate, hidden, shared, residual);
        break;
    }
}
}  // namespace

void moe_gate_up(const float* x, const ExpertWeights* selected, int ranks, int columns,
                 int intermediate, WeightKind kind, float* mid, Stream s) {
    if (ranks <= 0 || columns <= 0 || intermediate <= 0) return;
    if (!check_moe("moe_gate_up", x, selected, ranks, columns, kind, mid)) return;
    const int total_rows = ranks * intermediate;
    const int rows_per_warp = moe_rows_per_warp(intermediate, total_rows, kind);
    if (kind == WeightKind::Nvfp4) {
        if ((reinterpret_cast<std::uintptr_t>(x) % 16) == 0) {
            launch_moe_gate_up<true, true>(rows_per_warp, x, selected, columns, intermediate,
                                           total_rows, mid, S(s));
        } else {
            launch_moe_gate_up<true, false>(rows_per_warp, x, selected, columns, intermediate,
                                            total_rows, mid, S(s));
        }
    } else {
        launch_moe_gate_up<false, false>(1, x, selected, columns, intermediate, total_rows, mid,
                                         S(s));
    }
}

void moe_down_combine(const float* mid, const ExpertWeights* selected, const float* weights,
                      int ranks, int intermediate, int hidden, WeightKind kind,
                      const float* shared, float* residual, Stream s) {
    if (ranks <= 0 || intermediate <= 0 || hidden <= 0) return;
    if (!check_moe("moe_down_combine", mid, selected, ranks, intermediate, kind, residual)) return;
    const int rows_per_warp = moe_rows_per_warp(hidden, hidden, kind);
    // Rank r reads mid + r * intermediate; linear()'s float4 path needs every
    // one of those rows 16-byte aligned.
    const bool xv = (reinterpret_cast<std::uintptr_t>(mid) % 16) == 0 && (intermediate % 4) == 0;
    if (kind == WeightKind::Nvfp4) {
        if (xv) {
            launch_moe_down_combine<true, true>(rows_per_warp, mid, selected, weights, ranks,
                                                intermediate, hidden, shared, residual, S(s));
        } else {
            launch_moe_down_combine<true, false>(rows_per_warp, mid, selected, weights, ranks,
                                                 intermediate, hidden, shared, residual, S(s));
        }
    } else {
        launch_moe_down_combine<false, false>(1, mid, selected, weights, ranks, intermediate,
                                              hidden, shared, residual, S(s));
    }
}

void hybrid_publish(const float* x, int hidden, const int* ids, const float* weights,
                    const ExpertWeights* selected, const std::uint8_t* tiers, int top_k,
                    ExpertWeights* gpu_selected, HybridSlot* slot, float* x_out,
                    const unsigned* epoch, unsigned tag, Stream s) {
    if (hidden <= 0 || top_k <= 0 || top_k > kRouteRankLimit) {
        reject("hybrid_publish: need hidden > 0 and 1 <= top_k <= 8");
        return;
    }
    if (tag >= kHybridTagStride) {
        reject("hybrid_publish: tag " + std::to_string(tag) + " must be below " +
               std::to_string(kHybridTagStride));
        return;
    }
    if (x == nullptr || ids == nullptr || weights == nullptr || selected == nullptr ||
        tiers == nullptr || gpu_selected == nullptr || slot == nullptr || x_out == nullptr ||
        epoch == nullptr) {
        reject("hybrid_publish: null activation, routing, weight, slot or output buffer");
        return;
    }
    k_hybrid_publish<<<1, 256, 0, S(s)>>>(x, hidden, ids, weights, selected, tiers, top_k,
                                          gpu_selected, slot, x_out, epoch, tag);
}

void hybrid_await_add(HybridSlot* slot, const float* out, const unsigned* epoch, unsigned tag,
                      float* residual, int hidden, unsigned* timeout_flag, Stream s) {
    if (hidden <= 0) {
        reject("hybrid_await_add: hidden must be positive");
        return;
    }
    if (tag >= kHybridTagStride) {
        reject("hybrid_await_add: tag " + std::to_string(tag) + " must be below " +
               std::to_string(kHybridTagStride));
        return;
    }
    if (slot == nullptr || out == nullptr || epoch == nullptr || residual == nullptr ||
        timeout_flag == nullptr) {
        reject("hybrid_await_add: null slot, response, residual or timeout buffer");
        return;
    }
    k_hybrid_await_add<<<1, 256, 0, S(s)>>>(slot, out, epoch, tag, residual, hidden,
                                            timeout_flag);
}

}  // namespace strata::flint::dev
