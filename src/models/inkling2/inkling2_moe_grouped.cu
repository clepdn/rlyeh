#include "strata/models/inkling2/inkling2_moe.hpp"

#include "../../../kernels/cuda/detail/ggml_quant_row.cuh"
#include "inkling2_situ.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::inkling2 {
namespace {

using ggml_quant_detail::q5_scale_min;
using ggml_quant_detail::q5_scale_min_of;
using ggml_quant_detail::q5_weight;
using ggml_quant_detail::scale_f32;
using ggml_quant_detail::warp_sum;

constexpr int kWarp = 32;
constexpr int kRows = 4;
static_assert(kMoeIntermediate % kRows == 0 && kMoeHidden % kRows == 0);

constexpr int kNvBlockValues = 64;
constexpr int kNvBlockBytes = 36;
constexpr int kNvSub = 16;
constexpr int kNvValues = 16;
__constant__ float kNvLut[kNvValues] = {0.F, 1.F, 2.F, 3.F, 4.F, 6.F, 8.F, 12.F,
                                       0.F, -1.F, -2.F, -3.F, -4.F, -6.F, -8.F, -12.F};

template <bool Nv, bool Gate>
__device__ constexpr int row_bytes() {
    if constexpr (Nv) return (Gate ? kMoeHidden : kMoeIntermediate) / kNvBlockValues * kNvBlockBytes;
    if constexpr (Gate) return kMoeHidden / kQK_K * kGgmlQ5_KBlockBytes;
    return kMoeIntermediate / kGgmlQ8_0BlockValues * kGgmlQ8_0BlockBytes;
}

// Every quantized byte belongs to exactly one CTA. A coalesced striped load
// stages the entire row slice so even groups larger than a register tile do
// not revisit the original weights. Use the widest aligned load available.
template <int Bytes, bool RequireFour, int Threads>
__device__ void stage(unsigned char* dst, const unsigned char* src) {
    static_assert(Bytes % 16 == 0);
    const auto addr = reinterpret_cast<std::uintptr_t>(src);
    if (addr % 16 == 0) {
        for (int i = threadIdx.x; i < Bytes / 16; i += Threads) {
            reinterpret_cast<uint4*>(dst)[i] = __ldcs(reinterpret_cast<const uint4*>(src) + i);
        }
    } else if (RequireFour || addr % 4 == 0) {
        for (int i = threadIdx.x; i < Bytes / 4; i += Threads) {
            reinterpret_cast<unsigned*>(dst)[i] = __ldcs(reinterpret_cast<const unsigned*>(src) + i);
        }
    } else {
        for (int i = threadIdx.x; i < Bytes / 2; i += Threads) {
            reinterpret_cast<unsigned short*>(dst)[i] = __ldcs(reinterpret_cast<const unsigned short*>(src) + i);
        }
    }
}

// Mirrors nvfp4_apply_words in inkling2_moe_project.inc.cuh. Decode into registers
// once for several routes, but keep its four partial dots and rounded adds.
struct NvSub {
    unsigned q0, q1;
    float scale;
};

__device__ __forceinline__ NvSub nv_load(const unsigned char* row, int g) {
    const auto* block = row + (g / 4) * kNvBlockBytes;
    const auto* q = reinterpret_cast<const unsigned*>(block + 4 + (g % 4) * 8);
    const unsigned d = block[g % 4];
    const unsigned e = (d >> 3) & 15u;
    // The reference normal-scale product is exact; assemble those bits directly.
    const float scale = d == 0x7fu ? 0.0f : e == 0 ? static_cast<float>(d & 7u) * 0.0009765625F
                          : __uint_as_float(((e + 119u) << 23) | ((d & 7u) << 20));
    return {q[0], q[1], scale};
}

__device__ __forceinline__ float4 load4(const float* x) {
    return __ldg(reinterpret_cast<const float4*>(x));
}

__device__ __forceinline__ float fma4(const float* v, const float4 x, float acc) {
    acc = fmaf(v[0], x.x, acc);
    acc = fmaf(v[1], x.y, acc);
    acc = fmaf(v[2], x.z, acc);
    return fmaf(v[3], x.w, acc);
}

__device__ __forceinline__ float dot4(const float* v, const float4 x) {
    float acc = v[0] * x.x;
    acc = fmaf(v[1], x.y, acc);
    acc = fmaf(v[2], x.z, acc);
    return fmaf(v[3], x.w, acc);
}

__device__ __forceinline__ void nv_weights(const NvSub& w, int c, const float* values, float (&v)[4]) {
    const unsigned word = (c & 1 ? w.q1 : w.q0) >> (c >= 2 ? 4 : 0);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = values[(word >> (8 * j)) & 15u];
}

// Preserve q5_row_partial's block/half order and four consecutive FMAs.
__device__ __forceinline__ void q5_load(const GgmlBlockQ5_K& blk, int g, int off,
                                        unsigned high, float (&v)[4]) {
    float d, min;
    q5_scale_min(blk, g, scale_f32(blk.d), scale_f32(blk.dmin), d, min);
    const unsigned low = *reinterpret_cast<const unsigned*>(blk.qs + g / 2 * 32 + off);
    const unsigned codes = ((low >> ((g & 1) * 4)) & 0x0f0f0f0fu) |
                           (((high >> g) & 0x01010101u) << 4);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = q5_weight(d, min, (codes >> (8 * j)) & 31u);
}

// Dense NVFP4 warps hold several independent output rows and routes. Load
// each activation quad once, reuse across gate/up and the row tile, and keep
// the reference lane, sub-block order, and two pairs of partial sums.
#include "../../../kernels/cuda/detail/inkling2_moe_tc.inc.cuh"

template <bool Nv, bool Gate, int Tile, int RowsPerWarp>
__device__ __forceinline__ void project_tile(const unsigned char* weight, const unsigned char* up,
                                            const float* const (&xs)[Tile], int active, int lane,
                                            const float* values, float (&a)[RowsPerWarp][Tile],
                                            float (&b)[RowsPerWarp][Tile]) {
    constexpr bool padded = RowsPerWarp > 1 || Tile >= 4;
    if constexpr (Nv) {
        constexpr int k = Gate ? kMoeHidden : kMoeIntermediate;
        constexpr int stride = row_bytes<Nv, Gate>();
        for (int g = lane; g < k / kNvSub; g += kWarp) {
            NvSub wg[RowsPerWarp], wu[RowsPerWarp];
#pragma unroll
            for (int r = 0; r < RowsPerWarp; ++r) {
                wg[r] = nv_load(weight + r * stride, g);
                if constexpr (Gate) wu[r] = nv_load(up + r * stride, g);
            }
            float p01[RowsPerWarp][Tile], p23[RowsPerWarp][Tile];
            float u01[RowsPerWarp][Tile], u23[RowsPerWarp][Tile];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float v[RowsPerWarp][4], u[RowsPerWarp][4];
#pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) {
                    nv_weights(wg[r], c, values, v[r]);
                    if constexpr (Gate) nv_weights(wu[r], c, values, u[r]);
                }
#pragma unroll
                for (int t = 0; t < Tile; ++t) {
                    if (!padded && t >= active) continue;
                    const auto x4 = load4(xs[t] + g * kNvSub + c * 4);
#pragma unroll
                    for (int r = 0; r < RowsPerWarp; ++r) {
                        const float p = dot4(v[r], x4);
                        if (c == 0) p01[r][t] = p;
                        if (c == 1) p01[r][t] += p;
                        if (c == 2) p23[r][t] = p;
                        if (c == 3) a[r][t] = fmaf(p01[r][t] + (p23[r][t] + p), wg[r].scale, a[r][t]);
                        if constexpr (Gate) {
                            const float q = dot4(u[r], x4);
                            if (c == 0) u01[r][t] = q;
                            if (c == 1) u01[r][t] += q;
                            if (c == 2) u23[r][t] = q;
                            if (c == 3) b[r][t] = fmaf(u01[r][t] + (u23[r][t] + q), wu[r].scale, b[r][t]);
                        }
                    }
                }
            }
        }
    } else if constexpr (Gate) {
        const auto* wg = reinterpret_cast<const GgmlBlockQ5_K*>(weight);
        const auto* wu = reinterpret_cast<const GgmlBlockQ5_K*>(up);
        const int off = (lane & 7) * 4;
        for (int k = 0; k < kMoeHidden / kQK_K; ++k) {
            const unsigned hg = *reinterpret_cast<const unsigned*>(wg[k].qh + off);
            const unsigned hu = *reinterpret_cast<const unsigned*>(wu[k].qh + off);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int g = half * 4 + lane / 8;
                float v[4], u[4];
                q5_load(wg[k], g, off, hg, v);
                q5_load(wu[k], g, off, hu, u);
#pragma unroll
                for (int t = 0; t < Tile; ++t) {
                    if (padded || t < active) {
                        const auto x4 = load4(xs[t] + k * kQK_K + g * 32 + off);
                        a[0][t] = fma4(v, x4, a[0][t]);
                        b[0][t] = fma4(u, x4, b[0][t]);
                    }
                }
            }
        }
    } else {
        const auto* w = reinterpret_cast<const GgmlBlockQ8_0*>(weight);
        const int off = (lane & 7) * 4;
        for (int k = lane / 8; k < kMoeIntermediate / kGgmlQ8_0BlockValues; k += 4) {
            const auto& blk = w[k];
            const float d = scale_f32(blk.d);
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = static_cast<float>(blk.qs[off + j]) * d;
#pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (padded || t < active) a[0][t] = fma4(v, load4(xs[t] + k * kGgmlQ8_0BlockValues + off), a[0][t]);
            }
        }
    }
}

template <bool Nv, bool Gate, int Tile, int RowsPerWarp, int Threads>
__global__ void project_grouped(const MoeGroup* groups, const int* route_list, const float* x,
                                float beta, float linear_beta, MoeWorkspace w) {
    constexpr int stride = row_bytes<Nv, Gate>();
    constexpr int bytes = kRows * stride;
    __shared__ __align__(16) unsigned char packed[bytes * (Gate ? 2 : 1)];
    __shared__ float values[Nv ? kNvValues : 1];
    if constexpr (Nv) {
        if (threadIdx.x < kNvValues) values[threadIdx.x] = kNvLut[threadIdx.x];
    }
    const MoeGroup group = groups[blockIdx.y];
    if (group.count == 0) return;
    const int first = blockIdx.x * kRows;
    const auto& expert = group.expert;
    if (!expert.gate_up || !expert.down) return;
    if constexpr (Gate) {
        const auto* gate = static_cast<const unsigned char*>(expert.gate_up) + first * stride;
        stage<bytes, true, Threads>(packed, gate);
        stage<bytes, true, Threads>(packed + bytes, gate + kMoeIntermediate * stride);
    } else {
        stage<bytes, Nv, Threads>(packed, static_cast<const unsigned char*>(expert.down) + first * stride);
    }
    __syncthreads();

    const int warp = threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    constexpr int row_warps = kRows / RowsPerWarp;
    constexpr int route_warps = Threads / (kWarp * row_warps);
    const int row = warp % row_warps * RowsPerWarp;
    const auto* weight = packed + row * stride;
    const auto* up = Gate ? weight + bytes : nullptr;
    const float scale = Nv ? (Gate ? expert.gate_up_scale : expert.down_scale) : 1.0F;
    const int* routes = route_list + group.begin;
    for (int i = (warp / row_warps) * Tile; i < group.count; i += Tile * route_warps) {
        const int active = min(Tile, group.count - i);
        int route[Tile];
        const float* xs[Tile];
        float a[RowsPerWarp][Tile]{}, b[RowsPerWarp][Tile]{};
#pragma unroll
        for (int t = 0; t < Tile; ++t) {
            // A padded dense tail uses a valid activation for inactive slots,
            // avoiding per-route conditionals inside the dot. Only live slots store.
            route[t] = routes[i + (t < active ? t : 0)];
            if constexpr (Gate) xs[t] = x + (route[t] / kMoeTop) * kMoeHidden;
            else xs[t] = w.situ + route[t] * kMoeIntermediate;
        }
        project_tile<Nv, Gate, Tile, RowsPerWarp>(weight, up, xs, active, lane, values, a, b);
#pragma unroll
        for (int t = 0; t < Tile; ++t) {
            if (t < active) {
#pragma unroll
                for (int r = 0; r < RowsPerWarp; ++r) {
                    const float dot = warp_sum(a[r][t]) * scale;
                    if constexpr (Gate) {
                        const float up_dot = warp_sum(b[r][t]) * scale;
                        if (lane == 0) {
                            w.situ[route[t] * kMoeIntermediate + first + row + r] =
                                portable::situ(dot, up_dot, beta, linear_beta);
                        }
                    } else if (lane == 0) {
                        w.down[static_cast<std::size_t>(route[t]) * kMoeHidden + first + row + r] = dot;
                    }
                }
            }
        }
    }
}

constexpr int kBuildThreads = 128;
constexpr int kBuildWarps = kBuildThreads / kWarp;
constexpr unsigned kFullWarp = 0xffffffffu;

__device__ int subgroup_sum(int x) {
#pragma unroll
    for (int i = kWarp / 2; i > 0; i /= 2) x += __shfl_down_sync(kFullWarp, x, i);
    return x;
}

// Count and partition in separate launches, using the output groups as
// intermediate storage. Each reader sees cacheable, contiguous IDs. The work
// is O(experts * routes), with no scratch besides the caller's outputs.
__global__ void count_groups(const MoeExpert* table, const int* ids, int routes,
                             MoeGroup* groups) {
    __shared__ int totals[kBuildWarps];
    const int expert = blockIdx.x;
    const int lane = threadIdx.x % kWarp;
    int count = 0;
    for (int r = threadIdx.x; r < routes; r += kBuildThreads) count += ids[r] == expert;
    count = subgroup_sum(count);
    if (lane == 0) totals[threadIdx.x / kWarp] = count;
    __syncthreads();
    if (threadIdx.x == 0) {
        int total = 0;
#pragma unroll
        for (int i = 0; i < kBuildWarps; ++i) total += totals[i];
        groups[expert] = {table[expert], 0, total};
    }
}

__global__ void partition_routes(const int* ids, int routes, MoeGroup* groups, int* route_list) {
    __shared__ int begin;
    __shared__ int totals[kBuildWarps];
    const int expert = blockIdx.x;
    const int warp = threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    if (warp == 0) {
        int prefix = 0;
        for (int e = lane; e < expert; e += kWarp) prefix += groups[e].count;
        prefix = subgroup_sum(prefix);
        if (lane == 0) {
            begin = prefix;
            groups[expert].begin = prefix;
        }
    }
    if (groups[expert].count == 0) return;

    // Give each warp a contiguous, aligned slice. Once the four counts are
    // known, the warp prefix + ballot rank gives stable route order without
    // atomics or barriers between the chunks of a slice.
    const int span = ((routes + kBuildThreads - 1) / kBuildThreads) * kWarp;
    const int first = warp * span;
    const int end = min(routes, first + span);
    int count = 0;
    for (int r = first; r < end; r += kWarp) {
        const int idx = r + lane;
        count += idx < end && ids[idx] == expert;
    }
    count = subgroup_sum(count);
    if (lane == 0) totals[warp] = count;
    __syncthreads();

    int cursor = begin;
#pragma unroll
    for (int w = 0; w < kBuildWarps; ++w) cursor += w < warp ? totals[w] : 0;
    const unsigned peers = (1u << lane) - 1u;
    for (int r = first; r < end; r += kWarp) {
        const int idx = r + lane;
        const bool member = idx < end && ids[idx] == expert;
        const unsigned matches = __ballot_sync(kFullWarp, member);
        if (member) route_list[cursor + __popc(matches & peers)] = idx;
        cursor += __popc(matches);
    }
}

bool aligned(const void* p, std::size_t n) {
    return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % n == 0;
}

bool launch_status(std::string& error, const char* name) {
    const auto status = cudaGetLastError();
    if (status == cudaSuccess) {
        error.clear();
        return true;
    }
    error.assign(name).append(": ").append(cudaGetErrorString(status));
    return false;
}

template <bool Nv, int Tile, int RowsPerWarp, int Threads>
bool project(const MoeGroup* groups, int group_count, const int* routes, const float* x,
             float beta, float linear_beta, const MoeWorkspace& w, cudaStream_t stream,
             std::string& error) {
    project_grouped<Nv, true, Tile, RowsPerWarp, Threads>
        <<<dim3(kMoeIntermediate / kRows, group_count), Threads, 0, stream>>>(
        groups, routes, x, beta, linear_beta, w);
    if (!launch_status(error, "Inkling 2 grouped gate/up")) return false;
    project_grouped<Nv, false, Tile, RowsPerWarp, Threads>
        <<<dim3(kMoeHidden / kRows, group_count), Threads, 0, stream>>>(
        groups, routes, nullptr, 0.0F, 0.0F, w);
    return launch_status(error, "Inkling 2 grouped down");
}

}  // namespace

namespace {

// Does this device have mma.sync m16n8k8? The attribute reads are host-side and
// cheap next to a visit's expert work.
bool tc_available() {
    int device = 0, major = 0, minor = 0;
    return cudaGetDevice(&device) == cudaSuccess &&
           cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
           cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess &&
           (major > 7 || (major == 7 && minor >= 5));
}

// Tensor-core grouped projection: grid.y covers the largest group's routes and
// CTAs past a group's own count exit immediately.
template <bool Nv>
bool project_tc(const MoeGroup* groups, int group_count, int max_count, const int* routes, const float* x,
                float beta, float linear_beta, const MoeWorkspace& w, cudaStream_t stream,
                std::string& error) {
    const int route_tiles = (max_count + kTcRouteTile - 1) / kTcRouteTile;
    tc_gate_up<Nv><<<dim3(kMoeIntermediate / kTcOutTile, route_tiles, group_count), kTcThreads, 0, stream>>>(
        groups, routes, x, beta, linear_beta, w);
    if (!launch_status(error, "Inkling 2 tensor-core gate/up")) return false;
    tc_down<Nv><<<dim3(kMoeHidden / kTcOutTile, route_tiles, group_count), kTcThreads, 0, stream>>>(
        groups, routes, w);
    return launch_status(error, "Inkling 2 tensor-core down");
}

}  // namespace

bool moe_project_grouped(MoeExpertFormat format, const MoeGroup* groups, int group_count,
                         int max_count, const int* route_list, const float* x, int tokens,
                         float beta, float linear_beta, const MoeWorkspace& w, void* stream,
                         std::string& error, bool tensor_cores) {
    const bool nv = format == MoeExpertFormat::Nvfp4;
    if (group_count == 0 && max_count == 0) {
        error.clear();
        return true;
    }
    if ((!nv && format != MoeExpertFormat::Q5K_Q8_0) || tokens <= 0 || tokens > kMoeMaxBatch ||
        group_count <= 0 || group_count > kMoeExperts || max_count <= 0 ||
        max_count > tokens * kMoeTop ||
        !aligned(groups, alignof(MoeGroup)) || !aligned(route_list, alignof(int)) ||
        !aligned(x, 16) || !aligned(w.situ, 16) || !aligned(w.down, 4) ||
        !(std::isfinite(beta) && beta > 0.0F) || !(std::isfinite(linear_beta) && linear_beta > 0.0F)) {
        error = "invalid Inkling 2 grouped MoE project arguments";
        return false;
    }
    auto s = static_cast<cudaStream_t>(stream);
    // A page or a full chunk has enough routes per expert to fill the
    // tensor-core tiles; small chunks keep the tuned CUDA-core variants, and a
    // device without mma.sync never gets here.
    if (tensor_cores && tokens > 32 && tc_available()) {
        if (nv) {
            return project_tc<true>(groups, group_count, max_count, route_list, x, beta, linear_beta, w, s,
                                    error);
        }
        return project_tc<false>(groups, group_count, max_count, route_list, x, beta, linear_beta, w, s, error);
    }
    constexpr int small = 2 * kRows * kWarp;
    constexpr int dense = kRows * kWarp;
    // Small chunks have many singleton groups: use more threads for the
    // one-time PCIe read instead of spending registers on padded routes.
    if (max_count <= 2) {
        if (nv) return project<true, 1, 1, small>(groups, group_count, route_list, x, beta, linear_beta, w, s, error);
        return project<false, 1, 1, small>(groups, group_count, route_list, x, beta, linear_beta, w, s, error);
    }
    if (tokens <= 32) {
        if (nv) return project<true, 2, 1, small>(groups, group_count, route_list, x, beta, linear_beta, w, s, error);
        return project<false, 2, 1, small>(groups, group_count, route_list, x, beta, linear_beta, w, s, error);
    }
    if (nv) return project<true, 2, 4, dense>(groups, group_count, route_list, x, beta, linear_beta, w, s, error);
    return project<false, 4, 1, dense>(groups, group_count, route_list, x, beta, linear_beta, w, s, error);
}


bool moe_build_groups(const MoeExpert* table, const int* ids, int tokens, MoeGroup* groups,
                      int* route_list, void* stream, std::string& error) {
    if (tokens <= 0 || tokens > kMoeMaxBatch || !aligned(table, alignof(MoeExpert)) ||
        !aligned(ids, alignof(int)) || !aligned(groups, alignof(MoeGroup)) ||
        !aligned(route_list, alignof(int))) {
        error = "invalid Inkling 2 grouped MoE build arguments";
        return false;
    }
    const auto s = static_cast<cudaStream_t>(stream);
    const int routes = tokens * kMoeTop;
    count_groups<<<kMoeExperts, kBuildThreads, 0, s>>>(table, ids, routes, groups);
    if (!launch_status(error, "Inkling 2 count MoE groups")) return false;
    partition_routes<<<kMoeExperts, kBuildThreads, 0, s>>>(ids, routes, groups, route_list);
    return launch_status(error, "Inkling 2 partition MoE routes");
}

}  // namespace strata::inkling2
