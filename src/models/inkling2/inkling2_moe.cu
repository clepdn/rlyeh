#include "strata/models/inkling2/inkling2_moe.hpp"

#include "../../../kernels/cuda/detail/ggml_quant_row.cuh"
#include "inkling2_situ.hpp"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::inkling2 {
namespace {

using ggml_quant_detail::warp_sum;

constexpr int kWarp = 32;
constexpr int kThreads = 128;
constexpr int kWarps = kThreads / kWarp;
static_assert(kMoeExperts % kWarp == 0 && kMoeExperts % kWarps == 0);
static_assert(kMoeIntermediate % kWarps == 0 && kMoeHidden % kThreads == 0);

#include "inkling2_moe_route.inc.cuh"
#include "inkling2_moe_project.inc.cuh"

// Post-conv history slots per channel: a ring indexed by the absolute position,
// not a shift register, so a forward never slides it and a speculative verify
// that keeps fewer positions than it consumed rewinds by moving the position
// counters alone (docs/models/inkling2-mtp.md, "State rollback"). A slot reads
// zero before its position is written, which is what a sequence starting at 0
// sees. kMoeConvHistory > 0 and a power of two.
__device__ float ring_sample(const float* state, int q) {
    return q < 0 ? 0.0F : state[q & (kMoeConvHistory - 1)];
}

// Channels are independent. Each thread walks its channel's three input samples
// over exactly the same sequence of tokens for decode and prefill.
__global__ void combine_conv(const float* conv, float* history, float* out, int tokens, int start,
                             MoeWorkspace w, MoeTrace trace) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    conv += row * kMoeConvTaps;
    history += row * kMoeConvHistory;
    for (int t = 0; t < tokens; ++t) {
        const int q = start + t;
        const float oldest = ring_sample(history, q - 3);
        const float prev = ring_sample(history, q - 2);
        const float newest = ring_sample(history, q - 1);
        const int offset = t * kMoeTop;
        float combined = 0.0F;
#pragma unroll
        for (int r = 0; r < kMoeTop; ++r) {
            const std::size_t idx = static_cast<std::size_t>(offset + r) * kMoeHidden + row;
            // Round the rank product before adding it in router order, just as
            // a GGML MUL node followed by its sequence of ADD nodes does.
            const float weighted = __fmul_rn(w.weights[offset + r], w.down[idx]);
            if (trace.weighted) trace.weighted[idx] = weighted;
            combined += weighted;
        }
        const int out_idx = t * kMoeHidden + row;
        if (trace.sum) trace.sum[out_idx] = combined;
        float s = conv[0] * oldest;
        s = fmaf(conv[1], prev, s);
        s = fmaf(conv[2], newest, s);
        s = fmaf(conv[3], combined, s);
        out[out_idx] = (combined + s) * 0.44721359549995793928F;  // 1/sqrt(5)
        history[q & (kMoeConvHistory - 1)] = combined;
    }
}

// Batched decode across sequences (moe_combine_rows). Identical arithmetic to
// combine_conv, but every row loads and stores the taps of its own sequence
// from an [sequences][hidden][kMoeConvHistory] ring at that sequence's position,
// so no history slides across rows.
__global__ void combine_conv_rows(const float* conv, float* history, const int* row_sequence,
                                  const int* positions, int position_stride, float* out, int tokens,
                                  MoeWorkspace w) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= kMoeHidden) return;
    const float* taps = conv + channel * kMoeConvTaps;
    for (int t = 0; t < tokens; ++t) {
        const auto sequence = static_cast<std::size_t>(row_sequence[t]);
        const int q = positions[sequence * static_cast<std::size_t>(position_stride)];
        const std::size_t state_offset = (sequence * kMoeHidden + channel) * kMoeConvHistory;
        float* state = history + state_offset;
        const float oldest = ring_sample(state, q - 3);
        const float prev = ring_sample(state, q - 2);
        const float newest = ring_sample(state, q - 1);
        const int offset = t * kMoeTop;
        float combined = 0.0F;
#pragma unroll
        for (int r = 0; r < kMoeTop; ++r) {
            const std::size_t idx = static_cast<std::size_t>(offset + r) * kMoeHidden + channel;
            combined += __fmul_rn(w.weights[offset + r], w.down[idx]);
        }
        float s = taps[0] * oldest;
        s = fmaf(taps[1], prev, s);
        s = fmaf(taps[2], newest, s);
        s = fmaf(taps[3], combined, s);
        out[t * kMoeHidden + channel] = (combined + s) * 0.44721359549995793928F;  // 1/sqrt(5)
        state[q & (kMoeConvHistory - 1)] = combined;
    }
}

bool fail(std::string& error, const char* message) {
    error = message;
    return false;
}

bool launch_status(std::string& error, const char* name) {
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        error.assign(name);
        error.append(": ");
        error.append(cudaGetErrorString(status));
        return false;
    }
    error.clear();
    return true;
}

bool aligned(const void* p, std::size_t n) {
    return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % n == 0;
}

bool valid_tokens(int n) { return n > 0 && n <= kMoeMaxBatch; }

bool valid_route(const MoeRouterWeights& router, const float* x, int tokens, const MoeWorkspace& w) {
    return valid_tokens(tokens) && aligned(router.gate, 4) && aligned(router.selection_bias, 4) &&
           std::isfinite(router.weights_scale) && router.weights_scale > 0.0F &&
           aligned(x, 4) && aligned(w.logits, 4) && aligned(w.ids, 4) && aligned(w.weights, 4);
}

bool valid_project(const MoeExpertAccess& a, const float* x, int tokens, float beta,
                   float linear_beta, const MoeWorkspace& w) {
    const bool nv = a.format == MoeExpertFormat::Nvfp4;
    if (!nv && a.format != MoeExpertFormat::Q5K_Q8_0) return false;
    if (!valid_tokens(tokens) || !aligned(x, 16) || !aligned(w.situ, 16) || !aligned(w.down, 4) ||
        !(std::isfinite(beta) && beta > 0.0F) || !(std::isfinite(linear_beta) && linear_beta > 0.0F)) {
        return false;
    }
    if (a.selected) return aligned(a.selected, alignof(MoeExpert));
    return aligned(w.ids, 4) && aligned(a.gate_up, 4) && aligned(a.down, nv ? 4 : 2) &&
           (!nv || (aligned(a.gate_up_scales, 4) && aligned(a.down_scales, 4)));
}

bool valid_combine(const float* conv, const float* history, const float* out, int tokens,
                   const MoeWorkspace& w) {
    return valid_tokens(tokens) && aligned(conv, 4) && aligned(history, 4) && aligned(out, 4) &&
           aligned(w.weights, 4) && aligned(w.down, 4);
}

}  // namespace

bool moe_cuda_available() noexcept {
    int device = 0;
    int major = 0, minor = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        return false;
    }
#if defined(STRATA_CUDA_ALLOW_PRE_SM75)
    return 10 * major + minor >= 60;   // validation-only build; see CMakeLists.txt
#else
    return 10 * major + minor >= 75;
#endif
}

bool moe_route(const MoeRouterWeights& router, const float* x, int tokens, const MoeWorkspace& w,
               const MoeTrace& trace, void* stream, std::string& error) {
    if (!valid_route(router, x, tokens, w)) return fail(error, "Inkling 2 MoE: invalid router arguments");
    const auto s = static_cast<cudaStream_t>(stream);
    router_logits<<<dim3(kMoeExperts / kWarps, tokens), kThreads, 0, s>>>(router.gate, x, w.logits);
    if (!launch_status(error, "Inkling 2 MoE router logits")) return false;
    router_select<<<tokens, kWarp, 0, s>>>(router, w, trace);
    return launch_status(error, "Inkling 2 MoE router top-k");
}

bool moe_project(const MoeExpertAccess& a, const float* x, int tokens, float beta, float linear_beta,
                 const MoeWorkspace& w, const MoeTrace& trace, void* stream, std::string& error) {
    if (!valid_project(a, x, tokens, beta, linear_beta, w)) {
        return fail(error, "Inkling 2 MoE: invalid projection arguments");
    }
    const char* failed = "";
    const cudaError_t status = a.format == MoeExpertFormat::Nvfp4
        ? launch_project<true>(a, x, tokens, beta, linear_beta, w, trace.gate_up, static_cast<cudaStream_t>(stream), &failed)
        : launch_project<false>(a, x, tokens, beta, linear_beta, w, trace.gate_up, static_cast<cudaStream_t>(stream), &failed);
    if (status != cudaSuccess) {
        error.assign(failed);
        error.append(": ");
        error.append(cudaGetErrorString(status));
        return false;
    }
    error.clear();
    return true;
}

bool moe_combine(const float* conv, float* history, float* out, int tokens, int position,
                 const MoeWorkspace& w, const MoeTrace& trace, void* stream, std::string& error) {
    if (!valid_combine(conv, history, out, tokens, w) || position < 0) {
        return fail(error, "Inkling 2 MoE: invalid combine arguments");
    }
    combine_conv<<<kMoeHidden / kThreads, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        conv, history, out, tokens, position, w, trace);
    return launch_status(error, "Inkling 2 MoE combine and post-conv");
}

bool moe_combine_rows(const float* conv, float* history, const int* row_sequence, const int* positions,
                      int position_stride, float* out, int tokens, const MoeWorkspace& w, void* stream,
                      std::string& error) {
    if (!valid_tokens(tokens) || !aligned(conv, 4) || !aligned(history, 4) ||
        !aligned(row_sequence, 4) || !aligned(positions, 4) || position_stride < 1 || !aligned(out, 4) ||
        !aligned(w.weights, 4) || !aligned(w.down, 4)) {
        return fail(error, "Inkling 2 MoE: invalid batched combine arguments");
    }
    combine_conv_rows<<<kMoeHidden / kThreads, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        conv, history, row_sequence, positions, position_stride, out, tokens, w);
    return launch_status(error, "Inkling 2 MoE batched combine and post-conv");
}

bool moe_forward(const MoeRouterWeights& router, const MoeExpertAccess& a, const float* x,
                 const float* conv, float* history, float* out, int tokens, int position, float beta,
                 float linear_beta, const MoeWorkspace& w, const MoeTrace& trace, void* stream,
                 std::string& error) {
    if (!valid_route(router, x, tokens, w) || !valid_project(a, x, tokens, beta, linear_beta, w) ||
        !valid_combine(conv, history, out, tokens, w)) {
        return fail(error, "Inkling 2 MoE: invalid forward arguments");
    }
    return moe_route(router, x, tokens, w, trace, stream, error) &&
           moe_project(a, x, tokens, beta, linear_beta, w, trace, stream, error) &&
           moe_combine(conv, history, out, tokens, position, w, trace, stream, error);
}

}  // namespace strata::inkling2
