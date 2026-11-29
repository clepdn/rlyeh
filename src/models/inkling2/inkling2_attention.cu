#include "strata/models/inkling2/inkling2_attention.hpp"

#include "strata/models/inkling2/inkling2_kv4.hpp"

#include "strata/kernels/ggml_q8_0.hpp"
#include "strata/kernels/ggml_quant_device.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <string>

namespace strata::inkling2 {
namespace {

constexpr int kEmb = kAttentionEmbedding;
constexpr int kHeads = kAttentionHeads;
constexpr int kKvHeads = kAttentionKvHeads;
constexpr int kDim = kAttentionHeadSize;
constexpr int kQ = kHeads * kDim;
constexpr int kKv = kKvHeads * kDim;
constexpr int kRel = kAttentionRelative;
constexpr int kExtent = kAttentionExtent;
constexpr int kTable = kExtent + 1;
constexpr int kDyn = kKvHeads * 4;
constexpr int kConvChannels = 2 * kKv + kEmb;
constexpr int kHistory = 3 * kConvChannels;
constexpr int kThreads = 128;
constexpr float kEps = 1.0e-6F;
constexpr float kQkClip = 22.627416998F;

// Visit order from the original-layout Inkling 2 Mini checkpoint. The core
// has 12 blocks per loop, so the two full blocks repeat every six visits.
constexpr bool is_full(int visit) { return (visit + 1) % 6 == 0; }

#include "../../../kernels/cuda/detail/inkling2_attn_kv.inc.cuh"
#include "../../../kernels/cuda/detail/inkling2_attn_kv4.inc.cuh"
#include "../../../kernels/cuda/detail/inkling2_attn_prepare.inc.cuh"
#include "../../../kernels/cuda/detail/inkling2_attn_projection.inc.cuh"
#include "../../../kernels/cuda/detail/inkling2_attn_score.inc.cuh"
#include "../../../kernels/cuda/detail/inkling2_attn_prefill_mma.inc.cuh"

static_assert(kMaxSplits == kThreads);
static_assert(kKv4VectorWidth == kDim && kThreads >= kKv4VectorWidth);

constexpr int ceil_div(int value, int divisor) { return 1 + (value - 1) / divisor; }

bool ok(cudaError_t result, const char* operation, std::string& error) {
    if (result == cudaSuccess) return true;
    error = std::string("Inkling 2 attention ") + operation + ": " + cudaGetErrorString(result);
    return false;
}

bool project_q8(const void* w, int rows, int columns, const float* x,
                int tokens, float* y, cudaStream_t stream, std::string& error) {
    if (tokens <= 8) return ggml_q8_0_matvec_device(w, rows, columns, x, tokens, y, stream, error);
    // Every output width in the Mini is a multiple of 64.
    prefill_q8_mma<<<dim3(rows / kQ8MmaTile, ceil_div(tokens, kQ8MmaTile)), 128, 0, stream>>>(
        static_cast<const GgmlBlockQ8_0*>(w), rows, columns, x, tokens, y);
    return ok(cudaGetLastError(), "prefill Q8_0 projection", error);
}

bool aligned(const void* p, std::size_t alignment) {
    return p && reinterpret_cast<std::uintptr_t>(p) % alignment == 0;
}

bool validate_weights(const AttentionWeights& w, bool full) {
    for (const float* p : {w.q_norm, w.k_norm, w.v_norm, w.k_conv, w.v_conv,
                           w.post_conv, w.q_clip, w.rel_clip, w.rel_bias}) {
        if (!aligned(p, alignof(float))) return false;
    }
    for (const void* p : {w.q, w.k, w.v, w.rel, w.gate, w.output, static_cast<const void*>(w.sink)}) {
        if (!aligned(p, alignof(std::uint16_t))) return false;
    }
    return full ? aligned(w.k_dynamic, alignof(std::uint16_t)) && aligned(w.v_dynamic, alignof(std::uint16_t))
                : !w.k_dynamic && !w.v_dynamic;
}

}  // namespace

struct Inkling2Attention::State {
    int context{};
    int max_chunk{};
    cudaStream_t stream{};
    bool usable = false;
    bool kv4 = false;
    std::array<int, kAttentionVisits> next{};
    std::array<int, kAttentionVisits> slots{};
    // Full visits store their ring as four-bit groups when kv4 is enabled; a
    // visit uses exactly one of the two rings.
    std::array<bool, kAttentionVisits> compressed{};
    std::array<std::size_t, kAttentionVisits> cache_offsets{};
    std::array<std::size_t, kAttentionVisits> kv4_offsets{};
    __half* keys{};
    __half* values{};
    std::uint8_t* keys4{};
    std::uint8_t* values4{};
    float* history{};
    float* scratch{};
    int* positions{}; // device copy of next[], read by the decode kernels

    ~State() {
        if (positions) cudaFree(positions);
        if (scratch) cudaFree(scratch);
        if (history) cudaFree(history);
        if (values4) cudaFree(values4);
        if (keys4) cudaFree(keys4);
        if (values) cudaFree(values);
        if (keys) cudaFree(keys);
    }
};

Inkling2Attention::~Inkling2Attention() { delete state_; }

bool Inkling2Attention::cuda_available() noexcept {
    int device{};
    cudaDeviceProp props{};
    return cudaGetDevice(&device) == cudaSuccess &&
           cudaGetDeviceProperties(&props, device) == cudaSuccess &&
           (props.major > 7 || (props.major == 7 && props.minor >= 5));
}

bool Inkling2Attention::initialize(int context, int max_chunk, void* stream, std::string& error, bool kv4) {
    if (state_ || context < 1 || context > (1 << 29) || max_chunk < 1 || max_chunk > context || max_chunk > 65535) {
        error = "Inkling 2 attention: invalid context/chunk capacity or already initialized";
        return false;
    }
    if (!cuda_available()) {
        error = "Inkling 2 attention requires an SM75+ device";
        return false;
    }
    std::unique_ptr<State> state(new (std::nothrow) State);
    if (!state) {
        error = "Inkling 2 attention: could not allocate host state";
        return false;
    }
    state->context = context;
    state->max_chunk = max_chunk;
    state->stream = static_cast<cudaStream_t>(stream);
    state->kv4 = kv4;
    std::size_t cache_elements = 0, kv4_bytes = 0;
    for (int visit = 0; visit < kAttentionVisits; ++visit) {
        // The entire incoming chunk's K/V is appended before any attention
        // reads. Include up to chunk-1 extra slots so early query rows don't
        // lose their oldest visible key if the ring wraps on that append.
        const bool compressed = kv4 && is_full(visit);
        const int slots = is_full(visit) ? context : std::min(context, kExtent + max_chunk - 1);
        state->slots[visit] = slots;
        state->compressed[visit] = compressed;
        state->cache_offsets[visit] = cache_elements;
        state->kv4_offsets[visit] = kv4_bytes;
        if (compressed) {
            kv4_bytes += static_cast<std::size_t>(slots) * kKvHeads * kKv4VectorBytes;
        } else {
            cache_elements += static_cast<std::size_t>(slots) * kKv;
        }
    }
    constexpr int scratch_per_token = 4 * kEmb + 5 * kQ + 4 * kKv +
                                      kHeads * (kRel + 1 + kTable) + 2 * kDyn;
    const auto scratch = static_cast<std::size_t>(scratch_per_token) * max_chunk +
                         static_cast<std::size_t>(std::max(max_chunk, kMaxSplits)) * kHeads * kSplitStride;
    constexpr auto history_bytes = sizeof(float) * kHistory * kAttentionVisits;
    if ((cache_elements != 0 &&
         (!ok(cudaMalloc(&state->keys, cache_elements * sizeof(__half)), "allocate keys", error) ||
          !ok(cudaMalloc(&state->values, cache_elements * sizeof(__half)), "allocate values", error))) ||
        (kv4_bytes != 0 &&
         (!ok(cudaMalloc(&state->keys4, kv4_bytes), "allocate compressed keys", error) ||
          !ok(cudaMalloc(&state->values4, kv4_bytes), "allocate compressed values", error))) ||
        !ok(cudaMalloc(&state->history, history_bytes), "allocate history", error) ||
        !ok(cudaMalloc(&state->scratch, scratch * sizeof(float)), "allocate scratch", error) ||
        !ok(cudaMalloc(&state->positions, sizeof(int) * kAttentionVisits), "allocate positions", error) ||
        !ok(cudaMemsetAsync(state->history, 0, history_bytes, state->stream), "clear history", error) ||
        !ok(cudaMemsetAsync(state->positions, 0, sizeof(int) * kAttentionVisits, state->stream),
            "clear positions", error)) return false;
    // KV need not be cleared: positions are contiguous and masked, and reads
    // are enqueued after the writes in the same stream.
    state->usable = true;
    state_ = state.release();
    error.clear();
    return true;
}

bool Inkling2Attention::reset(std::string& error) {
    if (!state_) {
        error = "Inkling 2 attention: initialize before reset";
        return false;
    }
    constexpr auto history_bytes = sizeof(float) * kHistory * kAttentionVisits;
    state_->usable = ok(cudaMemsetAsync(state_->history, 0, history_bytes, state_->stream), "clear history", error) &&
                     ok(cudaMemsetAsync(state_->positions, 0, sizeof(int) * kAttentionVisits, state_->stream),
                        "clear positions", error);
    if (!state_->usable) return false;
    state_->next.fill(0);
    error.clear();
    return true;
}

bool Inkling2Attention::forward(int visit, int position, int tokens, const AttentionWeights& w,
                                AttentionInputs x, float* output, std::string& error, AttentionTrace* trace) {
    if (trace) *trace = {};
    if (!state_ || !state_->usable) {
        error = "Inkling 2 attention state must be initialized (or reset after a failed launch)";
        return false;
    }
    auto& s = *state_;
    if (visit < 0 || visit >= kAttentionVisits || tokens < 1 || tokens > s.max_chunk ||
        position != s.next[visit] || tokens > s.context - position) {
        error = "Inkling 2 attention: invalid visit, position, or chunk length";
        return false;
    }
    const bool full = is_full(visit);
    const bool compressed = s.compressed[visit];
    const bool decode = tokens == 1 && decode_ == AttentionDecodePath::Optimized;
    if (!validate_weights(w, full) || !aligned(x.q, alignof(float)) || !aligned(x.k, alignof(float)) ||
        !aligned(x.v, alignof(float)) || !aligned(output, alignof(float)) ||
        output == x.q || output == x.k || output == x.v) {
        error = "Inkling 2 attention: invalid weights or activation pointers";
        return false;
    }
    float* next = s.scratch;
    const auto take = [&](int width) {
        auto* p = next;
        next += static_cast<std::size_t>(tokens) * width;
        return p;
    };
    auto* nq = take(kEmb);
    const bool share_k_q = x.q == x.k && w.q_norm == w.k_norm;
    const bool share_v_q = x.q == x.v && w.q_norm == w.v_norm;
    const bool share_v_k = x.k == x.v && w.k_norm == w.v_norm;
    auto* nk = share_k_q ? nq : take(kEmb);
    auto* nv = share_v_q ? nq : share_v_k ? nk : take(kEmb);
    auto* q = take(kQ);
    auto* q_rotated = compressed ? take(kQ) : nullptr;
    auto* k0 = take(kKv);
    auto* v0 = take(kKv);
    auto* k = take(kKv);
    auto* v = take(kKv);
    auto* rel = take(kHeads * kRel);
    auto* gate = take(kQ);
    auto* sink = take(kHeads);
    auto* kd = full ? take(kDyn) : nullptr;
    auto* vd = full ? take(kDyn) : nullptr;
    auto* bias = take(kHeads * kTable);
    auto* mix = take(kQ);
    auto* gated = take(kQ);
    auto* post0 = take(kEmb);
    auto* partials = next;
    auto* history = s.history + visit * kHistory;
    auto* keys = compressed ? nullptr : s.keys + s.cache_offsets[visit];
    auto* values = compressed ? nullptr : s.values + s.cache_offsets[visit];
    auto* keys4 = compressed ? s.keys4 + s.kv4_offsets[visit] : nullptr;
    auto* values4 = compressed ? s.values4 + s.kv4_offsets[visit] : nullptr;
    const int slots = s.slots[visit];
    const auto stream = s.stream;

    s.usable = false;
    weighted_norm<<<dim3(tokens, share_k_q && share_v_q ? 1 : 3), kThreads, 0, stream>>>(
        {x.q, w.q_norm, nq}, {x.k, w.k_norm, share_k_q ? nullptr : nk},
        {x.v, w.v_norm, (share_v_q || share_v_k) ? nullptr : nv});
    if (!ok(cudaGetLastError(), "input RMSNorm", error)) return false;
    if (decode) {
        const int rows = kDecodeQ8Rows + kHeads + (full ? 2 * kDyn : 0);
        decode_input_project<<<rows / kDecodeRowsPerBlock, kThreads, 0, stream>>>(
            {w.q, nq, q}, {w.k, nk, k0}, {w.v, nv, v0}, {w.rel, nq, rel}, {w.gate, nq, gate},
            {w.sink, nq, sink, kHeads}, {w.k_dynamic, nk, kd, kDyn}, {w.v_dynamic, nv, vd, kDyn});
        if (!ok(cudaGetLastError(), "decode input projections", error)) return false;
    } else {
        if (!project_q8(w.q, kQ, kEmb, nq, tokens, q, stream, error) ||
            !project_q8(w.k, kKv, kEmb, nk, tokens, k0, stream, error) ||
            !project_q8(w.v, kKv, kEmb, nv, tokens, v0, stream, error) ||
            !project_q8(w.rel, kHeads * kRel, kEmb, nq, tokens, rel, stream, error) ||
            !project_q8(w.gate, kQ, kEmb, nq, tokens, gate, stream, error)) return false;
        bf16_project<<<dim3(full ? 8 : 6, tokens, full ? 3 : 1), kThreads, 0, stream>>>(
            {w.sink, nq, sink, kHeads}, {w.k_dynamic, nk, kd, kDyn}, {w.v_dynamic, nv, vd, kDyn});
        if (!ok(cudaGetLastError(), "BF16 projection", error)) return false;
    }
    if (decode) {
        // Four more launches, none with position-dependent arguments.
        int* device_position = s.positions + visit;
        decode_prepare<<<2 * kKvHeads + kHeads, kThreads, 0, stream>>>(
            k0, v0, history, w.k_conv, w.v_conv, kd, vd, k, v, keys, values,
            q, rel, sink, w.q_clip, w.rel_clip, w.rel_bias, bias, device_position, slots, full);
        if (!ok(cudaGetLastError(), "decode prepare", error)) return false;
        if (compressed) {
            kv4_compress<<<dim3(kKvHeads, 1, 2), kThreads, 0, stream>>>(k, v, keys4, values4, position, slots);
            kv4_rotate_q<<<dim3(kHeads, 1), kThreads, 0, stream>>>(q_rotated, q, 1);
            if (!ok(cudaGetLastError(), "store compressed KV", error)) return false;
        }
        decode_attention_splits<<<dim3(full ? kMaxSplits : kMaxSlidingSplits, 1, kKvHeads), kThreads, 0, stream>>>(
            compressed ? q_rotated : q, bias, keys, values, keys4, values4, partials, device_position, slots, full);
        if (!ok(cudaGetLastError(), "decode split attention", error)) return false;
        decode_attention_merge<<<kHeads, kThreads, 0, stream>>>(partials, gate, mix, gated, device_position, full,
                                                               compressed);
        if (!ok(cudaGetLastError(), "decode merge attention splits", error)) return false;
        decode_output_project<<<kEmb / kDecodeRowsPerBlock, kThreads, 0, stream>>>(
            w.output, gated, history, w.post_conv, output, device_position);
        if (!ok(cudaGetLastError(), "decode output projection/convolution", error)) return false;
    } else {
        // Original sequence; also the reference for one-token forwards.
        prepare_kv<<<dim3(kKvHeads, tokens, 2), kThreads, 0, stream>>>(
            k0, v0, history, w.k_conv, w.v_conv, kd, vd, k, v, keys, values, position, slots);
        if (!ok(cudaGetLastError(), "prepare K/V", error)) return false;
        prepare_q_bias<<<dim3(kHeads, tokens), kThreads, 0, stream>>>(
            q, rel, sink, w.q_clip, w.rel_clip, w.rel_bias, bias, position, full);
        if (!ok(cudaGetLastError(), "prepare Q/relative bias", error)) return false;
        if (compressed) {
            kv4_compress<<<dim3(kKvHeads, tokens, 2), kThreads, 0, stream>>>(k, v, keys4, values4, position, slots);
            kv4_rotate_q<<<dim3(kHeads, tokens), kThreads, 0, stream>>>(q_rotated, q, tokens);
            if (!ok(cudaGetLastError(), "store compressed KV", error)) return false;
        }
        const auto shape = split_shape(position, tokens, full);
        // Multi-token chunks use tensor cores (split-FP16, FP32 accumulate);
        // one-token forwards and short sliding chunks with several splits
        // use the FP32 CUDA-core kernel.
        if (tokens >= kMinMmaTokens && (full || shape.splits == 1)) {
            prefill_mma<<<dim3(full ? shape.splits : 1, ceil_div(tokens, kMmaTokens), kKvHeads), kMmaThreads, 0, stream>>>(
                compressed ? q_rotated : q, bias, keys, values, keys4, values4, partials, position, tokens, slots,
                shape.splits, shape.keys_per_split, full);
        } else {
            attention_splits<<<dim3(shape.splits, tokens, kKvHeads), kThreads, 0, stream>>>(
                compressed ? q_rotated : q, bias, keys, values, keys4, values4, partials, position, slots,
                shape.splits, shape.keys_per_split, full);
        }
        if (!ok(cudaGetLastError(), "split attention", error)) return false;
        attention_merge<<<dim3(kHeads, tokens), kThreads, 0, stream>>>(
            partials, gate, mix, gated, position, shape.splits, shape.keys_per_split, full, compressed);
        if (!ok(cudaGetLastError(), "merge attention splits", error) ||
            !project_q8(w.output, kEmb, kQ, gated, tokens, post0, stream, error)) return false;
        post_convolve<<<dim3(ceil_div(kEmb, kThreads), tokens), kThreads, 0, stream>>>(
            post0, history, w.post_conv, output);
        if (!ok(cudaGetLastError(), "output short convolution", error)) return false;
        save_history<<<ceil_div(kConvChannels, kThreads), kThreads, 0, stream>>>(
            history, k0, v0, post0, tokens, s.positions + visit);
        if (!ok(cudaGetLastError(), "store convolution history", error)) return false;
    }

    s.next[visit] += tokens;
    s.usable = true;
    if (trace) {
        *trace = {};
        trace->q = q;
        trace->k = k;
        trace->v = v;
        trace->rel = rel;
        trace->bias = bias;
        trace->value_mix = mix;
        if (compressed) {
            trace->keys4 = keys4;
            trace->values4 = values4;
        } else {
            trace->keys = reinterpret_cast<const std::uint16_t*>(keys);
            trace->values = reinterpret_cast<const std::uint16_t*>(values);
        }
        trace->cache_slots = slots;
        trace->history = history;
    }
    error.clear();
    return true;
}

}  // namespace strata::inkling2
