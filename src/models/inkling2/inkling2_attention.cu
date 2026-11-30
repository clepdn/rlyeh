#include "strata/models/inkling2/inkling2_attention.hpp"

#include "strata/models/inkling2/inkling2_cartridge.hpp"
#include "strata/models/inkling2/inkling2_kv4.hpp"
#include "strata/models/inkling2/inkling2_sparse.hpp"

#include "strata/kernels/ggml_q8_0.hpp"
#include "strata/kernels/ggml_quant_device.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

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
// Short-conv history slots per channel: a ring indexed by the absolute position
// (docs/models/inkling2-mtp.md, "State rollback"). kAttentionHistorySlots is 16,
// not 4: a speculative verify consumes up to kAttentionDecodeRows positions and
// keeps only a prefix, and its rejected rows write the slots of the positions
// they occupy, so a ring of 8 + 3 or fewer slots would have the taps of the next
// forward's convolution overwritten by the rejections.
constexpr int kHistorySlots = kAttentionHistorySlots;
// A cartridge carries whole rings, so its ring slot count is this one and the FFN
// ring's; a change to either without bumping the cartridge version would mount a
// section into the wrong stride.
static_assert(kCartridgeHistory == kAttentionHistorySlots,
              "a cartridge's conv section must be the attention ring");
constexpr int kHistory = kHistorySlots * kConvChannels;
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
// Sparse paging reuses the dense split/merge bodies, so it comes last.
#include "../../../kernels/cuda/detail/inkling2_attn_sparse.inc.cuh"

static_assert(kMaxSplits == kThreads);
static_assert(kKv4VectorWidth == kDim && kThreads >= kKv4VectorWidth);

constexpr int ceil_div(int value, int divisor) { return 1 + (value - 1) / divisor; }

bool ok(cudaError_t result, const char* operation, std::string& error) {
    if (result == cudaSuccess) return true;
    error = std::string("Inkling 2 attention ") + operation + ": " + cudaGetErrorString(result);
    return false;
}

bool project_q8(const void* w, int rows, int columns, const float* x,
                int tokens, float* y, cudaStream_t stream, std::string& error, bool tensor_cores) {
    if (tokens <= 8 || !tensor_cores) {
        // The matvec takes at most eight rows, so a wide chunk without tensor
        // cores goes through it eight rows at a time. Every row keeps the
        // arithmetic (and bits) of a one-token projection.
        for (int done = 0; done < tokens; done += 8) {
            const int n = std::min(8, tokens - done);
            if (!ggml_q8_0_matvec_device(w, rows, columns, x + static_cast<std::size_t>(done) * columns, n,
                                         y + static_cast<std::size_t>(done) * rows, stream, error)) {
                return false;
            }
        }
        return true;
    }
    // Every output width in the Mini is a multiple of 64.
#if defined(STRATA_HAS_INKLING2_TENSOR_CORES)
    prefill_q8_mma<<<dim3(rows / kQ8MmaTile, ceil_div(tokens, kQ8MmaTile)), 128, 0, stream>>>(
        static_cast<const GgmlBlockQ8_0*>(w), rows, columns, x, tokens, y);
#else
    prefill_q8<<<dim3(rows / 64, ceil_div(tokens, 32)), kThreads, 0, stream>>>(
        static_cast<const GgmlBlockQ8_0*>(w), rows, columns, x, tokens, y);
#endif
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
    int sequences{};
    cudaStream_t stream{};
    bool usable = false;
    // Tensor-core prefill needs SM75; a validation build for older cards runs
    // the FP32 split kernel instead.
    bool tensor_cores = true;
    // [sequence][visit]: the position that sequence appends at next.
    std::vector<std::array<int, kAttentionVisits>> next;
    std::array<int, kAttentionVisits> slots{};
    // Full visits store their ring as four-bit groups when kv4 is enabled; a
    // visit uses exactly one of the two rings.
    std::array<bool, kAttentionVisits> compressed{};
    // Where each visit's KV ring starts inside one sequence's block, and how
    // many elements/bytes one sequence occupies.
    std::array<std::size_t, kAttentionVisits> cache_offsets{};
    std::array<std::size_t, kAttentionVisits> kv4_offsets{};
    std::size_t cache_stride{};     // K/V elements per sequence (all visits)
    std::size_t kv4_stride{};       // four-bit bytes per sequence (all visits)
    std::size_t history_stride{};   // history floats per sequence (all visits)
    __half* keys{};
    __half* values{};
    std::uint8_t* keys4{};
    std::uint8_t* values4{};
    float* history{};
    float* scratch{};
    // [min(sequences, kAttentionDecodeRows)][heads][kMaxSplits][kSplitStride],
    // the split partials of a batched decode step.
    float* batch_partials{};
    int* positions{}; // [sequence][visit] device copy of next[], for the decode kernels
    // Sparse paging of the eight full-attention visits
    // (docs/models/inkling2-sparse.md). The sketch records of one sequence are
    // laid out visit by visit, then page, then KV head, then sub-block; only
    // pages that are complete are sketched, and `sketched` counts them per
    // (sequence, visit) so an append can sketch just what it completed.
    bool sparse{};
    int sparse_top{};
    std::array<std::size_t, kAttentionVisits> sketch_offsets{};
    std::size_t sketch_stride{};   // records per sequence
    SparsePageSketch* sketch{};
    std::vector<std::array<int, kAttentionVisits>> sketched;
    int* page_list{};              // [row][KV head][kSparseMaxTopPages] selected pages
    float* sparse_partials{};      // [row][head][kSparseMaxTopPages][kSplitStride] paged split partials

    ~State() {
        if (sparse_partials) cudaFree(sparse_partials);
        if (page_list) cudaFree(page_list);
        if (sketch) cudaFree(sketch);
        if (positions) cudaFree(positions);
        if (scratch) cudaFree(scratch);
        if (history) cudaFree(history);
        if (values4) cudaFree(values4);
        if (keys4) cudaFree(keys4);
        if (values) cudaFree(values);
        if (keys) cudaFree(keys);
    }

    // Sketch every page of `visit` this append completed. Called after the K/V
    // writes are enqueued, so the sketch kernel reads what they stored; the
    // host counter makes a page cost one pass, never one per token.
    bool sketch_visit(int visit, int sequence, int position, int tokens, std::string& error) {
        if (!sparse || !is_full(visit) || sequence < 0 || sequence >= sequences) return true;
        const int complete = (position + tokens) / kSparsePageTokens;
        auto& done = sketched[static_cast<std::size_t>(sequence)][visit];
        if (complete <= done) return true;
        const bool compressed = this->compressed[visit];
        const auto ring = static_cast<std::size_t>(sequence) * cache_stride + cache_offsets[visit];
        const auto ring4 = static_cast<std::size_t>(sequence) * kv4_stride + kv4_offsets[visit];
        SparsePageSketch* out = sketch + static_cast<std::size_t>(sequence) * sketch_stride + sketch_offsets[visit];
        sparse_sketch_pages<<<dim3(kKvHeads, complete - done), kDim, 0, stream>>>(
            compressed ? nullptr : keys + ring, compressed ? keys4 + ring4 : nullptr, out, done, complete,
            kKvHeads, slots[visit]);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) {
            error = std::string("Inkling 2 attention page sketch: ") + cudaGetErrorString(status);
            return false;
        }
        done = complete;
        return true;
    }

    // Rebuild the sketches of a restored sequence: the rings are back at
    // `position`, so every complete page has to be summarized again. Snapshots
    // carry no sketch bytes, which is what keeps their format unchanged.
    bool rebuild_sketches(int sequence, int position, std::string& error) {
        if (!sparse) return true;
        for (int visit = 0; visit < kAttentionVisits; ++visit) {
            if (!is_full(visit)) continue;
            sketched[static_cast<std::size_t>(sequence)][visit] = 0;
            if (!sketch_visit(visit, sequence, 0, position, error)) return false;
        }
        return true;
    }
};

Inkling2Attention::~Inkling2Attention() { delete state_; }

bool Inkling2Attention::cuda_available() noexcept {
    int device{};
    cudaDeviceProp props{};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&props, device) != cudaSuccess) return false;
#if defined(STRATA_CUDA_ALLOW_PRE_SM75)
    // Validation-only build: the kernels compile for sm_61, so the decode and
    // prefill paths run on Pascal without tensor cores.
    return props.major >= 6;
#else
    return props.major > 7 || (props.major == 7 && props.minor >= 5);
#endif
}

bool Inkling2Attention::initialize(int context, int max_chunk, void* stream, std::string& error, bool kv4,
                                   const AttentionSparseConfig& sparse) {
    return initialize(context, max_chunk, 1, stream, error, kv4, sparse);
}

bool Inkling2Attention::initialize(int context, int max_chunk, int sequences, void* stream, std::string& error,
                                   bool kv4, const AttentionSparseConfig& sparse) {
    if (state_ || context < 1 || context > (1 << 29) || max_chunk < 1 || max_chunk > context ||
        max_chunk > 65535 || sequences < 1 || sequences > kAttentionMaxSequences) {
        error = "Inkling 2 attention: invalid context/chunk/sequence capacity or already initialized";
        return false;
    }
    const int sparse_top = sparse.top_pages > 0 ? sparse.top_pages : kSparseTopPages;
    const int sparse_pages = (context + kSparsePageTokens - 1) / kSparsePageTokens;
    if (sparse.enabled && (sparse_top > kSparseMaxTopPages || sparse_top < kSparseSinkPages + kSparseRecentPages)) {
        error = "Inkling 2 attention: sparse top pages must be between " +
                std::to_string(kSparseSinkPages + kSparseRecentPages) + " and " +
                std::to_string(kSparseMaxTopPages);
        return false;
    }
    if (sparse.enabled && sparse_pages > kSparseMaxPages) {
        error = "Inkling 2 attention: sparse paging keeps its page scores in shared memory, so it supports a "
                "context of at most " + std::to_string(kSparseMaxPages * kSparsePageTokens) + " tokens, not " +
                std::to_string(context);
        return false;
    }
    if (!cuda_available()) {
#if defined(STRATA_CUDA_ALLOW_PRE_SM75)
        error = "Inkling 2 attention requires an SM60+ device";
#else
        error = "Inkling 2 attention requires an SM75+ device";
#endif
        return false;
    }
    std::unique_ptr<State> state(new (std::nothrow) State);
    if (!state) {
        error = "Inkling 2 attention: could not allocate host state";
        return false;
    }
    state->context = context;
    state->max_chunk = max_chunk;
    state->sequences = sequences;
    state->stream = static_cast<cudaStream_t>(stream);
    {
        int device{};
        cudaDeviceProp props{};
        if (!ok(cudaGetDevice(&device), "read device", error) ||
            !ok(cudaGetDeviceProperties(&props, device), "read device properties", error)) return false;
        state->tensor_cores = props.major > 7 || (props.major == 7 && props.minor >= 5);
    }
    // Value-initialized: every sequence starts at position 0 of every visit.
    state->next.resize(static_cast<std::size_t>(sequences));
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
    state->cache_stride = cache_elements;
    state->kv4_stride = kv4_bytes;
    state->history_stride = static_cast<std::size_t>(kHistory) * kAttentionVisits;
    // Sparse paging: one sketch record per (page, KV head, sub-block) of a full
    // visit, contiguously per sequence.
    state->sparse = sparse.enabled;
    state->sparse_top = sparse_top;
    // Sized even when paging is off, because reset() clears it unconditionally.
    state->sketched.assign(static_cast<std::size_t>(sequences), std::array<int, kAttentionVisits>{});
    if (state->sparse) {
        std::size_t records = 0U;
        for (int visit = 0; visit < kAttentionVisits; ++visit) {
            if (!is_full(visit)) continue;
            state->sketch_offsets[visit] = records;
            records += static_cast<std::size_t>(sparse_pages) * kKvHeads;
        }
        state->sketch_stride = records;
    }
    constexpr int scratch_per_token = 4 * kEmb + 5 * kQ + 4 * kKv +
                                      kHeads * (kRel + 1 + kTable) + 2 * kDyn;
    // A batched decode step needs one partials row per sequence; the row count
    // is capped by the decode batch limit, not by the sequence capacity.
    const auto batch_rows = static_cast<std::size_t>(std::min(sequences, kAttentionDecodeRows));
    const auto single_scratch = static_cast<std::size_t>(scratch_per_token) * max_chunk +
                                static_cast<std::size_t>(std::max(max_chunk, kMaxSplits)) * kHeads * kSplitStride;
    const auto scratch = single_scratch + batch_rows * kHeads * kMaxSplits * kSplitStride;
    const auto copies = static_cast<std::size_t>(sequences);
    const auto history_bytes = sizeof(float) * state->history_stride * copies;
    const auto position_bytes = sizeof(int) * kAttentionVisits * copies;
    if ((cache_elements != 0 &&
         (!ok(cudaMalloc(&state->keys, cache_elements * copies * sizeof(__half)), "allocate keys", error) ||
          !ok(cudaMalloc(&state->values, cache_elements * copies * sizeof(__half)), "allocate values", error))) ||
        (kv4_bytes != 0 &&
         (!ok(cudaMalloc(&state->keys4, kv4_bytes * copies), "allocate compressed keys", error) ||
          !ok(cudaMalloc(&state->values4, kv4_bytes * copies), "allocate compressed values", error))) ||
        !ok(cudaMalloc(&state->history, history_bytes), "allocate history", error) ||
        !ok(cudaMalloc(&state->scratch, scratch * sizeof(float)), "allocate scratch", error) ||
        !ok(cudaMalloc(&state->positions, position_bytes), "allocate positions", error) ||
        (state->sparse &&
         (!ok(cudaMalloc(&state->sketch, state->sketch_stride * copies * sizeof(SparsePageSketch)),
              "allocate page sketches", error) ||
          !ok(cudaMalloc(&state->page_list,
                         static_cast<std::size_t>(kAttentionDecodeRows) * kKvHeads * kSparseMaxTopPages *
                             sizeof(int)),
              "allocate page lists", error) ||
          !ok(cudaMalloc(&state->sparse_partials,
                         batch_rows * kHeads * kSparseMaxTopPages * kSplitStride * sizeof(float)),
              "allocate paged split partials", error))) ||
        !ok(cudaMemsetAsync(state->history, 0, history_bytes, state->stream), "clear history", error) ||
        !ok(cudaMemsetAsync(state->positions, 0, position_bytes, state->stream),
            "clear positions", error)) return false;
    state->batch_partials = state->scratch + single_scratch;
    // KV need not be cleared: positions are contiguous and masked, and reads
    // are enqueued after the writes in the same stream.
    state->usable = true;
    state_ = state.release();
    return true;
}

bool Inkling2Attention::reset(std::string& error) {
    if (!state_) {
        error = "Inkling 2 attention: initialize before reset";
        return false;
    }
    auto& s = *state_;
    const auto copies = static_cast<std::size_t>(s.sequences);
    s.usable = ok(cudaMemsetAsync(s.history, 0, sizeof(float) * s.history_stride * copies, s.stream),
                  "clear history", error) &&
               ok(cudaMemsetAsync(s.positions, 0, sizeof(int) * kAttentionVisits * copies, s.stream),
                  "clear positions", error);
    if (!s.usable) return false;
    for (auto& counters : s.next) counters.fill(0);
    for (auto& counters : s.sketched) counters.fill(0);
    return true;
}

bool Inkling2Attention::reset(int sequence, std::string& error) {
    if (!state_ || sequence < 0 || sequence >= state_->sequences) {
        error = "Inkling 2 attention: initialize before reset, or invalid sequence";
        return false;
    }
    auto& s = *state_;
    const auto index = static_cast<std::size_t>(sequence);
    s.usable = ok(cudaMemsetAsync(s.history + index * s.history_stride, 0, sizeof(float) * s.history_stride, s.stream),
                  "clear history", error) &&
               ok(cudaMemsetAsync(s.positions + index * kAttentionVisits, 0, sizeof(int) * kAttentionVisits, s.stream),
                  "clear positions", error);
    if (!s.usable) return false;
    s.next[index].fill(0);
    s.sketched[index].fill(0);
    return true;
}

bool Inkling2Attention::forward(int visit, int position, int tokens, const AttentionWeights& w,
                                AttentionInputs x, float* output, std::string& error, AttentionTrace* trace,
                                int sequence, bool exact_rows) {
    if (trace) *trace = {};
    if (!state_ || !state_->usable) {
        error = "Inkling 2 attention state must be initialized (or reset after a failed launch)";
        return false;
    }
    auto& s = *state_;
    if (sequence < 0 || sequence >= s.sequences || visit < 0 || visit >= kAttentionVisits) {
        error = "Inkling 2 attention: invalid sequence or visit";
        return false;
    }
    auto& counters = s.next[static_cast<std::size_t>(sequence)];
    if (tokens < 1 || tokens > s.max_chunk || position != counters[visit] || tokens > s.context - position) {
        error = "Inkling 2 attention: invalid position or chunk length";
        return false;
    }
    const bool full = is_full(visit);
    const bool compressed = s.compressed[visit];
    const bool decode = tokens == 1 && decode_ == AttentionDecodePath::Optimized;
    // Sparse paging only replaces the attention of a one-token forward on a
    // full visit; prefill, the sliding visits and the Reference path stay exact
    // (docs/models/inkling2-sparse.md).
    const bool page = s.sparse && full && decode;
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
    auto* q_rotated = compressed || page ? take(kQ) : nullptr;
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
    const auto base = static_cast<std::size_t>(sequence);
    auto* history = s.history + base * s.history_stride + static_cast<std::size_t>(visit) * kHistory;
    auto* keys = compressed ? nullptr : s.keys + base * s.cache_stride + s.cache_offsets[visit];
    auto* values = compressed ? nullptr : s.values + base * s.cache_stride + s.cache_offsets[visit];
    auto* keys4 = compressed ? s.keys4 + base * s.kv4_stride + s.kv4_offsets[visit] : nullptr;
    auto* values4 = compressed ? s.values4 + base * s.kv4_stride + s.kv4_offsets[visit] : nullptr;
    int* device_position = s.positions + base * kAttentionVisits + static_cast<std::size_t>(visit);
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
        if (!project_q8(w.q, kQ, kEmb, nq, tokens, q, stream, error, s.tensor_cores) ||
            !project_q8(w.k, kKv, kEmb, nk, tokens, k0, stream, error, s.tensor_cores) ||
            !project_q8(w.v, kKv, kEmb, nv, tokens, v0, stream, error, s.tensor_cores) ||
            !project_q8(w.rel, kHeads * kRel, kEmb, nq, tokens, rel, stream, error, s.tensor_cores) ||
            !project_q8(w.gate, kQ, kEmb, nq, tokens, gate, stream, error, s.tensor_cores)) return false;
        bf16_project<<<dim3(full ? 8 : 6, tokens, full ? 3 : 1), kThreads, 0, stream>>>(
            {w.sink, nq, sink, kHeads}, {w.k_dynamic, nk, kd, kDyn}, {w.v_dynamic, nv, vd, kDyn});
        if (!ok(cudaGetLastError(), "BF16 projection", error)) return false;
    }
    if (decode) {
        // Four more launches, none with position-dependent arguments.
        decode_prepare<<<2 * kKvHeads + kHeads, kThreads, 0, stream>>>(
            k0, v0, history, w.k_conv, w.v_conv, kd, vd, k, v, keys, values,
            q, rel, sink, w.q_clip, w.rel_clip, w.rel_bias, bias, device_position, slots, full);
        if (!ok(cudaGetLastError(), "decode prepare", error)) return false;
        if (compressed) {
            kv4_compress<<<dim3(kKvHeads, 1, 2), kThreads, 0, stream>>>(k, v, keys4, values4, position, slots);
            kv4_rotate_q<<<dim3(kHeads, 1), kThreads, 0, stream>>>(q_rotated, q, 1);
            if (!ok(cudaGetLastError(), "store compressed KV", error)) return false;
        } else if (page) {
            // Page scores are taken in the rotated domain, where the two-bit
            // sub-block sketches live.
            kv4_rotate_q<<<dim3(kHeads, 1), kThreads, 0, stream>>>(q_rotated, q, 1);
            if (!ok(cudaGetLastError(), "rotate query for page scores", error)) return false;
        }
        if (!s.sketch_visit(visit, sequence, position, 1, error)) return false;
        if (page) {
            // One row: the page kernels take the row's sequence and its own
            // device position, exactly like a batched decode row.
            DecodeRows row_map{};
            row_map.ids[0] = sequence;
            auto* pages = s.page_list;
            auto* page_partials = s.sparse_partials;
            // These kernels take sequence 0's ring and sketch bases and apply the
            // per-sequence stride themselves, and they index the position array
            // by sequence (device_position and keys carry both offsets already).
            int* row_positions = s.positions + visit;
            auto* ring_keys = compressed ? nullptr : s.keys + s.cache_offsets[visit];
            auto* ring_values = compressed ? nullptr : s.values + s.cache_offsets[visit];
            auto* ring_keys4 = compressed ? s.keys4 + s.kv4_offsets[visit] : nullptr;
            auto* ring_values4 = compressed ? s.values4 + s.kv4_offsets[visit] : nullptr;
            const auto select_shared = static_cast<std::size_t>(sparse_select_shared_words(position)) * sizeof(int);
            sparse_select_pages<<<dim3(kKvHeads, 1), kSparseSelectThreads, select_shared, stream>>>(
                q_rotated, s.sketch + s.sketch_offsets[visit], row_positions, pages, s.sketch_stride,
                static_cast<std::size_t>(kKvHeads), row_map, kAttentionVisits);
            if (!ok(cudaGetLastError(), "select KV pages", error)) return false;
            decode_attention_splits_pages<<<dim3(kSparseMaxTopPages, 1, kKvHeads), kThreads, 0, stream>>>(
                compressed ? q_rotated : q, bias, ring_keys, ring_values, ring_keys4, ring_values4, page_partials,
                pages, row_positions, row_map, s.cache_stride, s.kv4_stride, slots, kAttentionVisits);
            if (!ok(cudaGetLastError(), "decode page split attention", error)) return false;
            decode_attention_merge_pages<<<dim3(kHeads, 1), kThreads, 0, stream>>>(
                page_partials, gate, mix, gated, row_positions, row_map, compressed, kAttentionVisits);
            if (!ok(cudaGetLastError(), "decode merge page attention", error)) return false;
        } else {
            decode_attention_splits<<<dim3(full ? kMaxSplits : kMaxSlidingSplits, 1, kKvHeads), kThreads, 0, stream>>>(
                compressed ? q_rotated : q, bias, keys, values, keys4, values4, partials, device_position, slots, full);
            if (!ok(cudaGetLastError(), "decode split attention", error)) return false;
            decode_attention_merge<<<kHeads, kThreads, 0, stream>>>(partials, gate, mix, gated, device_position, full,
                                                                   compressed);
            if (!ok(cudaGetLastError(), "decode merge attention splits", error)) return false;
        }
        decode_output_project<<<kEmb / kDecodeRowsPerBlock, kThreads, 0, stream>>>(
            w.output, gated, history, w.post_conv, output, device_position, position);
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
        // A prefill chunk sketches the pages it completed, so a later decode
        // reads a page it never had to summarize on the decode token.
        if (!s.sketch_visit(visit, sequence, position, tokens, error)) return false;
        // A one-token forward partitions the keys of its own position; a verify
        // chunk asks for the same partition so each of its rows keeps that
        // row's bits (empty extra splits contribute exactly nothing).
        const auto shape = exact_rows ? split_shape(position + tokens - 1, 1, full)
                                      : split_shape(position, tokens, full);
        // Multi-token chunks use tensor cores (split-FP16, FP32 accumulate);
        // one-token forwards and short sliding chunks with several splits use the
        // FP32 CUDA-core kernel. Tensor cores are a runtime property of the
        // device and a compile-time property of the build: the kernels exist only
        // where an SM75+ target was configured, and are used only on an SM75+
        // device.
#if defined(STRATA_HAS_INKLING2_TENSOR_CORES)
        if (!exact_rows && tokens >= kMinMmaTokens && s.tensor_cores && (full || shape.splits == 1)) {
            prefill_mma<<<dim3(full ? shape.splits : 1, ceil_div(tokens, kMmaTokens), kKvHeads), kMmaThreads, 0, stream>>>(
                compressed ? q_rotated : q, bias, keys, values, keys4, values4, partials, position, tokens, slots,
                shape.splits, shape.keys_per_split, full);
        } else
#endif
        {
            attention_splits<<<dim3(shape.splits, tokens, kKvHeads), kThreads, 0, stream>>>(
                compressed ? q_rotated : q, bias, keys, values, keys4, values4, partials, position, slots,
                shape.splits, shape.keys_per_split, full);
        }
        if (!ok(cudaGetLastError(), "split attention", error)) return false;
        attention_merge<<<dim3(kHeads, tokens), kThreads, 0, stream>>>(
            partials, gate, mix, gated, position, shape.splits, shape.keys_per_split, full, compressed);
        if (!ok(cudaGetLastError(), "merge attention splits", error) ||
            !project_q8(w.output, kEmb, kQ, gated, tokens, post0, stream, error, s.tensor_cores)) return false;
        post_convolve<<<dim3(ceil_div(kEmb, kThreads), tokens), kThreads, 0, stream>>>(
            post0, history, w.post_conv, output, position);
        if (!ok(cudaGetLastError(), "output short convolution", error)) return false;
        save_history<<<ceil_div(kConvChannels, kThreads), kThreads, 0, stream>>>(
            history, k0, v0, post0, tokens, position, device_position);
        if (!ok(cudaGetLastError(), "store convolution history", error)) return false;
    }

    counters[visit] += tokens;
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
        if (page) {
            trace->pages = s.page_list;
            trace->page_count = std::min(s.sparse_top, position / kSparsePageTokens + 1);
        }
    }
    return true;
}

bool Inkling2Attention::forward_decode(int visit, int rows, const int* sequences, const int* positions,
                                       const AttentionWeights& w, AttentionInputs x, float* output,
                                       std::string& error, AttentionTrace* trace) {
    if (trace) {
        for (int i = 0; i < rows && i < kAttentionDecodeRows; ++i) trace[i] = {};
    }
    if (!state_ || !state_->usable) {
        error = "Inkling 2 attention state must be initialized (or reset after a failed launch)";
        return false;
    }
    auto& s = *state_;
    if (visit < 0 || visit >= kAttentionVisits || rows < 1 || rows > kAttentionDecodeRows ||
        rows > s.max_chunk) {
        error = "Inkling 2 attention: invalid visit or decode row count";
        return false;
    }
    for (int i = 0; i < rows; ++i) {
        const int sequence = sequences[i];
        if (sequence < 0 || sequence >= s.sequences || positions[i] < 0 || positions[i] + 1 > s.context ||
            positions[i] != s.next[static_cast<std::size_t>(sequence)][visit]) {
            error = "Inkling 2 attention: invalid decode row";
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (sequences[j] == sequence) {
                error = "Inkling 2 attention: decode rows must name distinct sequences";
                return false;
            }
        }
    }
    // The row map travels as a kernel parameter, so no host array is
    // dereferenced on the device.
    DecodeRows row_map{};
    for (int i = 0; i < rows; ++i) row_map.ids[i] = sequences[i];
    const bool full = is_full(visit);
    const bool compressed = s.compressed[visit];
    const bool page = s.sparse && full;
    if (!validate_weights(w, full) || !aligned(x.q, alignof(float)) || !aligned(x.k, alignof(float)) ||
        !aligned(x.v, alignof(float)) || !aligned(output, alignof(float)) ||
        output == x.q || output == x.k || output == x.v) {
        error = "Inkling 2 attention: invalid weights or activation pointers";
        return false;
    }
    if (decode_ == AttentionDecodePath::Reference) {
        // The reference launch sequence has no row form; one call per row keeps
        // its bits for the equivalence test. Every row reuses the same
        // workspace, so only the last row's activation views would survive;
        // the per-sequence ring and history views are dropped in as usual.
        for (int i = 0; i < rows; ++i) {
            const auto offset = static_cast<std::size_t>(i) * kEmb;
            if (!forward(visit, positions[i], 1, w, {x.q + offset, x.k + offset, x.v + offset}, output + offset,
                         error, trace ? &trace[i] : nullptr, sequences[i])) return false;
            if (trace) {
                trace[i].q = nullptr;
                trace[i].k = nullptr;
                trace[i].v = nullptr;
                trace[i].rel = nullptr;
                trace[i].bias = nullptr;
                trace[i].value_mix = nullptr;
            }
        }
        return true;
    }
    float* next = s.scratch;
    const auto take = [&](int width) {
        auto* p = next;
        next += static_cast<std::size_t>(rows) * width;
        return p;
    };
    auto* nq = take(kEmb);
    const bool share_k_q = x.q == x.k && w.q_norm == w.k_norm;
    const bool share_v_q = x.q == x.v && w.q_norm == w.v_norm;
    const bool share_v_k = x.k == x.v && w.k_norm == w.v_norm;
    auto* nk = share_k_q ? nq : take(kEmb);
    auto* nv = share_v_q ? nq : share_v_k ? nk : take(kEmb);
    auto* q = take(kQ);
    auto* q_rotated = compressed || page ? take(kQ) : nullptr;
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
    auto* partials = s.batch_partials;
    auto* history = s.history + static_cast<std::size_t>(visit) * kHistory;
    auto* keys = compressed ? nullptr : s.keys + s.cache_offsets[visit];
    auto* values = compressed ? nullptr : s.values + s.cache_offsets[visit];
    auto* keys4 = compressed ? s.keys4 + s.kv4_offsets[visit] : nullptr;
    auto* values4 = compressed ? s.values4 + s.kv4_offsets[visit] : nullptr;
    int* device_positions = s.positions + visit;
    const int slots = s.slots[visit];
    const auto stream = s.stream;

    s.usable = false;
    weighted_norm<<<dim3(rows, share_k_q && share_v_q ? 1 : 3), kThreads, 0, stream>>>(
        {x.q, w.q_norm, nq}, {x.k, w.k_norm, share_k_q ? nullptr : nk},
        {x.v, w.v_norm, (share_v_q || share_v_k) ? nullptr : nv});
    if (!ok(cudaGetLastError(), "input RMSNorm", error)) return false;
    if (!project_q8(w.q, kQ, kEmb, nq, rows, q, stream, error, s.tensor_cores) ||
        !project_q8(w.k, kKv, kEmb, nk, rows, k0, stream, error, s.tensor_cores) ||
        !project_q8(w.v, kKv, kEmb, nv, rows, v0, stream, error, s.tensor_cores) ||
        !project_q8(w.rel, kHeads * kRel, kEmb, nq, rows, rel, stream, error, s.tensor_cores) ||
        !project_q8(w.gate, kQ, kEmb, nq, rows, gate, stream, error, s.tensor_cores)) return false;
    bf16_project<<<dim3(full ? 8 : 6, rows, full ? 3 : 1), kThreads, 0, stream>>>(
        {w.sink, nq, sink, kHeads}, {w.k_dynamic, nk, kd, kDyn}, {w.v_dynamic, nv, vd, kDyn});
    if (!ok(cudaGetLastError(), "BF16 projection", error)) return false;
    decode_prepare_rows<<<dim3(2 * kKvHeads + kHeads, rows), kThreads, 0, stream>>>(
        k0, v0, history, w.k_conv, w.v_conv, kd, vd, k, v, keys, values, q, rel, sink, w.q_clip, w.rel_clip,
        w.rel_bias, bias, device_positions, row_map, s.cache_stride, s.history_stride, slots, full);
    if (!ok(cudaGetLastError(), "decode prepare", error)) return false;
    if (compressed) {
        kv4_compress_rows<<<dim3(kKvHeads, rows, 2), kThreads, 0, stream>>>(
            k, v, keys4, values4, device_positions, row_map, s.kv4_stride, slots);
        kv4_rotate_q<<<dim3(kHeads, rows), kThreads, 0, stream>>>(q_rotated, q, rows);
        if (!ok(cudaGetLastError(), "store compressed KV", error)) return false;
    } else if (page) {
        kv4_rotate_q<<<dim3(kHeads, rows), kThreads, 0, stream>>>(q_rotated, q, rows);
        if (!ok(cudaGetLastError(), "rotate query for page scores", error)) return false;
    }
    // Every row sketches the page its own token completed (none on most rows).
    for (int i = 0; i < rows && s.sparse && full; ++i) {
        if (!s.sketch_visit(visit, sequences[i], positions[i], 1, error)) return false;
    }
    if (page) {
        int widest = 0;
        for (int i = 0; i < rows; ++i) widest = std::max(widest, positions[i]);
        const auto select_shared = static_cast<std::size_t>(sparse_select_shared_words(widest)) * sizeof(int);
        sparse_select_pages<<<dim3(kKvHeads, rows), kSparseSelectThreads, select_shared, stream>>>(
            q_rotated, s.sketch + s.sketch_offsets[visit], device_positions, s.page_list, s.sketch_stride,
            static_cast<std::size_t>(kKvHeads), row_map, kAttentionVisits);
        if (!ok(cudaGetLastError(), "select KV pages", error)) return false;
        decode_attention_splits_pages<<<dim3(kSparseMaxTopPages, rows, kKvHeads), kThreads, 0, stream>>>(
            compressed ? q_rotated : q, bias, keys, values, keys4, values4, s.sparse_partials, s.page_list,
            device_positions, row_map, s.cache_stride, s.kv4_stride, slots, kAttentionVisits);
        if (!ok(cudaGetLastError(), "decode page split attention", error)) return false;
        decode_attention_merge_pages<<<dim3(kHeads, rows), kThreads, 0, stream>>>(
            s.sparse_partials, gate, mix, gated, device_positions, row_map, compressed, kAttentionVisits);
        if (!ok(cudaGetLastError(), "decode merge page attention", error)) return false;
    } else {
        decode_attention_splits_rows<<<dim3(full ? kMaxSplits : kMaxSlidingSplits, rows, kKvHeads), kThreads, 0,
                                     stream>>>(compressed ? q_rotated : q, bias, keys, values, keys4, values4,
                                               partials, device_positions, row_map, s.cache_stride, s.kv4_stride,
                                               slots, full);
        if (!ok(cudaGetLastError(), "decode split attention", error)) return false;
        decode_attention_merge_rows<<<dim3(kHeads, rows), kThreads, 0, stream>>>(
            partials, gate, mix, gated, device_positions, row_map, full, compressed);
        if (!ok(cudaGetLastError(), "decode merge attention splits", error)) return false;
    }
    if (!project_q8(w.output, kEmb, kQ, gated, rows, post0, stream, error, s.tensor_cores)) return false;
    DecodeRows row_positions{};
    for (int i = 0; i < rows; ++i) row_positions.ids[i] = positions[i];
    decode_post_rows<<<dim3(ceil_div(kEmb, kThreads), rows), kThreads, 0, stream>>>(
        post0, history, w.post_conv, output, device_positions, row_map, row_positions, s.history_stride);
    if (!ok(cudaGetLastError(), "decode output short convolution", error)) return false;

    // The kernels advanced the device counters; mirror them on the host.
    for (int i = 0; i < rows; ++i) ++s.next[static_cast<std::size_t>(sequences[i])][visit];
    s.usable = true;
    if (trace) {
        for (int i = 0; i < rows; ++i) {
            const auto row = static_cast<std::size_t>(i);
            const auto sequence = static_cast<std::size_t>(sequences[i]);
            const auto ring = sequence * s.cache_stride;
            trace[i] = {};
            trace[i].q = q + row * kQ;
            trace[i].k = k + row * kKv;
            trace[i].v = v + row * kKv;
            trace[i].rel = rel + row * kHeads * kRel;
            trace[i].bias = bias + row * kHeads * kTable;
            trace[i].value_mix = mix + row * kQ;
            if (compressed) {
                trace[i].keys4 = keys4 + sequence * s.kv4_stride;
                trace[i].values4 = values4 + sequence * s.kv4_stride;
            } else {
                trace[i].keys = reinterpret_cast<const std::uint16_t*>(keys + ring);
                trace[i].values = reinterpret_cast<const std::uint16_t*>(values + ring);
            }
            trace[i].cache_slots = slots;
            trace[i].history = history + sequence * s.history_stride;
            if (page) {
                trace[i].pages = s.page_list + i * (kKvHeads * kSparseMaxTopPages);
                trace[i].page_count = std::min(s.sparse_top, positions[i] / kSparsePageTokens + 1);
            }
        }
    }
    return true;
}

// Prompt-boundary snapshots of one sequence. The layout is, visit by visit,
// that visit's K/V rows, followed by the trailer of
// [history][device positions][host counters] for that sequence:
//
//   full visit        (visit + 1) % 6 == 0: `position` rows, slot 0 upward,
//                     because a context-sized ring never wraps
//   sliding visit     all `slots` rows of the ring, since every slot of a
//                     1024-token window can still be read
//
// Copying only the consumed rows of the full visits is what keeps a 50k-token
// prompt's snapshot at ~2 GiB instead of the 4 GiB a 128k-token context's rings
// would cost. Rows past `position` are never read (the kernels mask by position)
// and are not restored, so a stale row from an earlier generation cannot survive.
namespace {

// Rows of `visit` worth copying at `position`.
int live_rows(int position, int slots, bool full) noexcept {
    return full ? std::min(position, slots) : slots;
}

}  // namespace

bool Inkling2Attention::rewind(int sequence, int position, std::string& error) {
    if (!state_ || !state_->usable) {
        error = "Inkling 2 attention state must be initialized (or reset after a failed launch)";
        return false;
    }
    auto& s = *state_;
    if (sequence < 0 || sequence >= s.sequences || position < 0 || position > s.context) {
        error = "Inkling 2 attention: invalid rewind";
        return false;
    }
    auto& counters = s.next[static_cast<std::size_t>(sequence)];
    if (position > counters[0]) {
        error = "Inkling 2 attention: rewind must move a sequence back, not forward";
        return false;
    }
    for (int v = 0; v < kAttentionVisits; ++v) counters[v] = position;
    std::array<int, kAttentionVisits> copies{};
    copies.fill(position);
    if (!ok(cudaMemcpyAsync(s.positions + static_cast<std::size_t>(sequence) * kAttentionVisits, copies.data(),
                            sizeof(copies), cudaMemcpyHostToDevice, s.stream),
            "rewind position counters", error)) {
        s.usable = false;
        return false;
    }
    return true;
}

std::size_t Inkling2Attention::state_bytes(int sequence, int position) const noexcept {
    if (!state_ || position < 0 || sequence < 0 || sequence >= state_->sequences) return 0U;
    std::size_t rows = 0U, compressed_rows = 0U;
    for (int visit = 0; visit < kAttentionVisits; ++visit) {
        const auto live = static_cast<std::size_t>(live_rows(position, state_->slots[visit], is_full(visit)));
        (state_->compressed[visit] ? compressed_rows : rows) += live;
    }
    return 2U * rows * kKv * sizeof(__half) +
           2U * compressed_rows * kKvHeads * kKv4VectorBytes +
           sizeof(float) * state_->history_stride +
           sizeof(int) * kAttentionVisits + sizeof(int) * kAttentionVisits;
}

bool Inkling2Attention::save_state(std::span<std::byte> out, int sequence, int position,
                                   std::string& error) const {
    if (!state_ || !state_->usable) {
        error = "Inkling 2 attention: initialize before saving state";
        return false;
    }
    if (position < 0 || position > state_->context || sequence < 0 ||
        sequence >= state_->sequences || out.size() != state_bytes(sequence, position)) {
        error = "Inkling 2 attention: state buffer has the wrong size for this sequence and position";
        return false;
    }
    const auto& s = *state_;
    const auto index = static_cast<std::size_t>(sequence);
    const auto kv_base = index * s.cache_stride;
    std::size_t offset = 0U;
    const auto kv4_base = index * s.kv4_stride;
    for (int visit = 0; visit < kAttentionVisits; ++visit) {
        const int rows = live_rows(position, s.slots[visit], is_full(visit));
        if (s.compressed[visit]) {
            const auto bytes = static_cast<std::size_t>(rows) * kKvHeads * kKv4VectorBytes;
            const auto keys = out.subspan(offset, bytes);
            offset += bytes;
            const auto values = out.subspan(offset, bytes);
            offset += bytes;
            if (!ok(cudaMemcpyAsync(keys.data(), s.keys4 + kv4_base + s.kv4_offsets[visit], bytes,
                                    cudaMemcpyDeviceToHost, s.stream), "copy compressed keys to host", error) ||
                !ok(cudaMemcpyAsync(values.data(), s.values4 + kv4_base + s.kv4_offsets[visit], bytes,
                                    cudaMemcpyDeviceToHost, s.stream), "copy compressed values to host", error)) {
                return false;
            }
            continue;
        }
        const auto bytes = static_cast<std::size_t>(rows) * kKv * sizeof(__half);
        const auto keys = out.subspan(offset, bytes);
        offset += bytes;
        const auto values = out.subspan(offset, bytes);
        offset += bytes;
        if (!ok(cudaMemcpyAsync(keys.data(), s.keys + kv_base + s.cache_offsets[visit], bytes,
                                cudaMemcpyDeviceToHost, s.stream), "copy keys to host", error) ||
            !ok(cudaMemcpyAsync(values.data(), s.values + kv_base + s.cache_offsets[visit], bytes,
                                cudaMemcpyDeviceToHost, s.stream), "copy values to host", error)) {
            return false;
        }
    }
    const auto history = out.subspan(offset, sizeof(float) * s.history_stride);
    offset += history.size();
    const auto positions = out.subspan(offset, sizeof(int) * kAttentionVisits);
    offset += positions.size();
    if (!ok(cudaMemcpyAsync(history.data(), s.history + index * s.history_stride, history.size(),
                            cudaMemcpyDeviceToHost, s.stream), "copy history to host", error) ||
        !ok(cudaMemcpyAsync(positions.data(), s.positions + index * kAttentionVisits, positions.size(),
                            cudaMemcpyDeviceToHost, s.stream), "copy positions to host", error) ||
        !ok(cudaStreamSynchronize(s.stream), "wait for the state copy", error)) {
        return false;
    }
    std::memcpy(out.data() + offset, s.next[index].data(), sizeof(int) * kAttentionVisits);
    return true;
}

bool Inkling2Attention::restore_state(std::span<const std::byte> in, int sequence, int position,
                                      std::string& error) {
    if (!state_) {
        error = "Inkling 2 attention: initialize before restoring state";
        return false;
    }
    if (position < 0 || position > state_->context || sequence < 0 ||
        sequence >= state_->sequences || in.size() != state_bytes(sequence, position)) {
        error = "Inkling 2 attention: state buffer has the wrong size for this sequence and position";
        return false;
    }
    auto& s = *state_;
    const auto index = static_cast<std::size_t>(sequence);
    const auto kv_base = index * s.cache_stride;
    const auto kv4_base = index * s.kv4_stride;
    s.usable = false;
    std::size_t offset = 0U;
    for (int visit = 0; visit < kAttentionVisits; ++visit) {
        const int rows = live_rows(position, s.slots[visit], is_full(visit));
        if (s.compressed[visit]) {
            const auto bytes = static_cast<std::size_t>(rows) * kKvHeads * kKv4VectorBytes;
            const auto keys = in.subspan(offset, bytes);
            offset += bytes;
            const auto values = in.subspan(offset, bytes);
            offset += bytes;
            if (!ok(cudaMemcpyAsync(s.keys4 + kv4_base + s.kv4_offsets[visit], keys.data(), bytes,
                                    cudaMemcpyHostToDevice, s.stream), "copy compressed keys back", error) ||
                !ok(cudaMemcpyAsync(s.values4 + kv4_base + s.kv4_offsets[visit], values.data(), bytes,
                                    cudaMemcpyHostToDevice, s.stream), "copy compressed values back", error)) {
                return false;
            }
            continue;
        }
        const auto bytes = static_cast<std::size_t>(rows) * kKv * sizeof(__half);
        const auto keys = in.subspan(offset, bytes);
        offset += bytes;
        const auto values = in.subspan(offset, bytes);
        offset += bytes;
        if (!ok(cudaMemcpyAsync(s.keys + kv_base + s.cache_offsets[visit], keys.data(), bytes,
                                cudaMemcpyHostToDevice, s.stream), "copy keys back", error) ||
            !ok(cudaMemcpyAsync(s.values + kv_base + s.cache_offsets[visit], values.data(), bytes,
                                cudaMemcpyHostToDevice, s.stream), "copy values back", error)) {
            return false;
        }
    }
    const auto history = in.subspan(offset, sizeof(float) * s.history_stride);
    offset += history.size();
    const auto positions = in.subspan(offset, sizeof(int) * kAttentionVisits);
    offset += positions.size();
    if (!ok(cudaMemcpyAsync(s.history + index * s.history_stride, history.data(), history.size(),
                            cudaMemcpyHostToDevice, s.stream), "copy history back", error) ||
        !ok(cudaMemcpyAsync(s.positions + index * kAttentionVisits, positions.data(), positions.size(),
                            cudaMemcpyHostToDevice, s.stream), "copy positions back", error)) {
        return false;
    }
    std::memcpy(s.next[index].data(), in.data() + offset, sizeof(int) * kAttentionVisits);
    // The sketches are derived state: a snapshot carries no sketch bytes, so
    // every complete page is summarized again from the restored ring.
    if (!s.rebuild_sketches(sequence, position, error)) return false;
    s.usable = true;
    return true;
}


// --- KV cartridges ---------------------------------------------------------
//
// Layout, sizes and the reasoning live in inkling2_cartridge.hpp; this is the
// device side. Full visits are copied row-block for row-block (the ring is
// context-sized, so a span at `at` never wraps). A sliding visit's window is
// copied by age -- the last min(tokens, 1024) rows, oldest first -- and mapped
// to slots at the mount position, which keeps a cartridge independent of the
// chunk this machine admitted.

bool Inkling2Attention::kv4() const noexcept {
    if (!state_) return false;
    for (int visit = 0; visit < kAttentionVisits; ++visit) {
        if (state_->compressed[visit]) return true;
    }
    return false;
}

std::size_t Inkling2Attention::cartridge_bytes(int tokens, bool rings) const noexcept {
    if (!state_ || tokens <= 0) return 0U;
    return static_cast<std::size_t>(
        cartridge_state_bytes(static_cast<std::uint32_t>(tokens), CartridgeGeometry{kv4(), rings}));
}

bool Inkling2Attention::save_cartridge(std::span<std::byte> out, int sequence, int prefix, int tokens,
                                       bool rings, std::string& error) const {
    if (!state_ || !state_->usable) {
        error = "Inkling 2 attention: initialize before saving a cartridge";
        return false;
    }
    const auto& s = *state_;
    if (sequence < 0 || sequence >= s.sequences || prefix < 0 || tokens <= 0 ||
        prefix + tokens > s.context || out.size() != cartridge_bytes(tokens, rings)) {
        error = "Inkling 2 attention: a cartridge needs a valid span and a matching buffer";
        return false;
    }
    for (int visit = 0; visit < kAttentionVisits; ++visit) {
        if (s.next[static_cast<std::size_t>(sequence)][visit] != prefix + tokens) {
            error = "Inkling 2 attention: a cartridge is saved at a chunk boundary only";
            return false;
        }
    }
    const auto layout = cartridge_state_layout(static_cast<std::uint32_t>(tokens),
                                               CartridgeGeometry{kv4(), rings});
    const auto index = static_cast<std::size_t>(sequence);
    const auto kv_base = index * s.cache_stride;
    const auto kv4_base = index * s.kv4_stride;
    const auto rows = static_cast<std::size_t>(tokens);
    std::uint64_t cursor = layout.full_off;
    for (int visit = 0; visit < kAttentionVisits; ++visit) {
        if (!is_full(visit)) continue;
        if (s.compressed[visit]) {
            const auto bytes = rows * kCartridgeKv4RowBytes;
            const auto* keys = s.keys4 + kv4_base + s.kv4_offsets[visit] +
                               static_cast<std::size_t>(prefix) * kCartridgeKv4RowBytes;
            const auto* values = s.values4 + kv4_base + s.kv4_offsets[visit] +
                                 static_cast<std::size_t>(prefix) * kCartridgeKv4RowBytes;
            if (!ok(cudaMemcpyAsync(out.data() + cursor, keys, bytes, cudaMemcpyDeviceToHost, s.stream),
                    "copy compressed cartridge keys", error)) return false;
            cursor += bytes;
            if (!ok(cudaMemcpyAsync(out.data() + cursor, values, bytes, cudaMemcpyDeviceToHost, s.stream),
                    "copy compressed cartridge values", error)) return false;
            cursor += bytes;
            continue;
        }
        const auto bytes = rows * kCartridgeRowBytes;
        const auto* keys = s.keys + kv_base + s.cache_offsets[visit] + static_cast<std::size_t>(prefix) * kKv;
        const auto* values = s.values + kv_base + s.cache_offsets[visit] + static_cast<std::size_t>(prefix) * kKv;
        if (!ok(cudaMemcpyAsync(out.data() + cursor, keys, bytes, cudaMemcpyDeviceToHost, s.stream),
                "copy cartridge keys", error)) return false;
        cursor += bytes;
        if (!ok(cudaMemcpyAsync(out.data() + cursor, values, bytes, cudaMemcpyDeviceToHost, s.stream),
                "copy cartridge values", error)) return false;
        cursor += bytes;
    }
    const auto window = static_cast<std::size_t>(layout.window_rows);
    cursor = layout.window_off;
    if (window > 0) {
        for (int visit = 0; visit < kAttentionVisits; ++visit) {
            if (is_full(visit)) continue;
            const auto slots = static_cast<std::size_t>(s.slots[visit]);
            const auto first = static_cast<std::size_t>(prefix + tokens - static_cast<int>(window)) % slots;
            const auto run = std::min(window, slots - first);
            for (int kv = 0; kv < 2; ++kv) {
                const auto* ring = (kv == 0 ? s.keys : s.values) + kv_base + s.cache_offsets[visit];
                if (!ok(cudaMemcpyAsync(out.data() + cursor, ring + first * kKv,
                                        run * kCartridgeRowBytes, cudaMemcpyDeviceToHost, s.stream),
                        "copy cartridge window", error)) return false;
                cursor += run * kCartridgeRowBytes;
                if (window > run) {
                    if (!ok(cudaMemcpyAsync(out.data() + cursor, ring, (window - run) * kCartridgeRowBytes,
                                            cudaMemcpyDeviceToHost, s.stream),
                            "copy cartridge window wrap", error)) return false;
                    cursor += (window - run) * kCartridgeRowBytes;
                }
            }
        }
    }
    if (rings) {
        if (!ok(cudaMemcpyAsync(out.data() + layout.conv_off, s.history + index * s.history_stride,
                                static_cast<std::size_t>(layout.conv_len), cudaMemcpyDeviceToHost, s.stream),
                "copy cartridge conv history", error)) return false;
    }
    if (!ok(cudaStreamSynchronize(s.stream), "wait for the cartridge copy", error)) return false;
    error.clear();
    return true;
}

bool Inkling2Attention::mount_cartridge(std::span<const std::byte> in, int sequence, int tokens, int at,
                                        bool rings, std::string& error) {
    if (!state_) {
        error = "Inkling 2 attention: initialize before mounting a cartridge";
        return false;
    }
    auto& s = *state_;
    if (sequence < 0 || sequence >= s.sequences || tokens <= 0 || at < 0 || at + tokens > s.context ||
        in.size() != cartridge_bytes(tokens, rings)) {
        error = "Inkling 2 attention: a mounted cartridge needs a valid span and a matching buffer";
        return false;
    }
    const auto layout = cartridge_state_layout(static_cast<std::uint32_t>(tokens),
                                               CartridgeGeometry{kv4(), rings});
    const auto index = static_cast<std::size_t>(sequence);
    const auto kv_base = index * s.cache_stride;
    const auto kv4_base = index * s.kv4_stride;
    const auto rows = static_cast<std::size_t>(tokens);
    const auto at_rows = static_cast<std::size_t>(at);
    std::uint64_t cursor = layout.full_off;
    for (int visit = 0; visit < kAttentionVisits; ++visit) {
        if (!is_full(visit)) continue;
        if (s.compressed[visit]) {
            const auto bytes = rows * kCartridgeKv4RowBytes;
            auto* keys = s.keys4 + kv4_base + s.kv4_offsets[visit] + at_rows * kCartridgeKv4RowBytes;
            auto* values = s.values4 + kv4_base + s.kv4_offsets[visit] + at_rows * kCartridgeKv4RowBytes;
            if (!ok(cudaMemcpyAsync(keys, in.data() + cursor, bytes, cudaMemcpyHostToDevice, s.stream),
                    "mount compressed cartridge keys", error)) return false;
            cursor += bytes;
            if (!ok(cudaMemcpyAsync(values, in.data() + cursor, bytes, cudaMemcpyHostToDevice, s.stream),
                    "mount compressed cartridge values", error)) return false;
            cursor += bytes;
            continue;
        }
        const auto bytes = rows * kCartridgeRowBytes;
        auto* keys = s.keys + kv_base + s.cache_offsets[visit] + at_rows * kKv;
        auto* values = s.values + kv_base + s.cache_offsets[visit] + at_rows * kKv;
        if (!ok(cudaMemcpyAsync(keys, in.data() + cursor, bytes, cudaMemcpyHostToDevice, s.stream),
                "mount cartridge keys", error)) return false;
        cursor += bytes;
        if (!ok(cudaMemcpyAsync(values, in.data() + cursor, bytes, cudaMemcpyHostToDevice, s.stream),
                "mount cartridge values", error)) return false;
        cursor += bytes;
    }
    const auto window = static_cast<std::size_t>(layout.window_rows);
    cursor = layout.window_off;
    if (window > 0) {
        for (int visit = 0; visit < kAttentionVisits; ++visit) {
            if (is_full(visit)) continue;
            const auto slots = static_cast<std::size_t>(s.slots[visit]);
            const auto first = static_cast<std::size_t>(at + tokens - static_cast<int>(window)) % slots;
            const auto run = std::min(window, slots - first);
            for (int kv = 0; kv < 2; ++kv) {
                auto* ring = (kv == 0 ? s.keys : s.values) + kv_base + s.cache_offsets[visit];
                if (!ok(cudaMemcpyAsync(ring + first * kKv, in.data() + cursor,
                                        run * kCartridgeRowBytes, cudaMemcpyHostToDevice, s.stream),
                        "mount cartridge window", error)) return false;
                cursor += run * kCartridgeRowBytes;
                if (window > run) {
                    if (!ok(cudaMemcpyAsync(ring, in.data() + cursor, (window - run) * kCartridgeRowBytes,
                                            cudaMemcpyHostToDevice, s.stream),
                            "mount cartridge window wrap", error)) return false;
                    cursor += (window - run) * kCartridgeRowBytes;
                }
            }
        }
    }
    if (rings) {
        if (!ok(cudaMemcpyAsync(s.history + index * s.history_stride, in.data() + layout.conv_off,
                                static_cast<std::size_t>(layout.conv_len), cudaMemcpyHostToDevice, s.stream),
                "mount cartridge conv history", error)) return false;
    }
    std::array<int, kAttentionVisits> positions{};
    positions.fill(at + tokens);
    if (!ok(cudaMemcpyAsync(s.positions + index * kAttentionVisits, positions.data(), sizeof(positions),
                            cudaMemcpyHostToDevice, s.stream), "mount cartridge positions", error)) return false;
    if (!ok(cudaStreamSynchronize(s.stream), "wait for the cartridge mount", error)) return false;
    s.next[index].fill(at + tokens);
    error.clear();
    return true;
}

}  // namespace strata::inkling2
