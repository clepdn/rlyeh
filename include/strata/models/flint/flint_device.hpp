#pragma once

// Device seam for the Flint runtime (49-layer BF16 MoE, RTX 2080 SUPER/SM75).
//
// Every model-arithmetic operation of the forward pass is declared here and
// executes on the GPU. The host side of the runtime only moves bytes
// (checkpoint reads through the shard reader, host<->device copies of expert
// projections and logits) and makes scheduling decisions from device-produced
// routing. There is no host arithmetic fallback: a build without CUDA links the
// stub, whose every entry point reports that CUDA is unavailable.
//
// The header is CUDA-free on purpose so the runtime translation unit builds
// with the host compiler. Streams are opaque handles.
//
// Layout contract (the runtime allocates every buffer, this file never does):
//   * Linear weights are BF16 [rows, columns] row-major (PyTorch Linear
//     `weight` layout: row = output feature) or GGML block_nvfp4 rows; both are
//     decoded in registers; no FP32 weight copy exists anywhere.
//   * Activations and accumulators are FP32 vectors, one token at a time.
//   * Norm weights and the KV cache are BF16; the KV cache is KV-head-major
//     with head_dim innermost (see attention()).
//   * head_dim must be a multiple of 2 (RoPE pairs) and at most 256; the
//     runtime's model uses 128.

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::flint::dev {

using Stream = void*;

// True only when this translation unit is the CUDA implementation. The stub
// returns false and no arithmetic is available.
[[nodiscard]] bool available() noexcept;
[[nodiscard]] int device_count() noexcept;  // visible CUDA devices (0 without CUDA)

// Selects the device and verifies it is SM75 or newer (the architecture these
// kernels are compiled for). Returns false and fills `error` otherwise.
[[nodiscard]] bool initialize(int device, std::string& error);
[[nodiscard]] std::string last_error();
// Reports and clears one pending error, in this order: a call rejected for
// structurally invalid arguments (last_error() also shows that message), then a
// pending CUDA/launch error. Returns true when nothing is pending. A rejected
// call never launches a kernel and writes no output.
[[nodiscard]] bool check(std::string& error);

void* device_alloc(std::size_t bytes);  // nullptr on failure
void device_free(void* pointer) noexcept;
void* host_alloc_pinned(std::size_t bytes);  // nullptr on failure
void host_free_pinned(void* pointer) noexcept;
// Device-visible address of a byte inside a host_alloc_pinned() block, for
// zero-copy kernel reads over PCIe (weights, per-token scalars written by the
// host before a launch). Under unified addressing it is the host address
// itself. nullptr when CUDA cannot map the pointer; pass only pointers from
// host_alloc_pinned() (a driver with pageable-memory access may also map other
// host memory, which is not a supported use). A kernel may read such memory
// while the host does not write it.
void* host_device_pointer(void* host);
void device_memory(std::size_t& free_bytes, std::size_t& total_bytes) noexcept;

Stream stream_create();  // non-blocking stream; nullptr on failure
void stream_destroy(Stream stream) noexcept;
bool stream_synchronize(Stream stream);

bool copy_h2d(void* device, const void* host, std::size_t bytes, Stream stream);
bool copy_d2h(void* host, const void* device, std::size_t bytes, Stream stream);
bool copy_d2d(void* destination, const void* source, std::size_t bytes, Stream stream);
bool memset_async(void* device, int value, std::size_t bytes, Stream stream);

// ------------------------------------------------------------------ events --
// Ordering between streams (a copy stream feeding the compute stream) and
// GPU-side timing. `timing` events support event_elapsed_ms(); plain events
// are cheaper to record and wait on. Every call returns false (and sets
// last_error()) on a CUDA failure.
using Event = void*;
Event event_create(bool timing = false);  // nullptr on failure
void event_destroy(Event event) noexcept;
bool event_record(Event event, Stream stream);
// Later work on `stream` waits until `event`'s recorded work has completed.
bool stream_wait_event(Stream stream, Event event);
bool event_synchronize(Event event);
// True when the recorded work has completed. False while it is pending; a real
// failure also returns false and sets last_error().
bool event_query(Event event);
// Milliseconds between two completed timing events; negative on failure.
float event_elapsed_ms(Event start, Event end);

// ------------------------------------------------------------- CUDA graphs --
// Stream capture into an instantiated executable graph:
//
//   Graph g = graph_capture_begin(stream);   // nullptr on failure
//   ... enqueue kernels/copies/event records on `stream` ...
//   if (!graph_capture_end(g)) { graph_destroy(g); fall back; }
//   graph_launch(g, stream);                 // replay; repeatable
//   graph_destroy(g);
//
// Capture is thread-local: other host threads may keep calling CUDA, but the
// capturing thread must not synchronize, allocate, or copy to pageable memory
// until graph_capture_end(). Work enqueued before capture begins (including a
// stream_wait_event on another stream) is not part of the graph. Inside the
// capture, a stream may only wait on events recorded inside the same capture
// (fork/join through other streams is allowed). Per-token scalars must live in
// device (or mapped host) memory; the graph replays the captured pointers and
// launch arguments verbatim. graph_capture_end() fails -- and the stream leaves
// capture mode either way -- when a capture call failed or a wrapper rejected
// an argument during the capture (that rejection stays pending for check()).
using Graph = void*;
Graph graph_capture_begin(Stream stream);
bool graph_capture_end(Graph graph);
bool graph_launch(Graph graph, Stream stream);
void graph_destroy(Graph graph) noexcept;

// ------------------------------------------------------------------ linear --
enum class WeightKind : std::uint8_t {
    Bf16,   // BF16 payload [N, K] row-major (PyTorch Linear `weight` layout).
    Nvfp4,  // GGML `block_nvfp4` rows, K/64 blocks of 36 bytes each.
};

struct Linear {
    int rows{};      // N (output features)
    int columns{};   // K (input features)
    WeightKind kind{WeightKind::Bf16};
    const void* weight{};      // Bf16: uint16 [N, K]; Nvfp4: 36 B blocks, K/64 per row
    float global_scale{1.0F};  // multiplies the output (1 for BF16)
};

// y[N] = W[N, K] x[K] * global_scale. Overwrites y (does not accumulate); one
// token at a time. Weights are decoded in registers and accumulated in FP32.
//
// NVFP4 rows are llama.cpp's `block_nvfp4`: 36 bytes per 64 columns, `uint8
// d[4]` (one UE4M3 scale per 16 values) followed by `uint8 qs[32]`. For
// sub-block s (0..3) and byte j (0..7):
//   value[s*16 + j]     = E2M1(qs[s*8 + j] & 0xF)  * S(d[s])
//   value[s*16 + j + 8] = E2M1(qs[s*8 + j] >> 4)   * S(d[s])
// where E2M1 is the signed 4-bit magnitude set {0, .5, 1, 1.5, 2, 3, 4, 6} and
// S is ggml_ue4m3_to_fp32: 0 for 0x00 and 0x7F, else
// (e ? (1 + m/8) * 2^(e-7) : m * 2^-9) * 0.5 with e = (d >> 3) & 15,
// m = d & 7. The checkpoint's per-tensor or per-expert scale goes in
// global_scale. NVFP4 needs columns % 64 == 0 and a 4-byte aligned weight
// pointer; anything else is rejected through check() without a launch.
void linear(const Linear& weight, const float* x, float* y, Stream stream);

// y[N] += W[N, K] x[K] * global_scale: linear() with the residual add folded in,
// i.e. exactly linear(w, x, tmp, s); add_scaled(tmp, y, 1.0F, N, s) with tmp
// scratch -- fmaf(1, p, y) is p + y with one rounding, so the fused call is
// bit-identical to the pair. `y` is read and written (the decode residual
// stream); one row belongs to one lane, so the in-place accumulate needs no
// atomics. Arguments are validated as linear() validates them.
void linear_add(const Linear& weight, const float* x, float* y, Stream stream);

// Up to kLinearGroupLimit linear() calls that share one input, in one launch
// (the decode Q/K/V projections). outputs[i] receives exactly what
// linear(weights[i], x, outputs[i]) writes: same per-row lane split, load path
// and FP32 accumulation order, so the results are bit-identical. Every entry
// is validated as linear() validates it; one bad entry rejects the whole call
// without a launch. `weights` and `outputs` are host arrays read at call time.
inline constexpr int kLinearGroupLimit = 4;
void linear_group(const Linear* weights, float* const* outputs, int count, const float* x,
                  Stream stream);

// y[M, N] = x[M, K] W[N, K]^T * global_scale with row-major
// leading dimension N / K: the same product as m calls to linear(), but every
// weight tile is decoded once and reused across the rows of its M tile. This is
// the prompt-prefill projection: a chunk of tokens costs one weight pass
// through the cache instead of one per token.
//
// The launch tiles N, M and K (64 x 32 x 64) over shared memory; the decoded
// tile is FP32 and all products/accumulations stay FP32. m == 1 may take the
// linear() path. N, K and NVFP4 validation are those of linear(); m must be
// positive. Buffers are caller-owned, no allocation happens here.
//
// NVFP4 weights additionally take an FP16 tensor-core path (m16n8k8, FP32
// accumulate) by default: a dequantised NVFP4 value is exactly FP16, and each
// activation row is rescaled by a power-of-two factor per K tile so large
// hidden norms (and unnormalised down-projection inputs) stay inside FP16's
// range. BF16 weights stay on the exact FP32 tile path because BF16 values are
// not always FP16-representable. Set STRATA_FLINT_PREFILL_MATH=fp32 to force
// the FP32 path for NVFP4 (accuracy A/B); any other value is rejected through
// check(). The FP16 path returns the same real-valued product up to FP16
// activation rounding and accumulation order.
void linear_batched(const Linear& weight, const float* x, float* y, int m, Stream stream);

// out[hidden] = bf16(table[token, :]) with table [vocabulary, hidden] row-major.
// A token outside [0, vocabulary) is rejected through check() without a launch.
void embedding(const std::uint16_t* table, int vocabulary, int token, int hidden, float* out,
               Stream stream);

// out[r, hidden] = bf16(table[tokens[r], :]) for r in [0, m), table
// [vocabulary, hidden] row-major. The ids live in device memory, so the call
// reads them back through a bounded host staging buffer (stream-ordered, no
// allocation) and rejects any id outside [0, vocabulary) through check()
// before a kernel launches; a rejected call writes nothing.
void embedding_batched(const std::uint16_t* table, int vocabulary, const int* tokens, int m,
                       int hidden, float* out, Stream stream);

// embedding() with the token id read from device (or mapped host) memory at
// execution time, so a captured graph replays it for every new token. The
// host cannot validate the id: the caller writes only ids it has checked, and
// an id outside [0, vocabulary) fills `out` with NaN instead of reading
// outside the table.
void embedding_token(const std::uint16_t* table, int vocabulary, const int* token, int hidden,
                     float* out, Stream stream);

// Grouped RMSNorm over `groups` contiguous groups of `dimension` per vector:
//   y[g, d] = x[g, d] * rsqrt(mean(x[g, :]^2) + eps) * bf16(weight[d])
// weight is BF16 [dimension] and is repeated for every group (per-head QK
// normalization is rms_norm with groups = heads and dimension = head_dim).
// Supports x == y.
void rms_norm(const float* x, float* y, const std::uint16_t* weight, int groups, int dimension,
              float eps, Stream stream);

// NeoX split-half rotary over full heads, in place:
//   pair (i, i + head_dim/2): y_i = x_i*cos - x_{i+h}*sin,
//                             y_{i+h} = x_{i+h}*cos + x_i*sin
// with angle = position * theta^(-2i/head_dim). q is [q_heads, head_dim] and k
// is [kv_heads, head_dim], both contiguous; inputs are already normed.
// Layers listed in the checkpoint's no_rope_layer_indices (exactly its full
// attention layers) must not call this.
void rope(float* q, float* k, int q_heads, int kv_heads, int head_dim, int position, float theta,
          Stream stream);

// rope() over m rows: row r holds one token's q [q_heads, head_dim] and
// k [kv_heads, head_dim] and is rotated at position position0 + r. Buffers are
// contiguous [m, q_heads * head_dim]; the math and validation match rope().
void rope_batched(float* q, float* k, int m, int q_heads, int kv_heads, int head_dim,
                  int position0, float theta, Stream stream);

// rope() with the position read from device (or mapped host) memory at
// execution time (graph replay). A negative position leaves q and k untouched;
// the caller writes only valid positions.
void rope_position(float* q, float* k, int q_heads, int kv_heads, int head_dim,
                   const int* position, float theta, Stream stream);

// ------------------------------------------------------- attention workspace --
// The single-token entry points below use a split-KV GQA decode kernel: one
// block per (KV head, position split) serves every query head that shares that
// KV head, so each K/V row is fetched from DRAM once instead of once per query
// head, and a deterministic device-side fold joins the split partials (fixed
// split order, no float atomics, no host sync, no position-dependent grid).
// The fold needs one scratch buffer, shared by all layers because the calls are
// stream-ordered:
//
//   float* scratch — at least attention_scratch_floats(q_heads, kv_heads)
//                    floats, which covers every capacity/window because the
//                    kernel caps its split count. The buffer carries a small
//                    completion counter, so it must be zeroed once before the
//                    first call; each launch leaves it zeroed again. nullptr is
//                    rejected.
//
// The launch grid (KV heads x splits) is a function of capacity and window only,
// never of the position, so a captured call keeps working while the position
// advances. How many of those splits actually run is derived from the visible
// length at execution time (long ranges spread over all of them, a short range
// over a few), which is also why the scratch size is dimensioned by
// kAttentionSplitLimit rather than by the ring.
inline constexpr int kAttentionSplitLimit = 64;
inline constexpr int kAttentionSplitHeadDim = 128;
inline std::size_t attention_scratch_floats(int q_heads, int kv_heads) noexcept {
    if (q_heads <= 0 || kv_heads < 0) return 0;
    return static_cast<std::size_t>(kAttentionSplitLimit) *
               static_cast<std::size_t>(q_heads) *
               static_cast<std::size_t>(kAttentionSplitHeadDim + 4) +
           static_cast<std::size_t>(kv_heads);
}

// ----------------------------------------------------------------- attention --
// Appends the current token's K/V to the ring caches and writes the attention
// output for one token.
//
//   q          FP32 [q_heads, head_dim], already QK-normed and rotated
//   k          FP32 [kv_heads, head_dim], already QK-normed and rotated
//   v          FP32 [kv_heads, head_dim]
//   sinks      BF16 [q_heads] learned per-head sink logits, or nullptr
//   k_cache    BF16 [kv_heads, capacity, head_dim]
//   v_cache    BF16 [kv_heads, capacity, head_dim]
//   position   absolute position of this token (>= 0)
//   capacity   rows per KV head (>= window for sliding layers, >= the longest
//              sequence for full layers)
//   window     0 = attend every position 0..position; otherwise attend
//              [position - window + 1, position] clamped at 0, i.e. the
//              current token is included (config sliding_window 513 => the
//              current token plus 512 previous ones)
//   out        FP32 [q_heads, head_dim]
//
// K/V are stored as BF16, so the current token contributes the same rounded
// values the cache holds. softmax is over the visible positions plus, when
// sinks is non-null, one extra logit per head with no value contribution
// (the denominator gains exp(sink)). Scores are scaled by
// 1/sqrt(head_dim); q head h reads KV head h / (q_heads / kv_heads).
//
// `scratch` is the attention workspace described above. head_dim 128 with
// q_heads / kv_heads <= 8 (the model's shape) runs the split-KV kernel; other
// shapes run the older one-block-per-head kernel, which ignores `scratch`.
void attention(const float* q, const float* k, const float* v, const std::uint16_t* sinks,
               std::uint16_t* k_cache, std::uint16_t* v_cache, int q_heads, int kv_heads,
               int head_dim, int position, int capacity, int window, float* out,
               float* scratch, Stream stream);

// attention() over a chunk of m tokens, positions position0 .. position0+m-1.
// Row r of q/k/v/out is the token at position position0 + r, laid out exactly
// as one call to attention() expects it. The whole chunk's K/V rows are
// appended to the ring first, at ring rows (position0 + r) % capacity, and
// then each row produces the same output attention() would produce for its
// position (causal, inclusive window, learned sink, KV-head-major cache).
//
// Rings are checked so no key a query needs is overwritten by a later row of
// the same chunk: window == 0 requires capacity >= position0 + m, and
// window > 0 requires capacity >= window + m - 1. A chunk that violates either
// bound is rejected through check() without a launch, as are the argument
// errors attention() rejects. head_dim 128 with at most eight query heads per
// KV head runs the tiled kernel (K/V staged in shared memory once per row tile
// and shared by the GQA group); other shapes run the one-block-per-(head, row)
// kernel. Either way it agrees with attention() to FP32 rounding rather than
// bit for bit.
void attention_batched(const float* q, const float* k, const float* v,
                       const std::uint16_t* sinks, std::uint16_t* k_cache,
                       std::uint16_t* v_cache, int q_heads, int kv_heads, int head_dim,
                       int position0, int m, int capacity, int window, float* out, Stream stream);

// attention_batched() with the original one-block-per-(head, row) kernel. It is
// the reference the tiled kernel's tests and benchmark compare against;
// prefill always uses attention_batched().
void attention_batched_legacy(const float* q, const float* k, const float* v,
                              const std::uint16_t* sinks, std::uint16_t* k_cache,
                              std::uint16_t* v_cache, int q_heads, int kv_heads, int head_dim,
                              int position0, int m, int capacity, int window, float* out,
                              Stream stream);

// attention() with the position read from device (or mapped host) memory at
// execution time (graph replay); everything else, including validation of the
// host-side arguments and the kernel, is attention(), so the two produce
// identical bits for the same token. The caller guarantees 0 <= *position and,
// for window == 0, *position < capacity; a negative position appends nothing
// and leaves out untouched.
void attention_position(const float* q, const float* k, const float* v,
                        const std::uint16_t* sinks, std::uint16_t* k_cache,
                        std::uint16_t* v_cache, int q_heads, int kv_heads, int head_dim,
                        const int* position, int capacity, int window, float* out,
                        float* scratch, Stream stream);

// The decode chain rms_norm(q, q_norm, q_heads groups) + rms_norm(k, k_norm,
// kv_heads groups) + rope_position (only when theta > 0; pass 0 for the no-RoPE
// layers) + attention_position()'s K/V ring append, in one launch and
// bit-identical to that sequence (same per-group reduction, rotation and BF16
// rounding). q and k are updated in place like the separate calls do. Follow
// it with attention_cached_position(). A negative *position does nothing.
void attention_prep_position(float* q, float* k, const float* v, const std::uint16_t* q_norm,
                             const std::uint16_t* k_norm, float eps, float theta,
                             std::uint16_t* k_cache, std::uint16_t* v_cache, int q_heads,
                             int kv_heads, int head_dim, const int* position, int capacity,
                             Stream stream);

// attention_position() for a ring whose row for *position was already written
// by attention_prep_position(): the attention half only, same output.
void attention_cached_position(const float* q, const std::uint16_t* sinks,
                               const std::uint16_t* k_cache, const std::uint16_t* v_cache,
                               int q_heads, int kv_heads, int head_dim, const int* position,
                               int capacity, int window, float* out, float* scratch,
                               Stream stream);

// ---------------------------------------------------------------------- moe --
// Descending top-`candidates` of sigmoid(logits). Writes exactly `candidates`
// expert ids and their raw (UNNORMALIZED) sigmoid scores; ties break toward
// the lower expert id. 0 < candidates <= experts <= 256. The runtime applies
// protection, substitution and renormalization over the returned set.
void router_topk(const float* logits, int experts, int candidates, int* ids, float* scores,
                 Stream stream);

// router_topk() per row of logits [m, experts]: row r writes ids[r, candidates]
// and scores[r, candidates], identical to a router_topk() call on that row.
// experts, candidates and the buffer checks are those of router_topk().
void router_topk_batched(const float* logits, int m, int experts, int candidates, int* ids,
                         float* scores, Stream stream);

// dst[i, :] = src[rows[i], :] for r rows of `hidden` floats. rows is device
// memory; indices are the caller's responsibility (one expert's token list).
void gather_rows(const float* src, const int* rows, int r, int hidden, float* dst, Stream stream);

// One expert of a grouped prefill GEMM: its three projection device addresses
// (a VRAM slot, or host_device_pointer() of a pinned RAM record for zero-copy
// reads), their global scales, and the expert's slice of the grouped row space.
struct GroupedExpertWeights {
    const void* gate{};
    const void* up{};
    const void* down{};
    float gate_scale{1.0F};
    float up_scale{1.0F};
    float down_scale{1.0F};
    int row_offset{};
    int rows{};
};

// One launch for a list of experts, in place of six launches per expert. For
// expert e, rows [row_offset, row_offset + rows) of `y` are the projection of
// that expert's routed rows: y[row, :] = x[rows[row], :] * W_e^T * scale
// (projection 0 = gate, 1 = up). Projection 2 (down) reads its input in
// grouped order already, so its `rows` map is null, and when `x2` is non-null
// the activation is silu(x) * x2 (the up projection), folding the separate
// silu_mul pass into the down projection. `max_rows` is the largest e.rows in
// the list and sizes the row tiling. Output rows are indexed in the grouped
// space, so y must hold every grouped row of the layer (sum of e.rows), and
// only NVFP4 weights are accepted. STRATA_FLINT_PREFILL_MATH selects the FP16
// tensor path (default) or the FP32 tile path; both are implemented for
// grouped experts, and the FP32 path keeps linear_batched()'s decode and
// accumulation order so the two paths can be compared as an accuracy A/B.
void linear_batched_grouped(const GroupedExpertWeights* experts, int count, int projection,
                            const float* x, const float* x2, const int* rows, int columns,
                            int n_rows, int max_rows, float* y, Stream stream);

// routed_out[row, :] = sum_r weights[slots[row * ranks + r]] *
// expert_out[slots[row * ranks + r], :] over `hidden` floats, for `rows` rows.
// `slots` is row-major (ranks per row) and indexes the grouped row space of
// expert_out; weights is indexed by the same grouped slot (the old per-expert
// scatter_add_rows call per expert becomes one launch). Deterministic: one
// block per row, ascending r.
void scatter_add_grouped(const float* expert_out, const int* slots, const float* weights,
                         int rows, int ranks, int hidden, float* routed_out, Stream stream);

// dst[rows[i], :] += weights[i] * src[i, :] for r rows of `hidden` floats.
// `rows` is unique within one call (one expert's token list), so the
// accumulate needs no atomics; calls are stream-ordered. weights is a device
// [r] array.
void scatter_add_rows(const float* src, const int* rows, const float* weights, int r, int hidden,
                      float* dst, Stream stream);

// out[i] = silu(gate[i]) * up[i]
void silu_mul(const float* gate, const float* up, float* out, int width, Stream stream);

// y[i] += scale * x[i]
void add_scaled(const float* x, float* y, float scale, int width, Stream stream);

// ------------------------------------------------- device routing and FFN --
// One routed expert's three projections (gate [I, H], up [I, H], down [H, I])
// and their per-projection global scales. The pointers are device addresses:
// a VRAM slot, or host_device_pointer() of a pinned RAM record for zero-copy
// reads. NVFP4 pointers must be 4-byte aligned (a misaligned one faults the
// launch and surfaces through check()).
struct ExpertWeights {
    const void* gate{};
    const void* up{};
    const void* down{};
    float gate_scale{1.0F};
    float up_scale{1.0F};
    float down_scale{1.0F};
};

inline constexpr int kRouteRankLimit = 8;
// Values of a `tiers` byte; equal to flint::ResidencyTier's enumerators.
inline constexpr std::uint8_t kTierNone = 0U;
inline constexpr std::uint8_t kTierRam = 1U;
inline constexpr std::uint8_t kTierVram = 2U;
// Values of RoutePlan::substitution; equal to flint::SubstitutionMode's.
inline constexpr std::uint8_t kSubstituteOff = 0U;
inline constexpr std::uint8_t kSubstituteSsd = 1U;   // RAM or VRAM is eligible
inline constexpr std::uint8_t kSubstituteVram = 2U;  // only VRAM is eligible

struct RoutePlan {
    int experts{};     // router logits per row, <= 256
    int candidates{};  // ranks considered, top_k <= candidates <= experts
    int top_k{};       // selected ranks, 1..kRouteRankLimit
    std::uint8_t substitution{kSubstituteOff};
    int protect_ranks{};
    // Device [experts] tier of each expert of this layer as of token start.
    // Required when substitution != off, ignored otherwise.
    const std::uint8_t* tiers{};
    // Device [experts] weight locations of this layer. Optional; when set,
    // `selected` receives the table entries of the selected experts.
    const ExpertWeights* table{};
    int* ids{};                  // device [top_k], required
    float* weights{};            // device [top_k], required
    ExpertWeights* selected{};   // device [top_k], required exactly when table is set
    unsigned* substitutions{};   // device counter += substitutions made; optional
    unsigned* usage{};           // device [experts], += 1 per selected expert; optional
};

// Sigmoid routing for one token, entirely on the device (no readback): the
// top `candidates` of sigmoid(logits) in descending order with ties to the
// lower id -- the same scores router_topk() produces -- followed by exactly
// flint::select_routes()/select_exact_routes():
//   * exact (substitution off, protect_ranks >= top_k, or candidates <=
//     top_k): the first top_k candidates;
//   * substitution: ranks < protect_ranks stay; each lower rank whose expert
//     is not eligible (tiers byte; ssd: RAM or VRAM, vram: VRAM only) is
//     replaced by the best-ranked unused eligible candidate beyond top_k,
//     scanning forward only and stopping once the candidates are exhausted;
// then weights = the selected original sigmoid scores / (their sum, added in
// rank order, + 1e-20). Pass substitution off for prefill/verification rows.
// Structural argument errors are rejected through check() without a launch.
void route_experts(const float* logits, const RoutePlan& plan, Stream stream);

// Fused gate/up/SiLU for `ranks` experts sharing input x [columns]:
//   mid[r, i] = silu(gate_r x)[i] * (up_r x)[i],  i < intermediate,
// with selected[r] a device ExpertWeights entry (route_experts() output, or a
// fixed entry for a shared/dense MLP). Each gate/up value is computed exactly
// as linear() computes it and the SiLU product exactly as silu_mul(), so mid
// is bit-identical to linear(gate) + linear(up) + silu_mul per rank. `kind`
// applies to every projection; NVFP4 needs columns % 64 == 0. x must not alias
// mid. One launch for all ranks; 1 <= ranks <= kRouteRankLimit.
void moe_gate_up(const float* x, const ExpertWeights* selected, int ranks, int columns,
                 int intermediate, WeightKind kind, float* mid, Stream stream);

// Fused down projection, weighted rank combine and residual add:
//   routed[j] = 0; for r in rank order: routed[j] = fmaf(w_r, (down_r mid_r)[j], routed[j])
//   if shared: routed[j] = routed[j] + shared[j]
//   residual[j] = residual[j] + routed[j]
// with mid [ranks, intermediate], weights a device [ranks] array (nullptr =
// every weight 1) and shared an optional device [hidden] vector. Every down
// value is computed exactly as linear() computes it, so the result is
// bit-identical to the unfused decode sequence (memset, per rank linear(down)
// + add_scaled(w_r), add_scaled(shared, 1), add_scaled(routed, residual, 1)).
// NVFP4 needs intermediate % 64 == 0. mid/shared must not alias residual.
void moe_down_combine(const float* mid, const ExpertWeights* selected, const float* weights,
                      int ranks, int intermediate, int hidden, WeightKind kind,
                      const float* shared, float* residual, Stream stream);

// --------------------------------------------------- CPU/GPU hybrid decode --
// Handshake for a MoE layer whose RAM-resident experts the CPU computes while
// the GPU keeps everything else. The slot lives in pinned mapped host memory
// (one per MoE layer); a captured decode graph replays the two kernels below
// for every token, so every per-token scalar they consume lives in device
// (or mapped host) memory and is re-read at execution time.
//
//   host: epoch += 1; graph launch  (publish, then await_add)
//   GPU : publish x/ids/weights/on_host, ready = seq
//   host: compute the RAM-resident ranks, write out, done = seq
//   GPU : await done, residual += out
//
// seq = (*epoch) * kHybridTagStride + tag identifies one layer of one token;
// tag (the layer's index) must stay below kHybridTagStride.
inline constexpr unsigned kHybridTagStride = 64;
struct alignas(64) HybridSlot {  // lives in pinned mapped host memory, one per MoE layer
    std::uint32_t ready; std::uint32_t ready_pad[15];  // device -> host: seq once the fields below and x are visible
    std::uint32_t done;  std::uint32_t done_pad[15];   // host -> device: seq once out is complete
    int count;                                         // number of on_host ranks
    int ids[kRouteRankLimit];                          // expert id of every rank (all top_k)
    float weights[kRouteRankLimit];                    // route weight of every rank
    std::uint8_t on_host[kRouteRankLimit];             // 1 when tiers[ids[r]] == kTierRam
};

// One small launch. For r < top_k: on_host[r] = tiers[ids[r]] == kTierRam;
// gpu_selected[r] = on_host ? ExpertWeights{} (all null) : selected[r].
// Copies x[hidden] to x_out, ids/weights/on_host/count to *slot (entries at or
// beyond top_k are zeroed), then __threadfence_system() and stores
// slot->ready = seq.
// Structural argument errors (including tag >= kHybridTagStride) are rejected
// through check() without a launch.
void hybrid_publish(const float* x, int hidden, const int* ids, const float* weights,
                    const ExpertWeights* selected, const std::uint8_t* tiers, int top_k,
                    ExpertWeights* gpu_selected, HybridSlot* slot, float* x_out,
                    const unsigned* epoch, unsigned tag, Stream stream);

// Spins (volatile reads) until slot->done == seq, then residual[j] += out[j]
// for j < hidden. Gives up after ~2 s of %globaltimer: sets *timeout_flag = 1
// and returns without adding. `out` is read with __ldcv after the flag
// matched, so a replay never reuses a previous token's response.
void hybrid_await_add(HybridSlot* slot, const float* out, const unsigned* epoch, unsigned tag,
                      float* residual, int hidden, unsigned* timeout_flag, Stream stream);

}  // namespace strata::flint::dev
