// Included inside inkling2_attention.cu's private namespace.

__device__ float warp_sum(float x) {
    for (int step = 16; step > 0; step /= 2) x += __shfl_down_sync(0xffffffffU, x, step);
    return x;
}

__device__ float block_sum_128(float x) {
    __shared__ float totals[4];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    x = warp_sum(x);
    if (lane == 0) totals[warp] = x;
    __syncthreads();
    return (totals[0] + totals[1]) + (totals[2] + totals[3]);
}

struct NormJob {
    const float* input;
    const float* weight;
    float* output;
};

__global__ void weighted_norm(NormJob q, NormJob k, NormJob v) {
    const NormJob job = blockIdx.y == 0 ? q : blockIdx.y == 1 ? k : v;
    if (!job.output) return;
    const auto row = static_cast<std::size_t>(blockIdx.x) * kEmb;
    float sum = 0;
    for (int i = threadIdx.x; i < kEmb; i += blockDim.x) {
        const float x = job.input[row + i];
        sum = fmaf(x, x, sum);
    }
    const float scale = rsqrtf(block_sum_128(sum) / kEmb + kEps);
    for (int i = threadIdx.x; i < kEmb; i += blockDim.x) {
        job.output[row + i] = (job.input[row + i] * scale) * job.weight[i];
    }
}

// Sink and dynamic-convolution weights are small BF16 projections. Decode
// BF16 directly to F32 on SM75, where native BF16 math isn't supported.
struct Bf16Job {
    const std::uint16_t* weight;
    const float* input;
    float* output;
    int rows;
};

__device__ __forceinline__ void bf16_project_row(Bf16Job job, int row, int t) {
    if (row >= job.rows) return;
    const int lane = threadIdx.x % 32;
    const auto* w = job.weight + row * kEmb;
    const auto* x = job.input + static_cast<std::size_t>(t) * kEmb;
    float acc = 0;
    for (int i = lane; i < kEmb; i += 32) {
        acc = fmaf(__uint_as_float(static_cast<unsigned>(w[i]) << 16), x[i], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) job.output[static_cast<std::size_t>(t) * job.rows + row] = acc;
}

__global__ void bf16_project(Bf16Job sink, Bf16Job k, Bf16Job v) {
    const Bf16Job job = blockIdx.z == 0 ? sink : blockIdx.z == 1 ? k : v;
    bf16_project_row(job, blockIdx.x * 4 + threadIdx.x / 32, blockIdx.y);
}

// The short-conv state is a ring of kHistorySlots slots per channel indexed by
// the absolute position, not a shift register: position q's sample lives in
// slot q & (kHistorySlots - 1), so a forward never slides the state and a
// speculative verify that consumes more positions than it keeps rewinds by
// moving the position counters alone. A slot reads zero until a position writes
// it (reset zeroes the ring), which is what a sequence starting at 0 sees.
__device__ float ring_sample(const float* x, const float* state, int channels, int q, int start, int c) {
    if (q >= start) return x[static_cast<std::size_t>(q - start) * channels + c];
    return state[static_cast<std::size_t>(c) * kHistorySlots + (q & (kHistorySlots - 1))];
}

// The convolution of position q: its own value and the three positions before
// it, oldest tap weight first.
__device__ float convolve(const float* x, const float* state, const float* taps,
                          const float* dyn, int channels, int q, int start, int c) {
    float samples[4];
    float y = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        samples[i] = ring_sample(x, state, channels, q + i - 3, start, c);
        y = fmaf(samples[i], taps[4 * c + i], y);
    }
    if (dyn) {
#pragma unroll
        for (int lag = 0; lag < 4; ++lag) y = fmaf(samples[3 - lag], dyn[lag], y);
    }
    return (samples[3] + y) * (dyn ? 1.0F / 3.0F : 0.4472135954999579F);
}

__device__ __forceinline__ void prepare_kv_head(const float* k0, const float* v0, const float* history,
                                                const float* k_conv, const float* v_conv,
                                                const float* k_dyn, const float* v_dyn,
                                                float* k, float* v, __half* keys, __half* values,
                                                int start, int slots, int head, int t, bool is_v) {
    const int c = head * kDim + threadIdx.x;
    const auto* dyn = is_v ? v_dyn : k_dyn;
    const float a = convolve(is_v ? v0 : k0, history + (is_v ? kHistorySlots * kKv : 0),
                             is_v ? v_conv : k_conv,
                             dyn ? dyn + t * kDyn + 4 * head : nullptr, kKv, start + t, start, c);
    const float sum = block_sum_128(a * a);
    const float scale = is_v ? rsqrtf(sum / kDim + kEps)
                             : fminf(1.0F, kQkClip / (sqrtf(sum) + 1.0e-6F));
    (is_v ? v : k)[static_cast<std::size_t>(t) * kKv + c] = a * scale;
    // A compressed visit keeps no FP16 ring; its four-bit row is written from
    // this same FP32 value by kv4_compress after this kernel.
    if (__half* ring = is_v ? values : keys) {
        const auto slot = static_cast<std::size_t>((start + t) % slots);
        ring[slot * kKv + c] = __float2half_rn(a * scale);
    }
}

__global__ void prepare_kv(const float* k0, const float* v0, const float* history,
                           const float* k_conv, const float* v_conv,
                           const float* k_dyn, const float* v_dyn,
                           float* k, float* v, __half* keys, __half* values,
                           int start, int slots) {
    prepare_kv_head(k0, v0, history, k_conv, v_conv, k_dyn, v_dyn, k, v, keys, values,
                    start, slots, blockIdx.x, blockIdx.y, blockIdx.z != 0);
}

__device__ __forceinline__ void prepare_q_head(float* q, float* rel, const float* sink,
                                               const float* q_clip, const float* rel_clip,
                                               const float* rel_bias, float* bias, int start, bool full,
                                               int h, int t) {
    const int d = threadIdx.x;
    const auto row = static_cast<std::size_t>(t) * kHeads + h;
    const float tau = full ? 1.0F + 0.1F * logf(fmaxf(1.0F, (start + t + 1) / 8192.0F)) : 1.0F;
    const float x = q[row * kDim + d] * q_clip[h * kDim + d];
    const float sum = block_sum_128(x * x);
    q[row * kDim + d] = (x * fminf(1.0F, kQkClip / (sqrtf(sum) + 1.0e-6F))) * tau;

    __shared__ float r[kRel];
    if (d < kRel) {
        const float a = rel[row * kRel + d] * rel_clip[h * kRel + d];
        float rr = a * a;
        for (int step = kRel / 2; step > 0; step /= 2) {
            rr += __shfl_xor_sync(0x0000ffffU, rr, step, kRel);
        }
        const float b = (a * fminf(1.0F, 8.0F / (sqrtf(rr) + 1.0e-6F))) * tau;
        rel[row * kRel + d] = b;
        r[d] = b;
    }
    __syncthreads();
    const float neg_sink = -sink[row];
    for (int dist = d; dist < kExtent; dist += blockDim.x) {
        float dot = 0;
#pragma unroll
        for (int i = 0; i < kRel; ++i) dot = fmaf(rel_bias[dist * kRel + i], r[i], dot);
        bias[row * kTable + dist] = dot + neg_sink;
    }
    if (d == 0) bias[row * kTable + kExtent] = neg_sink;
}

__global__ void prepare_q_bias(float* q, float* rel, const float* sink,
                               const float* q_clip, const float* rel_clip,
                               const float* rel_bias, float* bias, int start, bool full) {
    prepare_q_head(q, rel, sink, q_clip, rel_clip, rel_bias, bias, start, full, blockIdx.x, blockIdx.y);
}

// Ring write for position q: the slot nothing reads once the position has moved
// past it (a token block reads only the three positions before its own).
__device__ __forceinline__ void store_history(float* state, int q, float x) {
    state[q & (kHistorySlots - 1)] = x;
}

// Decode: prepare_kv (blocks 0..15, K heads then V heads), prepare_q_bias
// (blocks 16..39) and the K/V part of save_history in one launch. The
// position comes from device memory so the launch is position-independent.
__global__ void decode_prepare(const float* k0, const float* v0, float* history,
                               const float* k_conv, const float* v_conv,
                               const float* k_dyn, const float* v_dyn,
                               float* k, float* v, __half* keys, __half* values,
                               float* q, float* rel, const float* sink,
                               const float* q_clip, const float* rel_clip, const float* rel_bias,
                               float* bias, const int* position, int slots, bool full) {
    const int start = *position;
    if (blockIdx.x >= 2 * kKvHeads) {
        prepare_q_head(q, rel, sink, q_clip, rel_clip, rel_bias, bias, start, full, blockIdx.x - 2 * kKvHeads, 0);
        return;
    }
    const int head = blockIdx.x % kKvHeads;
    const bool is_v = blockIdx.x >= kKvHeads;
    prepare_kv_head(k0, v0, history, k_conv, v_conv, k_dyn, v_dyn, k, v, keys, values,
                    start, slots, head, 0, is_v);
    const int c = head * kDim + threadIdx.x;
    store_history(history + (is_v ? kHistorySlots * kKv : 0) + kHistorySlots * c, start,
                  (is_v ? v0 : k0)[c]);
}

__global__ void post_convolve(const float* x, const float* history, const float* taps, float* out,
                              int start) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c < kEmb) out[static_cast<std::size_t>(t) * kEmb + c] =
        convolve(x, history + 2 * kHistorySlots * kKv, taps, nullptr, kEmb, start + t, start, c);
}

// Every position of the chunk stores its own sample, so the ring keeps every
// position this chunk wrote -- including the ones a speculative rewind rejects,
// which is why it is 16 slots wide (inkling2_attention.cu: kHistorySlots).
__global__ void save_history(float* history, const float* k0, const float* v0,
                             const float* post0, int tokens, int start, int* position) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) *position += tokens;
    if (i >= kConvChannels) return;
    const int c = i < 2 * kKv ? i % kKv : i - 2 * kKv;
    const int channels = i < 2 * kKv ? kKv : kEmb;
    const float* x = i < kKv ? k0 : i < 2 * kKv ? v0 : post0;
    float* state = history + kHistorySlots * i;
    for (int t = 0; t < tokens; ++t)
        store_history(state, start + t, x[static_cast<std::size_t>(t) * channels + c]);
}

// Row -> sequence map of a batched decode step. It travels by value because a
// kernel parameter lives in constant memory, so no host array is dereferenced
// on the device.
struct DecodeRows {
    int ids[kAttentionDecodeRows];
};

// Several sequences, one token each, in one launch: blockIdx.y selects the
// row, and rows read their own sequence's position counter, KV ring and
// short-conv history. The per-row work is the same body as decode_prepare, so
// a row produces the bits a one-token forward on its own object produces.
__global__ void decode_prepare_rows(const float* k0, const float* v0, float* history,
                                    const float* k_conv, const float* v_conv,
                                    const float* k_dyn, const float* v_dyn,
                                    float* k, float* v, __half* keys, __half* values,
                                    float* q, float* rel, const float* sink,
                                    const float* q_clip, const float* rel_clip, const float* rel_bias,
                                    float* bias, const int* positions, DecodeRows rows,
                                    std::size_t cache_stride, std::size_t history_stride,
                                    int slots, bool full) {
    const auto row = static_cast<std::size_t>(blockIdx.y);
    const auto sequence = static_cast<std::size_t>(rows.ids[blockIdx.y]);
    const int start = positions[sequence * kAttentionVisits];
    if (blockIdx.x >= 2 * kKvHeads) {
        prepare_q_head(q + row * kQ, rel + row * kHeads * kRel, sink + row * kHeads, q_clip, rel_clip, rel_bias,
                       bias + row * kHeads * kTable, start, full, blockIdx.x - 2 * kKvHeads, 0);
        return;
    }
    const int head = blockIdx.x % kKvHeads;
    const bool is_v = blockIdx.x >= kKvHeads;
    const auto row_kv = row * kKv;
    auto* row_history = history + sequence * history_stride;
    // A compressed visit has no FP16 ring at all, so its base is null here and
    // must stay null (kv4_compress_rows fills that visit's four-bit rows).
    auto* ring_keys = keys ? keys + sequence * cache_stride : nullptr;
    auto* ring_values = values ? values + sequence * cache_stride : nullptr;
    prepare_kv_head(k0 + row_kv, v0 + row_kv, row_history, k_conv, v_conv,
                    k_dyn ? k_dyn + row * kDyn : nullptr, v_dyn ? v_dyn + row * kDyn : nullptr,
                    k + row_kv, v + row_kv, ring_keys, ring_values,
                    start, slots, head, 0, is_v);
    const int c = head * kDim + threadIdx.x;
    store_history(row_history + (is_v ? kHistorySlots * kKv : 0) + kHistorySlots * c, start,
                  (is_v ? v0 + row_kv : k0 + row_kv)[c]);
}

// decode_post for several rows; each row's first thread advances that row's
// own sequence position, so every row advances exactly once.
// Each row's position travels by value: the counters this kernel advances are
// read by the next forward, and a block must not observe a half-advanced row.
__global__ void decode_post_rows(const float* post0, float* history, const float* taps, float* out,
                                 int* positions, DecodeRows rows, DecodeRows row_positions,
                                 std::size_t history_stride) {
    const auto row = static_cast<std::size_t>(blockIdx.y);
    const auto sequence = static_cast<std::size_t>(rows.ids[blockIdx.y]);
    const int start = row_positions.ids[blockIdx.y];
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    int* position = positions + sequence * kAttentionVisits;
    if (c == 0) ++*position;
    if (c >= kEmb) return;
    float* state = history + sequence * history_stride + 2 * kHistorySlots * kKv;
    out[row * kEmb + c] = convolve(post0 + row * kEmb, state, taps, nullptr, kEmb, start, start, c);
    store_history(state + kHistorySlots * c, start, post0[row * kEmb + c]);
}


// Opt-in four-bit KV ring (see inkling2_attn_kv4.inc.cuh): rotate and
// quantize this chunk's K/V, which prepare_kv has just written to the FP32
// scratch, into the compressed ring. One block per (head, token, is_v) with
// one thread per head coordinate.
__global__ void kv4_compress(const float* k, const float* v, std::uint8_t* keys, std::uint8_t* values,
                             int start, int slots) {
    __shared__ float wht[kDim];
    const int head = blockIdx.x;
    const int t = blockIdx.y;
    const bool is_v = blockIdx.z != 0;
    const int c = head * kDim + threadIdx.x;
    // The exact ring holds binary16; quantizing that same rounding keeps the
    // two caches comparable and the host oracle exact.
    const float raw = (is_v ? v : k)[static_cast<std::size_t>(t) * kKv + c];
    const float rounded = __half2float(__float2half_rn(raw));
    kv4_store_vector(rounded, (is_v ? values : keys) + kv4_row((start + t) % slots, head), wht);
}

// Decode rows: as kv4_compress, but each row targets its own sequence's ring
// at that sequence's next position (the counters have not advanced yet).
__global__ void kv4_compress_rows(const float* k, const float* v, std::uint8_t* keys, std::uint8_t* values,
                                  const int* positions, DecodeRows rows, std::size_t kv4_stride, int slots) {
    __shared__ float wht[kDim];
    const auto row = static_cast<std::size_t>(blockIdx.y);
    const auto sequence = static_cast<std::size_t>(rows.ids[blockIdx.y]);
    const int start = positions[sequence * kAttentionVisits];
    const int head = blockIdx.x;
    const bool is_v = blockIdx.z != 0;
    const auto row_kv = row * kKv;
    const int c = head * kDim + threadIdx.x;
    const float raw = (is_v ? v + row_kv : k + row_kv)[c];
    const float rounded = __half2float(__float2half_rn(raw));
    std::uint8_t* base = (is_v ? values : keys) + sequence * kv4_stride;
    kv4_store_vector(rounded, base + kv4_row(start % slots, head), wht);
}

// Rotated copy of the prepared query: scores against a compressed ring use
// dot(qH, kH), which equals dot(q, k) because the transform is orthonormal.
// q and `rotated` are [tokens, kHeads, kDim].
__global__ void kv4_rotate_q(float* rotated, const float* q, int tokens) {
    __shared__ float wht[kDim];
    const int head = blockIdx.x;
    const int t = blockIdx.y;
    const auto row = (static_cast<std::size_t>(t) * kHeads + head) * kDim;
    rotated[row + threadIdx.x] = kv4_wht(q[row + threadIdx.x], wht);
}
