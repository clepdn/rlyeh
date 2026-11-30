// Device implementation of the DSpark drafter (docs/models/inkling2-mtp.md).
// Weights stay BF16 (their checkpoint precision); activations are FP32, which is
// what the FP32 reference computes, so a device/reference comparison only has to
// allow for the order of the reductions. Everything runs on the caller's stream.
//
// Sizes assume the shipping Mini drafter: hidden 2304, intermediate 9216, 24 q
// heads and 8 kv heads of 128, three layers, rank 256, block 8, four taps.

#include "strata/models/inkling2/inkling2_mtp.hpp"

#include "strata/kernels/ggml_quant_device.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace strata::inkling2 {
namespace {

constexpr int kHidden = 2304;
constexpr int kIntermediate = 9216;
constexpr int kHeads = 24;
constexpr int kKvHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kQ = kHeads * kHeadDim;
constexpr int kKv = kKvHeads * kHeadDim;
constexpr int kRank = 256;
constexpr int kBlock = 8;
constexpr int kDrafts = kBlock - 1;
constexpr int kTaps = 4;
constexpr int kLayers = 3;
constexpr int kThreads = 256;
constexpr int kMaxRows = 8;
// The folded Markov projection is stored Q8_0 along the vocabulary, the format
// the target's head already ships: one block of 32 consecutive token rows with
// a shared binary16 scale. It is the drafter's largest per-step read (one pass
// per draft step), so halving it is the one cost this side of a block can move.
constexpr int kFoldBlock = 32;
struct FoldBlock {
    std::uint16_t d;          // binary16 scale
    std::int8_t qs[kFoldBlock];
};
static_assert(sizeof(FoldBlock) == 34, "a Q8_0 block is 34 bytes");

bool ok(cudaError_t code, const char* operation, std::string& error) {
    if (code == cudaSuccess) return true;
    error = std::string("Inkling 2 drafter ") + operation + ": " + cudaGetErrorString(code);
    return false;
}

__device__ __forceinline__ float bf16_to_float(std::uint16_t value) {
    return __uint_as_float(static_cast<unsigned>(value) << 16);
}

__device__ __forceinline__ std::uint16_t float_to_bf16(float value) {
    unsigned bits = __float_as_uint(value);
    bits = (bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16;
    return static_cast<std::uint16_t>(bits);
}

__device__ float warp_sum(float x) {
    for (int step = 16; step > 0; step /= 2) x += __shfl_down_sync(0xffffffffU, x, step);
    return x;
}

// RMSNorm over `width` values per row; `weight` may be null (plain normalize).
__global__ void rms_norm(const float* x, const float* weight, float* out, int width, int rows,
                         float epsilon) {
    const int row = blockIdx.x;
    __shared__ float total;
    float sum = 0.0F;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const float value = x[static_cast<std::size_t>(row) * width + i];
        sum = fmaf(value, value, sum);
    }
    __shared__ float parts[32];
    const float warp = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) parts[threadIdx.x / 32] = warp;
    __syncthreads();
    if (threadIdx.x == 0) {
        float all = 0.0F;
        for (int warp_index = 0; warp_index < blockDim.x / 32; ++warp_index) all += parts[warp_index];
        total = rsqrtf(all / static_cast<float>(width) + epsilon);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const float value = x[static_cast<std::size_t>(row) * width + i];
        out[static_cast<std::size_t>(row) * width + i] = weight == nullptr ? value * total : value * total * weight[i];
    }
}

// The alpha-weighted mix of the four taps of one position, then RMSNorm with the
// layer's dflare weight (docs: "Feature mixing"). `tap_stride` is the distance
// between two taps: the runtime stores the taps slot-major ([5][rows][hidden]),
// a test may store them row-major.
__global__ void mix_norm(const std::uint16_t* taps, std::size_t tap_stride, const float* alpha,
                         const float* weight, float* out, int rows, float epsilon) {
    const int row = blockIdx.x;
    const std::uint16_t* base = taps + static_cast<std::size_t>(row) * kHidden;
    (void)rows;
    __shared__ float parts[32];
    float sum = 0.0F;
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
        float value = 0.0F;
        for (int tap = 0; tap < kTaps; ++tap) {
            value += alpha[tap] * bf16_to_float(base[static_cast<std::size_t>(tap) * tap_stride + i]);
        }
        sum = fmaf(value, value, sum);
    }
    const float warp = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) parts[threadIdx.x / 32] = warp;
    __syncthreads();
    __shared__ float scale;
    if (threadIdx.x == 0) {
        float all = 0.0F;
        for (int warp_index = 0; warp_index < blockDim.x / 32; ++warp_index) all += parts[warp_index];
        scale = rsqrtf(all / static_cast<float>(kHidden) + epsilon);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
        float value = 0.0F;
        for (int tap = 0; tap < kTaps; ++tap) {
            value += alpha[tap] * bf16_to_float(base[static_cast<std::size_t>(tap) * tap_stride + i]);
        }
        out[static_cast<std::size_t>(row) * kHidden + i] = value * scale * weight[i];
    }
}

// Neox RoPE at an absolute position, in place, pairing coordinate i with
// i + head_dim / 2, rounding the rotated pair to BF16 as the reference does.
__device__ void rope_rotate(float* head_values, int position, float theta) {
    const int i = threadIdx.x;
    if (i >= kHeadDim / 2) return;
    const double exponent = -2.0 * static_cast<double>(i) / static_cast<double>(kHeadDim);
    const float inverse = static_cast<float>(std::pow(static_cast<double>(theta), exponent));
    const float angle = static_cast<float>(position) * inverse;
    const float cosine = cosf(angle);
    const float sine = sinf(angle);
    const float first = head_values[i];
    const float second = head_values[i + kHeadDim / 2];
    head_values[i] = bf16_to_float(float_to_bf16(first * cosine - second * sine));
    head_values[i + kHeadDim / 2] = bf16_to_float(float_to_bf16(first * sine + second * cosine));
}

// One CTA per (row, head): the RMSNorm of that head's q or k, then RoPE.
__global__ void norm_rope_heads(float* values, int rows, int heads, const float* weight,
                                const int* positions, float epsilon, float theta) {
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    float* head_values = values + (static_cast<std::size_t>(row) * heads + head) * kHeadDim;
    __shared__ float parts[32];
    float sum = 0.0F;
    for (int i = threadIdx.x; i < kHeadDim; i += blockDim.x) sum = fmaf(head_values[i], head_values[i], sum);
    const float warp = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) parts[threadIdx.x / 32] = warp;
    __syncthreads();
    __shared__ float scale;
    if (threadIdx.x == 0) {
        float all = 0.0F;
        for (int warp_index = 0; warp_index < blockDim.x / 32; ++warp_index) all += parts[warp_index];
        scale = rsqrtf(all / static_cast<float>(kHeadDim) + epsilon);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kHeadDim; i += blockDim.x) {
        head_values[i] = bf16_to_float(float_to_bf16(head_values[i] * scale * weight[i]));
    }
    __syncthreads();
    rope_rotate(head_values, positions[row], theta);
}

// Context rows: the mixed feature, then k/v through the context projections,
// the k per-head norm and RoPE at the position, and the ring store. One CTA per
// row for the projections is too little parallelism at width 2304, so the
// projections run as batched matvecs and this kernel only does the norm, rope
// and store.
__global__ void ctx_store(std::uint16_t* keys, std::uint16_t* values, const float* k, const float* v,
                          const int* positions, int slots, const float* k_norm, float epsilon,
                          float theta) {
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    float* key = const_cast<float*>(k) + (static_cast<std::size_t>(row) * kKvHeads + head) * kHeadDim;
    float* value = const_cast<float*>(v) + (static_cast<std::size_t>(row) * kKvHeads + head) * kHeadDim;
    __shared__ float parts[32];
    float sum = 0.0F;
    for (int i = threadIdx.x; i < kHeadDim; i += blockDim.x) sum = fmaf(key[i], key[i], sum);
    const float warp = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) parts[threadIdx.x / 32] = warp;
    __syncthreads();
    __shared__ float scale;
    if (threadIdx.x == 0) {
        float all = 0.0F;
        for (int warp_index = 0; warp_index < blockDim.x / 32; ++warp_index) all += parts[warp_index];
        scale = rsqrtf(all / static_cast<float>(kHeadDim) + epsilon);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kHeadDim; i += blockDim.x) {
        key[i] = bf16_to_float(float_to_bf16(key[i] * scale * k_norm[i]));
    }
    __syncthreads();
    rope_rotate(key, positions[row], theta);
    // rope_rotate pairs coordinate i with i + head_dim / 2, so thread 64..127
    // stores a value another thread rotated: the store must wait for it. (Without
    // this barrier the context ring's upper half is a race, which is a per
    // coordinate error in every key the block's rows then attend to.)
    __syncthreads();
    const int position = positions[row];
    if (position < 0) return;
    const auto slot = static_cast<std::size_t>(position % slots);
    std::uint16_t* dst_k = keys + (slot * kKvHeads + head) * kHeadDim;
    std::uint16_t* dst_v = values + (slot * kKvHeads + head) * kHeadDim;
    for (int i = threadIdx.x; i < kHeadDim; i += blockDim.x) {
        dst_k[i] = float_to_bf16(key[i]);
        dst_v[i] = float_to_bf16(value[i]);
    }
}

// The context keys one block row may see. The local layers' window is smaller, so
// this only bounds the full layer: its scores live in shared memory, and a draft
// window of the last 4096 positions is what fits (16 KiB) without splitting the
// score pass. Drafts are verified, so a shorter window can only cost acceptance,
// never correctness: docs/models/inkling2-mtp.md ("The block").
constexpr int kBlockContextKeys = 4096;

// The block's attention: one CTA per (row, head). Every block row sees the same
// key set — the context positions the layer may see (the last `window` before the
// block on a local layer, the last kBlockContextKeys on the full one) followed by
// all `block` rows of the block itself (bidirectional, no causal mask).
__global__ void block_attention(const float* q, const std::uint16_t* ctx_k, const std::uint16_t* ctx_v,
                                int ctx_slots, int ctx_rows, const float* block_k,
                                const float* block_v, int position, int window, float* out) {
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int kv_head = head / (kHeads / kKvHeads);
    const float* query = q + (static_cast<std::size_t>(row) * kHeads + head) * kHeadDim;
    const int reach = window <= 0 ? kBlockContextKeys
                                      : (window < kBlockContextKeys ? window : kBlockContextKeys);
    const int first = position > reach ? position - reach : 0;
    const int context_keys = position - first;
    __shared__ float scores[kBlockContextKeys + kBlock];
    __shared__ float parts[32];
    const int keys = context_keys + kBlock;
    const float scale = rsqrtf(static_cast<float>(kHeadDim));
    for (int key = threadIdx.x; key < keys; key += blockDim.x) {
        float dot = 0.0F;
        if (key < context_keys) {
            const auto slot = static_cast<std::size_t>((first + key) % ctx_slots);
            const std::uint16_t* key_row = ctx_k + (slot * kKvHeads + kv_head) * kHeadDim;
            for (int i = 0; i < kHeadDim; ++i) dot = fmaf(query[i], bf16_to_float(key_row[i]), dot);
        } else {
            const float* key_row = block_k + (static_cast<std::size_t>(key - context_keys) * kKvHeads + kv_head) * kHeadDim;
            for (int i = 0; i < kHeadDim; ++i) dot = fmaf(query[i], key_row[i], dot);
        }
        scores[key] = dot * scale;
    }
    __syncthreads();
    // softmax: a maximum (not a sum), then the denominator.
    float largest = -INFINITY;
    for (int key = threadIdx.x; key < keys; key += blockDim.x) largest = fmaxf(largest, scores[key]);
    for (int step = 16; step > 0; step /= 2) {
        largest = fmaxf(largest, __shfl_down_sync(0xffffffffU, largest, step));
    }
    if ((threadIdx.x & 31) == 0) parts[threadIdx.x / 32] = largest;
    __syncthreads();
    __shared__ float row_max;
    if (threadIdx.x == 0) {
        float all = -INFINITY;
        for (int warp_index = 0; warp_index < blockDim.x / 32; ++warp_index) all = fmaxf(all, parts[warp_index]);
        row_max = all;
    }
    __syncthreads();
    float sum = 0.0F;
    for (int key = threadIdx.x; key < keys; key += blockDim.x) {
        scores[key] = expf(scores[key] - row_max);
        sum += scores[key];
    }
    const float total = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) parts[threadIdx.x / 32] = total;
    __syncthreads();
    __shared__ float denominator;
    if (threadIdx.x == 0) {
        float all = 0.0F;
        for (int warp_index = 0; warp_index < blockDim.x / 32; ++warp_index) all += parts[warp_index];
        denominator = all;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kHeadDim; i += blockDim.x) {
        float value = 0.0F;
        for (int key = 0; key < keys; ++key) {
            const std::uint16_t* value_row;
            if (key < context_keys) {
                const auto slot = static_cast<std::size_t>((first + key) % ctx_slots);
                value_row = ctx_v + (slot * kKvHeads + kv_head) * kHeadDim + i;
                value = fmaf(scores[key] / denominator, bf16_to_float(*value_row), value);
            } else {
                const float* row_values =
                    block_v + (static_cast<std::size_t>(key - context_keys) * kKvHeads + kv_head) * kHeadDim + i;
                value = fmaf(scores[key] / denominator, *row_values, value);
            }
        }
        out[(static_cast<std::size_t>(row) * kHeads + head) * kHeadDim + i] = value;
    }
}

// silu(gate) * up per row; the checkpoint keeps gate and up as two matrices, so
// this reads two buffers rather than one interleaved one.
__global__ void silu_mul(const float* gate, const float* up, float* out) {
    const int row = blockIdx.x;
    const int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= kIntermediate) return;
    const auto offset = static_cast<std::size_t>(row) * kIntermediate + i;
    out[offset] = (gate[offset] / (1.0F + expf(-gate[offset]))) * up[offset];
}

__global__ void add_rows(float* out, const float* a, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] += a[i];
}

// The Markov recurrence's gate, exactly the reference's BF16 rounding schedule.
__global__ void markov_gate(const float* raw, const float* state, float* new_state, float* latent) {
    const int i = threadIdx.x;
    const float gate_raw = bf16_to_float(float_to_bf16(raw[i]));
    const float candidate_raw = bf16_to_float(float_to_bf16(raw[kRank + i]));
    const float out_raw = bf16_to_float(float_to_bf16(raw[2 * kRank + i]));
    const float gate = bf16_to_float(float_to_bf16(1.0F / (1.0F + expf(-gate_raw))));
    const float keep = bf16_to_float(float_to_bf16(gate * state[i]));
    const float candidate = bf16_to_float(float_to_bf16(tanhf(candidate_raw)));
    const float blend = bf16_to_float(float_to_bf16(bf16_to_float(float_to_bf16(1.0F - gate)) * candidate));
    new_state[i] = bf16_to_float(float_to_bf16(keep + blend));
    latent[i] = bf16_to_float(float_to_bf16(tanhf(out_raw)));
}

// bias[v] = fold_bias[v] + sum_r latent[r] * fold[r][v], the reference's
// head(hidden_out(latent) + hidden_out.bias) with both halves folded. The fold
// is Q8_0 along the vocabulary: thread v reads its block's scale (all 32 lanes
// of a warp read the same one, so it broadcasts) and one int8.
__global__ void bias_gemv(const float* latent, const FoldBlock* fold, const float* fold_bias, float* bias,
                          int vocab, int blocks) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vocab) return;
    const auto block_index = static_cast<std::size_t>(v / kFoldBlock);
    const int lane = v & (kFoldBlock - 1);
    float sum = fold_bias[v];
    for (int r = 0; r < kRank; ++r) {
        const FoldBlock& block = fold[static_cast<std::size_t>(r) * blocks + block_index];
        sum = fmaf(latent[r], __half2float(__ushort_as_half(block.d)) * static_cast<float>(block.qs[lane]), sum);
    }
    bias[v] = sum;
}

// fold[r][v] = sum_h W_head[v][h] * hidden_out[r][h] over the Q8_0 head: the
// existing batched matvec writes y[row][columns], i.e. exactly this layout, in
// row batches of the decode width.
//
// The block's post-norm hidden rows are read back to the host as BF16.
__global__ void f32_to_bf16(const float* in, std::uint16_t* out, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) out[i] = float_to_bf16(in[i]);
}

// The fold is then quantized Q8_0 along the vocabulary (32 consecutive tokens
// per scale), the same way ggml quantizes a row: d = amax/127, q = round(x/d).
// One warp per block, one lane per token; tokens past the vocabulary are zero
// and the block's scale covers only the real ones.
__global__ void fold_to_q8_0(const float* in, FoldBlock* out, int vocab, int blocks) {
    const int row = blockIdx.y;
    const int b = blockIdx.x;
    const int lane = threadIdx.x & (kFoldBlock - 1);
    const int v = b * kFoldBlock + lane;
    const float x = v < vocab ? in[static_cast<std::size_t>(row) * vocab + v] : 0.0F;
    float amax = fabsf(x);
    for (int offset = kFoldBlock / 2; offset > 0; offset /= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, offset));
    }
    const float d = amax / 127.0F;
    FoldBlock& block = out[static_cast<std::size_t>(row) * blocks + b];
    if (lane == 0) block.d = __half_as_ushort(__float2half(d));
    const float inverse = d > 0.0F ? 1.0F / d : 0.0F;
    float q = rintf(x * inverse);
    q = fminf(fmaxf(q, -127.0F), 127.0F);
    block.qs[lane] = static_cast<std::int8_t>(q);
}

// The block's input rows: the anchor's target embedding, then masks.
__global__ void fill_block(float* x, const std::uint16_t* anchor, const std::uint16_t* mask_embed) {
    const int row = blockIdx.x;
    const std::uint16_t* source = row == 0 ? anchor : mask_embed;
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
        x[static_cast<std::size_t>(row) * kHidden + i] = bf16_to_float(source[i]);
    }
}

// The Markov head's per-step embedding of the previous token.
__global__ void gather_w1(const std::uint16_t* w1, const std::uint32_t* token, float* out) {
    const std::uint32_t id = *token;
    const std::uint16_t* row = w1 + static_cast<std::size_t>(id) * kRank;
    for (int i = threadIdx.x; i < kRank; i += blockDim.x) out[i] = bf16_to_float(row[i]);
}

// rnn_x[i] = [hidden row i, f_rnn] for the drafts' rows.
__global__ void fill_rnn_x(const float* hidden_rows, const float* f_rnn, float* out) {
    const int row = blockIdx.x;
    for (int i = threadIdx.x; i < 2 * kHidden; i += blockDim.x) {
        out[static_cast<std::size_t>(row) * 2 * kHidden + i] =
            i < kHidden ? hidden_rows[static_cast<std::size_t>(row) * kHidden + i] : f_rnn[i - kHidden];
    }
}

__global__ void add_rnn_bias(float* ctx_term, const float* bias, int rows) {
    const int row = blockIdx.x;
    for (int i = threadIdx.x; i < 3 * kRank; i += blockDim.x) {
        ctx_term[static_cast<std::size_t>(row) * 3 * kRank + i] += bias[i];
    }
}

// The step logits: softcap(base + bias) with the reference's rounding.
__global__ void step_logits(const float* base, const float* bias, float* out, int vocab, float softcap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vocab) return;
    out[i] = softcap * tanhf(bf16_to_float(float_to_bf16(base[i] + bias[i])) / softcap);
}

__global__ void argmax_row(const float* row, int vocab, std::uint32_t* token) {
    __shared__ float values[32];
    __shared__ int tokens[32];
    float best = -INFINITY;
    int best_token = 0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        if (row[i] > best || (row[i] == best && i < best_token)) {
            best = row[i];
            best_token = i;
        }
    }
    for (int step = 16; step > 0; step /= 2) {
        const float other = __shfl_down_sync(0xffffffffU, best, step);
        const int other_token = __shfl_down_sync(0xffffffffU, best_token, step);
        if (other > best || (other == best && other_token < best_token)) {
            best = other;
            best_token = other_token;
        }
    }
    const int warp = threadIdx.x / 32;
    if ((threadIdx.x & 31) == 0) {
        values[warp] = best;
        tokens[warp] = best_token;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float winner = values[0];
        int winner_token = tokens[0];
        for (int i = 1; i < static_cast<int>(blockDim.x) / 32; ++i) {
            if (values[i] > winner || (values[i] == winner && tokens[i] < winner_token)) {
                winner = values[i];
                winner_token = tokens[i];
            }
        }
        *token = static_cast<std::uint32_t>(winner_token);
    }
}

__global__ void set_token(std::uint32_t* token, std::uint32_t value) { *token = value; }

__global__ void upload_positions(int* positions, int start) {
    const int i = threadIdx.x;
    if (i < kBlock) positions[i] = start + i;
}

}  // namespace

// ---------------------------------------------------------------------------
// The object
// ---------------------------------------------------------------------------

struct MtpDevice::State {
    int device{};
    cudaStream_t stream{};
    int context{};
    int vocab{};
    int vocabulary{};      // unpadded vocabulary the drafts are drawn from
    std::size_t bytes{};   // every device allocation this object holds
    std::size_t ctx_bytes{};
    void* head{};
    double rope_theta{1.0e6};
    float epsilon{1.0e-6F};
    float softcap{30.0F};
    std::vector<void*> vram;

    // weights, always in their checkpoint precision (BF16) except the norms,
    // the fuse weights and the two rnn_proj halves, which the reference also
    // uses at FP32.
    float* fuse_alpha{};        // [(layers + 1) * taps]
    std::uint16_t* mask_embed{};  // [hidden]
    float* norm{};                // [hidden]
    struct LayerW {
        float* input_norm{};
        float* post_norm{};
        float* dflare_norm{};
        float* q_norm{};
        float* k_norm{};
        float* k_norm_ctx{};
        const void* q{};
        const void* k{};
        const void* v{};
        const void* o{};
        const void* k_ctx{};
        const void* v_ctx{};
        const void* gate{};
        const void* up{};
        const void* down{};
    };
    std::array<LayerW, kLayers> layer{};
    struct MarkovW {
        float* dflare_norm{};       // [hidden]
        const void* w1{};           // [padded_vocab][rank] BF16
        const void* rnn_hidden{};   // [3 * rank][2 * hidden] BF16 (rnn_proj's right half)
        const void* rnn_state{};    // [3 * rank][2 * rank] BF16 (its left half)
        float* rnn_bias{};          // [3 * rank]
        const void* hidden_out{};   // [hidden][rank] BF16
        float* hidden_out_bias{};   // [hidden]
        FoldBlock* fold{};          // [rank][fold_blocks] Q8_0 along the vocabulary
        float* fold_bias{};         // [vocab] FP32: the head applied to hidden_out.bias
        int fold_blocks{};          // Q8_0 blocks per rank row (vocab padded to 32)
    } markov;

    // Context K/V: one ring per layer, `slots` rows of [kv_heads][head_dim].
    std::uint16_t* ctx_keys{};
    std::uint16_t* ctx_values{};
    std::array<int, kLayers> slots{};
    std::array<std::size_t, kLayers> ctx_offset{};
    std::array<bool, kLayers> local{};

    // scratch
    float* x{};            // [block][hidden]
    float* normed{};       // [block][hidden]
    float* q{};            // [block][kQ]
    float* k{};            // [block][kKv]
    float* v{};            // [block][kKv]
    float* attn{};         // [block][kQ]
    float* proj{};         // [block][hidden] (or [block][intermediate])
    float* mlp{};          // [block][intermediate]
    float* up{};           // [block][intermediate]
    float* ctx_in{};       // [rows][hidden] mixed context feature
    float* ctx_k{};        // [rows][kKv]
    float* ctx_v{};        // [rows][kKv]
    float* head_rows{};    // [rows][hidden] f32 for the head matvec
    float* base{};         // [drafts][vocab]
    float* step{};         // [vocab]
    float* bias{};         // [vocab]
    float* latent{};       // [rank]
    float* state{};        // [rank]
    float* raw{};          // [3 * rank]
    float* ctx_term{};     // [drafts][3 * rank]
    float* rnn_u{};        // [drafts? one step at a time][2 * rank + ...]
    float* rnn_x{};        // [drafts][2 * hidden]
    std::uint16_t* hidden{};
    int* positions{};
    std::uint32_t* token{};
    std::vector<std::int32_t> position_host;
    std::vector<std::uint32_t> token_host;

    template <typename T>
    bool alloc(T*& out, std::size_t count, std::string& error) {
        if (count == 0) {
            out = nullptr;
            return true;
        }
        vram.push_back(nullptr);
        if (cudaMalloc(&vram.back(), count * sizeof(T)) != cudaSuccess) {
            std::size_t free_bytes = 0;
            std::size_t total_bytes = 0;
            const cudaError_t status = cudaGetLastError();
            (void)cudaMemGetInfo(&free_bytes, &total_bytes);
            int current = -1;
            (void)cudaGetDevice(&current);
            error = "Inkling 2 drafter: device allocation failed (" + std::to_string(count) + " x " +
                    std::to_string(sizeof(T)) + " B: " + cudaGetErrorString(status) + "; " +
                    std::to_string(free_bytes >> 20) + " MiB free of " + std::to_string(total_bytes >> 20) +
                    " MiB on device " + std::to_string(current) + ", state device " +
                    std::to_string(device) + ")";
            vram.pop_back();
            return false;
        }
        out = static_cast<T*>(vram.back());
        bytes += count * sizeof(T);
        return true;
    }

    // Load-time uploads are synchronous: their sources are local staging buffers
    // that die with the caller, and a pending asynchronous copy out of pageable
    // memory is allowed to be read after they are gone.
    template <typename T>
    bool upload(T*& out, const void* source, std::size_t count, std::string& error) {
        if (!alloc(out, count, error)) return false;
        return ok(cudaMemcpy(out, source, count * sizeof(T), cudaMemcpyHostToDevice), "upload", error);
    }

    ~State() {
        for (void* pointer : vram) {
            if (pointer) (void)cudaFree(pointer);
        }
    }
};

namespace {

// BF16 payload -> the FP32 value of one word.
float bf16_word(const std::byte* bytes, std::size_t index) {
    std::uint16_t word{};
    std::memcpy(&word, bytes + index * 2U, sizeof(word));
    const std::uint32_t bits = static_cast<std::uint32_t>(word) << 16;
    float value{};
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

}  // namespace

MtpDevice::MtpDevice() = default;
MtpDevice::~MtpDevice() = default;

int MtpDevice::count() noexcept {
    int devices = 0;
    return cudaGetDeviceCount(&devices) == cudaSuccess ? devices : 0;
}

bool MtpDevice::initialize(const MtpCheckpoint& checkpoint, const void* head_q8, int vocab,
                           int context, void* stream, std::string& error) {
    if (state_) {
        error = "Inkling 2 drafter: already initialized";
        return false;
    }
    const MtpGeometry& g = checkpoint.geometry;
    if (head_q8 == nullptr || vocab <= 0 || vocab > g.padded_vocab || context <= 0) {
        error = "Inkling 2 drafter: invalid head, vocabulary or context";
        return false;
    }
    auto s = std::make_unique<State>();
    s->stream = static_cast<cudaStream_t>(stream);
    s->vocab = vocab;
    s->context = context;
    s->vocabulary = vocab;
    s->head = const_cast<void*>(head_q8);
    s->rope_theta = g.rope_theta;
    s->epsilon = g.epsilon;
    s->softcap = g.softcap;
    if (!ok(cudaGetDevice(&s->device), "select device", error)) return false;

    const auto payload = [&](const char* name) -> const std::vector<std::byte>& {
        const auto* tensor = checkpoint.find(name);
        static const std::vector<std::byte> empty;
        return tensor == nullptr ? empty : tensor->bytes;
    };
    // The 27 attention and MLP projections ship as Q8_0: at the checkpoint's
    // BF16 they are 490 MiB, and every one of those bytes comes out of the
    // expert arena. Unsloth ships the same choice (worst relative row error
    // 0.62%, the same accept rate in their measurements).
    const auto matrix = [&](const char* name, int rows, int k, const void*& out) {
        std::byte* raw{};
        const auto& source = payload(name);
        if (source.size() != static_cast<std::size_t>(rows) * static_cast<std::size_t>(k) * 2U) {
            error = "Inkling 2 drafter: " + std::string(name) + " is not the shape the drafter needs";
            return false;
        }
        const auto packed = mtp_quantize_q8_0(source, rows, k);
        if (!s->upload(raw, packed.data(), packed.size(), error)) return false;
        out = raw;
        return true;
    };
    // A BF16 tensor that stays BF16 (the Markov head keeps the checkpoint's
    // precision, as it does in the reference).
    const auto bf16_matrix = [&](const char* name, const void*& out) {
        std::byte* raw{};
        if (!s->upload(raw, payload(name).data(), payload(name).size(), error)) return false;
        out = raw;
        return true;
    };
    // A BF16 norm becomes FP32, which is what the reference normalizes with.
    const auto norm = [&](const char* name, float*& out, std::size_t count) {
        const auto& bytes = payload(name);
        std::vector<float> staging(count, 0.0F);
        for (std::size_t i = 0; i < count; ++i) staging[i] = bf16_word(bytes.data(), i);
        return s->upload(out, staging.data(), count, error);
    };
    // rnn_proj is [3 * rank][2 * rank + 2 * hidden]; the reference reads its two
    // halves separately, so they are copied out contiguous.
    {
        const auto& bytes = payload("markov_head.rnn_proj.weight");
        const std::size_t row = 2U * kRank + 2U * kHidden;
        std::vector<std::byte> left(3U * kRank * 2U * kRank * 2U);
        std::vector<std::byte> right(3U * kRank * 2U * kHidden * 2U);
        for (std::size_t r = 0; r < 3U * kRank; ++r) {
            std::memcpy(left.data() + r * 2U * kRank * 2U, bytes.data() + r * row * 2U, 2U * kRank * 2U);
            std::memcpy(right.data() + r * 2U * kHidden * 2U, bytes.data() + (r * row + 2U * kRank) * 2U,
                        2U * kHidden * 2U);
        }
        std::uint16_t* state_half{};
        std::uint16_t* hidden_half{};
        if (!s->upload(state_half, left.data(), left.size() / 2U, error) ||
            !s->upload(hidden_half, right.data(), right.size() / 2U, error)) {
            return false;
        }
        s->markov.rnn_state = state_half;
        s->markov.rnn_hidden = hidden_half;
    }
    // fuse_alpha = softmax over the taps of every fuse row.
    {
        const auto& bytes = payload("fuse_weight");
        std::vector<float> alpha(static_cast<std::size_t>(kLayers + 1) * kTaps, 0.0F);
        for (int row = 0; row < kLayers + 1; ++row) {
            float maximum = -std::numeric_limits<float>::infinity();
            for (int tap = 0; tap < kTaps; ++tap) maximum = std::max(maximum, bf16_word(bytes.data(), static_cast<std::size_t>(row) * kTaps + tap));
            float total = 0.0F;
            for (int tap = 0; tap < kTaps; ++tap) {
                const float value = std::exp(bf16_word(bytes.data(), static_cast<std::size_t>(row) * kTaps + tap) - maximum);
                alpha[static_cast<std::size_t>(row) * kTaps + tap] = value;
                total += value;
            }
            for (int tap = 0; tap < kTaps; ++tap) alpha[static_cast<std::size_t>(row) * kTaps + tap] /= total;
        }
        if (!s->upload(s->fuse_alpha, alpha.data(), alpha.size(), error)) return false;
    }
    {
        const auto& bytes = payload("mask_embed");
        std::vector<std::byte> staging = bytes;
        if (!s->upload(s->mask_embed, staging.data(), kHidden, error)) return false;
    }
    if (!norm("norm.weight", s->norm, kHidden)) return false;
    for (int layer = 0; layer < kLayers; ++layer) {
        auto& w = s->layer[static_cast<std::size_t>(layer)];
        const std::string prefix = "layers." + std::to_string(layer) + ".self_attn.";
        const std::string base = "layers." + std::to_string(layer) + ".";
        if (!norm((base + "input_layernorm.weight").c_str(), w.input_norm, kHidden) ||
            !norm((base + "post_attention_layernorm.weight").c_str(), w.post_norm, kHidden) ||
            !norm((base + "dflare_norm.weight").c_str(), w.dflare_norm, kHidden) ||
            !norm((prefix + "q_norm.weight").c_str(), w.q_norm, kHeadDim) ||
            !norm((prefix + "k_norm.weight").c_str(), w.k_norm, kHeadDim) ||
            !norm((prefix + "k_norm_ctx.weight").c_str(), w.k_norm_ctx, kHeadDim)) {
            return false;
        }
        if (!matrix((prefix + "q_proj.weight").c_str(), kQ, kHidden, w.q) ||
            !matrix((prefix + "k_proj.weight").c_str(), kKv, kHidden, w.k) ||
            !matrix((prefix + "v_proj.weight").c_str(), kKv, kHidden, w.v) ||
            !matrix((prefix + "o_proj.weight").c_str(), kHidden, kQ, w.o) ||
            !matrix((prefix + "k_proj_ctx.weight").c_str(), kKv, kHidden, w.k_ctx) ||
            !matrix((prefix + "v_proj_ctx.weight").c_str(), kKv, kHidden, w.v_ctx) ||
            !matrix((base + "mlp.gate_proj.weight").c_str(), kIntermediate, kHidden, w.gate) ||
            !matrix((base + "mlp.up_proj.weight").c_str(), kIntermediate, kHidden, w.up) ||
            !matrix((base + "mlp.down_proj.weight").c_str(), kHidden, kIntermediate, w.down)) {
            return false;
        }
        s->local[static_cast<std::size_t>(layer)] = g.local(layer);
    }
    if (!norm("markov_head.dflare_norm.weight", s->markov.dflare_norm, kHidden) ||
        !norm("markov_head.rnn_proj.bias", s->markov.rnn_bias, 3U * kRank) ||
        !norm("markov_head.hidden_out.bias", s->markov.hidden_out_bias, kHidden)) {
        return false;
    }
    if (!bf16_matrix("markov_head.markov_w1.weight", s->markov.w1) ||
        !bf16_matrix("markov_head.hidden_out.weight", s->markov.hidden_out)) {
        return false;
    }
    // The fold: rank rows of the target head's columns, one batched matvec call
    // per eight rank rows (the matvec's decode width), converted to BF16.
    {
        std::vector<float> hidden_out(kHidden * kRank, 0.0F);
        const auto& bytes = payload("markov_head.hidden_out.weight");
        for (std::size_t i = 0; i < hidden_out.size(); ++i) hidden_out[i] = bf16_word(bytes.data(), i);
        float* rank_rows{};
        float* fold_f32{};
        if (!s->upload(rank_rows, hidden_out.data(), hidden_out.size(), error)) return false;
        // The fold is built in FP32 and rounded once to BF16, exactly as the
        // reference folds it; the FP32 copy is scratch.
        if (!s->alloc(fold_f32, static_cast<std::size_t>(kRank) * vocab, error)) return false;
        for (int start = 0; start < kRank; start += kMaxRows) {
            const int rows = std::min(kMaxRows, kRank - start);
            if (!ggml_q8_0_matvec_device(s->head, vocab, kHidden, rank_rows + static_cast<std::size_t>(start) * kHidden,
                                         rows, fold_f32 + static_cast<std::size_t>(start) * vocab, s->stream, error)) {
                return false;
            }
        }
        // Q8_0 needs whole 32-token blocks, so the fold's row is padded: the
        // vocabulary (200058 rows) is not a multiple of 32, and the padding is
        // zero, which the quantizer's amax then ignores.
        s->markov.fold_blocks = (vocab + kFoldBlock - 1) / kFoldBlock;
        if (!s->alloc(s->markov.fold, static_cast<std::size_t>(kRank) *
                                           static_cast<std::size_t>(s->markov.fold_blocks), error) ||
            !ok(cudaGetLastError(), "fold buffers", error)) {
            return false;
        }
        fold_to_q8_0<<<dim3(static_cast<unsigned>(s->markov.fold_blocks), kRank), kFoldBlock, 0, s->stream>>>(
            fold_f32, s->markov.fold, vocab, s->markov.fold_blocks);
        if (!ok(cudaGetLastError(), "fold conversion", error) ||
            !ok(cudaStreamSynchronize(s->stream), "wait for the fold", error)) {
            return false;
        }
        // The bias half of the fold: the head applied to hidden_out.bias, one
        // matvec row.
        if (!s->alloc(s->markov.fold_bias, static_cast<std::size_t>(vocab), error)) return false;
        std::vector<float> bias_row(kHidden, 0.0F);
        const auto& bias_payload = payload("markov_head.hidden_out.bias");
        for (std::size_t i = 0; i < bias_row.size(); ++i) bias_row[i] = bf16_word(bias_payload.data(), i);
        float* bias_source{};
        if (!s->upload(bias_source, bias_row.data(), bias_row.size(), error)) return false;
        if (!ggml_q8_0_matvec_device(s->head, vocab, kHidden, bias_source, 1, s->markov.fold_bias, s->stream,
                                     error)) {
            return false;
        }
        // rank_rows, fold_f32 and the bias row are dead once the BF16 fold and
        // its bias exist. They are freed here and dropped from `vram` so the
        // destructor does not free them a second time.
        std::array<void*, 3> dead{};
        int dead_count = 0;
        dead[dead_count++] = rank_rows;
        dead[dead_count++] = fold_f32;
        dead[dead_count++] = bias_source;
        for (int i = 0; i < dead_count; ++i) {
            (void)cudaFree(dead[static_cast<std::size_t>(i)]);
            for (auto& pointer : s->vram) {
                if (pointer == dead[static_cast<std::size_t>(i)]) pointer = nullptr;
            }
        }
    }
    // Context K/V rings: the local layers keep the window, the full layer the
    // whole context.
    {
        std::size_t offset = 0;
        std::size_t total = 0;
        for (int layer = 0; layer < kLayers; ++layer) {
            s->slots[static_cast<std::size_t>(layer)] =
                s->local[static_cast<std::size_t>(layer)] ? std::min(context, 1024) : context;
            s->ctx_offset[static_cast<std::size_t>(layer)] = offset;
            offset += static_cast<std::size_t>(s->slots[static_cast<std::size_t>(layer)]) * kKv;
        }
        total = offset;
        s->ctx_bytes = total * sizeof(std::uint16_t);
        if (!s->alloc(s->ctx_keys, total, error) || !s->alloc(s->ctx_values, total, error)) return false;
        if (!ok(cudaMemsetAsync(s->ctx_keys, 0, total * sizeof(std::uint16_t), s->stream), "clear context", error) ||
            !ok(cudaMemsetAsync(s->ctx_values, 0, total * sizeof(std::uint16_t), s->stream), "clear context", error)) {
            return false;
        }
    }
    // scratch
    if (!s->alloc(s->x, static_cast<std::size_t>(kBlock) * kHidden, error) ||
        !s->alloc(s->normed, static_cast<std::size_t>(kBlock) * kHidden, error) ||
        !s->alloc(s->q, static_cast<std::size_t>(kBlock) * kQ, error) ||
        !s->alloc(s->k, static_cast<std::size_t>(kBlock) * kKv, error) ||
        !s->alloc(s->v, static_cast<std::size_t>(kBlock) * kKv, error) ||
        !s->alloc(s->attn, static_cast<std::size_t>(kBlock) * kQ, error) ||
        !s->alloc(s->proj, static_cast<std::size_t>(kBlock) * kHidden, error) ||
        !s->alloc(s->mlp, static_cast<std::size_t>(kBlock) * kIntermediate, error) ||
        !s->alloc(s->up, static_cast<std::size_t>(kBlock) * kIntermediate, error) ||
        !s->alloc(s->ctx_in, static_cast<std::size_t>(kMaxRows) * kHidden, error) ||
        !s->alloc(s->ctx_k, static_cast<std::size_t>(kMaxRows) * kKv, error) ||
        !s->alloc(s->ctx_v, static_cast<std::size_t>(kMaxRows) * kKv, error) ||
        !s->alloc(s->base, static_cast<std::size_t>(kDrafts) * vocab, error) ||
        !s->alloc(s->step, static_cast<std::size_t>(vocab), error) ||
        !s->alloc(s->bias, static_cast<std::size_t>(vocab), error) ||
        !s->alloc(s->latent, kRank, error) ||
        !s->alloc(s->state, kRank, error) ||
        !s->alloc(s->raw, 3U * kRank, error) ||
        !s->alloc(s->ctx_term, static_cast<std::size_t>(kDrafts) * 3U * kRank, error) ||
        !s->alloc(s->rnn_u, 2U * kRank, error) ||
        !s->alloc(s->rnn_x, static_cast<std::size_t>(kDrafts) * 2U * kHidden, error) ||
        !s->alloc(s->hidden, static_cast<std::size_t>(kBlock) * kHidden, error) ||
        !s->alloc(s->positions, kBlock, error) ||
        !s->alloc(s->token, 1U, error)) {
        return false;
    }
    s->position_host.assign(kBlock, 0);
    s->token_host.assign(1, 0);
    if (!ok(cudaStreamSynchronize(s->stream), "wait for the drafter upload", error)) return false;
    state_ = std::move(s);
    return true;
}


namespace {

// One Q8_0 matrix-vector product on the drafter's stream: the same batched
// matvec the target's projections use, so a row of the drafter keeps that
// kernel's arithmetic.
bool matvec(const void* weights, int rows, int k, const float* x, int m, float* y, cudaStream_t stream,
            std::string& error) {
    return ggml_q8_0_matvec_device(weights, rows, k, x, m, y, stream, error);
}

}  // namespace

bool MtpDevice::reset(std::string& error) {
    if (!state_) {
        error = "Inkling 2 drafter is not initialized";
        return false;
    }
    auto& s = *state_;
    const std::size_t total = s.ctx_bytes / sizeof(std::uint16_t);
    return ok(cudaMemsetAsync(s.ctx_keys, 0, s.ctx_bytes, s.stream), "clear context", error) &&
           ok(cudaMemsetAsync(s.ctx_values, 0, s.ctx_bytes, s.stream), "clear context", error) &&
           total > 0;
}

bool MtpDevice::write_context(int position, int rows, const std::uint16_t* taps, std::size_t tap_stride,
                              std::string& error) {
    if (!state_) {
        error = "Inkling 2 drafter is not initialized";
        return false;
    }
    auto& s = *state_;
    if (rows < 1 || position < 0 || position + rows > s.context || taps == nullptr) {
        error = "Inkling 2 drafter: invalid context rows or position";
        return false;
    }
    // The projection scratch holds kMaxRows rows, so a whole prefill page is
    // projected in batches of that many.
    for (int start = 0; start < rows; start += kMaxRows) {
        const int batch = std::min(kMaxRows, rows - start);
        upload_positions<<<1, 32, 0, s.stream>>>(s.positions, position + start);
        for (int layer = 0; layer < kLayers; ++layer) {
            const auto& w = s.layer[static_cast<std::size_t>(layer)];
            // Tap t of row r is at taps[t * tap_stride + r * hidden]: the runtime
            // keeps the taps slot-major, so a page's rows are consecutive inside
            // each slot and one tap slot covers the whole page.
            const auto* base = taps + static_cast<std::size_t>(start) * kHidden;
            mix_norm<<<batch, kThreads, 0, s.stream>>>(
                base, tap_stride, s.fuse_alpha + static_cast<std::size_t>(layer) * kTaps, w.dflare_norm,
                s.ctx_in, batch, s.epsilon);
            if (!ok(cudaGetLastError(), "context mix", error) ||
                !matvec(w.k_ctx, kKv, kHidden, s.ctx_in, batch, s.ctx_k, s.stream, error) ||
                !matvec(w.v_ctx, kKv, kHidden, s.ctx_in, batch, s.ctx_v, s.stream, error)) {
                return false;
            }
            ctx_store<<<dim3(batch, kKvHeads), 128, 0, s.stream>>>(
                s.ctx_keys + s.ctx_offset[static_cast<std::size_t>(layer)],
                s.ctx_values + s.ctx_offset[static_cast<std::size_t>(layer)], s.ctx_k, s.ctx_v, s.positions,
                s.slots[static_cast<std::size_t>(layer)], w.k_norm_ctx, s.epsilon,
                static_cast<float>(s.rope_theta));
            if (!ok(cudaGetLastError(), "context store", error)) return false;
        }
    }
    return true;
}

bool MtpDevice::compute_f_rnn(const std::uint16_t* taps, std::size_t tap_stride, float* f_rnn,
                              std::string& error) {
    if (!state_ || taps == nullptr || f_rnn == nullptr) {
        error = "Inkling 2 drafter is not initialized";
        return false;
    }
    auto& s = *state_;
    mix_norm<<<1, kThreads, 0, s.stream>>>(taps, tap_stride,
                                          s.fuse_alpha + static_cast<std::size_t>(kLayers) * kTaps,
                                          s.markov.dflare_norm, f_rnn, 1, s.epsilon);
    return ok(cudaGetLastError(), "markov context", error);
}

bool MtpDevice::draft_block(int position, std::uint32_t anchor, const std::uint16_t* anchor_embedding,
                            const float* f_rnn, int count, std::uint32_t* drafts, float* logits,
                            std::string& error) {
    if (!state_ || anchor_embedding == nullptr || f_rnn == nullptr || drafts == nullptr) {
        error = "Inkling 2 drafter: invalid block arguments";
        return false;
    }
    auto& s = *state_;
    if (count < 1 || count > kDrafts) {
        error = "Inkling 2 drafter: a block proposes between 1 and " + std::to_string(kDrafts) + " drafts";
        return false;
    }
    if (position < 0 || position + kBlock > s.context || static_cast<int>(anchor) >= s.vocabulary) {
        error = "Inkling 2 drafter: block exceeds the context or names an unknown token";
        return false;
    }
    upload_positions<<<1, 32, 0, s.stream>>>(s.positions, position);
    fill_block<<<kBlock, kThreads, 0, s.stream>>>(s.x, anchor_embedding, s.mask_embed);
    if (!ok(cudaGetLastError(), "block input", error)) return false;
    for (int layer = 0; layer < kLayers; ++layer) {
        const auto& w = s.layer[static_cast<std::size_t>(layer)];
        rms_norm<<<kBlock, kThreads, 0, s.stream>>>(s.x, w.input_norm, s.normed, kHidden, kBlock, s.epsilon);
        if (!ok(cudaGetLastError(), "block norm", error) ||
            !matvec(w.q, kQ, kHidden, s.normed, kBlock, s.q, s.stream, error) ||
            !matvec(w.k, kKv, kHidden, s.normed, kBlock, s.k, s.stream, error) ||
            !matvec(w.v, kKv, kHidden, s.normed, kBlock, s.v, s.stream, error)) {
            return false;
        }
        norm_rope_heads<<<dim3(kBlock, kHeads), 128, 0, s.stream>>>(s.q, kBlock, kHeads, w.q_norm, s.positions,
                                                                   s.epsilon, static_cast<float>(s.rope_theta));
        norm_rope_heads<<<dim3(kBlock, kKvHeads), 128, 0, s.stream>>>(s.k, kBlock, kKvHeads, w.k_norm, s.positions,
                                                                    s.epsilon, static_cast<float>(s.rope_theta));
        if (!ok(cudaGetLastError(), "block qk", error)) return false;
        const int window = s.local[static_cast<std::size_t>(layer)] ? 1024 : 0;
        block_attention<<<dim3(kBlock, kHeads), 128, 0, s.stream>>>(
            s.q, s.ctx_keys + s.ctx_offset[static_cast<std::size_t>(layer)],
            s.ctx_values + s.ctx_offset[static_cast<std::size_t>(layer)],
            s.slots[static_cast<std::size_t>(layer)], position, s.k, s.v, position, window, s.attn);
        if (!ok(cudaGetLastError(), "block attention", error) ||
            !matvec(w.o, kHidden, kQ, s.attn, kBlock, s.proj, s.stream, error)) {
            return false;
        }
        add_rows<<<(kBlock * kHidden + 255) / 256, 256, 0, s.stream>>>(s.x, s.proj, kBlock * kHidden);
        rms_norm<<<kBlock, kThreads, 0, s.stream>>>(s.x, w.post_norm, s.normed, kHidden, kBlock, s.epsilon);
        if (!ok(cudaGetLastError(), "block post norm", error) ||
            !matvec(w.gate, kIntermediate, kHidden, s.normed, kBlock, s.mlp, s.stream, error) ||
            !matvec(w.up, kIntermediate, kHidden, s.normed, kBlock, s.up, s.stream, error)) {
            return false;
        }
        silu_mul<<<dim3(kBlock, (kIntermediate + 255) / 256), 256, 0, s.stream>>>(s.mlp, s.up, s.up);
        if (!ok(cudaGetLastError(), "block mlp", error) ||
            !matvec(w.down, kHidden, kIntermediate, s.up, kBlock, s.proj, s.stream, error)) {
            return false;
        }
        add_rows<<<(kBlock * kHidden + 255) / 256, 256, 0, s.stream>>>(s.x, s.proj, kBlock * kHidden);
        if (!ok(cudaGetLastError(), "block residual", error)) return false;
    }
    rms_norm<<<kBlock, kThreads, 0, s.stream>>>(s.x, s.norm, s.normed, kHidden, kBlock, s.epsilon);
    f32_to_bf16<<<(kBlock * kHidden + 255) / 256, 256, 0, s.stream>>>(s.normed, s.hidden, kBlock * kHidden);
    if (!ok(cudaGetLastError(), "block final norm", error)) return false;
    // Base logits for the drafts' rows (1..7) through the target's head, one
    // matvec call so the head is read once.
    if (!ggml_q8_0_matvec_device(s.head, s.vocab, kHidden, s.normed + kHidden, count, s.base, s.stream, error)) {
        return false;
    }
    fill_rnn_x<<<count, kThreads, 0, s.stream>>>(s.normed + kHidden, f_rnn, s.rnn_x);
    if (!ok(cudaGetLastError(), "markov inputs", error) ||
        !matvec(s.markov.rnn_hidden, 3U * kRank, 2U * kHidden, s.rnn_x, count, s.ctx_term, s.stream, error)) {
        return false;
    }
    add_rnn_bias<<<count, 128, 0, s.stream>>>(s.ctx_term, s.markov.rnn_bias, count);
    set_token<<<1, 1, 0, s.stream>>>(s.token, anchor);
    if (!ok(cudaGetLastError(), "markov context bias", error) ||
        !ok(cudaMemsetAsync(s.state, 0, kRank * sizeof(float), s.stream), "clear markov state", error)) {
        return false;
    }
    for (int step = 0; step < count; ++step) {
        gather_w1<<<1, 128, 0, s.stream>>>(static_cast<const std::uint16_t*>(s.markov.w1), s.token,
                                          s.rnn_u + kRank);
        if (!ok(cudaGetLastError(), "markov embedding", error) ||
            !ok(cudaMemcpyAsync(s.rnn_u, s.state, kRank * sizeof(float), cudaMemcpyDeviceToDevice, s.stream),
                "markov state copy", error) ||
            !matvec(s.markov.rnn_state, 3U * kRank, 2U * kRank, s.rnn_u, 1, s.raw, s.stream, error)) {
            return false;
        }
        add_rows<<<(3 * kRank + 255) / 256, 256, 0, s.stream>>>(
            s.raw, s.ctx_term + static_cast<std::size_t>(step) * 3U * kRank, 3 * kRank);
        markov_gate<<<1, kRank, 0, s.stream>>>(s.raw, s.state, s.state, s.latent);
        bias_gemv<<<(s.vocab + 255) / 256, 256, 0, s.stream>>>(s.latent, s.markov.fold, s.markov.fold_bias,
                                                             s.bias, s.vocab, s.markov.fold_blocks);
        step_logits<<<(s.vocab + 255) / 256, 256, 0, s.stream>>>(
            s.base + static_cast<std::size_t>(step) * s.vocab, s.bias, s.step, s.vocab, s.softcap);
        argmax_row<<<1, 256, 0, s.stream>>>(s.step, s.vocab, s.token);
        if (!ok(cudaGetLastError(), "step logits", error)) return false;
        if (logits != nullptr &&
            !ok(cudaMemcpyAsync(logits + static_cast<std::size_t>(step) * s.vocab, s.step,
                                static_cast<std::size_t>(s.vocab) * sizeof(float), cudaMemcpyDeviceToHost,
                                s.stream), "read step logits", error)) {
            return false;
        }
        if (!ok(cudaMemcpyAsync(drafts + step, s.token, sizeof(std::uint32_t), cudaMemcpyDeviceToHost, s.stream),
                "read draft token", error)) {
            return false;
        }
    }
    return ok(cudaStreamSynchronize(s.stream), "wait for the block", error);
}

bool MtpDevice::read_hidden(std::uint16_t* out, std::size_t elements, std::string& error) {
    if (!state_ || out == nullptr || elements < static_cast<std::size_t>(kBlock) * kHidden) {
        error = "Inkling 2 drafter: invalid hidden read";
        return false;
    }
    return ok(cudaMemcpyAsync(out, state_->hidden, static_cast<std::size_t>(kBlock) * kHidden * sizeof(std::uint16_t),
                              cudaMemcpyDeviceToHost, state_->stream), "read hidden", error) &&
           ok(cudaStreamSynchronize(state_->stream), "wait for hidden", error);
}

std::size_t MtpDevice::vram_bytes() const noexcept { return state_ ? state_->bytes : 0; }

}  // namespace strata::inkling2
