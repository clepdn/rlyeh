#pragma once

// Device seam for the Qwen4-Exp (Qwen3.8-Flash-Next) runtime.
//
// Every model-arithmetic operation of the forward pass is declared here and
// executes on the GPU. The host side of the runtime only moves bytes
// (checkpoint reads, host->device copies of expert blobs and n-gram rows) and
// makes scheduling decisions from device-produced routing. There is no host
// arithmetic fallback: a build without CUDA links the stub, whose every entry
// point reports that CUDA is unavailable.
//
// The header is CUDA-free on purpose so the runtime translation unit builds
// with the host compiler. Streams and events are opaque handles.

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::qwen4exp::dev {

using Stream = void*;
using Event = void*;

[[nodiscard]] bool available() noexcept;
[[nodiscard]] int device_count() noexcept;  // visible CUDA devices (0 without CUDA)
// Selects the device and verifies its compute capability is one this file was
// compiled for. Returns false and fills `error` otherwise.
[[nodiscard]] bool initialize(int device, std::string& error);
[[nodiscard]] std::string last_error();
[[nodiscard]] bool check(std::string& error);  // sticky/async error probe

void* device_alloc(std::size_t bytes);  // nullptr on failure
void device_free(void* pointer) noexcept;
void* host_alloc_pinned(std::size_t bytes);  // nullptr on failure
void host_free_pinned(void* pointer) noexcept;
void device_memory(std::size_t& free_bytes, std::size_t& total_bytes) noexcept;

Stream stream_create();
// priority: 0 = normal, larger = more urgent (mapped onto the device range)
Stream stream_create_priority(int urgency);
void stream_destroy(Stream stream) noexcept;
bool stream_synchronize(Stream stream);
Event event_create();
void event_destroy(Event event) noexcept;
void event_record(Event event, Stream stream);
void stream_wait_event(Stream stream, Event event);
bool event_synchronize(Event event);
bool event_query(Event event);  // true when complete
float event_elapsed_ms(Event start, Event end);

bool copy_h2d(void* device, const void* host, std::size_t bytes, Stream stream);
bool copy_d2h(void* host, const void* device, std::size_t bytes, Stream stream);
bool copy_d2d(void* destination, const void* source, std::size_t bytes, Stream stream);
bool memset_async(void* device, int value, std::size_t bytes, Stream stream);

// ---------------------------------------------------------------- linears --
enum class WeightKind : std::uint8_t {
    // E4M3 payload [N,K] with one E8M0 exponent byte per 32 columns (MXFP8).
    Mxfp8,
    // BF16 payload [N,K].
    Bf16,
    // E2M1 nibble pairs [N,K/2] (low nibble first) with one E4M3 scale per 16
    // columns and one FP32 global multiplier (NVFP4, modelopt convention:
    // w = e2m1 * e4m3 * global).
    Nvfp4,
};

struct Linear {
    WeightKind kind{WeightKind::Bf16};
    int rows{};      // N (output features)
    int columns{};   // K (input features)
    const std::uint8_t* weight{};
    const std::uint8_t* scale{};
    float global_scale{1.0F};
};

// y[m, n] (+)= sum_k x[m, k] * W[n, k] for m < tokens. FP32 activations,
// FP32 accumulation; the weight is decoded in registers from its stored form.
void linear(const Linear& weight, const float* x, int ldx, float* y, int ldy,
            int tokens, bool accumulate, Stream stream);

// ------------------------------------------------------------ elementwise --
// dst[m, r*D + d] = bf16(src[m, d]) for r < repeats.
void bf16_rows_to_f32(const std::uint16_t* source, float* destination, int tokens,
                      int dimension, int repeats, Stream stream);
enum class NormWeight : std::uint8_t { F32, Bf16 };
// Grouped RMSNorm over `groups` contiguous groups of `dimension` per row.
// one_plus selects y = x*rsqrt(mean(x^2)+eps)*(1+w) (Qwen4ExpTextRMSNorm) vs
// the plain y = ...*w (RMSNormGated's normalization stage).
void rms_norm(const float* x, int ldx, float* y, int ldy, const void* weight,
              NormWeight weight_kind, bool one_plus, int tokens, int groups,
              int dimension, float eps, Stream stream);
// x = silu(x * pre_scale) in place over [tokens, width] with leading dim ld.
void silu_scaled(float* x, int ld, int tokens, int width, float pre_scale, Stream stream);
// Hyper-connection read: mixed[m,d] = mean_s sigmoid(up[m,s*D+d]) * normed[m,s*D+d]
void hc_mix(const float* up, const float* normed, float* mixed, int tokens,
            int dimension, int streams, Stream stream);
// injection[m, s] = 2 * sigmoid(raw[m, s] / streams)
void hc_injection(float* raw, int tokens, int streams, Stream stream);
// hidden[m, s*D+d] += block[m, d] * injection[m, s]
void hc_combine(float* hidden, const float* block, const float* injection,
                int tokens, int dimension, int streams, Stream stream);

// -------------------------------------------------------- gated deltanet --
// Causal depthwise conv (kernel 4) over x[tokens, channels] in place, with a
// persistent [channels, 3] state of the previous raw inputs; applies SiLU.
void gdn_conv(float* x, int ldx, float* state, const std::uint16_t* weight,
              int tokens, int channels, Stream stream);
// Normalizes q/k heads (L2, eps 1e-6, q scaled by 1/sqrt(dk)), and computes
// g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b).
void gdn_prepare(float* qkv, int ld_qkv, const float* a, const float* b, int ld_ab,
                 const std::uint16_t* a_log, const std::uint16_t* dt_bias,
                 float* g, float* beta, int tokens, int key_heads, int value_heads,
                 int key_dim, Stream stream);
// Sequential gated delta rule over tokens with state [value_heads][dk][dv].
void gdn_recurrence(const float* qkv, int ld_qkv, const float* g, const float* beta,
                    float* state, float* out, int ld_out, int tokens, int key_heads,
                    int value_heads, int key_dim, int value_dim, Stream stream);
// out = rmsnorm(out per value head) * w * sigmoid(z)  (output_gate_type sigmoid)
void gdn_norm_gate(float* out, int ld_out, const float* z, int ld_z,
                   const std::uint16_t* weight, int tokens, int heads, int dimension,
                   float eps, bool sigmoid_gate, Stream stream);

// --------------------------------------------------------------- attention --
struct AttentionShape {
    int query_heads{};
    int kv_heads{};
    int head_dim{};
    int rotary_dim{};
    float rope_theta{};
    float eps{};
};
// q_proj output qg[m, h*(2*hd) + {0..hd-1 query, hd..2hd-1 gate}], k[m, kvh*hd],
// v[m, kvh*hd]. Writes normed+roped queries to q_out[m, h*hd], and appends
// normed+roped keys / raw values (BF16) to the caches at rows position0+m.
void attention_prepare(const float* qg, const float* k, const float* v,
                       const std::uint16_t* q_norm, const std::uint16_t* k_norm,
                       const AttentionShape& shape, int tokens, int position0,
                       float* q_out, std::uint16_t* k_cache, std::uint16_t* v_cache,
                       Stream stream);
// Causal attention of `tokens` queries (absolute positions position0..) over
// cache rows [0, position0+m]. If `selected` is non-null, query m attends only
// to the selected rows selected[m*selected_stride + j] (-1 terminated, sorted
// not required) -- the QSA sparse pattern; otherwise densely.
// out[m, h*hd] = softmax(q k^T / sqrt(hd)) v, then multiplied by sigmoid(gate)
// taken from qg.
void attention(const float* q, const std::uint16_t* k_cache, const std::uint16_t* v_cache,
               const float* qg, const AttentionShape& shape, int tokens, int position0,
               const int* selected, int selected_stride, float* out, Stream stream);

// QSA indexer. index_qk[m, (n_heads+1)*idx_dim]: queries then the raw token key.
// Appends raw keys (F32) at rows position0+m of raw_keys; maintains the
// pooled+normed+roped block keys for every block that becomes complete.
void indexer_append(const float* index_qk, int ld, int tokens, int position0,
                    int n_heads, int index_dim, int compress_ratio, int rotary_dim,
                    float rope_theta, const std::uint16_t* k_norm, float eps,
                    float* raw_keys, float* block_keys, Stream stream);
// Normalizes+ropes index queries in place, scores every complete visible block
// for each query (sum_h relu(q_h . kb) / sqrt(dim)), and writes the selected
// token rows (top `block_topk` blocks plus the incomplete tail) to `selected`,
// -1 padded to `selected_stride`. Valid only when some query sees more than
// block_topk complete blocks; otherwise dense attention is identical.
void indexer_select(float* index_qk, int ld, int tokens, int position0, int n_heads,
                    int index_dim, int compress_ratio, int rotary_dim, float rope_theta,
                    const std::uint16_t* q_norm, float eps, const float* block_keys,
                    int block_topk, float* scores_scratch, int* selected,
                    int selected_stride, Stream stream);

// -------------------------------------------------------------------- moe --
// softmax over experts, top-k, renormalize. ids/weights [tokens, top_k].
void router_topk(const float* logits, int tokens, int experts, int top_k, int* ids,
                 float* weights, Stream stream);
// h[m, j] = silu(gu[m, j]) * gu[m, I + j]  for j < I
void silu_mul(const float* gate_up, int ld_gu, float* h, int ld_h, int tokens,
              int intermediate, Stream stream);
// y[m, :] *= sigmoid(gate[m])
void sigmoid_scale_rows(float* y, int ld_y, const float* gate, int tokens, int width,
                        Stream stream);

// One routed expert resident on the device.
struct ExpertSlot {
    const std::uint8_t* gate_weight{};
    const std::uint8_t* up_weight{};
    const std::uint8_t* down_weight{};
    const std::uint8_t* gate_scale{};
    const std::uint8_t* up_scale{};
    const std::uint8_t* down_scale{};
    float gate_global{};
    float up_global{};
    float down_global{};
    float pad_{};
};
// Grouped routed-expert FFN over groups [group_offset, group_offset+groups).
// Entry e (e < entries) runs expert slots[group[e]]
// on token token_of[e] and writes route_weight[e] * down(silu(gate x) * up x)
// to partial[e, :]. Entries of one group are contiguous; group_begin has
// groups+1 offsets.
void moe_experts(const ExpertSlot* slots /*device*/, const int* group_begin /*device*/,
                 int group_offset, int groups, const int* token_of /*device*/,
                 const float* route_weight /*device*/, int entries, const float* x,
                 int ldx, float* h_scratch /*[entries, I]*/, float* partial,
                 int hidden, int intermediate, Stream stream);
// Writes n (<= any) 32-bit words to device memory through kernel parameters,
// i.e. on the compute engine rather than a copy engine.
void write_words(const std::uint32_t* words, int n, void* destination, Stream stream);
// out[m, :] += sum_j partial[entry_of[m*top_k + j], :] in j order; entries < 0
// (not part of this batch) are skipped.
void moe_reduce(const float* partial, const int* entry_of, int tokens, int top_k,
                int hidden, float* out, Stream stream);
// Expands a CSF-compressed E4M3 scale tensor [rows, cols]: 16-row slabs of
// 16 row bases then 4-bit offsets (low nibble first), and exceptions
// (pos | byte << 24) overriding single positions.
void csf_decode(const std::uint8_t* fixed, int rows, int cols,
                const std::uint32_t* exceptions, int exception_count,
                std::uint8_t* out, Stream stream);

// All three projections of one expert in one launch. Exceptions must be
// sorted by position (validated at load).
void csf_decode_expert(const std::uint8_t* const fixed[3], const std::uint32_t* const exc[3], const int nexc[3],
                       std::uint8_t* const out[3], const int rows[3], const int cols[3], Stream stream);

// -------------------------------------------------------------------- ple --
// rows [tokens*heads, row_bytes] E2M1, scales [tokens*heads, row_bytes/8] E4M3
// -> emb[tokens, heads*2*row_bytes] F32 with global multiplier.
void ple_dequant(const std::uint8_t* rows, const std::uint8_t* scales, float global,
                 int tokens, int heads, int row_bytes, float* emb, Stream stream);
// gate[m,s] = <key_n[m,s,:], query_n[m,s,:]>/sqrt(D); g = sign*sqrt(max(|g|,1e-6));
// gated[m, s*D+d] = sigmoid(g) * value[m, d]
void ple_gate(const float* key_normed, const float* query_normed, const float* value,
              float* gated, int tokens, int dimension, int streams, Stream stream);
// out[m,c] = silu(sum_j w[c,j] * x[m - dilation*(K-1-j), c]) with state of
// the previous dilation*(K-1) inputs; then hidden[m,c] += gated[m,c] + out.
void ple_conv_add(const float* normed, const float* gated, float* state,
                  const std::uint16_t* weight, int kernel, int dilation, int tokens,
                  int channels, float* hidden, Stream stream);

// ----------------------------------------------------------------- output --
// argmax over each row of logits[tokens, vocab].
void argmax_rows(const float* logits, int tokens, int vocab, int* out, Stream stream);

}  // namespace strata::qwen4exp::dev
