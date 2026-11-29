#include "strata/models/inkling2/inkling2_mtp.hpp"

#include "strata/platform/numerics.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

// FP32 reference of the DSpark drafter (`mtp.safetensors`), following
// docs/models/inkling2-mtp.md ("Exact drafter math"). Every projection is a
// plain FP32 matrix-vector product over the given weights; the only BF16
// roundings reproduced are the ones the vLLM reference performs in BF16 and
// the document names: the per-head Q/K RMSNorm and RoPE results, the Markov
// gate schedule (ops/dspark.py `_markov_gate_kernel`) and the softcapped
// logits (ops/dspark.py `_add_softcap_kernel`). Reductions accumulate in
// double and round once, the convention of the target's host reference
// (src/models/inkling2/inkling2_reference.cpp), so a device comparison has a
// stable oracle rather than one that moves with the compiler's vectorizer.

namespace strata::inkling2 {
namespace {

using strata::bf16_round_f32;
using strata::silu_f32;

// One dot product, accumulated in double and rounded once to FP32.
[[nodiscard]] float dot_product(const float* left, const float* right, std::size_t count) noexcept {
    double sum = 0.0;
    for (std::size_t index = 0; index < count; ++index) {
        sum += static_cast<double>(left[index]) * static_cast<double>(right[index]);
    }
    return static_cast<float>(sum);
}

// `output = weights * input` with `weights` row-major [rows][columns].
void matvec(const float* weights, const float* input, float* output, std::size_t rows,
            std::size_t columns) {
    for (std::size_t row = 0; row < rows; ++row) {
        output[row] = dot_product(weights + row * columns, input, columns);
    }
}

// RMSNorm over `count` values: mean square in double, one rounding per output.
void rms_norm(const float* input, const float* weight, std::size_t count, float epsilon,
              float* output) {
    double squares = 0.0;
    for (std::size_t index = 0; index < count; ++index) {
        squares += static_cast<double>(input[index]) * static_cast<double>(input[index]);
    }
    const float mean_square = static_cast<float>(squares / static_cast<double>(count));
    const float inverse = 1.0F / std::sqrt(mean_square + epsilon);
    for (std::size_t index = 0; index < count; ++index) {
        output[index] = input[index] * inverse * weight[index];
    }
}

// mix_rmsnorm: the alpha-weighted fp32 sum of `tap_count` feature rows, then
// RMSNorm(weight, epsilon) (ops/dspark.py `_mix_rmsnorm_kernel`).
[[nodiscard]] std::vector<float> mix_rms_norm(const float* taps, std::size_t tap_count,
                                              std::size_t hidden, const float* alpha,
                                              const float* weight, float epsilon) {
    std::vector<float> mixed(hidden, 0.0F);
    for (std::size_t tap = 0; tap < tap_count; ++tap) {
        const float gain = alpha[tap];
        const float* row = taps + tap * hidden;
        for (std::size_t index = 0; index < hidden; ++index) mixed[index] += row[index] * gain;
    }
    std::vector<float> output(hidden, 0.0F);
    rms_norm(mixed.data(), weight, hidden, epsilon, output.data());
    return output;
}

// neox RoPE's inverse frequencies: theta^(-2 i / head_dim) for i < head_dim / 2.
[[nodiscard]] float rotary_inverse_frequency(std::size_t index, std::size_t head_dim,
                                             float theta) noexcept {
    const double exponent = -2.0 * static_cast<double>(index) / static_cast<double>(head_dim);
    return static_cast<float>(std::pow(static_cast<double>(theta), exponent));
}

// ops/dspark.py `_qk_norm_rope_kernel`: per-head RMSNorm, rounded to BF16, then
// neox RoPE at `position` (fp32 cos/sin) with the rotated pair rounded to BF16.
// Pair `i` with `i + head_dim / 2`, the same layout the kernel reads from its
// [cos | sin] cache. The values are rotated in place.
void norm_and_rope(float* values, std::size_t heads, std::size_t head_dim, const float* weight,
                   float epsilon, float theta, std::int64_t position) {
    const std::size_t half = head_dim / 2U;
    std::vector<float> cosine(half, 0.0F);
    std::vector<float> sine(half, 0.0F);
    for (std::size_t index = 0; index < half; ++index) {
        const float angle =
            static_cast<float>(position) * rotary_inverse_frequency(index, head_dim, theta);
        cosine[index] = std::cos(angle);
        sine[index] = std::sin(angle);
    }
    std::vector<float> normed(head_dim, 0.0F);
    for (std::size_t head = 0; head < heads; ++head) {
        float* head_values = values + head * head_dim;
        double squares = 0.0;
        for (std::size_t index = 0; index < head_dim; ++index) {
            squares += static_cast<double>(head_values[index]) * static_cast<double>(head_values[index]);
        }
        const float mean_square = static_cast<float>(squares / static_cast<double>(head_dim));
        const float inverse = 1.0F / std::sqrt(mean_square + epsilon);
        for (std::size_t index = 0; index < head_dim; ++index) {
            normed[index] = bf16_round_f32(head_values[index] * inverse * weight[index]);
        }
        for (std::size_t index = 0; index < half; ++index) {
            const float first = normed[index];
            const float second = normed[index + half];
            head_values[index] = bf16_round_f32(first * cosine[index] - second * sine[index]);
            head_values[index + half] = bf16_round_f32(second * cosine[index] + first * sine[index]);
        }
    }
}

// Every weight vector has exactly the length its shape implies. A model that
// fails this computes nothing (the header declares no error channel).
[[nodiscard]] bool weight_sizes_match(const MtpFloatWeights& weights) noexcept {
    const MtpGeometry& g = weights.geometry;
    if (g.layers <= 0 || g.hidden <= 0 || g.intermediate <= 0 || g.heads <= 0 || g.kv_heads <= 0 ||
        g.head_dim <= 0 || g.head_dim % 2 != 0 || g.markov_rank <= 0 || g.block < 2 || g.taps <= 0 ||
        g.window < 0 || g.vocab <= 0 || g.padded_vocab < g.vocab || g.heads % g.kv_heads != 0 ||
        !(g.epsilon > 0.0F) || !(g.softcap > 0.0F) || !(g.rope_theta > 1.0F)) {
        return false;
    }
    const std::size_t hidden = static_cast<std::size_t>(g.hidden);
    const std::size_t intermediate = static_cast<std::size_t>(g.intermediate);
    const std::size_t head_dim = static_cast<std::size_t>(g.head_dim);
    const std::size_t heads = static_cast<std::size_t>(g.heads);
    const std::size_t kv_heads = static_cast<std::size_t>(g.kv_heads);
    const std::size_t rank = static_cast<std::size_t>(g.markov_rank);
    const std::size_t layers = static_cast<std::size_t>(g.layers);
    const std::size_t taps = static_cast<std::size_t>(g.taps);
    const std::size_t q_width = heads * head_dim;
    const std::size_t kv_width = kv_heads * head_dim;
    if (weights.fuse_weight.size() != (layers + 1U) * taps) return false;
    if (weights.mask_embed.size() != hidden || weights.norm.size() != hidden) return false;
    if (weights.layer.size() != layers) return false;
    for (const MtpFloatWeights::Layer& layer : weights.layer) {
        if (layer.input_norm.size() != hidden || layer.post_norm.size() != hidden ||
            layer.dflare_norm.size() != hidden) {
            return false;
        }
        if (layer.q_norm.size() != head_dim || layer.k_norm.size() != head_dim ||
            layer.k_norm_ctx.size() != head_dim) {
            return false;
        }
        if (layer.q.size() != q_width * hidden || layer.o.size() != hidden * q_width) return false;
        if (layer.k.size() != kv_width * hidden || layer.v.size() != kv_width * hidden) return false;
        if (layer.k_ctx.size() != kv_width * hidden || layer.v_ctx.size() != kv_width * hidden) {
            return false;
        }
        if (layer.gate.size() != intermediate * hidden || layer.up.size() != intermediate * hidden) {
            return false;
        }
        if (layer.down.size() != hidden * intermediate) return false;
    }
    const MtpFloatWeights::Markov& markov = weights.markov;
    if (markov.dflare_norm.size() != hidden) return false;
    if (markov.w1.size() != static_cast<std::size_t>(g.padded_vocab) * rank) return false;
    if (markov.rnn_proj.size() != 3U * rank * (2U * rank + 2U * hidden)) return false;
    if (markov.rnn_bias.size() != 3U * rank) return false;
    if (markov.hidden_out.size() != hidden * rank) return false;
    if (markov.hidden_out_bias.size() != hidden) return false;
    return weights.head.size() == static_cast<std::size_t>(g.vocab) * hidden;
}

}  // namespace

MtpReference::MtpReference(MtpFloatWeights weights) : weights_(std::move(weights)) {
    const MtpGeometry& g = weights_.geometry;
    if (g.layers > 0) context_.resize(static_cast<std::size_t>(g.layers));
    if (!weight_sizes_match(weights_)) return;
    const std::size_t hidden = static_cast<std::size_t>(g.hidden);
    const std::size_t rank = static_cast<std::size_t>(g.markov_rank);
    const std::size_t layers = static_cast<std::size_t>(g.layers);
    const std::size_t taps = static_cast<std::size_t>(g.taps);

    // fuse_alpha = softmax(fuse_weight, dim=-1), fp32, one row per context
    // layer plus the Markov head's f_rnn row.
    fuse_alpha_.assign((layers + 1U) * taps, 0.0F);
    for (std::size_t row = 0; row <= layers; ++row) {
        const float* source = weights_.fuse_weight.data() + row * taps;
        float largest = source[0];
        for (std::size_t tap = 1; tap < taps; ++tap) largest = std::max(largest, source[tap]);
        double total = 0.0;
        for (std::size_t tap = 0; tap < taps; ++tap) {
            const float exponential = std::exp(source[tap] - largest);
            fuse_alpha_[row * taps + tap] = exponential;
            total += static_cast<double>(exponential);
        }
        const float inverse = static_cast<float>(1.0 / total);
        for (std::size_t tap = 0; tap < taps; ++tap) fuse_alpha_[row * taps + tap] *= inverse;
    }

    // fold_weight = W_head @ hidden_out.weight and fold_bias = W_head @
    // hidden_out.bias, both accumulated in fp64 and rounded once (the
    // reference's `Inkling2MarkovHead.fold`).
    const std::size_t vocab = static_cast<std::size_t>(g.vocab);
    fold_weight_.assign(vocab * rank, 0.0F);
    fold_bias_.assign(vocab, 0.0F);
    for (std::size_t token = 0; token < vocab; ++token) {
        const float* head_row = weights_.head.data() + token * hidden;
        for (std::size_t index = 0; index < rank; ++index) {
            double sum = 0.0;
            for (std::size_t column = 0; column < hidden; ++column) {
                sum += static_cast<double>(head_row[column]) *
                       static_cast<double>(weights_.markov.hidden_out[column * rank + index]);
            }
            fold_weight_[token * rank + index] = static_cast<float>(sum);
        }
        double bias = 0.0;
        for (std::size_t column = 0; column < hidden; ++column) {
            bias += static_cast<double>(head_row[column]) *
                    static_cast<double>(weights_.markov.hidden_out_bias[column]);
        }
        fold_bias_[token] = static_cast<float>(bias);
    }
}

void MtpReference::reset() {
    for (Context& context : context_) {
        context.k.clear();
        context.v.clear();
        context.rows = 0;
    }
    position_ = 0;
}

void MtpReference::write_context(std::span<const float> taps, int rows, int position) {
    const MtpGeometry& g = weights_.geometry;
    if (rows <= 0 || position < 0 || fuse_alpha_.empty() || context_.empty() ||
        context_.size() != weights_.layer.size()) {
        return;
    }
    const std::size_t hidden = static_cast<std::size_t>(g.hidden);
    const std::size_t taps_count = static_cast<std::size_t>(g.taps);
    const std::size_t kv_heads = static_cast<std::size_t>(g.kv_heads);
    const std::size_t head_dim = static_cast<std::size_t>(g.head_dim);
    const std::size_t kv_width = kv_heads * head_dim;
    const std::size_t count = static_cast<std::size_t>(rows);
    if (taps.size() != count * taps_count * hidden) return;
    const std::size_t start = static_cast<std::size_t>(position);
    for (std::size_t layer_index = 0; layer_index < context_.size(); ++layer_index) {
        const MtpFloatWeights::Layer& layer = weights_.layer[layer_index];
        Context& context = context_[layer_index];
        // Rows are position-addressed: a rewritten suffix overwrites its own
        // slots and nothing rewinds, so the buffer only ever grows.
        if (context.k.size() < (start + count) * kv_width) {
            context.k.resize((start + count) * kv_width, 0.0F);
            context.v.resize((start + count) * kv_width, 0.0F);
        }
        for (std::size_t row = 0; row < count; ++row) {
            const float* row_taps = taps.data() + row * taps_count * hidden;
            const std::vector<float> mixed =
                mix_rms_norm(row_taps, taps_count, hidden,
                             fuse_alpha_.data() + layer_index * taps_count,
                             layer.dflare_norm.data(), g.epsilon);
            float* key = context.k.data() + (start + row) * kv_width;
            float* value = context.v.data() + (start + row) * kv_width;
            matvec(layer.k_ctx.data(), mixed.data(), key, kv_width, hidden);
            matvec(layer.v_ctx.data(), mixed.data(), value, kv_width, hidden);
            // k_norm_ctx over each head, then RoPE at the absolute position;
            // v has no norm.
            norm_and_rope(key, kv_heads, head_dim, layer.k_norm_ctx.data(), g.epsilon, g.rope_theta,
                          static_cast<std::int64_t>(start + row));
            // The device keeps these rows in BF16 (MtpDevice's context ring); a
            // comparison that asks where a device's error came from rounds them
            // here too, so the weights and the context can be told apart.
            if (context_bf16_) {
                for (std::size_t i = 0; i < kv_width; ++i) {
                    key[i] = bf16_round_f32(key[i]);
                    value[i] = bf16_round_f32(value[i]);
                }
            }
        }
        context.rows = std::max(context.rows, position + rows);
    }
    position_ = static_cast<std::uint32_t>(position + rows);
}

std::vector<float> MtpReference::compute_f_rnn(std::span<const float> taps) const {
    const MtpGeometry& g = weights_.geometry;
    const std::size_t hidden = static_cast<std::size_t>(g.hidden);
    const std::size_t taps_count = static_cast<std::size_t>(g.taps);
    const std::size_t layers = static_cast<std::size_t>(g.layers);
    if (fuse_alpha_.size() != (layers + 1U) * taps_count ||
        taps.size() != taps_count * hidden) {
        return {};
    }
    // fuse_weight[-1] mixes the Markov head's features (row `layers`).
    return mix_rms_norm(taps.data(), taps_count, hidden, fuse_alpha_.data() + layers * taps_count,
                        weights_.markov.dflare_norm.data(), g.epsilon);
}

bool MtpReference::draft_block(std::uint32_t anchor, std::uint32_t position,
                               std::span<const float> anchor_embedding,
                               std::span<const float> f_rnn, std::span<std::uint32_t> drafts,
                               float* logits) {
    const MtpGeometry& g = weights_.geometry;
    const std::size_t hidden = static_cast<std::size_t>(g.hidden);
    const std::size_t intermediate = static_cast<std::size_t>(g.intermediate);
    const std::size_t head_dim = static_cast<std::size_t>(g.head_dim);
    const std::size_t heads = static_cast<std::size_t>(g.heads);
    const std::size_t kv_heads = static_cast<std::size_t>(g.kv_heads);
    const std::size_t block = static_cast<std::size_t>(g.block);
    const std::size_t rank = static_cast<std::size_t>(g.markov_rank);
    const std::size_t vocab = static_cast<std::size_t>(g.vocab);
    const std::size_t draft_count = static_cast<std::size_t>(g.drafts());
    const std::size_t q_width = heads * head_dim;
    const std::size_t kv_width = kv_heads * head_dim;
    const std::size_t group = heads / kv_heads;
    if (fuse_alpha_.empty() || fold_weight_.size() != vocab * rank ||
        fold_bias_.size() != vocab || anchor_embedding.size() != hidden || f_rnn.size() != hidden ||
        drafts.size() < draft_count || context_.size() != weights_.layer.size() ||
        static_cast<std::size_t>(anchor) >= static_cast<std::size_t>(g.padded_vocab)) {
        return false;
    }
    // The block reads context positions [0, position); a caller that has not
    // written that many rows gets nothing rather than a silent zero fill.
    const std::int64_t start = static_cast<std::int64_t>(position);
    for (const Context& context : context_) {
        if (static_cast<std::int64_t>(context.rows) < start) return false;
    }

    // The block's input rows: the caller's anchor embedding, then masks.
    std::vector<float> residual(block * hidden, 0.0F);
    std::copy_n(anchor_embedding.data(), hidden, residual.data());
    for (std::size_t row = 1; row < block; ++row) {
        std::copy_n(weights_.mask_embed.data(), hidden, residual.data() + row * hidden);
    }
    std::vector<float> normed(block * hidden, 0.0F);
    std::vector<float> partial(block * hidden, 0.0F);
    std::vector<float> head_out(block * q_width, 0.0F);
    std::vector<float> block_q(block * q_width, 0.0F);
    std::vector<float> block_k(block * kv_width, 0.0F);
    std::vector<float> block_v(block * kv_width, 0.0F);
    std::vector<float> gate(intermediate, 0.0F);
    std::vector<float> up(intermediate, 0.0F);
    std::vector<float> activation(intermediate, 0.0F);
    const float score_scale = 1.0F / std::sqrt(static_cast<float>(head_dim));

    for (int layer_index = 0; layer_index < g.layers; ++layer_index) {
        const std::size_t layer_offset = static_cast<std::size_t>(layer_index);
        const MtpFloatWeights::Layer& layer = weights_.layer[layer_offset];
        // r = x; h = input_norm(r); a = attn(h); r += a.
        for (std::size_t row = 0; row < block; ++row) {
            rms_norm(residual.data() + row * hidden, layer.input_norm.data(), hidden, g.epsilon,
                     normed.data() + row * hidden);
        }
        for (std::size_t row = 0; row < block; ++row) {
            const float* input = normed.data() + row * hidden;
            float* q = block_q.data() + row * q_width;
            float* k = block_k.data() + row * kv_width;
            float* v = block_v.data() + row * kv_width;
            matvec(layer.q.data(), input, q, q_width, hidden);
            matvec(layer.k.data(), input, k, kv_width, hidden);
            matvec(layer.v.data(), input, v, kv_width, hidden);
            const auto at = start + static_cast<std::int64_t>(row);
            norm_and_rope(q, heads, head_dim, layer.q_norm.data(), g.epsilon, g.rope_theta, at);
            norm_and_rope(k, kv_heads, head_dim, layer.k_norm.data(), g.epsilon, g.rope_theta, at);
        }
        // The key set is the same for all block rows (bidirectional, no causal
        // mask): the context positions this layer may see, then the block.
        const std::int64_t first =
            g.local(layer_index)
                ? std::max<std::int64_t>(0, start - static_cast<std::int64_t>(g.window))
                : 0;
        const std::size_t context_keys = static_cast<std::size_t>(start - first);
        const std::size_t keys = context_keys + block;
        const Context& context = context_[layer_offset];
        std::vector<float> scores(keys, 0.0F);
        std::vector<float> probabilities(keys, 0.0F);
        for (std::size_t row = 0; row < block; ++row) {
            float* out = head_out.data() + row * q_width;
            for (std::size_t head = 0; head < heads; ++head) {
                const std::size_t kv_head = head / group;
                const float* q_head = block_q.data() + row * q_width + head * head_dim;
                for (std::size_t key = 0; key < context_keys; ++key) {
                    const std::size_t key_position = static_cast<std::size_t>(first) + key;
                    const float* key_row =
                        context.k.data() + key_position * kv_width + kv_head * head_dim;
                    scores[key] = dot_product(q_head, key_row, head_dim) * score_scale;
                }
                for (std::size_t other = 0; other < block; ++other) {
                    const float* key_row =
                        block_k.data() + other * kv_width + kv_head * head_dim;
                    scores[context_keys + other] = dot_product(q_head, key_row, head_dim) * score_scale;
                }
                // fp32 softmax over the combined key set.
                float largest = -std::numeric_limits<float>::infinity();
                for (std::size_t key = 0; key < keys; ++key) largest = std::max(largest, scores[key]);
                double total = 0.0;
                for (std::size_t key = 0; key < keys; ++key) {
                    probabilities[key] = std::exp(scores[key] - largest);
                    total += static_cast<double>(probabilities[key]);
                }
                const float inverse = static_cast<float>(1.0 / total);
                for (std::size_t key = 0; key < keys; ++key) probabilities[key] *= inverse;
                float* head_values = out + head * head_dim;
                std::fill_n(head_values, head_dim, 0.0F);
                for (std::size_t key = 0; key < context_keys; ++key) {
                    const std::size_t key_position = static_cast<std::size_t>(first) + key;
                    const float* value =
                        context.v.data() + key_position * kv_width + kv_head * head_dim;
                    const float weight = probabilities[key];
                    for (std::size_t index = 0; index < head_dim; ++index) {
                        head_values[index] += weight * value[index];
                    }
                }
                for (std::size_t other = 0; other < block; ++other) {
                    const float* value = block_v.data() + other * kv_width + kv_head * head_dim;
                    const float weight = probabilities[context_keys + other];
                    for (std::size_t index = 0; index < head_dim; ++index) {
                        head_values[index] += weight * value[index];
                    }
                }
            }
            // o = o_proj(concat heads).
            matvec(layer.o.data(), out, partial.data() + row * hidden, hidden, q_width);
        }
        for (std::size_t index = 0; index < residual.size(); ++index) residual[index] += partial[index];
        // h = post_norm(r); m = mlp(h); r += m.
        for (std::size_t row = 0; row < block; ++row) {
            rms_norm(residual.data() + row * hidden, layer.post_norm.data(), hidden, g.epsilon,
                     normed.data() + row * hidden);
        }
        for (std::size_t row = 0; row < block; ++row) {
            const float* input = normed.data() + row * hidden;
            matvec(layer.gate.data(), input, gate.data(), intermediate, hidden);
            matvec(layer.up.data(), input, up.data(), intermediate, hidden);
            for (std::size_t index = 0; index < intermediate; ++index) {
                activation[index] = silu_f32(gate[index]) * up[index];
            }
            matvec(layer.down.data(), activation.data(), partial.data() + row * hidden, hidden,
                   intermediate);
        }
        for (std::size_t index = 0; index < residual.size(); ++index) residual[index] += partial[index];
    }
    // out = norm(r_final): one final normalized row per block slot.
    hidden_.assign(block * hidden, 0.0F);
    for (std::size_t row = 0; row < block; ++row) {
        rms_norm(residual.data() + row * hidden, weights_.norm.data(), hidden, g.epsilon,
                 hidden_.data() + row * hidden);
    }

    // Base logits and the Markov recurrence. Row 0's output is unused: the
    // drafts for positions start + 1 .. start + block - 1 are built from the
    // rows after the anchor.
    const std::size_t rnn_columns = 2U * rank + 2U * hidden;
    std::vector<float> state(rank, 0.0F);
    std::vector<float> latent(rank, 0.0F);
    std::vector<float> raw(3U * rank, 0.0F);
    std::vector<float> base(vocab, 0.0F);
    std::vector<float> step_logits(vocab, 0.0F);
    std::uint32_t previous = anchor;
    for (std::size_t step = 0; step < draft_count; ++step) {
        const float* row = hidden_.data() + (step + 1U) * hidden;
        matvec(weights_.head.data(), row, base.data(), vocab, hidden);
        const float* embedding =
            weights_.markov.w1.data() + static_cast<std::size_t>(previous) * rank;
        for (std::size_t column = 0; column < 3U * rank; ++column) {
            const float* rnn = weights_.markov.rnn_proj.data() + column * rnn_columns;
            // c = rnn_bias + [hidden_row, f_rnn] @ rnn_proj[:, 2 rank:].
            double context_sum = 0.0;
            for (std::size_t index = 0; index < hidden; ++index) {
                context_sum += static_cast<double>(row[index]) * rnn[2U * rank + index];
                context_sum += static_cast<double>(f_rnn[index]) * rnn[2U * rank + hidden + index];
            }
            // raw = c + [state, markov_w1(prev)] @ rnn_proj[:, :2 rank], where
            // both halves of u are BF16 values.
            double recurrence = 0.0;
            for (std::size_t index = 0; index < rank; ++index) {
                recurrence += static_cast<double>(state[index]) * rnn[index];
                recurrence += static_cast<double>(bf16_round_f32(embedding[index])) *
                              rnn[rank + index];
            }
            raw[column] = weights_.markov.rnn_bias[column] +
                          static_cast<float>(context_sum) + static_cast<float>(recurrence);
        }
        // The reference's per-op BF16 schedule (ops/dspark.py `_markov_gate_kernel`).
        for (std::size_t index = 0; index < rank; ++index) {
            const float gain =
                bf16_round_f32(1.0F / (1.0F + std::exp(-bf16_round_f32(raw[index]))));
            const float candidate = bf16_round_f32(std::tanh(bf16_round_f32(raw[rank + index])));
            latent[index] = bf16_round_f32(std::tanh(bf16_round_f32(raw[2U * rank + index])));
            const float keep = bf16_round_f32(gain * state[index]);
            const float blend = bf16_round_f32(bf16_round_f32(1.0F - gain) * candidate);
            state[index] = bf16_round_f32(keep + blend);
        }
        // bias = fold_bias + fold_weight @ latent, then
        // logits = bf16(softcap * tanh(bf16(base + bias) / softcap)).
        for (std::size_t token = 0; token < vocab; ++token) {
            const float* fold = fold_weight_.data() + token * rank;
            double fold_sum = 0.0;
            for (std::size_t index = 0; index < rank; ++index) {
                fold_sum += static_cast<double>(latent[index]) * fold[index];
            }
            const float bias = fold_bias_[token] + static_cast<float>(fold_sum);
            const float summed = bf16_round_f32(base[token] + bias);
            step_logits[token] = bf16_round_f32(std::tanh(summed / g.softcap) * g.softcap);
        }
        // Greedy over [0, vocab), NaN as -inf, the first maximum on a tie.
        std::size_t best = 0;
        float best_value = -std::numeric_limits<float>::infinity();
        for (std::size_t token = 0; token < vocab; ++token) {
            const float value = std::isnan(step_logits[token])
                                    ? -std::numeric_limits<float>::infinity()
                                    : step_logits[token];
            if (value > best_value) {
                best_value = value;
                best = token;
            }
        }
        previous = static_cast<std::uint32_t>(best);
        drafts[step] = previous;
        if (logits != nullptr) std::copy_n(step_logits.data(), vocab, logits + step * vocab);
    }
    return true;
}

}  // namespace strata::inkling2
