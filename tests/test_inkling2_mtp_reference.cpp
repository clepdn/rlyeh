#include "test.hpp"

#include "strata/kernels/ggml_q8_0.hpp"
#include "strata/models/inkling2/inkling2_mtp.hpp"
#include "strata/platform/numerics.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// Model-free tests of the DSpark drafter's CPU reference
// (src/models/inkling2/inkling2_mtp_reference.cpp, docs/models/inkling2-mtp.md).
// Everything runs on toy weights: no checkpoint, no GPU.

namespace {

using namespace strata::inkling2;

// Deterministic pseudo-random numbers, an LCG so every platform and standard
// library produces the same weights.
struct Rng {
    std::uint64_t state{0U};

    std::uint32_t next() noexcept {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(state >> 33U);
    }

    float uniform(float low, float high) noexcept {
        return low + (high - low) * (static_cast<float>(next()) * 0x1p-31F);
    }
};

// The shipping layout scaled down: 3 layers (0 and 2 local, window 8),
// 4 q heads over 2 kv heads, block 4 (anchor + 3 drafts), 4 taps.
MtpGeometry toy_geometry(int layers = 3, int window = 8) {
    MtpGeometry g;
    g.layers = layers;
    g.hidden = 32;
    g.intermediate = 64;
    g.heads = 4;
    g.kv_heads = 2;
    g.head_dim = 8;
    g.markov_rank = 8;
    g.block = 4;
    g.taps = 4;
    g.window = window;
    g.vocab = 40;
    g.padded_vocab = 48;
    g.rope_theta = 1.0e6F;
    g.epsilon = 1.0e-6F;
    g.softcap = 30.0F;
    return g;
}

void fill_projection(std::vector<float>& values, std::size_t count, Rng& rng, float scale) {
    values.assign(count, 0.0F);
    for (float& value : values) value = rng.uniform(-scale, scale);
}

void fill_norm(std::vector<float>& values, std::size_t count, Rng& rng) {
    values.assign(count, 0.0F);
    for (float& value : values) value = rng.uniform(0.5F, 1.5F);
}

// Toy weights with trained-model scales, so three layers stay O(1) instead of
// blowing up or underflowing through the residual adds.
MtpFloatWeights toy_weights(const MtpGeometry& g, std::uint64_t seed) {
    Rng rng{seed};
    MtpFloatWeights w;
    w.geometry = g;
    const std::size_t hidden = static_cast<std::size_t>(g.hidden);
    const std::size_t intermediate = static_cast<std::size_t>(g.intermediate);
    const std::size_t head_dim = static_cast<std::size_t>(g.head_dim);
    const std::size_t q_width = static_cast<std::size_t>(g.heads) * head_dim;
    const std::size_t kv_width = static_cast<std::size_t>(g.kv_heads) * head_dim;
    const std::size_t rank = static_cast<std::size_t>(g.markov_rank);
    const std::size_t layers = static_cast<std::size_t>(g.layers);
    const std::size_t taps = static_cast<std::size_t>(g.taps);
    fill_projection(w.fuse_weight, (layers + 1U) * taps, rng, 1.0F);
    fill_projection(w.mask_embed, hidden, rng, 0.5F);
    fill_norm(w.norm, hidden, rng);
    w.layer.resize(layers);
    for (MtpFloatWeights::Layer& layer : w.layer) {
        fill_norm(layer.input_norm, hidden, rng);
        fill_norm(layer.post_norm, hidden, rng);
        fill_norm(layer.dflare_norm, hidden, rng);
        fill_norm(layer.q_norm, head_dim, rng);
        fill_norm(layer.k_norm, head_dim, rng);
        fill_norm(layer.k_norm_ctx, head_dim, rng);
        fill_projection(layer.q, q_width * hidden, rng, 1.0F / std::sqrt(static_cast<float>(hidden)));
        fill_projection(layer.k, kv_width * hidden, rng, 1.0F / std::sqrt(static_cast<float>(hidden)));
        fill_projection(layer.v, kv_width * hidden, rng, 1.0F / std::sqrt(static_cast<float>(hidden)));
        fill_projection(layer.o, hidden * q_width, rng, 1.0F / std::sqrt(static_cast<float>(q_width)));
        fill_projection(layer.k_ctx, kv_width * hidden, rng,
                        1.0F / std::sqrt(static_cast<float>(hidden)));
        fill_projection(layer.v_ctx, kv_width * hidden, rng,
                        1.0F / std::sqrt(static_cast<float>(hidden)));
        fill_projection(layer.gate, intermediate * hidden, rng,
                        1.0F / std::sqrt(static_cast<float>(hidden)));
        fill_projection(layer.up, intermediate * hidden, rng,
                        1.0F / std::sqrt(static_cast<float>(hidden)));
        fill_projection(layer.down, hidden * intermediate, rng,
                        1.0F / std::sqrt(static_cast<float>(intermediate)));
    }
    fill_norm(w.markov.dflare_norm, hidden, rng);
    fill_projection(w.markov.w1, static_cast<std::size_t>(g.padded_vocab) * rank, rng, 0.5F);
    fill_projection(w.markov.rnn_proj, 3U * rank * (2U * rank + 2U * hidden), rng,
                    1.0F / std::sqrt(static_cast<float>(2U * rank + 2U * hidden)));
    fill_projection(w.markov.rnn_bias, 3U * rank, rng, 0.5F);
    fill_projection(w.markov.hidden_out, hidden * rank, rng,
                    1.0F / std::sqrt(static_cast<float>(rank)));
    fill_projection(w.markov.hidden_out_bias, hidden, rng, 0.5F);
    fill_projection(w.head, static_cast<std::size_t>(g.vocab) * hidden, rng,
                    1.0F / std::sqrt(static_cast<float>(hidden)));
    return w;
}

// `rows` context rows of [taps][hidden] tapped features, in the layout
// write_context expects.
std::vector<float> random_taps(Rng& rng, const MtpGeometry& g, int rows) {
    std::vector<float> taps(static_cast<std::size_t>(rows) * static_cast<std::size_t>(g.taps) *
                                static_cast<std::size_t>(g.hidden),
                            0.0F);
    for (float& value : taps) value = rng.uniform(-1.0F, 1.0F);
    return taps;
}

std::span<const float> tap_row(const std::vector<float>& taps, const MtpGeometry& g, int row) {
    const std::size_t width =
        static_cast<std::size_t>(g.taps) * static_cast<std::size_t>(g.hidden);
    return std::span<const float>(taps).subspan(static_cast<std::size_t>(row) * width, width);
}

std::vector<float> random_vector(Rng& rng, std::size_t count) {
    std::vector<float> values(count, 0.0F);
    for (float& value : values) value = rng.uniform(-1.0F, 1.0F);
    return values;
}

std::vector<float> snapshot(std::span<const float> values) {
    return std::vector<float>(values.begin(), values.end());
}

// Same block, same inputs: returns the drafts and the post-final-norm rows.
struct BlockResult {
    std::vector<std::uint32_t> drafts;
    std::vector<float> hidden;
    std::vector<float> logits;
};

BlockResult run_block(MtpReference& model, std::uint32_t anchor, std::uint32_t position,
                      std::span<const float> anchor_embedding, std::span<const float> f_rnn,
                      bool want_logits = true) {
    const MtpGeometry& g = model.geometry();
    BlockResult result;
    result.drafts.assign(static_cast<std::size_t>(g.drafts()), 0U);
    result.logits.assign(static_cast<std::size_t>(g.drafts()) * static_cast<std::size_t>(g.vocab),
                         0.0F);
    if (!model.draft_block(anchor, position, anchor_embedding, f_rnn, result.drafts,
                           want_logits ? result.logits.data() : nullptr)) {
        throw std::runtime_error("draft_block rejected a well-formed block");
    }
    result.hidden = snapshot(model.hidden());
    return result;
}

// ---------------------------------------------------------------------------
// (a) fuse_alpha = softmax(fuse_weight, dim=-1), one row per layer plus f_rnn.
// ---------------------------------------------------------------------------

TEST_CASE("Inkling2 MTP reference softmaxes the fuse weights per row") {
    const MtpGeometry g = toy_geometry();
    const MtpFloatWeights w = toy_weights(g, 11U);
    const MtpReference model(w);
    const std::span<const float> alpha = model.fuse_alpha();
    const std::size_t taps = static_cast<std::size_t>(g.taps);
    REQUIRE(alpha.size() == (static_cast<std::size_t>(g.layers) + 1U) * taps);
    for (std::size_t row = 0; row <= static_cast<std::size_t>(g.layers); ++row) {
        double total = 0.0;
        for (std::size_t tap = 0; tap < taps; ++tap) {
            REQUIRE(alpha[row * taps + tap] > 0.0F);
            total += static_cast<double>(alpha[row * taps + tap]);
        }
        REQUIRE_NEAR(total, 1.0, 1.0e-6);
        // The explicit softmax of the same row.
        const float* weight = w.fuse_weight.data() + row * taps;
        double expected_total = 0.0;
        for (std::size_t tap = 0; tap < taps; ++tap) {
            expected_total += std::exp(static_cast<double>(weight[tap]));
        }
        for (std::size_t tap = 0; tap < taps; ++tap) {
            const auto expected = static_cast<float>(std::exp(static_cast<double>(weight[tap])) /
                                                     expected_total);
            REQUIRE_NEAR(alpha[row * taps + tap], expected, 1.0e-6);
        }
    }
    // Different rows have different alphas (the toy fuse weights are not flat).
    bool differs = false;
    for (std::size_t tap = 0; tap < taps; ++tap) {
        if (alpha[tap] != alpha[static_cast<std::size_t>(g.layers) * taps + tap]) differs = true;
    }
    REQUIRE(differs);
}

// ---------------------------------------------------------------------------
// (b) The folded Markov projection is the explicit two-step product.
// ---------------------------------------------------------------------------

TEST_CASE("Inkling2 MTP reference folds the Markov head into the target head") {
    const MtpGeometry g = toy_geometry();
    const MtpFloatWeights w = toy_weights(g, 12U);
    const MtpReference model(w);
    const std::size_t hidden = static_cast<std::size_t>(g.hidden);
    const std::size_t rank = static_cast<std::size_t>(g.markov_rank);
    const std::size_t vocab = static_cast<std::size_t>(g.vocab);
    const std::span<const float> fold_weight = model.fold_weight();
    const std::span<const float> fold_bias = model.fold_bias();
    REQUIRE(fold_weight.size() == vocab * rank);
    REQUIRE(fold_bias.size() == vocab);
    for (std::size_t token = 0; token < vocab; ++token) {
        const float* head_row = w.head.data() + token * hidden;
        for (std::size_t index = 0; index < rank; ++index) {
            double expected = 0.0;
            for (std::size_t column = 0; column < hidden; ++column) {
                expected += static_cast<double>(head_row[column]) *
                            static_cast<double>(w.markov.hidden_out[column * rank + index]);
            }
            // The same fp64 accumulation, so this only allows the compiler's
            // FMA contraction to differ between the two translation units.
            const auto magnitude = static_cast<float>(std::max(1.0, std::fabs(expected)));
            REQUIRE_NEAR(fold_weight[token * rank + index], static_cast<float>(expected),
                         1.0e-7 * magnitude);
        }
        double expected = 0.0;
        for (std::size_t column = 0; column < hidden; ++column) {
            expected += static_cast<double>(head_row[column]) *
                        static_cast<double>(w.markov.hidden_out_bias[column]);
        }
        REQUIRE_NEAR(fold_bias[token], static_cast<float>(expected),
                     1.0e-7 * static_cast<double>(std::max(1.0, std::fabs(expected))));
    }
    // The fold's meaning: head @ (hidden_out^T latent + bias) equals
    // fold_weight @ latent + fold_bias for an arbitrary latent.
    Rng rng{13U};
    const std::vector<float> latent = random_vector(rng, rank);
    std::vector<double> two_step(vocab, 0.0);
    for (std::size_t token = 0; token < vocab; ++token) {
        for (std::size_t column = 0; column < hidden; ++column) {
            double value = static_cast<double>(w.markov.hidden_out_bias[column]);
            for (std::size_t index = 0; index < rank; ++index) {
                value += static_cast<double>(w.markov.hidden_out[column * rank + index]) *
                         static_cast<double>(latent[index]);
            }
            two_step[token] += static_cast<double>(w.head[token * hidden + column]) * value;
        }
    }
    for (std::size_t token = 0; token < vocab; ++token) {
        double folded = static_cast<double>(fold_bias[token]);
        for (std::size_t index = 0; index < rank; ++index) {
            folded += static_cast<double>(fold_weight[token * rank + index]) *
                      static_cast<double>(latent[index]);
        }
        const double magnitude = std::max(1.0, std::fabs(two_step[token]));
        REQUIRE_NEAR(folded, two_step[token], 1.0e-5 * magnitude);
    }
}

// ---------------------------------------------------------------------------
// (c) mix_rmsnorm: the alpha-weighted tap sum, then RMSNorm, through the
// Markov head's f_rnn (the only public path to a tap mix besides the context
// K/V, which adds a projection and RoPE on top).
// ---------------------------------------------------------------------------

TEST_CASE("Inkling2 MTP reference mixes taps with the Markov head's alpha") {
    const MtpGeometry g = toy_geometry();
    const MtpFloatWeights w = toy_weights(g, 21U);
    const MtpReference model(w);
    const std::size_t hidden = static_cast<std::size_t>(g.hidden);
    const std::size_t taps_count = static_cast<std::size_t>(g.taps);
    const std::size_t layers = static_cast<std::size_t>(g.layers);
    Rng rng{22U};
    const std::vector<float> taps = random_taps(rng, g, 1);
    const std::vector<float> f_rnn = model.compute_f_rnn(taps);
    REQUIRE(f_rnn.size() == hidden);

    // Hand-written: mixed = sum_i alpha[layers][i] * taps[i]; rmsnorm with
    // markov_head.dflare_norm.
    const std::span<const float> alpha = model.fuse_alpha();
    REQUIRE(alpha.size() == (layers + 1U) * taps_count);
    std::vector<double> mixed(hidden, 0.0);
    for (std::size_t tap = 0; tap < taps_count; ++tap) {
        const float gain = alpha[layers * taps_count + tap];
        for (std::size_t index = 0; index < hidden; ++index) {
            mixed[index] += static_cast<double>(gain) *
                            static_cast<double>(taps[tap * hidden + index]);
        }
    }
    double squares = 0.0;
    for (std::size_t index = 0; index < hidden; ++index) squares += mixed[index] * mixed[index];
    const auto mean_square = static_cast<float>(squares / static_cast<double>(hidden));
    const float inverse = 1.0F / std::sqrt(mean_square + g.epsilon);
    for (std::size_t index = 0; index < hidden; ++index) {
        const auto expected = static_cast<float>(mixed[index]) * inverse *
                              w.markov.dflare_norm[index];
        REQUIRE_NEAR(f_rnn[index], expected, 1.0e-5);
    }
    // A different alpha row (a different seed) gives a different mix of the
    // same taps, and the mix uses row `layers`, not row 0.
    const MtpReference other(toy_weights(g, 23U));
    const std::vector<float> other_rnn = other.compute_f_rnn(taps);
    REQUIRE(other_rnn.size() == hidden);
    bool differs = false;
    for (std::size_t index = 0; index < hidden; ++index) {
        if (std::fabs(other_rnn[index] - f_rnn[index]) > 1.0e-6F) differs = true;
    }
    REQUIRE(differs);
    // The f_rnn row is fuse_weight[layers]; tracking row 0 instead would move
    // the result. A model whose f_rnn row matches another alpha row must match
    // that other model's mix.
    MtpFloatWeights swapped = w;
    for (std::size_t tap = 0; tap < taps_count; ++tap) {
        std::swap(swapped.fuse_weight[layers * taps_count + tap], swapped.fuse_weight[tap]);
    }
    const MtpReference swapped_model(swapped);
    const std::vector<float> swapped_rnn = swapped_model.compute_f_rnn(taps);
    REQUIRE(swapped_model.fuse_alpha()[layers * taps_count] == alpha[0]);
    REQUIRE(swapped_rnn.size() == hidden);
    bool moved = false;
    for (std::size_t index = 0; index < hidden; ++index) {
        if (swapped_rnn[index] != f_rnn[index]) moved = true;
    }
    REQUIRE(moved);
}

// ---------------------------------------------------------------------------
// (d) A local layer ignores context older than its window; the full layer does
// not. With one layer only layer 0 exists, and layer 0 is local, so the whole
// block output is invariant to the older rows.
// ---------------------------------------------------------------------------

TEST_CASE("Inkling2 MTP reference local layers ignore context older than the window") {
    const MtpGeometry g = toy_geometry(/*layers=*/1, /*window=*/4);
    MtpReference model(toy_weights(g, 31U));
    Rng rng{32U};
    const int rows = g.window + 3;  // three rows older than the window
    const std::vector<float> taps = random_taps(rng, g, rows);
    model.write_context(taps, rows, 0);
    const std::vector<float> anchor_embedding = random_vector(rng, static_cast<std::size_t>(g.hidden));
    const std::vector<float> f_rnn = model.compute_f_rnn(tap_row(taps, g, rows - 1));
    REQUIRE(f_rnn.size() == static_cast<std::size_t>(g.hidden));
    const auto position = static_cast<std::uint32_t>(rows);
    const BlockResult baseline = run_block(model, 7U, position, anchor_embedding, f_rnn);

    // Rewrite the rows the local window cannot see.
    const std::vector<float> older = random_taps(rng, g, 3);
    model.write_context(older, 3, 0);
    const BlockResult rewound_older = run_block(model, 7U, position, anchor_embedding, f_rnn);
    REQUIRE(rewound_older.hidden == baseline.hidden);
    REQUIRE(rewound_older.drafts == baseline.drafts);
    REQUIRE(rewound_older.logits == baseline.logits);

    // Rewriting a row inside the window does move the block.
    const std::vector<float> newest = random_taps(rng, g, 1);
    model.write_context(newest, 1, rows - 1);
    const BlockResult rewound_newest = run_block(model, 7U, position, anchor_embedding, f_rnn);
    REQUIRE(rewound_newest.hidden != baseline.hidden);

    // The full layer (index 1) reads those older rows: with two layers the same
    // rewrite moves the block's output even though layer 0 is local.
    const MtpGeometry full_geometry = toy_geometry(/*layers=*/2, /*window=*/4);
    MtpReference full_model(toy_weights(full_geometry, 33U));
    const int full_rows = full_geometry.window + 3;
    const std::vector<float> full_taps = random_taps(rng, full_geometry, full_rows);
    full_model.write_context(full_taps, full_rows, 0);
    const std::vector<float> full_f_rnn =
        full_model.compute_f_rnn(tap_row(full_taps, full_geometry, full_rows - 1));
    const std::vector<float> full_embedding =
        random_vector(rng, static_cast<std::size_t>(full_geometry.hidden));
    const auto full_position = static_cast<std::uint32_t>(full_rows);
    const BlockResult full_baseline =
        run_block(full_model, 9U, full_position, full_embedding, full_f_rnn);
    const std::vector<float> full_older = random_taps(rng, full_geometry, 3);
    full_model.write_context(full_older, 3, 0);
    const BlockResult full_rewound =
        run_block(full_model, 9U, full_position, full_embedding, full_f_rnn);
    REQUIRE(full_rewound.hidden != full_baseline.hidden);
}

// ---------------------------------------------------------------------------
// (e) A block drafts drafts() tokens, keeps block * hidden finite rows and
// repeats exactly; its logits are the rounded, softcapped rows the Markov
// head argmaxes into those drafts.
// ---------------------------------------------------------------------------

TEST_CASE("Inkling2 MTP reference drafts a block deterministically") {
    const MtpGeometry g = toy_geometry();
    const MtpFloatWeights w = toy_weights(g, 41U);
    MtpReference model(w);
    Rng rng{42U};
    const int rows = 12;
    const std::vector<float> taps = random_taps(rng, g, rows);
    model.write_context(taps, rows, 0);
    const std::vector<float> anchor_embedding = random_vector(rng, static_cast<std::size_t>(g.hidden));
    const std::vector<float> f_rnn = model.compute_f_rnn(tap_row(taps, g, rows - 1));
    const auto position = static_cast<std::uint32_t>(rows);
    const auto anchor = static_cast<std::uint32_t>(g.vocab - 1);

    const BlockResult first = run_block(model, anchor, position, anchor_embedding, f_rnn);
    const std::size_t hidden = static_cast<std::size_t>(g.hidden);
    const std::size_t vocab = static_cast<std::size_t>(g.vocab);
    const std::size_t draft_count = static_cast<std::size_t>(g.drafts());
    REQUIRE(first.drafts.size() == draft_count);
    REQUIRE(first.hidden.size() == static_cast<std::size_t>(g.block) * hidden);
    for (const float value : first.hidden) REQUIRE(std::isfinite(value));
    for (const std::uint32_t token : first.drafts) REQUIRE(token < static_cast<std::uint32_t>(g.vocab));

    // Each logits row is BF16-rounded, inside the softcap, and its argmax is
    // the token the block proposed for that step.
    REQUIRE(first.logits.size() == draft_count * vocab);
    for (std::size_t step = 0; step < draft_count; ++step) {
        const float* row = first.logits.data() + step * vocab;
        std::size_t best = 0;
        for (std::size_t token = 0; token < vocab; ++token) {
            const float value = row[token];
            REQUIRE(std::isfinite(value));
            REQUIRE(value == strata::bf16_round_f32(value));
            REQUIRE(std::fabs(value) <= g.softcap);
            if (value > row[best]) best = token;
        }
        REQUIRE(first.drafts[step] == static_cast<std::uint32_t>(best));
    }
    // The same call twice is bit-identical (no state carried between blocks).
    const BlockResult second = run_block(model, anchor, position, anchor_embedding, f_rnn);
    REQUIRE(second.drafts == first.drafts);
    REQUIRE(second.hidden == first.hidden);
    REQUIRE(second.logits == first.logits);

    // A second instance over the same weights, fed the same context, agrees.
    MtpReference twin(toy_weights(g, 41U));
    twin.write_context(taps, rows, 0);
    const BlockResult copy = run_block(twin, anchor, position, anchor_embedding, f_rnn);
    REQUIRE(copy.drafts == first.drafts);
    REQUIRE(copy.hidden == first.hidden);
    REQUIRE(copy.logits == first.logits);

    // Without a logits buffer the drafts are unchanged.
    std::vector<std::uint32_t> drafts_only(draft_count, 0U);
    REQUIRE(model.draft_block(anchor, position, anchor_embedding, f_rnn, drafts_only));
    REQUIRE(drafts_only == first.drafts);
}

// ---------------------------------------------------------------------------
// (f) A block at `position` reads exactly the `position` rows write_context
// stored, nothing before them and nothing after them.
// ---------------------------------------------------------------------------

TEST_CASE("Inkling2 MTP reference reads exactly the written context rows") {
    const MtpGeometry g = toy_geometry();
    const MtpFloatWeights w = toy_weights(g, 51U);
    MtpReference model(w);
    Rng rng{52U};
    const int rows = 10;
    const std::vector<float> taps = random_taps(rng, g, rows);
    model.write_context(taps, rows, 0);
    const std::vector<float> anchor_embedding = random_vector(rng, static_cast<std::size_t>(g.hidden));
    const std::vector<float> f_rnn = model.compute_f_rnn(tap_row(taps, g, rows - 1));
    const auto position = static_cast<std::uint32_t>(rows);
    const auto anchor = static_cast<std::uint32_t>(g.vocab / 2);
    const std::vector<std::uint32_t> anchor_ids(static_cast<std::size_t>(g.drafts()), 0U);
    const BlockResult first = run_block(model, anchor, position, anchor_embedding, f_rnn);

    // Drafting past the written context is refused rather than zero-filled.
    {
        std::vector<std::uint32_t> drafts(anchor_ids.size(), 0U);
        REQUIRE(!model.draft_block(anchor, position + 1U, anchor_embedding, f_rnn, drafts));
    }
    // Context rows at or after the block's own start are never read.
    const std::vector<float> unused = random_taps(rng, g, 4);
    model.write_context(unused, 4, rows);
    const BlockResult after = run_block(model, anchor, position, anchor_embedding, f_rnn);
    REQUIRE(after.hidden == first.hidden);
    REQUIRE(after.drafts == first.drafts);
    REQUIRE(after.logits == first.logits);

    // Malformed blocks are rejected, not partially computed.
    {
        std::vector<std::uint32_t> drafts(anchor_ids.size(), 0U);
        REQUIRE(!model.draft_block(anchor, position, std::span<const float>(anchor_embedding).first(3),
                                   f_rnn, drafts));
        REQUIRE(!model.draft_block(anchor, position, anchor_embedding,
                                   std::span<const float>(f_rnn).first(3), drafts));
        REQUIRE(!model.draft_block(anchor, position, anchor_embedding, f_rnn,
                                   std::span<std::uint32_t>(drafts).first(1)));
        REQUIRE(!model.draft_block(static_cast<std::uint32_t>(g.padded_vocab), position,
                                   anchor_embedding, f_rnn, drafts));
    }

    // write_context rejects a tap block of the wrong size.
    {
        MtpReference other(w);
        other.write_context(std::span<const float>(taps).first(taps.size() - 1), rows, 0);
        std::vector<std::uint32_t> drafts(anchor_ids.size(), 0U);
        REQUIRE(!other.draft_block(anchor, position, anchor_embedding, f_rnn, drafts));
    }

    // reset() drops the context; position 0 then needs no context rows at all.
    model.reset();
    {
        std::vector<std::uint32_t> drafts(anchor_ids.size(), 0U);
        REQUIRE(!model.draft_block(anchor, position, anchor_embedding, f_rnn, drafts));
        REQUIRE(model.draft_block(anchor, 0U, anchor_embedding, f_rnn, drafts));
    }
    MtpReference fresh(w);
    const BlockResult at_zero = run_block(fresh, anchor, 0U, anchor_embedding, f_rnn);
    const BlockResult reset_zero = run_block(model, anchor, 0U, anchor_embedding, f_rnn);
    REQUIRE(reset_zero.hidden == at_zero.hidden);
    REQUIRE(reset_zero.drafts == at_zero.drafts);
    REQUIRE(at_zero.hidden != first.hidden);
}


// ---------------------------------------------------------------------------
// (g) The device's weight path, on the real checkpoint, as a precision budget:
// every one of the 27 projections is rounded to Q8_0 exactly as MtpDevice does
// it, and the block is compared against the same reference with the widened
// weights. The device also stores its context K/V in BF16 and its final hidden
// in BF16, so this is a floor for the device/reference difference, not an
// equality: it answers whether a device run's hidden rows are explainable by
// the quantized weights alone (docs/models/inkling2-mtp.md, "What works").
// ---------------------------------------------------------------------------

namespace {

// The runtime captures its taps and the anchor embedding in BF16, so both the
// device and this comparison see BF16 inputs.
float bf16_round(float value) {
    std::uint32_t bits{};
    std::memcpy(&bits, &value, sizeof(bits));
    bits = (bits + 0x7FFFu + ((bits >> 16) & 1U)) >> 16;
    bits <<= 16;
    float rounded{};
    std::memcpy(&rounded, &bits, sizeof(rounded));
    return rounded;
}

void bf16_round_all(std::vector<float>& values) {
    for (float& value : values) value = bf16_round(value);
}

std::vector<std::byte> to_bf16_bytes(const std::vector<float>& values) {
    std::vector<std::byte> bytes(values.size() * 2U);
    for (std::size_t i = 0; i < values.size(); ++i) {
        std::uint32_t bits{};
        std::memcpy(&bits, &values[i], sizeof(bits));
        bits = (bits + 0x7FFFu + ((bits >> 16) & 1U)) >> 16;
        const auto word = static_cast<std::uint16_t>(bits);
        std::memcpy(bytes.data() + i * 2U, &word, sizeof(word));
    }
    return bytes;
}

// One [rows][k] projection through the device's load-time path.
void quantize_q8_0_in_place(std::vector<float>& matrix, int rows, int k) {
    const auto packed = mtp_quantize_q8_0(to_bf16_bytes(matrix), rows, k);
    const auto dequantized = strata::ggml_q8_0_dequantize_rows(packed.data(), rows, k, matrix.data());
    if (!dequantized.ok()) throw std::runtime_error("q8_0 dequantization rejected a packed matrix");
}

// The (rows, k) pairs MtpDevice::initialize passes for each projection.
void quantize_all_projections(MtpFloatWeights& weights) {
    const MtpGeometry& g = weights.geometry;
    const int hidden = g.hidden;
    const int q_width = g.heads * g.head_dim;
    const int kv_width = g.kv_heads * g.head_dim;
    for (MtpFloatWeights::Layer& layer : weights.layer) {
        quantize_q8_0_in_place(layer.q, q_width, hidden);
        quantize_q8_0_in_place(layer.k, kv_width, hidden);
        quantize_q8_0_in_place(layer.v, kv_width, hidden);
        quantize_q8_0_in_place(layer.o, hidden, q_width);
        quantize_q8_0_in_place(layer.k_ctx, kv_width, hidden);
        quantize_q8_0_in_place(layer.v_ctx, kv_width, hidden);
        quantize_q8_0_in_place(layer.gate, g.intermediate, hidden);
        quantize_q8_0_in_place(layer.up, g.intermediate, hidden);
        quantize_q8_0_in_place(layer.down, hidden, g.intermediate);
    }
}

double worst_difference(std::span<const float> a, std::span<const float> b) {
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        worst = std::max(worst, std::abs(static_cast<double>(a[i]) - b[i]));
    }
    return worst;
}

double peak(std::span<const float> values) {
    double scale = 0.0;
    for (const float value : values) scale = std::max(scale, std::abs(static_cast<double>(value)));
    return scale;
}

}  // namespace

TEST_CASE("Inkling 2 DSpark drafter: Q8_0 projections explain the device's hidden error") {
    const char* configured = std::getenv("STRATA_INKLING2_MTP");
    std::filesystem::path path;
    if (configured != nullptr && *configured != '\0') {
        path = configured;
    } else if (const char* home = std::getenv("HOME")) {
        path = std::filesystem::path(home) / "models/inkling2/mtp.safetensors";
    }
    if (path.empty() || !std::filesystem::exists(path)) {
        SKIP("set STRATA_INKLING2_MTP to run the drafter's precision budget");
    }
    auto loaded = load_mtp_checkpoint(path.string());
    REQUIRE(loaded.ok());
    const auto& checkpoint = loaded.value;
    const MtpGeometry& g = checkpoint.geometry;

    // A small synthetic head: the hidden rows do not depend on it, and the
    // drafts only need some head the two runs share.
    Rng rng{0x9a11U};
    std::vector<float> head(static_cast<std::size_t>(512) * static_cast<std::size_t>(g.hidden), 0.0F);
    for (float& value : head) {
        value = rng.uniform(-1.0F, 1.0F) / std::sqrt(static_cast<float>(g.hidden));
    }
    MtpFloatWeights plain = mtp_float_weights(checkpoint, head.data(), 512);
    MtpFloatWeights quantized = plain;
    quantize_all_projections(quantized);

    MtpReference exact(plain);
    MtpReference approx(quantized);
    // The device's whole precision budget: Q8_0 projections *and* the BF16
    // context ring it keeps.
    MtpReference budget(quantized);
    budget.set_context_bf16(true);
    // The widened copies are 1.2 GB each; the references hold their own.
    plain = MtpFloatWeights{};
    quantized = MtpFloatWeights{};

    // 33 rows: the local layers see the whole window, the full layer the lot.
    constexpr int kRows = 33;
    std::vector<float> taps = random_taps(rng, g, kRows);
    bf16_round_all(taps);
    exact.write_context(taps, kRows, 0);
    approx.write_context(taps, kRows, 0);
    budget.write_context(taps, kRows, 0);
    std::vector<float> anchor_embedding = random_vector(rng, static_cast<std::size_t>(g.hidden));
    bf16_round_all(anchor_embedding);
    const std::vector<float> f_rnn = exact.compute_f_rnn(tap_row(taps, g, kRows - 1));
    const auto position = static_cast<std::uint32_t>(kRows);
    const auto anchor = static_cast<std::uint32_t>(g.vocab / 2);
    const BlockResult reference = run_block(exact, anchor, position, anchor_embedding, f_rnn);
    const BlockResult quantized_block = run_block(approx, anchor, position, anchor_embedding, f_rnn);
    const BlockResult budget_block = run_block(budget, anchor, position, anchor_embedding, f_rnn);

    std::size_t matching = 0;
    for (std::size_t i = 0; i < reference.drafts.size(); ++i) {
        matching += reference.drafts[i] == quantized_block.drafts[i] ? 1U : 0U;
    }
    const double difference = worst_difference(quantized_block.hidden, reference.hidden);
    const double hidden_error = difference / peak(reference.hidden);
    std::cout << "  q8_0-only block: hidden " << hidden_error << " (worst " << difference << " of "
              << peak(reference.hidden) << "), drafts " << matching << "/" << reference.drafts.size()
              << '\n';
    {
        std::size_t budget_matching = 0;
        for (std::size_t i = 0; i < reference.drafts.size(); ++i) {
            budget_matching += reference.drafts[i] == budget_block.drafts[i] ? 1U : 0U;
        }
        const double budget_difference = worst_difference(budget_block.hidden, reference.hidden);
        std::cout << "  budget block (q8_0 + bf16 context): hidden "
                  << budget_difference / peak(reference.hidden) << " (worst " << budget_difference
                  << "), drafts " << budget_matching << "/" << reference.drafts.size() << '\n';
        REQUIRE(budget_difference / peak(reference.hidden) < 1.0e-1);
    }
    // Per row, so a single bad row (the anchor) cannot hide inside the mask rows.
    const auto row_span = [&](const std::vector<float>& values, std::size_t row) {
        return std::span<const float>(values).subspan(row * static_cast<std::size_t>(g.hidden),
                                                     static_cast<std::size_t>(g.hidden));
    };
    for (std::size_t row = 0; row < static_cast<std::size_t>(g.block); ++row) {
        std::cout << "    row " << row << ": worst "
                  << worst_difference(row_span(quantized_block.hidden, row), row_span(reference.hidden, row))
                  << " of " << peak(row_span(reference.hidden, row)) << '\n';
    }
    REQUIRE(hidden_error < 5e-2);
    REQUIRE(matching + 2U >= reference.drafts.size());
}

}  // namespace
