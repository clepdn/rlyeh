#pragma once

// Host side of the Inkling 2 Mini DSpark drafter (`mtp.safetensors`): the
// tensor census, the FP32 reference implementation, and the geometry both the
// reference and the device path use. See docs/models/inkling2-mtp.md for the
// math this file and its implementations follow.
//
// The drafter proposes the next `block - 1` tokens for a greedy request; the
// target verifies them in one multi-token forward. Nothing here is used unless
// speculation is enabled, and nothing here changes what the target computes.

#include "strata/platform/result.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strata::inkling2 {

// One checkpoint tensor: name, dtype and the shape every reference agrees on.
struct MtpTensorSpec {
    const char* name;
    const char* dtype;          // "BF16" only, today
    int dimensions[3];          // row-major, most significant first
    int rank;
};

// The 54 tensors of mtp.safetensors, in the order the file stores them.
[[nodiscard]] std::span<const MtpTensorSpec> mtp_tensor_census() noexcept;

// Geometry of one drafter. The defaults are the shipping Mini checkpoint; the
// vocabulary is a parameter because the reference tests run a small one.
struct MtpGeometry {
    int layers{3};
    int hidden{2304};
    int intermediate{9216};
    int heads{24};
    int kv_heads{8};
    int head_dim{128};
    int markov_rank{256};
    int block{8};               // slots per block: the anchor plus block - 1 drafts
    int taps{4};                // tapped target nodes
    int window{1024};           // local layers' context window
    int vocab{200058};          // unpadded output vocabulary the drafts come from
    int padded_vocab{201024};   // markov_w1's row count
    float rope_theta{1.0e6F};
    float epsilon{1.0e-6F};
    float softcap{30.0F};

    [[nodiscard]] int drafts() const noexcept { return block - 1; }
    // Layer 0 and 2 are local (sliding window), layer 1 is full.
    [[nodiscard]] bool local(int layer) const noexcept { return layer != 1; }
};

// One checkpoint tensor: the census entry and its BF16 payload, little-endian
// 16-bit words exactly as the file stores them.
struct MtpTensorData {
    const MtpTensorSpec* spec{};
    std::vector<std::byte> bytes;
};

// A whole drafter file: every census tensor, in census order, with the geometry
// its shapes imply.
struct MtpCheckpoint {
    std::uint64_t file_size{};
    MtpGeometry geometry;
    std::vector<MtpTensorData> tensors;

    [[nodiscard]] const MtpTensorData* find(std::string_view name) const noexcept;
};

// Reads and validates mtp.safetensors: the tensor set must be exactly the
// census, every dtype BF16, every shape the one the reference name implies, and
// the payloads the sizes those shapes imply. `maximum_bytes` bounds the whole
// file, so a wrong path to something huge fails instead of allocating it.
[[nodiscard]] ParseResult<MtpCheckpoint> load_mtp_checkpoint(
    const std::string& path, std::uint64_t maximum_bytes = 4ULL << 30U);


// Host FP32 copy of every drafter weight, plus the target's output head rows the
// Markov head folds. Row-major with the shape named on each member; the
// reference does no quantization, the device path quantizes its projections to
// Q8_0 and keeps the Markov tensors in BF16.
struct MtpFloatWeights {
    MtpGeometry geometry;
    // fuse_weight is [layers + 1][taps]: rows 0..layers-1 mix the context K/V
    // features of that layer, row `layers` mixes f_rnn.
    std::vector<float> fuse_weight, mask_embed, norm;
    struct Layer {
        std::vector<float> input_norm;   // [hidden]
        std::vector<float> post_norm;    // [hidden]
        std::vector<float> dflare_norm;  // [hidden]
        std::vector<float> q_norm;       // [head_dim]
        std::vector<float> k_norm;       // [head_dim]
        std::vector<float> k_norm_ctx;   // [head_dim]
        std::vector<float> q;            // [heads * head_dim][hidden]
        std::vector<float> k;            // [kv_heads * head_dim][hidden]
        std::vector<float> v;            // [kv_heads * head_dim][hidden]
        std::vector<float> o;            // [hidden][heads * head_dim]
        std::vector<float> k_ctx;        // [kv_heads * head_dim][hidden]
        std::vector<float> v_ctx;        // [kv_heads * head_dim][hidden]
        std::vector<float> gate;         // [intermediate][hidden]
        std::vector<float> up;           // [intermediate][hidden]
        std::vector<float> down;         // [hidden][intermediate]
    };
    std::vector<Layer> layer;
    struct Markov {
        std::vector<float> dflare_norm;     // [hidden]
        std::vector<float> w1;              // [padded_vocab][markov_rank]
        std::vector<float> rnn_proj;        // [3 * markov_rank][2 * markov_rank + 2 * hidden]
        std::vector<float> rnn_bias;        // [3 * markov_rank]
        std::vector<float> hidden_out;      // [hidden][markov_rank]
        std::vector<float> hidden_out_bias; // [hidden]
    } markov;
    // The target's output head rows, dequantized: [vocab][hidden]. The Markov
    // bias is this head applied to `hidden_out(latent)`, folded once.
    std::vector<float> head;
};

// FP32 reference of one drafter. Every rounding the reference checkpoint does in
// BF16 is reproduced per element (see docs/models/inkling2-mtp.md); the
// projections themselves are FP32 here, so a device comparison has to allow for
// the device's Q8_0 weights and BF16 activations.
class MtpReference {
public:
    explicit MtpReference(MtpFloatWeights weights);

    [[nodiscard]] const MtpGeometry& geometry() const noexcept { return weights_.geometry; }

    // Drops every context row and the f_rnn.
    void reset();
    // Appends `rows` context rows at consecutive positions from `position`:
    // `taps` is [rows][taps][hidden], the four tapped target nodes per position.
    void write_context(std::span<const float> taps, int rows, int position);
    // The Markov head's context for one position's taps: the tap mix through
    // markov_head.dflare_norm. `taps` is [taps][hidden].
    [[nodiscard]] std::vector<float> compute_f_rnn(std::span<const float> taps) const;

    // One block: the anchor token sits at `position`, the drafts at
    // position + 1 .. position + drafts() - 1. `anchor_embedding` is the
    // target's embedding stage for the anchor ([hidden], already normalized).
    // `drafts` receives drafts() token ids; `logits`, when not null, receives
    // [drafts()][vocab] rows of the sampled step's logits (after softcap).
    bool draft_block(std::uint32_t anchor, std::uint32_t position,
                     std::span<const float> anchor_embedding, std::span<const float> f_rnn,
                     std::span<std::uint32_t> drafts, float* logits = nullptr);

    // The last block's hidden rows after the final norm, [block][hidden]: row 0
    // is the anchor's, rows 1.. are the drafts'. Valid after draft_block.
    [[nodiscard]] std::span<const float> hidden() const noexcept { return hidden_; }
    // The folded Markov projection as the reference derived it, [vocab][rank]
    // and [vocab]; the device folds the same two tensors in fp64.
    [[nodiscard]] std::span<const float> fold_weight() const noexcept { return fold_weight_; }
    [[nodiscard]] std::span<const float> fold_bias() const noexcept { return fold_bias_; }
    // softmax(fuse_weight) per row, [layers + 1][taps].
    [[nodiscard]] std::span<const float> fuse_alpha() const noexcept { return fuse_alpha_; }

private:
    MtpFloatWeights weights_;
    std::vector<float> fuse_alpha_;    // [layers + 1][taps]
    std::vector<float> fold_weight_;   // [vocab][rank]
    std::vector<float> fold_bias_;     // [vocab]
    // Context K/V per layer: [position][kv_heads][head_dim] each, grown by
    // write_context and read by the block.
    struct Context {
        std::vector<float> k, v;
        int rows{};
    };
    std::vector<Context> context_;
    std::vector<float> hidden_;   // [block][hidden]
    std::uint32_t position_{};    // the last cached context length
};

}  // namespace strata::inkling2
