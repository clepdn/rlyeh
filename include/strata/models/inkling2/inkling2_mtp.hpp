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
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strata::inkling2 {

// The drafter's hidden width, which is the target's: the tap rows and the
// block's rows are all this wide.
inline constexpr int kMtpHidden = 2304;

// One checkpoint tensor: name, dtype and the shape every reference agrees on.
struct MtpTensorSpec {
    const char* name;
    const char* dtype;          // "BF16" only, today
    int dimensions[3];          // row-major, most significant first
    int rank;
};

// The 54 tensors of mtp.safetensors, in the order the file stores them.
[[nodiscard]] std::span<const MtpTensorSpec> mtp_tensor_census() noexcept;

// An upper bound on the device memory one drafter will take at this context:
// its weights (the Q8_0 projections, the BF16 Markov head and the Q8_0 fold), its
// scratch, and the context rings, of which only the full-attention layer grows
// with the context. The device placement needs this *before* the drafter exists,
// because the drafter is allocated after the spine and before the expert arena,
// so the bytes it will take cannot be handed to the arena or to all-VRAM mode.
// Measured on the shipping checkpoint: 643 MiB at 1k, 679 at 10k, 766 at 32k;
// this returns 640 MiB + 4 KiB per context token, which covers all three.
[[nodiscard]] std::uint64_t mtp_device_bytes_estimate(std::uint32_t context) noexcept;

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

// One BF16 matrix of a loaded checkpoint as Q8_0 rows ([rows][k], k % 32 == 0):
// the drafter's 27 projections ship quantized to save VRAM out of the expert
// arena, which is what Unsloth's drafter GGUF does too.
[[nodiscard]] std::vector<std::byte> mtp_quantize_q8_0(const std::vector<std::byte>& bf16, int rows,
                                                     int k);

// Host FP32 copy of a loaded checkpoint's weights: the FP32 reference's input.
// `head` is the target's output head, [vocab][hidden] FP32 rows. Every BF16
// payload is widened as it stands (no requantization), and `vocab` also fixes
// the drafter's vocabulary.
[[nodiscard]] MtpFloatWeights mtp_float_weights(const MtpCheckpoint& checkpoint, const float* head,
                                                int vocab);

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
    // Stores the context K/V rounded to BF16, which is what the device path
    // keeps (its context ring is BF16); off by default, so the reference stays
    // the FP32 oracle of a block whose context is exactly the taps' projection.
    void set_context_bf16(bool enabled) noexcept { context_bf16_ = enabled; }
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
    bool context_bf16_{};         // round the context K/V like the device's ring
};


// --- Device path ------------------------------------------------------------
//
// One drafter on one CUDA device and stream: its BF16 weights, its context K/V
// (one row per consumed position, a 1024-slot ring on the two local layers and
// the whole context on the full one), and the scratch the block needs. The
// device path follows docs/models/inkling2-mtp.md with FP32 activations and
// BF16 weights; the FP32 reference above is its oracle.
class MtpDevice {
public:
    MtpDevice();
    ~MtpDevice();
    MtpDevice(const MtpDevice&) = delete;
    MtpDevice& operator=(const MtpDevice&) = delete;

    [[nodiscard]] static int count() noexcept;
    // `checkpoint` supplies the drafter's weights (BF16 payloads), `head_q8` the
    // target's Q8_0 output head the Markov bias folds and the base logits go
    // through, `vocab` its unpadded row count. `context` bounds the positions
    // the context K/V can hold. The stream is a cudaStream_t the caller owns.
    [[nodiscard]] bool initialize(const MtpCheckpoint& checkpoint, const void* head_q8, int vocab,
                                 int context, void* stream, std::string& error);
    // Drops every context row (a new sequence).
    [[nodiscard]] bool reset(std::string& error);
    // Appends `rows` context rows at consecutive positions from `position`:
    // `taps` is BF16 device memory holding the four tapped target nodes
    // slot-major, tap t of row r at taps[t * rows * hidden + r * hidden] (the
    // layout the runtime's tap capture writes). Async on the object's stream.
    // `tap_stride` is the distance between two taps of the same row; row r of
    // tap t is at taps[t * tap_stride + r * hidden]. The runtime's capture
    // stores [5][rows][hidden], so it passes rows * hidden.
    [[nodiscard]] bool write_context(int position, int rows, const std::uint16_t* taps,
                                     std::size_t tap_stride, std::string& error);
    // One block. `anchor_embedding` is the target's embedding stage for the
    // anchor (BF16 [hidden]), `f_rnn` the Markov head's context (FP32 [hidden]),
    // `position` the anchor's position. `count` is how many drafts to propose
    // (1 to drafts()), and only those steps run: the Markov recurrence is
    // sequential and each step costs a vocabulary-wide folded bias, so a block is
    // never paid for at the geometry's width when the plan asks for less.
    // `drafts` therefore receives `count` host token ids; `logits`, when not
    // null, receives [count][vocab] FP32 rows of the step logits. Synchronizes
    // the stream before touching `drafts`.
    [[nodiscard]] bool draft_block(int position, std::uint32_t anchor,
                                   const std::uint16_t* anchor_embedding, const float* f_rnn,
                                   int count, std::uint32_t* drafts, float* logits, std::string& error);
    // The Markov head's context for one position's taps, BF16 with tap t at
    // taps[t * hidden].
    [[nodiscard]] bool compute_f_rnn(const std::uint16_t* taps, std::size_t tap_stride, float* f_rnn,
                                     std::string& error);
    // The block's post-norm hidden rows of the last call, BF16 [block][hidden],
    // for the device/reference comparison.
    [[nodiscard]] bool read_hidden(std::uint16_t* out, std::size_t elements, std::string& error);
    [[nodiscard]] std::size_t vram_bytes() const noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace strata::inkling2
