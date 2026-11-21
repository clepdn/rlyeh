#pragma once

// Flint checkpoint contract.
//
// This is the only place that knows the exact shapes and tensor names of the
// Flint checkpoint. The runtime opens shards itself (experts are streamed, not
// mapped), so this header returns positions into the shard files rather than
// bytes. Everything is validated against the checkpoint before a single
// weight is uploaded; a checkpoint that drifts from the contract is rejected
// instead of run approximately.
//
// The architecture constants come from the shipped config and the upstream
// `flint_sglang/model.py`:
//   49 layers, first 2 dense SwiGLU, 47 sigmoid-routed MoE (256 experts,
//   top 6, renormalized), shared expert 1024, hidden 2048, 32 Q heads /
//   4 KV heads, head_dim 128, 35 sliding layers (window 513 including the
//   current token), 14 full layers with no RoPE, learned per-head sinks.

#include "strata/engine/expert_record.hpp"
#include "strata/models/common/tokenizer.hpp"
#include "strata/platform/result.hpp"
#include "strata/platform/safetensors.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strata::flint {

inline constexpr int kFlintHidden = 2048;
inline constexpr int kFlintLayers = 49;
inline constexpr int kFlintHeads = 32;
inline constexpr int kFlintKvHeads = 4;
inline constexpr int kFlintHeadDim = 128;
inline constexpr int kFlintExperts = 256;
inline constexpr int kFlintExpertsPerToken = 6;
inline constexpr int kFlintMoeIntermediate = 512;
inline constexpr int kFlintSharedIntermediate = 1024;
inline constexpr int kFlintDenseIntermediate = 6144;
inline constexpr int kFlintVocab = 150144;
inline constexpr int kFlintSlidingWindow = 513;
inline constexpr int kFlintDenseLayers = 2;
inline constexpr int kFlintMoeLayers = kFlintLayers - kFlintDenseLayers;

struct FlintConfig {
    std::string model_type;
    std::vector<std::string> architectures;
    int hidden_size{};
    int intermediate_size{};
    int num_hidden_layers{};
    int num_attention_heads{};
    int num_key_value_heads{};
    int head_dim{};
    int num_experts{};
    int num_experts_per_tok{};
    int moe_intermediate_size{};
    int shared_expert_intermediate_size{};
    int vocab_size{};
    int max_position_embeddings{};
    int sliding_window{};
    int bos_token_id{};
    std::vector<int> eos_token_ids;
    double rms_norm_eps{};
    double rope_theta{};
    bool use_sliding_window{};
    bool attention_bias{true};
    bool tie_word_embeddings{true};
    bool norm_topk_prob{};
    int decoder_sparse_step{};
    std::string hidden_act;
    std::string router_score_function;
    std::string softmax_type;
    std::vector<std::string> layer_types;
    std::vector<int> no_rope_layer_indices;
    std::vector<int> mlp_only_layers;

    [[nodiscard]] bool is_dense_layer(int layer) const noexcept {
        for (const auto value : mlp_only_layers)
            if (value == layer) return true;
        return false;
    }
    [[nodiscard]] bool is_sliding_layer(int layer) const noexcept {
        return layer >= 0 && static_cast<std::size_t>(layer) < layer_types.size() &&
               layer_types[static_cast<std::size_t>(layer)] == "sliding_attention";
    }
    [[nodiscard]] bool skips_rope(int layer) const noexcept {
        for (const auto value : no_rope_layer_indices)
            if (value == layer) return true;
        return false;
    }
};

enum class FlintWeightFormat : std::uint8_t { Bf16Safetensors, Nvfp4Gguf };

// How a FlintTensorRef's bytes are encoded. The runtime decides from this,
// not from the file name or the tensor name.
enum class FlintTensorEncoding : std::uint8_t { Bf16, F32, Nvfp4 };

struct FlintTensorRef {
    int shard{-1};
    // Absolute byte offset in shard_paths[shard]. For GGUF the data section
    // offset is already folded in.
    std::uint64_t offset{};
    std::uint64_t bytes{};
    FlintTensorEncoding encoding{FlintTensorEncoding::Bf16};
    // Multiplies the matmul output. 1 for BF16/F32; the sibling F32
    // `X.scale` value for NVFP4, one per expert for routed projections.
    float global_scale{1.0F};
};

struct FlintExpertRef {
    // gate_proj, up_proj, down_proj in that order.
    FlintTensorRef projections[3];
};

struct FlintCheckpoint {
    FlintWeightFormat format{FlintWeightFormat::Bf16Safetensors};
    // The path load_flint_checkpoint was given: the BF16 model directory or
    // the GGUF file.
    std::string model_path;
    FlintConfig config;
    std::vector<std::string> shard_paths;
    // Dense/spine tensors by checkpoint name.
    std::unordered_map<std::string, FlintTensorRef> tensors;
    // Indexed [layer * num_experts + expert] for MoE layers; empty entries for
    // the two dense layers.
    std::vector<FlintExpertRef> experts;
    std::uint64_t expert_record_bytes{};
    std::uint64_t total_expert_bytes{};
    int moe_layers{};
    int dense_layers{};
};

// Reads and parses <directory>/config.json.
[[nodiscard]] ParseResult<FlintConfig> parse_flint_config(const std::string& model_directory);
// Same, from text, for validation tests.
[[nodiscard]] ParseResult<FlintConfig> parse_flint_config_text(std::string_view json);
// The architecture invariants the kernels are written for.
[[nodiscard]] ValidationResult validate_flint_config(const FlintConfig& config);

// Accepts a BF16 directory (config.json + safetensors), a GGUF file, or a
// directory holding exactly one *.gguf file. Parses the metadata, validates
// every tensor name, shape and encoding against the Flint contract and reads
// only the tiny per-tensor F32 global-scale payloads. Does not read weights.
[[nodiscard]] ParseResult<FlintCheckpoint> load_flint_checkpoint(
    const std::string& model_path);

// Routed-expert geometry for the engine's tiered expert cache: one spec per
// layer, empty for the dense layers, num_experts experts selecting
// num_experts_per_tok, one record class, one pass per token.
[[nodiscard]] std::vector<ExpertLayerSpec> flint_expert_layers(const FlintConfig& config);

// The byte layout of every routed-expert record as the tiers move it: gate,
// up and down back to back in their stored encoding (all BF16 or all NVFP4).
// Per-expert global scales stay on the FlintTensorRefs. Fails when the
// records disagree with each other, with the configured shapes, or carry a
// non-finite scale.
[[nodiscard]] ParseResult<ExpertRecordLayout> flint_expert_record_layout(
    const FlintCheckpoint& checkpoint);

// tokenizer.json for BF16 safetensors, or the byte-level BPE tokenizer
// reconstructed from a GGUF `tokenizer.ggml.*` metadata block, with
// TokenizerContract::Flint semantics. IDs match the reference tokenizer.json.
[[nodiscard]] ParseResult<ModelTokenizer> load_flint_tokenizer(
    const FlintCheckpoint& checkpoint);

}  // namespace strata::flint
