#pragma once

#include "strata/platform/gguf.hpp"
#include "strata/platform/result.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace strata::inkling2 {

// An expected tensor and a validated file slice, both in ggml dimension order
// (shape[0] is the innermost dimension). Types are GGML storage type IDs.
struct Inkling2TensorSpec {
    std::string name;
    std::uint32_t ggml_type{};
    std::vector<std::uint64_t> shape;
};

struct Inkling2TensorView {
    std::string name;
    std::uint32_t ggml_type{};
    std::vector<std::uint64_t> shape;
    std::uint64_t absolute_offset{}; // relative to the beginning of a whole-file mmap
    std::uint64_t bytes{};           // payload length, excluding any alignment padding
};

enum class Inkling2ExpertQuant {
    Nvfp4,    // both expert tensors are NVFP4, each with per-expert F32 scales
    Q5K_Q8_0, // Q5_K gate/up, Q8_0 down, no separate scales
};

struct Inkling2Config {
    std::uint32_t block_count{};         // physical blocks with stored weights
    std::uint32_t logical_block_count{}; // inkling2.block_count, including loop repetitions
    std::uint32_t context_length{};
    std::uint32_t embedding_length{};
    std::uint32_t feed_forward_length{};
    std::uint32_t expert_feed_forward_length{};
    std::uint32_t expert_count{};
    std::uint32_t expert_used_count{};
    std::uint32_t vocab_size{};          // padded embedding/output dimension
    std::uint32_t vocab_size_unpadded{};
    std::uint32_t key_length{};
    std::uint32_t value_length{};
    std::uint32_t key_length_swa{};
    std::uint32_t value_length_swa{};
    std::uint32_t rope_dimension_count{};
    std::uint32_t sliding_window{};
    std::uint32_t num_loops{};
    std::uint32_t loop_core_start{};     // inclusive physical block index
    std::uint32_t loop_core_end{};       // exclusive physical block index
    std::uint32_t loop_gate_rank{};
    std::uint32_t shortconv_l_cache{};
    std::uint32_t attn_res_block_size{};
    std::uint32_t attention_relative_length{};
    std::uint32_t attention_relative_extent{};
    std::uint32_t attention_log_scale_floor{};
    double rms_norm_eps{};
    double situ_beta{};
    double situ_linear_beta{};
    double expert_weights_scale{};
    double final_logit_softcapping{};
    double attention_qk_clip{};
    double attention_relative_clip{};
    double attention_log_scale_alpha{};

    // Indexed by LOGICAL pass, exactly as stored (48 entries in the Mini).
    std::vector<std::uint32_t> head_count;
    std::vector<std::uint32_t> head_count_kv;
    std::vector<bool> sliding_window_pattern;
    // The supported Mini checkpoint's storage profile, indexed by PHYSICAL block.
    std::vector<Inkling2ExpertQuant> expert_quant;

    [[nodiscard]] std::optional<std::uint32_t> physical_block(
        std::uint32_t logical_pass) const noexcept;
    [[nodiscard]] std::optional<std::uint32_t> first_logical_pass(
        std::uint32_t physical_block) const noexcept;
};

// Owning raw metadata; no parsing of merge pairs, pretokenizer rules, or templates.
struct Inkling2TokenizerData {
    std::string model;
    std::string pre;
    std::vector<std::string> tokens;
    std::vector<std::int32_t> token_type;
    std::vector<std::string> merges;
    std::optional<std::uint32_t> bos_token_id;
    std::uint32_t eos_token_id{};
    std::uint32_t eot_token_id{};
    std::uint32_t padding_token_id{};
    bool add_bos_token{};
    bool add_eos_token{};
    bool clean_spaces{};
    std::string chat_template;
};

struct Inkling2Checkpoint {
    Inkling2Config config;
    Inkling2TokenizerData tokenizer;
    std::uint64_t data_offset{};
    std::uint64_t file_size{};
    std::vector<Inkling2TensorView> tensors; // sorted by name for lookup

    // Does not access the file; nullptr when the exact GGUF name is absent.
    [[nodiscard]] const Inkling2TensorView* find(std::string_view name) const noexcept;
};

[[nodiscard]] ParseResult<Inkling2Config> parse_inkling2_config(const GgufMetadata& metadata);

// Inventory for a valid parsed config. Includes physical blocks only.
[[nodiscard]] std::vector<Inkling2TensorSpec> expected_tensors(const Inkling2Config& config);

// Validates architecture metadata and tensor descriptors; no tensor payload I/O.
[[nodiscard]] ValidationResult validate_inkling2_checkpoint(const GgufMetadata& metadata);

// Validates the checkpoint, also extracting raw tokenizer metadata. Does not
// mmap or decode weights; offsets in the returned views can address a caller's mmap.
[[nodiscard]] ParseResult<Inkling2Checkpoint> open_inkling2_checkpoint(const std::string& path);

}  // namespace strata::inkling2
