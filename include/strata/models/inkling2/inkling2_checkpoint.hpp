#pragma once

// Inkling-2-Mini GGUF checkpoint contract.
//
// open_inkling2_checkpoint parses the "inkling2.*" metadata keys, checks
// every tensor of the file against the pinned inventory (name, GGML type
// id, shape), and returns the parsed configuration plus one view per
// tensor (absolute file offset, bytes). It never maps tensor payloads.

#include "strata/platform/gguf.hpp"
#include "strata/platform/result.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::inkling2 {

// One expected tensor: exact GGUF name, GGML type id, ggml-ordered shape.
struct Inkling2TensorSpec {
    std::string name;
    std::uint32_t ggml_type{};
    std::vector<std::uint64_t> shape;
};

// Architecture facts, parsed verbatim from the "inkling2.*" GGUF keys.
struct Inkling2Config {
    std::uint32_t block_count{};         // 24 physical blocks (blk.0 .. blk.23)
    std::uint32_t logical_block_count{}; // inkling2.block_count (48)
    std::uint32_t context_length{};      // 1048576
    std::uint32_t embedding_length{};    // 2304
    std::uint32_t feed_forward_length{}; // 1152
    std::uint32_t expert_count{};        // 128
    std::uint32_t expert_used_count{};   // 8
    std::uint32_t head_count{};          // 24
    std::uint32_t head_count_kv{};       // 8
    std::uint32_t key_length{};          // 128
    std::uint32_t value_length{};        // 128
    std::uint32_t num_loops{};           // 3
    std::uint32_t loop_core_start{};     // 6
    std::uint32_t loop_core_end{};       // 18 (exclusive)
    std::uint32_t shortconv_l_cache{};   // 4
    double rms_norm_eps{};               // 1e-6
    double situ_beta{};                  // 4.0
    double situ_linear_beta{};           // 25.0
    double attn_res_block_size{};        // 6
    double final_logit_softcapping{};    // 30.0
    double attention_relative_length{};  // 16
    double attention_relative_extent{};  // 1024
    double attention_relative_clip{};    // 8.0
    double attention_log_scale_floor{};  // 8192
    double attention_log_scale_alpha{};  // 0.1
    // Per logical block: true when attention is sliding-window.
    std::vector<bool> sliding_window_pattern;
};

// Everything a later slice needs from one opened checkpoint: the parsed
// configuration plus every tensor as observed (name, type, offset, bytes).
struct Inkling2Checkpoint {
    Inkling2Config config;
    std::vector<Inkling2TensorView> tensors;

    // View lookup by exact GGUF name; nullptr when absent.
    [[nodiscard]] const Inkling2TensorView* find(
        std::string_view name) const noexcept;
};

// The tensor inventory the architecture defines for `config`, in file order
// (top-level tensors first, then every physical block in order).
[[nodiscard]] std::vector<Inkling2TensorSpec> expected_tensors(
    const Inkling2Config& config);

// Parses and validates an Inkling-2-Mini GGUF file: architecture string,
// every "inkling2.*" key, and every tensor against the pinned shapes above.
// Never maps tensor payloads; safe on a 16 GB checkpoint.
[[nodiscard]] ParseResult<Inkling2Checkpoint> open_inkling2_checkpoint(
    const std::string& path);

}  // namespace strata::inkling2
