#include "strata/models/inkling2/inkling2_checkpoint.hpp"

#include "strata/platform/gguf.hpp"
#include "strata/platform/result.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::inkling2 {
namespace {

constexpr std::uint32_t kF32 = 0;
constexpr std::uint32_t kQ8_0 = 8;
constexpr std::uint32_t kQ5K = 13;
constexpr std::uint32_t kBF16 = 30;
constexpr std::uint32_t kNVFP4 = 40;
constexpr std::uint32_t kPhysicalBlocks = 24;
constexpr std::uint32_t kNvfp4Blocks = 20;

[[noreturn]] void invalid(std::string message) {
    throw std::runtime_error("inkling2: " + std::move(message));
}

[[noreturn]] void invalid_key(std::string_view key, std::string_view expected) {
    invalid("GGUF key " + std::string(key) + ": expected " + std::string(expected));
}

const GgufValue& required(const GgufMetadata& metadata, std::string_view key) {
    if (const auto* value = metadata.find(key)) return *value;
    invalid("missing GGUF key " + std::string(key));
}

std::uint32_t read_uint(const GgufValue& value, std::string_view key, bool allow_zero) {
    const auto number = value.as_int();
    if (!number || *number < (allow_zero ? 0 : 1) ||
        *number > std::numeric_limits<std::uint32_t>::max()) {
        invalid_key(key, allow_zero ? "a uint32" : "a positive uint32");
    }
    return static_cast<std::uint32_t>(*number);
}

double read_number(const GgufValue& value, std::string_view key, bool allow_zero) {
    const auto number = value.as_number();
    if (!number || !std::isfinite(*number) || *number < 0.0 ||
        (!allow_zero && *number == 0.0) || *number > std::numeric_limits<float>::max()) {
        invalid_key(key, allow_zero ? "a finite nonnegative float" : "a finite positive float");
    }
    return *number;
}

Inkling2Config read_config(const GgufMetadata& metadata) {
    const auto* arch = required(metadata, "general.architecture").as_string();
    if (arch == nullptr || *arch != "inkling2") {
        invalid_key("general.architecture", "the string 'inkling2'");
    }

    const auto uint = [&metadata](std::string_view key, bool allow_zero = false) {
        return read_uint(required(metadata, key), key, allow_zero);
    };
    const auto number = [&metadata](std::string_view key, bool allow_zero = false) {
        return read_number(required(metadata, key), key, allow_zero);
    };

    Inkling2Config c;
    c.logical_block_count = uint("inkling2.block_count");
    c.context_length = uint("inkling2.context_length");
    c.embedding_length = uint("inkling2.embedding_length");
    c.feed_forward_length = uint("inkling2.feed_forward_length");
    c.expert_feed_forward_length = uint("inkling2.expert_feed_forward_length");
    c.expert_count = uint("inkling2.expert_count");
    c.expert_used_count = uint("inkling2.expert_used_count");
    c.vocab_size = uint("inkling2.vocab_size");
    c.vocab_size_unpadded = uint("inkling2.vocab_size_unpadded");
    c.key_length = uint("inkling2.attention.key_length");
    c.value_length = uint("inkling2.attention.value_length");
    c.key_length_swa = uint("inkling2.attention.key_length_swa");
    c.value_length_swa = uint("inkling2.attention.value_length_swa");
    c.rope_dimension_count = uint("inkling2.rope.dimension_count", true);
    c.sliding_window = uint("inkling2.attention.sliding_window");
    c.num_loops = uint("inkling2.num_loops");
    c.loop_core_start = uint("inkling2.loop.core_start", true);
    c.loop_core_end = uint("inkling2.loop.core_end");
    c.loop_gate_rank = uint("inkling2.loop.gate_rank");
    c.shortconv_l_cache = uint("inkling2.shortconv.l_cache");
    c.attn_res_block_size = uint("inkling2.attn_res.block_size");
    c.attention_relative_length = uint("inkling2.attention.relative_length");
    c.attention_relative_extent = uint("inkling2.attention.relative_extent");
    c.attention_log_scale_floor = uint("inkling2.attention.log_scale_floor");
    c.rms_norm_eps = number("inkling2.attention.layer_norm_rms_epsilon");
    c.situ_beta = number("inkling2.activation.situ_beta");
    c.situ_linear_beta = number("inkling2.activation.situ_linear_beta");
    c.expert_weights_scale = number("inkling2.expert_weights_scale");
    c.final_logit_softcapping = number("inkling2.final_logit_softcapping", true);
    c.attention_qk_clip = number("inkling2.attention.qk_clip");
    c.attention_relative_clip = number("inkling2.attention.relative_clip");
    c.attention_log_scale_alpha = number("inkling2.attention.log_scale_alpha", true);

    if (c.num_loops < 2 || c.loop_core_end <= c.loop_core_start) {
        invalid("invalid loop metadata (num_loops and loop.core_start/core_end)");
    }
    const std::uint64_t core_length = c.loop_core_end - c.loop_core_start;
    const std::uint64_t repeated = (c.num_loops - 1U) * core_length;
    if (repeated >= c.logical_block_count ||
        c.loop_core_end > c.logical_block_count - repeated) {
        invalid("loop metadata is inconsistent with inkling2.block_count");
    }
    c.block_count = static_cast<std::uint32_t>(c.logical_block_count - repeated);
    if (c.block_count != kPhysicalBlocks) {
        invalid("Mini expert storage profile requires 24 physical blocks, got " +
                std::to_string(c.block_count));
    }
    if (c.expert_used_count > c.expert_count) {
        invalid("inkling2.expert_used_count exceeds inkling2.expert_count");
    }
    if (c.vocab_size_unpadded > c.vocab_size) {
        invalid("inkling2.vocab_size_unpadded exceeds inkling2.vocab_size");
    }
    if (c.key_length != c.value_length || c.key_length_swa != c.value_length_swa) {
        invalid("key and value head dimensions must match in each attention mode");
    }
    if (c.rope_dimension_count != 0) invalid("inkling2.rope.dimension_count must be zero");
    if (c.shortconv_l_cache < 2 || c.shortconv_l_cache > 64) {
        invalid("inkling2.shortconv.l_cache must be in [2, 64]");
    }

    const auto logical_array = [&c, &metadata](std::string_view key) -> const auto& {
        const auto* values = required(metadata, key).as_array();
        if (values == nullptr || values->size() != c.logical_block_count) {
            invalid_key(key, "an array with one entry per logical pass");
        }
        return *values;
    };
    constexpr std::string_view head_key = "inkling2.attention.head_count";
    constexpr std::string_view kv_key = "inkling2.attention.head_count_kv";
    constexpr std::string_view pattern_key = "inkling2.attention.sliding_window_pattern";
    const auto& heads = logical_array(head_key);
    const auto& kv_heads = logical_array(kv_key);
    const auto& pattern = logical_array(pattern_key);
    for (std::uint32_t i = 0; i < c.logical_block_count; ++i) {
        c.head_count.push_back(read_uint(heads[i], head_key, false));
        c.head_count_kv.push_back(read_uint(kv_heads[i], kv_key, false));
        if (c.head_count[i] % c.head_count_kv[i] != 0) {
            invalid("attention head count is not divisible by KV head count at pass " +
                    std::to_string(i));
        }
        const auto sliding = pattern[i].as_bool();
        if (!sliding) invalid_key(pattern_key, "boolean elements");
        c.sliding_window_pattern.push_back(*sliding);

        const auto first = *c.first_logical_pass(*c.physical_block(i));
        if (c.head_count[first] != c.head_count[i] ||
            c.head_count_kv[first] != c.head_count_kv[i] ||
            c.sliding_window_pattern[first] != *sliding) {
            invalid("inconsistent attention head counts or sliding window pattern across "
                    "logical passes " + std::to_string(first) + " and " + std::to_string(i) +
                    " of the same physical block");
        }
    }

    // Quantization is not an architecture KV. Pin the exact UD-Q4_K_M profile
    // rather than allowing the input descriptors to define their own expected types.
    c.expert_quant.assign(c.block_count, Inkling2ExpertQuant::Q5K_Q8_0);
    std::fill_n(c.expert_quant.begin(), kNvfp4Blocks, Inkling2ExpertQuant::Nvfp4);
    return c;
}

std::string shape_string(const std::vector<std::uint64_t>& shape) {
    std::string result = "[";
    for (const auto dimension : shape) {
        if (result.size() > 1) result += ", ";
        result += std::to_string(dimension);
    }
    return result + "]";
}

void validate_tensors(const Inkling2Config& config, const GgufMetadata& metadata) {
    std::unordered_map<std::string_view, const GgufTensorInfo*> by_name;
    std::vector<const GgufTensorInfo*> by_offset;
    by_name.reserve(metadata.tensors.size());
    by_offset.reserve(metadata.tensors.size());
    for (const auto& tensor : metadata.tensors) {
        if (!by_name.emplace(tensor.name, &tensor).second) {
            invalid("duplicate tensor " + tensor.name);
        }
        by_offset.push_back(&tensor);
    }
    for (const auto& expected : expected_tensors(config)) {
        const auto found = by_name.find(expected.name);
        if (found == by_name.end()) invalid("missing tensor " + expected.name);
        const auto& tensor = *found->second;
        if (tensor.shape != expected.shape) {
            invalid("tensor " + tensor.name + " has shape " + shape_string(tensor.shape) +
                    ", expected " + shape_string(expected.shape));
        }
        if (tensor.type != expected.ggml_type) {
            invalid("tensor " + tensor.name + " has GGML type " + std::to_string(tensor.type) +
                    ", expected " + std::to_string(expected.ggml_type));
        }
        // A ggml row is independently block-encoded. A divisible total
        // element count alone is not sufficient for the runtime to slice it.
        if (!gguf_tensor_bytes(tensor.type, std::span(tensor.shape).first(1))) {
            invalid("tensor " + tensor.name + " has a row not aligned to its GGML type");
        }
        const auto bytes = gguf_tensor_bytes(tensor.type, tensor.shape);
        if (!bytes || tensor.bytes != *bytes) invalid("invalid payload size for " + tensor.name);
        by_name.erase(found);
    }
    // List unexpected tensors in descriptor order rather than hash iteration order.
    for (const auto& tensor : metadata.tensors) {
        if (by_name.contains(tensor.name)) invalid("unexpected tensor " + tensor.name);
    }

    if (metadata.alignment == 0 || metadata.data_offset % metadata.alignment != 0 ||
        metadata.data_offset > metadata.file_size) {
        invalid("invalid GGUF data section alignment or bounds");
    }
    std::sort(by_offset.begin(), by_offset.end(), [](const auto* a, const auto* b) {
        return a->absolute_offset < b->absolute_offset;
    });
    auto end = metadata.data_offset;
    for (const auto* tensor : by_offset) {
        const auto offset = tensor->absolute_offset;
        if (offset < metadata.data_offset || offset - metadata.data_offset != tensor->offset ||
            tensor->offset % metadata.alignment != 0 || offset > metadata.file_size ||
            tensor->bytes > metadata.file_size - offset) {
            invalid("invalid payload offset or bounds for " + tensor->name);
        }
        if (offset < end) invalid("overlapping tensor payload for " + tensor->name);
        end = offset + tensor->bytes;
    }
}

Inkling2TokenizerData read_tokenizer(GgufMetadata& metadata, std::uint32_t vocab) {
    // The parsed metadata is local to open(); transfer string buffers instead
    // of making a second full copy of the token vocabulary and merge list.
    const auto mutable_value = [&metadata](std::string_view key) -> GgufValue& {
        for (auto& [name, value] : metadata.values) {
            if (name == key) return value;
        }
        invalid("missing GGUF key " + std::string(key));
    };
    const auto text = [&mutable_value](std::string_view key) {
        auto& value = mutable_value(key);
        if (value.type != GgufValueType::String) invalid_key(key, "a string");
        return std::move(value.string_value);
    };
    const auto texts = [&mutable_value](std::string_view key) {
        auto& value = mutable_value(key);
        if (value.type != GgufValueType::Array || value.element_type != GgufValueType::String) {
            invalid_key(key, "a string array");
        }
        std::vector<std::string> output;
        output.reserve(value.array.size());
        for (auto& item : value.array) output.push_back(std::move(item.string_value));
        return output;
    };
    const auto token_id = [vocab](const GgufValue& value, std::string_view key) {
        const auto id = read_uint(value, key, true);
        if (id >= vocab) invalid_key(key, "a token ID within the unpadded vocabulary");
        return id;
    };
    const auto boolean = [&metadata](std::string_view key) {
        const auto value = required(metadata, key).as_bool();
        if (!value) invalid_key(key, "a bool");
        return *value;
    };

    Inkling2TokenizerData tokenizer;
    tokenizer.model = text("tokenizer.ggml.model");
    tokenizer.pre = text("tokenizer.ggml.pre");
    if (tokenizer.model != "gpt2") invalid_key("tokenizer.ggml.model", "'gpt2'");
    if (tokenizer.pre != "inkling2") invalid_key("tokenizer.ggml.pre", "'inkling2'");
    tokenizer.tokens = texts("tokenizer.ggml.tokens");
    if (tokenizer.tokens.size() != vocab) {
        invalid_key("tokenizer.ggml.tokens", "one string per unpadded vocabulary entry");
    }
    constexpr std::string_view type_key = "tokenizer.ggml.token_type";
    const auto& types = required(metadata, type_key);
    if (types.type != GgufValueType::Array || types.element_type != GgufValueType::I32 ||
        types.array.size() != vocab) {
        invalid_key(type_key, "one int32 per unpadded vocabulary entry");
    }
    tokenizer.token_type.reserve(vocab);
    for (const auto& type : types.array) {
        tokenizer.token_type.push_back(static_cast<std::int32_t>(type.signed_value));
    }
    tokenizer.merges = texts("tokenizer.ggml.merges");
    constexpr std::string_view bos_key = "tokenizer.ggml.bos_token_id";
    if (const auto* bos = metadata.find(bos_key)) tokenizer.bos_token_id = token_id(*bos, bos_key);
    constexpr std::string_view eos_key = "tokenizer.ggml.eos_token_id";
    constexpr std::string_view eot_key = "tokenizer.ggml.eot_token_id";
    constexpr std::string_view pad_key = "tokenizer.ggml.padding_token_id";
    tokenizer.eos_token_id = token_id(required(metadata, eos_key), eos_key);
    tokenizer.eot_token_id = token_id(required(metadata, eot_key), eot_key);
    tokenizer.padding_token_id = token_id(required(metadata, pad_key), pad_key);
    tokenizer.add_bos_token = boolean("tokenizer.ggml.add_bos_token");
    tokenizer.add_eos_token = boolean("tokenizer.ggml.add_eos_token");
    tokenizer.clean_spaces = boolean("tokenizer.ggml.clean_spaces");
    if (tokenizer.add_bos_token && !tokenizer.bos_token_id) invalid("add_bos_token requires a BOS ID");
    tokenizer.chat_template = text("tokenizer.chat_template");
    return tokenizer;
}

}  // namespace

std::optional<std::uint32_t> Inkling2Config::physical_block(std::uint32_t pass) const noexcept {
    if (pass >= logical_block_count || loop_core_end <= loop_core_start || num_loops == 0) {
        return std::nullopt;
    }
    if (pass < loop_core_start) return pass;
    const std::uint64_t core_length = loop_core_end - loop_core_start;
    const std::uint64_t in_core = pass - loop_core_start;
    if (in_core < core_length * num_loops) {
        return static_cast<std::uint32_t>(loop_core_start + in_core % core_length);
    }
    return static_cast<std::uint32_t>(pass - core_length * (num_loops - 1U));
}

std::optional<std::uint32_t> Inkling2Config::first_logical_pass(std::uint32_t block) const noexcept {
    if (block >= block_count || loop_core_end <= loop_core_start || num_loops == 0) {
        return std::nullopt;
    }
    if (block < loop_core_end) return block;
    const std::uint64_t core_length = loop_core_end - loop_core_start;
    return static_cast<std::uint32_t>(block + core_length * (num_loops - 1U));
}

std::vector<Inkling2TensorSpec> expected_tensors(const Inkling2Config& c) {
    std::vector<Inkling2TensorSpec> expected;
    std::string prefix;
    const auto add = [&expected, &prefix](std::string_view name, std::uint32_t type,
                                         std::initializer_list<std::uint64_t> shape) {
        expected.push_back({prefix + std::string(name), type, shape});
    };
    const std::uint64_t emb = c.embedding_length;
    const std::uint64_t conv = c.shortconv_l_cache;
    const std::uint64_t rel = c.attention_relative_length;
    const std::uint64_t experts = c.expert_count;
    const std::uint64_t ff = c.expert_feed_forward_length;
    const std::uint64_t rank = c.loop_gate_rank;

    add("loop_kv_res_query.weight", kF32, {emb, c.block_count});
    add("loop_res_query.weight", kF32, {emb, c.block_count});
    add("output.weight", kQ8_0, {emb, c.vocab_size});
    add("output_norm.weight", kF32, {emb});
    add("output_res_query.weight", kF32, {emb});
    add("token_embd.weight", kQ8_0, {emb, c.vocab_size});
    add("token_embd_norm.weight", kF32, {emb});

    for (std::uint32_t block = 0; block < c.block_count; ++block) {
        prefix = "blk." + std::to_string(block) + ".";
        const auto pass = c.first_logical_pass(block).value();
        const bool sliding = c.sliding_window_pattern.at(pass);
        const std::uint64_t heads = c.head_count.at(pass);
        const std::uint64_t kv_heads = c.head_count_kv.at(pass);
        const std::uint64_t key = sliding ? c.key_length_swa : c.key_length;
        const std::uint64_t value = sliding ? c.value_length_swa : c.value_length;
        const auto q_width = heads * key;
        const auto k_width = kv_heads * key;
        const auto v_width = kv_heads * value;

        add("attn_gate.weight", kQ8_0, {emb, heads * value});
        add("attn_k.weight", kQ8_0, {emb, k_width});
        add("attn_k_conv.weight", kF32, {conv, k_width});
        add("attn_output.weight", kQ8_0, {heads * value, emb});
        add("attn_post_conv.weight", kF32, {conv, emb});
        add("attn_q.weight", kQ8_0, {emb, q_width});
        add("attn_q_clip.weight", kF32, {key, heads});
        add("attn_rel.weight", kQ8_0, {emb, rel * heads});
        add("attn_rel_bias.weight", kF32,
            {rel, sliding ? c.sliding_window : c.attention_relative_extent});
        add("attn_rel_clip.weight", kF32, {rel, heads});
        add("attn_sink_proj.weight", kBF16, {emb, heads});
        add("attn_v.weight", kQ8_0, {emb, v_width});
        add("attn_v_conv.weight", kF32, {conv, v_width});
        if (sliding) {
            add("attn_norm.weight", kF32, {emb});
            if (block != 0) add("attn_res_query.weight", kF32, {emb});
        } else {
            add("attn_k_conv_proj.weight", kBF16, {emb, conv * kv_heads});
            add("attn_v_conv_proj.weight", kBF16, {emb, conv * kv_heads});
            add("attn_q_inp_norm.weight", kF32, {emb});
            add("attn_k_inp_norm.weight", kF32, {emb});
            add("attn_v_inp_norm.weight", kF32, {emb});
            if (block != 0) add("attn_res_query.weight", kF32, {emb, 3});
        }

        add("exp_probs_b.bias", kF32, {experts});
        add("ffn_gate_inp.weight", kF32, {emb, experts});
        add("ffn_norm.weight", kF32, {emb});
        add("ffn_post_conv.weight", kF32, {conv, emb});
        add("ffn_res_query.weight", kF32, {emb});
        switch (c.expert_quant.at(block)) {
            case Inkling2ExpertQuant::Nvfp4:
                add("ffn_gate_up_exps.weight", kNVFP4, {emb, 2 * ff, experts});
                add("ffn_down_exps.weight", kNVFP4, {ff, emb, experts});
                add("ffn_gate_up_exps.scale", kF32, {experts});
                add("ffn_down_exps.scale", kF32, {experts});
                break;
            case Inkling2ExpertQuant::Q5K_Q8_0:
                add("ffn_gate_up_exps.weight", kQ5K, {emb, 2 * ff, experts});
                add("ffn_down_exps.weight", kQ8_0, {ff, emb, experts});
                break;
        }

        if (block >= c.loop_core_start && block < c.loop_core_end) {
            for (const std::string_view branch : {"loop_attn", "loop_k", "loop_mlp", "loop_v"}) {
                add(std::string(branch) + "_down.weight", kF32, {2 * emb, rank});
                add(std::string(branch) + "_forget.weight", kF32, {rank, emb});
                add(std::string(branch) + "_gain.weight", kF32, {rank, emb});
            }
        }
    }
    return expected;
}

const Inkling2TensorView* Inkling2Checkpoint::find(std::string_view name) const noexcept {
    const auto found = std::lower_bound(tensors.begin(), tensors.end(), name,
        [](const auto& tensor, std::string_view key) { return tensor.name < key; });
    return found != tensors.end() && found->name == name ? &*found : nullptr;
}

ParseResult<Inkling2Config> parse_inkling2_config(const GgufMetadata& metadata) {
    ParseResult<Inkling2Config> result;
    try {
        result.value = read_config(metadata);
    } catch (const std::runtime_error& error) {
        result.errors.emplace_back(error.what());
    }
    return result;
}

ValidationResult validate_inkling2_checkpoint(const GgufMetadata& metadata) {
    ValidationResult result;
    try {
        validate_tensors(read_config(metadata), metadata);
    } catch (const std::runtime_error& error) {
        result.errors.emplace_back(error.what());
    }
    return result;
}

ParseResult<Inkling2Checkpoint> open_inkling2_checkpoint(const std::string& path) {
    ParseResult<Inkling2Checkpoint> result;
    auto parsed = load_gguf_metadata(path);
    if (!parsed.ok()) {
        result.errors = std::move(parsed.errors);
        return result;
    }
    auto& metadata = parsed.value;
    try {
        Inkling2Checkpoint checkpoint;
        checkpoint.config = read_config(metadata);
        validate_tensors(checkpoint.config, metadata);
        checkpoint.tokenizer = read_tokenizer(metadata, checkpoint.config.vocab_size_unpadded);
        checkpoint.data_offset = metadata.data_offset;
        checkpoint.file_size = metadata.file_size;
        checkpoint.tensors.reserve(metadata.tensors.size());
        for (auto& tensor : metadata.tensors) {
            checkpoint.tensors.push_back({std::move(tensor.name), tensor.type,
                                          std::move(tensor.shape), tensor.absolute_offset,
                                          tensor.bytes});
        }
        std::sort(checkpoint.tensors.begin(), checkpoint.tensors.end(),
                  [](const auto& a, const auto& b) { return a.name < b.name; });
        result.value = std::move(checkpoint);
    } catch (const std::runtime_error& error) {
        result.errors.emplace_back(path + ": " + error.what());
    }
    return result;
}

}  // namespace strata::inkling2
