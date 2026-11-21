#include "strata/models/flint/flint_checkpoint.hpp"

#include "strata/platform/gguf.hpp"

#include "../../platform/json_cursor.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::flint {

namespace {

using detail::JsonCursor;

[[nodiscard]] int read_int(JsonCursor& cursor) {
    const double value = cursor.parse_number();
    if (!std::isfinite(value) || std::floor(value) != value ||
        value < static_cast<double>(std::numeric_limits<int>::min()) ||
        value > static_cast<double>(std::numeric_limits<int>::max()))
        throw std::runtime_error("config value is not a 32-bit integer");
    return static_cast<int>(value);
}

[[nodiscard]] std::vector<std::string> read_string_array(JsonCursor& cursor) {
    std::vector<std::string> values;
    cursor.expect('[');
    if (cursor.consume(']')) return values;
    for (;;) {
        values.push_back(cursor.parse_string());
        if (cursor.consume(']')) break;
        cursor.expect(',');
    }
    return values;
}

[[nodiscard]] std::vector<int> read_int_array(JsonCursor& cursor) {
    std::vector<int> values;
    cursor.expect('[');
    if (cursor.consume(']')) return values;
    for (;;) {
        values.push_back(read_int(cursor));
        if (cursor.consume(']')) break;
        cursor.expect(',');
    }
    return values;
}

void read_eos_ids(JsonCursor& cursor, std::vector<int>& ids) {
    if (cursor.peek() == '[') {
        ids = read_int_array(cursor);
        return;
    }
    ids.clear();
    ids.push_back(read_int(cursor));
}

[[nodiscard]] bool contains(const std::vector<std::string>& values, std::string_view wanted) {
    return std::find(values.begin(), values.end(), wanted) != values.end();
}

[[nodiscard]] bool contains(const std::vector<int>& values, int wanted) {
    return std::find(values.begin(), values.end(), wanted) != values.end();
}

[[nodiscard]] std::string expect_equal(int actual, int expected, const char* name) {
    if (actual == expected) return {};
    return std::string(name) + " is " + std::to_string(actual) + ", expected " +
           std::to_string(expected);
}

[[nodiscard]] std::string shape_text(std::span<const std::uint64_t> shape) {
    std::string text = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0U) text += ", ";
        text += std::to_string(shape[i]);
    }
    return text + "]";
}

[[nodiscard]] FlintTensorEncoding tensor_encoding(SafetensorsDtype dtype) {
    switch (dtype) {
        case SafetensorsDtype::Bf16:
            return FlintTensorEncoding::Bf16;
        case SafetensorsDtype::F32:
            return FlintTensorEncoding::F32;
        default:
            throw std::runtime_error("safetensors dtype " + std::string(to_string(dtype)) +
                                     " has no Flint tensor encoding");
    }
}

}  // namespace

ParseResult<FlintConfig> parse_flint_config_text(std::string_view json) {
    ParseResult<FlintConfig> result;
    try {
        FlintConfig config;
        JsonCursor cursor(json);
        cursor.expect('{');
        if (!cursor.consume('}')) {
            for (;;) {
                const auto key = cursor.parse_string();
                cursor.expect(':');
                if (key == "model_type") {
                    config.model_type = cursor.parse_string();
                } else if (key == "architectures") {
                    config.architectures = read_string_array(cursor);
                } else if (key == "hidden_size") {
                    config.hidden_size = read_int(cursor);
                } else if (key == "intermediate_size") {
                    config.intermediate_size = read_int(cursor);
                } else if (key == "num_hidden_layers") {
                    config.num_hidden_layers = read_int(cursor);
                } else if (key == "num_attention_heads") {
                    config.num_attention_heads = read_int(cursor);
                } else if (key == "num_key_value_heads") {
                    config.num_key_value_heads = read_int(cursor);
                } else if (key == "head_dim") {
                    config.head_dim = read_int(cursor);
                } else if (key == "num_experts") {
                    config.num_experts = read_int(cursor);
                } else if (key == "num_experts_per_tok") {
                    config.num_experts_per_tok = read_int(cursor);
                } else if (key == "moe_intermediate_size") {
                    config.moe_intermediate_size = read_int(cursor);
                } else if (key == "shared_expert_intermediate_size") {
                    config.shared_expert_intermediate_size = read_int(cursor);
                } else if (key == "vocab_size") {
                    config.vocab_size = read_int(cursor);
                } else if (key == "max_position_embeddings") {
                    config.max_position_embeddings = read_int(cursor);
                } else if (key == "sliding_window") {
                    config.sliding_window = read_int(cursor);
                } else if (key == "bos_token_id") {
                    config.bos_token_id = read_int(cursor);
                } else if (key == "eos_token_id") {
                    read_eos_ids(cursor, config.eos_token_ids);
                } else if (key == "rms_norm_eps") {
                    config.rms_norm_eps = cursor.parse_number();
                } else if (key == "rope_theta") {
                    config.rope_theta = cursor.parse_number();
                } else if (key == "rope_scaling") {
                    if (cursor.peek() != 'n')
                        throw std::runtime_error("rope_scaling is unsupported");
                    cursor.skip_value();
                } else if (key == "rope_parameters") {
                    if (cursor.peek() == 'n') {
                        cursor.skip_value();
                    } else {
                        cursor.expect('{');
                        if (!cursor.consume('}')) {
                            for (;;) {
                                const auto sub = cursor.parse_string();
                                cursor.expect(':');
                                if (sub == "rope_theta") {
                                    config.rope_theta = cursor.parse_number();
                                } else if (sub == "rope_type") {
                                    if (cursor.parse_string() != "default")
                                        throw std::runtime_error("unsupported rope_type");
                                } else if (sub == "partial_rotary_factor") {
                                    if (cursor.parse_number() != 1.0)
                                        throw std::runtime_error(
                                            "partial_rotary_factor is unsupported");
                                } else {
                                    cursor.skip_value();
                                }
                                if (cursor.consume('}')) break;
                                cursor.expect(',');
                            }
                        }
                    }
                } else if (key == "use_sliding_window") {
                    config.use_sliding_window = cursor.parse_bool();
                } else if (key == "attention_bias") {
                    config.attention_bias = cursor.parse_bool();
                } else if (key == "tie_word_embeddings") {
                    config.tie_word_embeddings = cursor.parse_bool();
                } else if (key == "norm_topk_prob") {
                    config.norm_topk_prob = cursor.parse_bool();
                } else if (key == "decoder_sparse_step") {
                    config.decoder_sparse_step = read_int(cursor);
                } else if (key == "hidden_act") {
                    config.hidden_act = cursor.parse_string();
                } else if (key == "router_score_function") {
                    config.router_score_function = cursor.parse_string();
                } else if (key == "softmax_type") {
                    config.softmax_type = cursor.parse_string();
                } else if (key == "layer_types") {
                    config.layer_types = read_string_array(cursor);
                } else if (key == "no_rope_layer_indices") {
                    config.no_rope_layer_indices = read_int_array(cursor);
                } else if (key == "mlp_only_layers") {
                    config.mlp_only_layers = read_int_array(cursor);
                } else {
                    cursor.skip_value();
                }
                if (cursor.consume('}')) break;
                cursor.expect(',');
            }
        }
        if (!cursor.finished()) throw std::runtime_error("trailing content after config object");
        result.value = std::move(config);
        const auto validation = validate_flint_config(result.value);
        result.errors = validation.errors;
    } catch (const std::exception& exception) {
        result.errors.emplace_back(std::string("config.json: ") + exception.what());
    }
    return result;
}

ParseResult<FlintConfig> parse_flint_config(const std::string& model_directory) {
    ParseResult<FlintConfig> result;
    const auto text = load_bounded_text_file(model_directory + "/config.json", 8ULL << 20U);
    if (!text.ok()) {
        result.errors = text.errors;
        return result;
    }
    return parse_flint_config_text(text.value);
}

ValidationResult validate_flint_config(const FlintConfig& config) {
    ValidationResult result;
    const auto require = [&](bool condition, std::string message) {
        if (!condition) result.errors.push_back(std::move(message));
    };
    require(config.model_type == "flint", "model_type is not flint");
    require(contains(config.architectures, "FlintForCausalLM"),
            "architectures does not contain FlintForCausalLM");
    const auto equal = [&](int actual, int expected, const char* name) {
        auto message = expect_equal(actual, expected, name);
        if (!message.empty()) result.errors.push_back(std::move(message));
    };
    equal(config.hidden_size, kFlintHidden, "hidden_size");
    equal(config.intermediate_size, kFlintDenseIntermediate, "intermediate_size");
    equal(config.num_hidden_layers, kFlintLayers, "num_hidden_layers");
    equal(config.num_attention_heads, kFlintHeads, "num_attention_heads");
    equal(config.num_key_value_heads, kFlintKvHeads, "num_key_value_heads");
    equal(config.head_dim, kFlintHeadDim, "head_dim");
    equal(config.num_experts, kFlintExperts, "num_experts");
    equal(config.num_experts_per_tok, kFlintExpertsPerToken, "num_experts_per_tok");
    equal(config.moe_intermediate_size, kFlintMoeIntermediate, "moe_intermediate_size");
    equal(config.shared_expert_intermediate_size, kFlintSharedIntermediate,
          "shared_expert_intermediate_size");
    equal(config.vocab_size, kFlintVocab, "vocab_size");
    equal(config.sliding_window, kFlintSlidingWindow, "sliding_window");
    require(config.max_position_embeddings > 0, "max_position_embeddings is not positive");
    require(config.use_sliding_window, "use_sliding_window is false");
    require(!config.attention_bias, "attention_bias is unsupported (true)");
    require(!config.tie_word_embeddings, "tie_word_embeddings is unsupported (true)");
    require(config.norm_topk_prob, "norm_topk_prob is false");
    require(config.decoder_sparse_step == 1, "decoder_sparse_step is not 1");
    require(config.hidden_act == "silu", "hidden_act is not silu");
    require(config.router_score_function == "sigmoid", "router_score_function is not sigmoid");
    require(config.softmax_type == "learnable", "softmax_type is not learnable");
    require(std::isfinite(config.rms_norm_eps) && config.rms_norm_eps > 0.0,
            "rms_norm_eps is not positive");
    require(std::isfinite(config.rope_theta) && config.rope_theta > 0.0,
            "rope_theta is not positive");
    require(config.bos_token_id >= 0 && config.bos_token_id < config.vocab_size,
            "bos_token_id is outside the vocabulary");
    require(!config.eos_token_ids.empty(), "eos_token_id is empty");
    for (const auto id : config.eos_token_ids)
        require(id >= 0 && id < config.vocab_size, "eos_token_id is outside the vocabulary");

    require(static_cast<int>(config.layer_types.size()) == config.num_hidden_layers,
            "layer_types length does not match num_hidden_layers");
    int sliding = 0;
    int full = 0;
    for (std::size_t layer = 0; layer < config.layer_types.size(); ++layer) {
        const auto& type = config.layer_types[layer];
        if (type == "sliding_attention") {
            ++sliding;
        } else if (type == "full_attention") {
            ++full;
            require(contains(config.no_rope_layer_indices, static_cast<int>(layer)),
                    "full_attention layer " + std::to_string(layer) +
                        " is not in no_rope_layer_indices");
        } else {
            result.errors.push_back("unsupported layer type " + type + " at layer " +
                                    std::to_string(layer));
        }
    }
    require(sliding == kFlintLayers - 14, "sliding_attention layer count is not 35");
    require(full == 14, "full_attention layer count is not 14");
    require(static_cast<int>(config.no_rope_layer_indices.size()) == 14,
            "no_rope_layer_indices does not have 14 entries");
    for (const auto layer : config.no_rope_layer_indices)
        require(layer >= 0 && layer < config.num_hidden_layers &&
                    !config.is_sliding_layer(layer),
                "no_rope layer " + std::to_string(layer) +
                    " is outside the full_attention layers");

    require(static_cast<int>(config.mlp_only_layers.size()) == kFlintDenseLayers,
            "mlp_only_layers does not have 2 entries");
    for (int layer = 0; layer < kFlintDenseLayers; ++layer)
        require(contains(config.mlp_only_layers, layer),
                "mlp_only_layers is not the first two layers");
    for (const auto layer : config.mlp_only_layers)
        require(layer >= 0 && layer < config.num_hidden_layers,
                "mlp_only_layers entry is outside the model");
    return result;
}

ParseResult<FlintCheckpoint> load_flint_safetensors_checkpoint(
    const std::string& model_directory) {
    ParseResult<FlintCheckpoint> result;
    auto config = parse_flint_config(model_directory);
    if (!config.ok()) {
        result.errors = std::move(config.errors);
        return result;
    }
    const auto index = load_safetensors_index(model_directory);
    if (!index.ok()) {
        result.errors.emplace_back("safetensors index: " + index.errors.front());
        return result;
    }

    using Entry = std::pair<int, SafetensorsTensor>;
    std::unordered_map<std::string, Entry> all;
    std::vector<std::string> shard_paths;
    for (std::size_t shard = 0; shard < index.value.shards.size(); ++shard) {
        const auto path = model_directory + "/" + index.value.shards[shard];
        shard_paths.push_back(path);
        auto parsed = load_safetensors_shard(path, 256ULL << 20U);
        if (!parsed.ok()) {
            result.errors.emplace_back(path + ": " + parsed.errors.front());
            return result;
        }
        for (auto& tensor : parsed.value.tensors) {
            auto name = tensor.name;
            if (name.find("expert_bias") != std::string::npos) {
                result.errors.emplace_back(
                    "checkpoint has a router expert bias (" + name +
                    "); Flint routing without bias is the only supported contract");
                return result;
            }
            const auto inserted = all.emplace(name, Entry{static_cast<int>(shard), tensor});
            if (!inserted.second) {
                result.errors.emplace_back("tensor " + name + " appears in more than one shard");
                return result;
            }
        }
    }

    std::unordered_set<std::string> consumed;
    const auto require = [&](const std::string& name, std::initializer_list<std::uint64_t> shape,
                             SafetensorsDtype dtype) -> FlintTensorRef {
        const auto found = all.find(name);
        if (found == all.end()) throw std::runtime_error("checkpoint is missing tensor " + name);
        const auto& tensor = found->second.second;
        if (tensor.dtype != dtype)
            throw std::runtime_error("tensor " + name + " has dtype " + std::string(to_string(tensor.dtype)) +
                                     ", expected " + std::string(to_string(dtype)));
        const std::vector<std::uint64_t> wanted(shape);
        if (tensor.shape != wanted)
            throw std::runtime_error("tensor " + name + " has shape " + shape_text(tensor.shape) +
                                     ", expected " + shape_text(wanted));
        consumed.insert(name);
        return FlintTensorRef{found->second.first, tensor.absolute_begin, tensor.bytes(),
                              tensor_encoding(dtype), 1.0F};
    };
    const auto require_vec = [&](const std::string& name, std::uint64_t length) {
        return require(name, {length}, SafetensorsDtype::Bf16);
    };
    const auto require_matrix = [&](const std::string& name, std::uint64_t rows,
                                    std::uint64_t columns) {
        return require(name, {rows, columns}, SafetensorsDtype::Bf16);
    };

    try {
        FlintCheckpoint checkpoint;
        checkpoint.format = FlintWeightFormat::Bf16Safetensors;
        checkpoint.model_path = model_directory;
        checkpoint.config = std::move(config.value);
        checkpoint.shard_paths = std::move(shard_paths);
        const auto& c = checkpoint.config;
        const auto hidden = static_cast<std::uint64_t>(c.hidden_size);
        const auto vocab = static_cast<std::uint64_t>(c.vocab_size);
        const auto moe_inter = static_cast<std::uint64_t>(c.moe_intermediate_size);
        const auto shared_inter = static_cast<std::uint64_t>(c.shared_expert_intermediate_size);
        const auto dense_inter = static_cast<std::uint64_t>(c.intermediate_size);
        const auto heads = static_cast<std::uint64_t>(c.num_attention_heads);
        const auto kv_heads = static_cast<std::uint64_t>(c.num_key_value_heads);
        const auto head_dim = static_cast<std::uint64_t>(c.head_dim);
        const auto experts = static_cast<std::uint64_t>(c.num_experts);

        checkpoint.tensors.emplace("model.embed_tokens.weight",
                                   require_matrix("model.embed_tokens.weight", vocab, hidden));
        checkpoint.tensors.emplace("model.norm.weight", require_vec("model.norm.weight", hidden));
        checkpoint.tensors.emplace("lm_head.weight",
                                   require_matrix("lm_head.weight", vocab, hidden));

        checkpoint.experts.resize(static_cast<std::size_t>(c.num_hidden_layers) * experts);
        std::uint64_t record_bytes = 0;
        std::uint64_t total_expert_bytes = 0;
        for (int layer = 0; layer < c.num_hidden_layers; ++layer) {
            const auto prefix = "model.layers." + std::to_string(layer) + ".";
            checkpoint.tensors.emplace(prefix + "input_layernorm.weight",
                                       require_vec(prefix + "input_layernorm.weight", hidden));
            checkpoint.tensors.emplace(
                prefix + "post_attention_layernorm.weight",
                require_vec(prefix + "post_attention_layernorm.weight", hidden));
            const auto attention = prefix + "self_attn.";
            checkpoint.tensors.emplace(attention + "q_proj.weight",
                                       require_matrix(attention + "q_proj.weight",
                                                      heads * head_dim, hidden));
            checkpoint.tensors.emplace(attention + "k_proj.weight",
                                       require_matrix(attention + "k_proj.weight",
                                                      kv_heads * head_dim, hidden));
            checkpoint.tensors.emplace(attention + "v_proj.weight",
                                       require_matrix(attention + "v_proj.weight",
                                                      kv_heads * head_dim, hidden));
            checkpoint.tensors.emplace(attention + "o_proj.weight",
                                       require_matrix(attention + "o_proj.weight", hidden,
                                                      heads * head_dim));
            checkpoint.tensors.emplace(attention + "q_norm.weight",
                                       require_vec(attention + "q_norm.weight", head_dim));
            checkpoint.tensors.emplace(attention + "k_norm.weight",
                                       require_vec(attention + "k_norm.weight", head_dim));
            checkpoint.tensors.emplace(attention + "softmax_offset",
                                       require_vec(attention + "softmax_offset", heads));
            const auto mlp = prefix + "mlp.";
            if (c.is_dense_layer(layer)) {
                ++checkpoint.dense_layers;
                checkpoint.tensors.emplace(mlp + "gate_proj.weight",
                                           require_matrix(mlp + "gate_proj.weight", dense_inter,
                                                          hidden));
                checkpoint.tensors.emplace(mlp + "up_proj.weight",
                                           require_matrix(mlp + "up_proj.weight", dense_inter,
                                                          hidden));
                checkpoint.tensors.emplace(mlp + "down_proj.weight",
                                           require_matrix(mlp + "down_proj.weight", hidden,
                                                          dense_inter));
                continue;
            }
            ++checkpoint.moe_layers;
            checkpoint.tensors.emplace(mlp + "gate.weight",
                                       require_matrix(mlp + "gate.weight", experts, hidden));
            checkpoint.tensors.emplace(
                mlp + "shared_expert.gate_proj.weight",
                require_matrix(mlp + "shared_expert.gate_proj.weight", shared_inter, hidden));
            checkpoint.tensors.emplace(
                mlp + "shared_expert.up_proj.weight",
                require_matrix(mlp + "shared_expert.up_proj.weight", shared_inter, hidden));
            checkpoint.tensors.emplace(
                mlp + "shared_expert.down_proj.weight",
                require_matrix(mlp + "shared_expert.down_proj.weight", hidden, shared_inter));
            for (std::uint64_t expert = 0; expert < experts; ++expert) {
                auto& record =
                    checkpoint.experts[static_cast<std::size_t>(layer) * experts + expert];
                const auto base = mlp + "experts." + std::to_string(expert) + ".";
                record.projections[0] = require_matrix(base + "gate_proj.weight", moe_inter,
                                                       hidden);
                record.projections[1] = require_matrix(base + "up_proj.weight", moe_inter,
                                                       hidden);
                record.projections[2] = require_matrix(base + "down_proj.weight", hidden,
                                                       moe_inter);
                const std::uint64_t bytes = record.projections[0].bytes +
                                            record.projections[1].bytes +
                                            record.projections[2].bytes;
                if (record_bytes == 0U) record_bytes = bytes;
                if (bytes != record_bytes)
                    throw std::runtime_error("routed expert records have inconsistent sizes");
                total_expert_bytes += bytes;
            }
        }
        if (consumed.size() != all.size()) {
            std::string extras;
            int shown = 0;
            for (const auto& item : all) {
                const auto& name = item.first;
                if (consumed.contains(name)) continue;
                if (shown++ == 5) break;
                if (!extras.empty()) extras += ", ";
                extras += name;
            }
            throw std::runtime_error("checkpoint has " +
                                     std::to_string(all.size() - consumed.size()) +
                                     " tensor(s) outside the Flint contract, e.g. " + extras);
        }
        checkpoint.expert_record_bytes = record_bytes;
        checkpoint.total_expert_bytes = total_expert_bytes;
        result.value = std::move(checkpoint);
    } catch (const std::exception& exception) {
        result.errors.emplace_back(std::string("checkpoint: ") + exception.what());
    }
    return result;
}

namespace {

using Shape = std::vector<std::uint64_t>;

[[nodiscard]] const GgufValue& require_gguf_value(const GgufMetadata& metadata,
                                                  std::string_view key) {
    const auto* value = metadata.find(key);
    if (value == nullptr) {
        throw std::runtime_error("GGUF metadata is missing " + std::string(key));
    }
    return *value;
}

[[nodiscard]] int gguf_int(const GgufMetadata& metadata, std::string_view key) {
    const auto value = require_gguf_value(metadata, key).as_int();
    if (!value) {
        throw std::runtime_error("GGUF key " + std::string(key) + " is not an integer");
    }
    if (*value < std::numeric_limits<int>::min() ||
        *value > std::numeric_limits<int>::max()) {
        throw std::runtime_error("GGUF key " + std::string(key) +
                                 " does not fit in a 32-bit integer");
    }
    return static_cast<int>(*value);
}

[[nodiscard]] double gguf_number(const GgufMetadata& metadata, std::string_view key) {
    const auto value = require_gguf_value(metadata, key).as_number();
    if (!value) {
        throw std::runtime_error("GGUF key " + std::string(key) + " is not numeric");
    }
    return *value;
}

[[nodiscard]] bool gguf_bool(const GgufMetadata& metadata, std::string_view key) {
    const auto value = require_gguf_value(metadata, key).as_bool();
    if (!value) {
        throw std::runtime_error("GGUF key " + std::string(key) + " is not a boolean");
    }
    return *value;
}

[[nodiscard]] std::string gguf_string(const GgufMetadata& metadata,
                                      std::string_view key) {
    const auto* value = require_gguf_value(metadata, key).as_string();
    if (value == nullptr) {
        throw std::runtime_error("GGUF key " + std::string(key) + " is not a string");
    }
    return *value;
}

[[nodiscard]] const std::vector<GgufValue>& gguf_array(const GgufMetadata& metadata,
                                                       std::string_view key) {
    const auto* value = require_gguf_value(metadata, key).as_array();
    if (value == nullptr) {
        throw std::runtime_error("GGUF key " + std::string(key) + " is not an array");
    }
    return *value;
}

[[nodiscard]] std::vector<bool> gguf_bool_array(const GgufMetadata& metadata,
                                                std::string_view key) {
    const auto& array = gguf_array(metadata, key);
    std::vector<bool> values;
    values.reserve(array.size());
    for (const auto& item : array) {
        const auto value = item.as_bool();
        if (!value) {
            throw std::runtime_error("GGUF key " + std::string(key) +
                                     " is not a boolean array");
        }
        values.push_back(*value);
    }
    return values;
}

[[nodiscard]] std::vector<int> gguf_int_array(const GgufMetadata& metadata,
                                              std::string_view key) {
    const auto& array = gguf_array(metadata, key);
    std::vector<int> values;
    values.reserve(array.size());
    for (const auto& item : array) {
        const auto value = item.as_int();
        if (!value || *value < std::numeric_limits<int>::min() ||
            *value > std::numeric_limits<int>::max()) {
            throw std::runtime_error("GGUF key " + std::string(key) +
                                     " is not a 32-bit integer array");
        }
        values.push_back(static_cast<int>(*value));
    }
    return values;
}

[[nodiscard]] std::string ggml_type_text(std::uint32_t type) {
    switch (type) {
        case 0:
            return "F32";
        case 1:
            return "F16";
        case 30:
            return "BF16";
        case 40:
            return "NVFP4";
        default:
            return "type " + std::to_string(type);
    }
}

[[nodiscard]] const GgufTensorInfo* require_tensor(
    const GgufMetadata& metadata, std::string_view name, std::uint32_t type,
    const Shape& shape, std::unordered_set<std::string>& consumed) {
    const auto* tensor = metadata.find_tensor(name);
    if (tensor == nullptr) {
        throw std::runtime_error("checkpoint is missing tensor " +
                                 std::string(name));
    }
    if (tensor->type != type) {
        throw std::runtime_error("tensor " + std::string(name) + " has type " +
                                 ggml_type_text(tensor->type) + ", expected " +
                                 ggml_type_text(type));
    }
    if (tensor->shape != shape) {
        throw std::runtime_error("tensor " + std::string(name) + " has shape " +
                                 shape_text(tensor->shape) + ", expected " +
                                 shape_text(shape));
    }
    consumed.insert(std::string(name));
    return tensor;
}

[[nodiscard]] FlintTensorRef gguf_ref(const GgufTensorInfo& tensor,
                                      FlintTensorEncoding encoding,
                                      float global_scale) {
    return FlintTensorRef{0, tensor.absolute_offset, tensor.bytes, encoding,
                          global_scale};
}

[[nodiscard]] bool pread_exact(int file, void* output, std::size_t bytes,
                               std::uint64_t offset, std::string& error) {
    auto* cursor = static_cast<unsigned char*>(output);
    std::size_t completed = 0;
    while (completed < bytes) {
        const auto result = pread(file, cursor + completed, bytes - completed,
                                  static_cast<off_t>(offset + completed));
        if (result == 0) {
            error = "unexpected end of file";
            return false;
        }
        if (result < 0) {
            if (errno == EINTR) continue;
            error = std::strerror(errno);
            return false;
        }
        completed += static_cast<std::size_t>(result);
    }
    return true;
}

[[nodiscard]] std::vector<float> read_scale_payload(const std::string& path,
                                                    const GgufTensorInfo& tensor,
                                                    std::size_t count) {
    if (count == 0U || tensor.bytes != static_cast<std::uint64_t>(count) * sizeof(float)) {
        throw std::runtime_error("scale tensor " + tensor.name +
                                 " does not have " + std::to_string(count) +
                                 " F32 values");
    }
    const auto file = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file < 0) throw std::runtime_error(path + ": " + std::strerror(errno));
    std::vector<std::uint32_t> bits(count);
    std::string error;
    const bool ok = pread_exact(file, bits.data(), bits.size() * sizeof(std::uint32_t),
                                tensor.absolute_offset, error);
    close(file);
    if (!ok) throw std::runtime_error(path + ": " + error);
    std::vector<float> values(count);
    for (std::size_t index = 0; index < count; ++index) {
        std::memcpy(&values[index], &bits[index], sizeof(float));
    }
    return values;
}

ParseResult<FlintCheckpoint> load_flint_gguf_checkpoint(const std::string& path) {
    ParseResult<FlintCheckpoint> result;
    auto parsed = load_gguf_metadata(path);
    if (!parsed.ok()) {
        result.errors = std::move(parsed.errors);
        return result;
    }
    const GgufMetadata& metadata = parsed.value;
    try {
        if (gguf_string(metadata, "general.architecture") != "flint") {
            throw std::runtime_error("GGUF architecture is not flint");
        }
        if (gguf_string(metadata, "tokenizer.ggml.model") != "gpt2" ||
            gguf_string(metadata, "tokenizer.ggml.pre") != "flint") {
            throw std::runtime_error(
                "GGUF tokenizer is not the Flint byte-level BPE contract");
        }

        FlintConfig config;
        config.model_type = "flint";
        config.architectures = {"FlintForCausalLM"};
        config.hidden_size = gguf_int(metadata, "flint.embedding_length");
        config.intermediate_size = gguf_int(metadata, "flint.feed_forward_length");
        config.num_hidden_layers = gguf_int(metadata, "flint.block_count");
        config.num_attention_heads = gguf_int(metadata, "flint.attention.head_count");
        config.num_key_value_heads =
            gguf_int(metadata, "flint.attention.head_count_kv");
        config.head_dim = gguf_int(metadata, "flint.attention.key_length");
        const auto value_length = gguf_int(metadata, "flint.attention.value_length");
        if (value_length != config.head_dim) {
            throw std::runtime_error("attention key_length and value_length differ");
        }
        config.num_experts = gguf_int(metadata, "flint.expert_count");
        config.num_experts_per_tok = gguf_int(metadata, "flint.expert_used_count");
        config.moe_intermediate_size =
            gguf_int(metadata, "flint.expert_feed_forward_length");
        config.shared_expert_intermediate_size =
            gguf_int(metadata, "flint.expert_shared_feed_forward_length");
        config.vocab_size =
            static_cast<int>(gguf_array(metadata, "tokenizer.ggml.tokens").size());
        config.max_position_embeddings = gguf_int(metadata, "flint.context_length");
        config.sliding_window = gguf_int(metadata, "flint.attention.sliding_window");
        config.bos_token_id = gguf_int(metadata, "tokenizer.ggml.bos_token_id");
        config.eos_token_ids = gguf_int_array(metadata, "tokenizer.ggml.eog_token_ids");
        config.rms_norm_eps =
            gguf_number(metadata, "flint.attention.layer_norm_rms_epsilon");
        config.rope_theta = gguf_number(metadata, "flint.rope.freq_base");
        config.hidden_act = "silu";
        config.router_score_function = "sigmoid";
        config.softmax_type = "learnable";
        config.decoder_sparse_step = 1;
        config.attention_bias = false;
        config.tie_word_embeddings = false;
        config.use_sliding_window = true;

        if (gguf_int(metadata, "flint.expert_gating_func") != 2) {
            throw std::runtime_error(
                "flint.expert_gating_func is not 2 (sigmoid)");
        }
        config.norm_topk_prob = gguf_bool(metadata, "flint.expert_weights_norm");
        if (!config.norm_topk_prob) {
            throw std::runtime_error("flint.expert_weights_norm is false");
        }
        if (gguf_number(metadata, "flint.expert_weights_scale") != 1.0) {
            throw std::runtime_error(
                "flint.expert_weights_scale is not 1.0; only unweighted "
                "expert combination is supported");
        }

        // llama.cpp creates the shared-expert tensors with a width of
        // n_ff_exp * n_expert_shared (see its LLM_ARCH_DEEPSEEK2 branch):
        // expert_shared_count is a width multiplier, not a count of separately
        // evaluated shared experts. Flint's 1024 = 512 * 2 shared width is the
        // single shared-expert SwiGLU the runtime implements.
        const auto shared_count = gguf_int(metadata, "flint.expert_shared_count");
        if (shared_count <= 0 ||
            config.shared_expert_intermediate_size !=
                config.moe_intermediate_size * shared_count) {
            throw std::runtime_error(
                "flint.expert_shared_count does not multiply "
                "flint.expert_feed_forward_length into "
                "flint.expert_shared_feed_forward_length");
        }
        const auto leading_dense =
            gguf_int(metadata, "flint.leading_dense_block_count");
        if (leading_dense != kFlintDenseLayers) {
            throw std::runtime_error("flint.leading_dense_block_count is not 2");
        }
        for (int layer = 0; layer < leading_dense; ++layer) {
            config.mlp_only_layers.push_back(layer);
        }

        const auto sliding_pattern =
            gguf_bool_array(metadata, "flint.attention.sliding_window_pattern");
        const auto rope_pattern =
            gguf_bool_array(metadata, "flint.attention.rope_pattern");
        const auto layers = static_cast<std::size_t>(config.num_hidden_layers);
        if (sliding_pattern.size() != layers || rope_pattern.size() != layers) {
            throw std::runtime_error(
                "attention sliding_window_pattern and rope_pattern must have "
                "one entry per layer");
        }
        for (std::size_t layer = 0; layer < layers; ++layer) {
            config.layer_types.push_back(sliding_pattern[layer]
                                             ? "sliding_attention"
                                             : "full_attention");
            if (!rope_pattern[layer]) {
                config.no_rope_layer_indices.push_back(static_cast<int>(layer));
            }
        }

        const auto* prec_a4 = metadata.find("general.tensor_extra.prec_a4");
        if (prec_a4 != nullptr) {
            const auto* array = prec_a4->as_array();
            if (array == nullptr) {
                throw std::runtime_error(
                    "general.tensor_extra.prec_a4 is not a boolean array");
            }
            for (std::size_t index = 0; index < array->size(); ++index) {
                const auto value = (*array)[index].as_bool();
                if (!value) {
                    throw std::runtime_error(
                        "general.tensor_extra.prec_a4 is not a boolean array");
                }
                if (*value) {
                    throw std::runtime_error(
                        "general.tensor_extra.prec_a4 selects A4 precision for "
                        "tensor " + std::to_string(index) +
                        "; the NVFP4 layout is the only supported one");
                }
            }
        }

        const auto validation = validate_flint_config(config);
        if (!validation.ok()) {
            for (const auto& error : validation.errors) {
                result.errors.push_back("GGUF config: " + error);
            }
            return result;
        }

        const auto hidden = static_cast<std::uint64_t>(config.hidden_size);
        const auto vocab = static_cast<std::uint64_t>(config.vocab_size);
        const auto moe_inter = static_cast<std::uint64_t>(config.moe_intermediate_size);
        const auto shared_inter =
            static_cast<std::uint64_t>(config.shared_expert_intermediate_size);
        const auto dense_inter = static_cast<std::uint64_t>(config.intermediate_size);
        const auto heads = static_cast<std::uint64_t>(config.num_attention_heads);
        const auto kv_heads = static_cast<std::uint64_t>(config.num_key_value_heads);
        const auto head_dim = static_cast<std::uint64_t>(config.head_dim);
        const auto q_dim = heads * head_dim;
        const auto kv_dim = kv_heads * head_dim;
        const auto experts = static_cast<std::uint64_t>(config.num_experts);

        FlintCheckpoint checkpoint;
        checkpoint.format = FlintWeightFormat::Nvfp4Gguf;
        checkpoint.model_path = path;
        checkpoint.shard_paths = {path};
        std::unordered_set<std::string> consumed;

        const auto& embed = *require_tensor(metadata, "token_embd.weight", 30,
                                            {hidden, vocab}, consumed);
        checkpoint.tensors.emplace("model.embed_tokens.weight",
                                   gguf_ref(embed, FlintTensorEncoding::Bf16, 1.0F));
        const auto& output_norm = *require_tensor(
            metadata, "output_norm.weight", 0, {hidden}, consumed);
        checkpoint.tensors.emplace("model.norm.weight",
                                   gguf_ref(output_norm, FlintTensorEncoding::F32, 1.0F));
        const auto& output = *require_tensor(metadata, "output.weight", 40,
                                             {hidden, vocab}, consumed);
        const auto& output_scale =
            *require_tensor(metadata, "output.scale", 0, {1}, consumed);
        checkpoint.tensors.emplace(
            "lm_head.weight",
            gguf_ref(output, FlintTensorEncoding::Nvfp4,
                     read_scale_payload(path, output_scale, 1U)[0]));

        const auto quantized = [&](const std::string& gguf_name,
                                   const std::string& hf_name, const Shape& shape) {
            const auto& weight =
                *require_tensor(metadata, gguf_name, 40, shape, consumed);
            // "blk.N.attn_q.weight" pairs with "blk.N.attn_q.scale".
            const auto stem = gguf_name.substr(0, gguf_name.size() - std::string_view(".weight").size());
            const auto& scale = *require_tensor(metadata, stem + ".scale", 0, {1}, consumed);
            checkpoint.tensors.emplace(
                hf_name, gguf_ref(weight, FlintTensorEncoding::Nvfp4,
                                  read_scale_payload(path, scale, 1U)[0]));
        };
        const auto f32_vector = [&](const std::string& gguf_name,
                                    const std::string& hf_name, std::uint64_t length) {
            const auto& tensor =
                *require_tensor(metadata, gguf_name, 0, {length}, consumed);
            checkpoint.tensors.emplace(hf_name,
                                       gguf_ref(tensor, FlintTensorEncoding::F32, 1.0F));
        };
        const auto bf16_matrix = [&](const std::string& gguf_name,
                                     const std::string& hf_name,
                                     const Shape& shape) {
            const auto& tensor =
                *require_tensor(metadata, gguf_name, 30, shape, consumed);
            checkpoint.tensors.emplace(hf_name,
                                       gguf_ref(tensor, FlintTensorEncoding::Bf16, 1.0F));
        };

        checkpoint.experts.resize(static_cast<std::size_t>(config.num_hidden_layers) *
                                  static_cast<std::size_t>(experts));
        std::uint64_t record_bytes = 0;
        std::uint64_t total_expert_bytes = 0;
        for (int layer = 0; layer < config.num_hidden_layers; ++layer) {
            const auto block = "blk." + std::to_string(layer) + ".";
            const auto attention = "model.layers." + std::to_string(layer) +
                                   ".self_attn.";
            const auto mlp =
                "model.layers." + std::to_string(layer) + ".mlp.";
            f32_vector(block + "attn_norm.weight", "model.layers." +
                           std::to_string(layer) + ".input_layernorm.weight", hidden);
            f32_vector(block + "ffn_norm.weight", "model.layers." +
                           std::to_string(layer) +
                           ".post_attention_layernorm.weight", hidden);
            f32_vector(block + "attn_q_norm.weight", attention + "q_norm.weight",
                       head_dim);
            f32_vector(block + "attn_k_norm.weight", attention + "k_norm.weight",
                       head_dim);
            f32_vector(block + "attn_sinks.weight", attention + "softmax_offset",
                       heads);
            quantized(block + "attn_q.weight", attention + "q_proj.weight",
                      {hidden, q_dim});
            quantized(block + "attn_k.weight", attention + "k_proj.weight",
                      {hidden, kv_dim});
            quantized(block + "attn_v.weight", attention + "v_proj.weight",
                      {hidden, kv_dim});
            quantized(block + "attn_output.weight", attention + "o_proj.weight",
                      {q_dim, hidden});

            if (config.is_dense_layer(layer)) {
                ++checkpoint.dense_layers;
                quantized(block + "ffn_gate.weight", mlp + "gate_proj.weight",
                          {hidden, dense_inter});
                quantized(block + "ffn_up.weight", mlp + "up_proj.weight",
                          {hidden, dense_inter});
                quantized(block + "ffn_down.weight", mlp + "down_proj.weight",
                          {dense_inter, hidden});
                continue;
            }

            ++checkpoint.moe_layers;
            bf16_matrix(block + "ffn_gate_inp.weight", mlp + "gate.weight",
                        {hidden, experts});
            quantized(block + "ffn_gate_shexp.weight",
                      mlp + "shared_expert.gate_proj.weight", {hidden, shared_inter});
            quantized(block + "ffn_up_shexp.weight",
                      mlp + "shared_expert.up_proj.weight", {hidden, shared_inter});
            quantized(block + "ffn_down_shexp.weight",
                      mlp + "shared_expert.down_proj.weight", {shared_inter, hidden});

            constexpr std::array<const char*, 3> kProjections{
                "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
            const std::array<Shape, 3> slices{
                Shape{hidden, moe_inter}, Shape{hidden, moe_inter},
                Shape{moe_inter, hidden}};
            std::array<const GgufTensorInfo*, 3> weights{};
            std::vector<float> expert_scales[3];
            std::uint64_t slice_bytes[3]{};
            std::uint64_t layer_record_bytes = 0;
            for (std::size_t projection = 0; projection < 3U; ++projection) {
                Shape full = slices[projection];
                full.push_back(experts);
                weights[projection] = require_tensor(
                    metadata, block + kProjections[projection] + ".weight", 40,
                    full, consumed);
                const auto& scale_tensor = *require_tensor(
                    metadata, block + kProjections[projection] + ".scale", 0,
                    {experts}, consumed);
                expert_scales[projection] =
                    read_scale_payload(path, scale_tensor,
                                       static_cast<std::size_t>(experts));
                const auto element_bytes =
                    gguf_tensor_bytes(40, slices[projection]);
                if (!element_bytes ||
                    weights[projection]->bytes != *element_bytes * experts) {
                    throw std::runtime_error(
                        "tensor " + weights[projection]->name +
                        " does not contain one contiguous record per expert");
                }
                slice_bytes[projection] = *element_bytes;
                layer_record_bytes += *element_bytes;
            }
            if (record_bytes == 0U) {
                record_bytes = layer_record_bytes;
            } else if (layer_record_bytes != record_bytes) {
                throw std::runtime_error(
                    "routed expert records have inconsistent sizes");
            }
            for (std::uint64_t expert = 0; expert < experts; ++expert) {
                auto& record =
                    checkpoint.experts[static_cast<std::size_t>(layer) *
                                           static_cast<std::size_t>(experts) +
                                       static_cast<std::size_t>(expert)];
                for (std::size_t projection = 0; projection < 3U; ++projection) {
                    record.projections[projection] = FlintTensorRef{
                        0,
                        weights[projection]->absolute_offset +
                            expert * slice_bytes[projection],
                        slice_bytes[projection], FlintTensorEncoding::Nvfp4,
                        expert_scales[projection][static_cast<std::size_t>(expert)]};
                }
                total_expert_bytes += record_bytes;
            }
        }
        if (consumed.size() != metadata.tensors.size()) {
            std::string extras;
            int shown = 0;
            for (const auto& tensor : metadata.tensors) {
                if (consumed.contains(tensor.name)) continue;
                if (shown++ == 5) break;
                if (!extras.empty()) extras += ", ";
                extras += tensor.name;
            }
            throw std::runtime_error(
                "GGUF checkpoint has " +
                std::to_string(metadata.tensors.size() - consumed.size()) +
                " tensor(s) outside the Flint contract, e.g. " + extras);
        }
        checkpoint.config = std::move(config);
        checkpoint.expert_record_bytes = record_bytes;
        checkpoint.total_expert_bytes = total_expert_bytes;
        result.value = std::move(checkpoint);
    } catch (const std::exception& exception) {
        result.errors.emplace_back(std::string("checkpoint: ") + exception.what());
    }
    return result;
}

}  // namespace

ParseResult<FlintCheckpoint> load_flint_checkpoint(const std::string& model_path) {
    ParseResult<FlintCheckpoint> result;
    std::error_code error;
    const auto status = std::filesystem::status(model_path, error);
    if (error) {
        result.errors.emplace_back(model_path + ": " + error.message());
        return result;
    }
    if (std::filesystem::is_regular_file(status)) {
        if (std::filesystem::path(model_path).extension() != ".gguf") {
            result.errors.emplace_back(
                model_path +
                " is a file but not a .gguf file; pass a BF16 model directory, "
                "a .gguf file, or a directory containing one .gguf file");
            return result;
        }
        return load_flint_gguf_checkpoint(model_path);
    }
    if (std::filesystem::is_directory(status)) {
        const auto config_path = std::filesystem::path(model_path) / "config.json";
        const bool has_config = std::filesystem::exists(config_path, error);
        if (error) {
            result.errors.emplace_back(model_path + ": " + error.message());
            return result;
        }
        if (has_config) {
            return load_flint_safetensors_checkpoint(model_path);
        }
        std::vector<std::string> candidates;
        std::filesystem::directory_iterator iterator(model_path, error);
        if (error) {
            result.errors.emplace_back(model_path + ": " + error.message());
            return result;
        }
        const std::filesystem::directory_iterator end;
        while (iterator != end) {
            std::error_code entry_error;
            if (iterator->is_regular_file(entry_error) &&
                iterator->path().extension() == ".gguf") {
                candidates.push_back(iterator->path().string());
            }
            iterator.increment(error);
            if (error) {
                result.errors.emplace_back(model_path + ": " + error.message());
                return result;
            }
        }
        if (candidates.size() == 1U) {
            return load_flint_gguf_checkpoint(candidates.front());
        }
        result.errors.emplace_back(
            model_path + " has no config.json and " +
            (candidates.empty() ? std::string("no .gguf file")
                                : std::to_string(candidates.size()) +
                                      " .gguf files; exactly one is required"));
        return result;
    }
    result.errors.emplace_back(model_path +
                               " is neither a model directory nor a .gguf file");
    return result;
}

std::vector<ExpertLayerSpec> flint_expert_layers(const FlintConfig& config) {
    std::vector<ExpertLayerSpec> layers(static_cast<std::size_t>(std::max(0, config.num_hidden_layers)));
    for (int layer = 0; layer < config.num_hidden_layers; ++layer) {
        if (config.is_dense_layer(layer)) continue;
        layers[static_cast<std::size_t>(layer)] =
            ExpertLayerSpec{static_cast<std::uint32_t>(config.num_experts),
                            static_cast<std::uint32_t>(config.num_experts_per_tok), 0U, 1U};
    }
    return layers;
}

ParseResult<ExpertRecordLayout> flint_expert_record_layout(const FlintCheckpoint& checkpoint) {
    ParseResult<ExpertRecordLayout> result;
    const auto reject = [&](std::string message) {
        result.errors.push_back(std::move(message));
        return result;
    };
    if (checkpoint.expert_record_bytes == 0U) return reject("checkpoint has no routed-expert records");
    const FlintExpertRef* sample = nullptr;
    for (const auto& record : checkpoint.experts) {
        if (record.projections[0].bytes != 0U) {
            sample = &record;
            break;
        }
    }
    if (sample == nullptr) return reject("checkpoint has no routed experts");
    const auto& config = checkpoint.config;
    const std::uint32_t hidden = static_cast<std::uint32_t>(config.hidden_size);
    const std::uint32_t intermediate = static_cast<std::uint32_t>(config.moe_intermediate_size);
    constexpr ExpertTensorRole roles[3] = {ExpertTensorRole::Gate, ExpertTensorRole::Up,
                                           ExpertTensorRole::Down};
    const std::uint32_t rows[3] = {intermediate, intermediate, hidden};
    const std::uint32_t columns[3] = {hidden, hidden, intermediate};
    ExpertRecordLayout layout;
    for (int projection = 0; projection < 3; ++projection) {
        const auto& reference = sample->projections[projection];
        ExpertWeightFormat format{};
        if (reference.encoding == FlintTensorEncoding::Bf16) {
            format = ExpertWeightFormat::Bf16;
        } else if (reference.encoding == FlintTensorEncoding::Nvfp4) {
            if (columns[projection] % 64U != 0U)
                return reject("routed-expert projection has input features that are not a "
                              "multiple of 64");
            format = ExpertWeightFormat::Nvfp4;
        } else {
            return reject("routed-expert projection is neither BF16 nor NVFP4");
        }
        layout.append(roles[projection], format, rows[projection], columns[projection],
                      reference.bytes);
    }
    if (layout.bytes() != checkpoint.expert_record_bytes)
        return reject("expert record layout is inconsistent");
    for (const auto& part : layout.parts())
        if (part.bytes != expert_weight_bytes(part.format, part.rows, part.columns))
            return reject("routed-expert projection has an unexpected size");
    if (sample->projections[0].encoding != sample->projections[1].encoding ||
        sample->projections[0].encoding != sample->projections[2].encoding)
        return reject("routed-expert projections use different encodings");
    if (checkpoint.experts.size() != static_cast<std::size_t>(config.num_hidden_layers) *
                                         static_cast<std::size_t>(config.num_experts))
        return reject("checkpoint expert table does not match the layer and expert counts");
    for (const auto& record : checkpoint.experts) {
        if (record.projections[0].bytes == 0U) continue;
        for (int projection = 0; projection < 3; ++projection) {
            const auto& reference = record.projections[projection];
            if (reference.bytes != sample->projections[projection].bytes ||
                reference.encoding != sample->projections[projection].encoding ||
                !std::isfinite(reference.global_scale))
                return reject("routed-expert record layout is inconsistent");
        }
    }
    result.value = std::move(layout);
    return result;
}

ParseResult<ModelTokenizer> load_flint_tokenizer(const FlintCheckpoint& checkpoint) {
    ParseResult<ModelTokenizer> result;
    if (checkpoint.format == FlintWeightFormat::Bf16Safetensors) {
        return ModelTokenizer::load(checkpoint.model_path + "/tokenizer.json");
    }
    if (checkpoint.shard_paths.empty()) {
        result.errors.emplace_back("GGUF checkpoint has no shard path");
        return result;
    }
    auto metadata = load_gguf_metadata(checkpoint.shard_paths.front());
    if (!metadata.ok()) {
        result.errors = std::move(metadata.errors);
        return result;
    }
    auto tokenizer = ModelTokenizer::load_gguf_gpt2(metadata.value);
    if (!tokenizer.ok()) {
        result.errors = std::move(tokenizer.errors);
        return result;
    }
    result.value = std::move(tokenizer.value);
    return result;
}

}  // namespace strata::flint
