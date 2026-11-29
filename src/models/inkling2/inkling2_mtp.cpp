#include "strata/models/inkling2/inkling2_mtp.hpp"

#include "strata/platform/safetensors.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>

namespace strata::inkling2 {
namespace {

// The checkpoint's 54 tensors, in the order the file stores them. Every
// reference agrees on exactly this set: SGLang's loader rejects an unknown or a
// missing name, and so does this one, so a drafter file from a different
// checkpoint fails at load instead of computing something subtly different.
constexpr MtpTensorSpec kCensus[] = {
    {"fuse_weight", "BF16", {4, 4, 1}, 2},
    {"layers.0.dflare_norm.weight", "BF16", {2304, 1, 1}, 1},
    {"layers.0.input_layernorm.weight", "BF16", {2304, 1, 1}, 1},
    {"layers.0.mlp.down_proj.weight", "BF16", {2304, 9216, 1}, 2},
    {"layers.0.mlp.gate_proj.weight", "BF16", {9216, 2304, 1}, 2},
    {"layers.0.mlp.up_proj.weight", "BF16", {9216, 2304, 1}, 2},
    {"layers.0.post_attention_layernorm.weight", "BF16", {2304, 1, 1}, 1},
    {"layers.0.self_attn.k_norm.weight", "BF16", {128, 1, 1}, 1},
    {"layers.0.self_attn.k_norm_ctx.weight", "BF16", {128, 1, 1}, 1},
    {"layers.0.self_attn.k_proj.weight", "BF16", {1024, 2304, 1}, 2},
    {"layers.0.self_attn.k_proj_ctx.weight", "BF16", {1024, 2304, 1}, 2},
    {"layers.0.self_attn.o_proj.weight", "BF16", {2304, 3072, 1}, 2},
    {"layers.0.self_attn.q_norm.weight", "BF16", {128, 1, 1}, 1},
    {"layers.0.self_attn.q_proj.weight", "BF16", {3072, 2304, 1}, 2},
    {"layers.0.self_attn.v_proj.weight", "BF16", {1024, 2304, 1}, 2},
    {"layers.0.self_attn.v_proj_ctx.weight", "BF16", {1024, 2304, 1}, 2},
    {"layers.1.dflare_norm.weight", "BF16", {2304, 1, 1}, 1},
    {"layers.1.input_layernorm.weight", "BF16", {2304, 1, 1}, 1},
    {"layers.1.mlp.down_proj.weight", "BF16", {2304, 9216, 1}, 2},
    {"layers.1.mlp.gate_proj.weight", "BF16", {9216, 2304, 1}, 2},
    {"layers.1.mlp.up_proj.weight", "BF16", {9216, 2304, 1}, 2},
    {"layers.1.post_attention_layernorm.weight", "BF16", {2304, 1, 1}, 1},
    {"layers.1.self_attn.k_norm.weight", "BF16", {128, 1, 1}, 1},
    {"layers.1.self_attn.k_norm_ctx.weight", "BF16", {128, 1, 1}, 1},
    {"layers.1.self_attn.k_proj.weight", "BF16", {1024, 2304, 1}, 2},
    {"layers.1.self_attn.k_proj_ctx.weight", "BF16", {1024, 2304, 1}, 2},
    {"layers.1.self_attn.o_proj.weight", "BF16", {2304, 3072, 1}, 2},
    {"layers.1.self_attn.q_norm.weight", "BF16", {128, 1, 1}, 1},
    {"layers.1.self_attn.q_proj.weight", "BF16", {3072, 2304, 1}, 2},
    {"layers.1.self_attn.v_proj.weight", "BF16", {1024, 2304, 1}, 2},
    {"layers.1.self_attn.v_proj_ctx.weight", "BF16", {1024, 2304, 1}, 2},
    {"layers.2.dflare_norm.weight", "BF16", {2304, 1, 1}, 1},
    {"layers.2.input_layernorm.weight", "BF16", {2304, 1, 1}, 1},
    {"layers.2.mlp.down_proj.weight", "BF16", {2304, 9216, 1}, 2},
    {"layers.2.mlp.gate_proj.weight", "BF16", {9216, 2304, 1}, 2},
    {"layers.2.mlp.up_proj.weight", "BF16", {9216, 2304, 1}, 2},
    {"layers.2.post_attention_layernorm.weight", "BF16", {2304, 1, 1}, 1},
    {"layers.2.self_attn.k_norm.weight", "BF16", {128, 1, 1}, 1},
    {"layers.2.self_attn.k_norm_ctx.weight", "BF16", {128, 1, 1}, 1},
    {"layers.2.self_attn.k_proj.weight", "BF16", {1024, 2304, 1}, 2},
    {"layers.2.self_attn.k_proj_ctx.weight", "BF16", {1024, 2304, 1}, 2},
    {"layers.2.self_attn.o_proj.weight", "BF16", {2304, 3072, 1}, 2},
    {"layers.2.self_attn.q_norm.weight", "BF16", {128, 1, 1}, 1},
    {"layers.2.self_attn.q_proj.weight", "BF16", {3072, 2304, 1}, 2},
    {"layers.2.self_attn.v_proj.weight", "BF16", {1024, 2304, 1}, 2},
    {"layers.2.self_attn.v_proj_ctx.weight", "BF16", {1024, 2304, 1}, 2},
    {"markov_head.dflare_norm.weight", "BF16", {2304, 1, 1}, 1},
    {"markov_head.hidden_out.bias", "BF16", {2304, 1, 1}, 1},
    {"markov_head.hidden_out.weight", "BF16", {2304, 256, 1}, 2},
    {"markov_head.markov_w1.weight", "BF16", {201024, 256, 1}, 2},
    {"markov_head.rnn_proj.bias", "BF16", {768, 1, 1}, 1},
    {"markov_head.rnn_proj.weight", "BF16", {768, 5120, 1}, 2},
    {"mask_embed", "BF16", {2304, 1, 1}, 1},
    {"norm.weight", "BF16", {2304, 1, 1}, 1},
};

const MtpTensorSpec* census_entry(std::string_view name) noexcept {
    for (const auto& entry : kCensus) {
        if (name == entry.name) return &entry;
    }
    return nullptr;
}

// small helpers for the file check
std::string describe(const std::string& name, const std::vector<std::uint64_t>& shape) {
    std::string text = name + " [";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) text += ", ";
        text += std::to_string(shape[i]);
    }
    return text + "]";
}

// The geometry the shipping file's shapes describe, cross-checked against the
// reference's constants so a look-alike file cannot slip through.
bool geometry_from_shapes(MtpGeometry& g, std::string& error) {
    if (const auto* entry = census_entry("mask_embed")) g.hidden = entry->dimensions[0];
    if (const auto* entry = census_entry("markov_head.markov_w1.weight")) {
        g.padded_vocab = entry->dimensions[0];
        g.markov_rank = entry->dimensions[1];
    }
    if (const auto* entry = census_entry("layers.0.mlp.gate_proj.weight")) g.intermediate = entry->dimensions[0];
    if (const auto* entry = census_entry("layers.0.self_attn.k_norm.weight")) g.head_dim = entry->dimensions[0];
    if (const auto* entry = census_entry("layers.0.self_attn.q_proj.weight")) g.heads = entry->dimensions[0] / g.head_dim;
    if (const auto* entry = census_entry("layers.0.self_attn.k_proj.weight")) g.kv_heads = entry->dimensions[0] / g.head_dim;
    if (const auto* entry = census_entry("fuse_weight")) g.taps = entry->dimensions[1];
    int layers = 0;
    for (const auto& entry : kCensus) {
        const std::string_view name = entry.name;
        if (name.starts_with("layers.")) layers = std::max(layers, entry.name[7] - '0' + 1);
    }
    g.layers = layers;
    if (g.hidden != 2304 || g.intermediate != 9216 || g.heads != 24 || g.kv_heads != 8 || g.head_dim != 128 ||
        g.markov_rank != 256 || g.layers != 3 || g.taps != 4 || g.padded_vocab != 201024) {
        error = "the drafter checkpoint is not the Inkling 2 Mini drafter";
        return false;
    }
    if (const auto* entry = census_entry("markov_head.rnn_proj.weight")) {
        if (entry->dimensions[0] != 3 * g.markov_rank ||
            entry->dimensions[1] != 2 * g.markov_rank + 2 * g.hidden) {
            error = "the drafter's markov rnn_proj has the wrong shape";
            return false;
        }
    }
    if (const auto* entry = census_entry("markov_head.hidden_out.weight")) {
        if (entry->dimensions[0] != g.hidden || entry->dimensions[1] != g.markov_rank) {
            error = "the drafter's hidden_out has the wrong shape";
            return false;
        }
    }
    return true;
}

}  // namespace

std::span<const MtpTensorSpec> mtp_tensor_census() noexcept { return kCensus; }

MtpFloatWeights mtp_float_weights(const MtpCheckpoint& checkpoint, const float* head, int vocab) {
    MtpFloatWeights weights;
    weights.geometry = checkpoint.geometry;
    weights.geometry.vocab = vocab;
    const auto widen = [&](const char* name, std::vector<float>& out) {
        const auto* tensor = checkpoint.find(name);
        if (tensor == nullptr) return false;
        out.resize(tensor->bytes.size() / 2U, 0.0F);
        for (std::size_t i = 0; i < out.size(); ++i) {
            std::uint16_t word{};
            std::memcpy(&word, tensor->bytes.data() + i * 2U, sizeof(word));
            const std::uint32_t bits = static_cast<std::uint32_t>(word) << 16;
            std::memcpy(&out[i], &bits, sizeof(float));
        }
        return true;
    };
    if (head != nullptr && vocab > 0) {
        weights.head.assign(head, head + static_cast<std::size_t>(vocab) * static_cast<std::size_t>(checkpoint.geometry.hidden));
    }
    widen("fuse_weight", weights.fuse_weight);
    widen("mask_embed", weights.mask_embed);
    widen("norm.weight", weights.norm);
    weights.layer.resize(static_cast<std::size_t>(checkpoint.geometry.layers));
    for (std::size_t layer = 0; layer < weights.layer.size(); ++layer) {
        auto& w = weights.layer[layer];
        const std::string base = "layers." + std::to_string(layer) + ".";
        const std::string prefix = base + "self_attn.";
        widen((base + "input_layernorm.weight").c_str(), w.input_norm);
        widen((base + "post_attention_layernorm.weight").c_str(), w.post_norm);
        widen((base + "dflare_norm.weight").c_str(), w.dflare_norm);
        widen((prefix + "q_norm.weight").c_str(), w.q_norm);
        widen((prefix + "k_norm.weight").c_str(), w.k_norm);
        widen((prefix + "k_norm_ctx.weight").c_str(), w.k_norm_ctx);
        widen((prefix + "q_proj.weight").c_str(), w.q);
        widen((prefix + "k_proj.weight").c_str(), w.k);
        widen((prefix + "v_proj.weight").c_str(), w.v);
        widen((prefix + "o_proj.weight").c_str(), w.o);
        widen((prefix + "k_proj_ctx.weight").c_str(), w.k_ctx);
        widen((prefix + "v_proj_ctx.weight").c_str(), w.v_ctx);
        widen((base + "mlp.gate_proj.weight").c_str(), w.gate);
        widen((base + "mlp.up_proj.weight").c_str(), w.up);
        widen((base + "mlp.down_proj.weight").c_str(), w.down);
    }
    widen("markov_head.dflare_norm.weight", weights.markov.dflare_norm);
    widen("markov_head.markov_w1.weight", weights.markov.w1);
    widen("markov_head.rnn_proj.weight", weights.markov.rnn_proj);
    widen("markov_head.rnn_proj.bias", weights.markov.rnn_bias);
    widen("markov_head.hidden_out.weight", weights.markov.hidden_out);
    widen("markov_head.hidden_out.bias", weights.markov.hidden_out_bias);
    return weights;
}

const MtpTensorData* MtpCheckpoint::find(std::string_view name) const noexcept {
    for (const auto& tensor : tensors) {
        if (tensor.spec != nullptr && name == tensor.spec->name) return &tensor;
    }
    return nullptr;
}

ParseResult<MtpCheckpoint> load_mtp_checkpoint(const std::string& path, std::uint64_t maximum_bytes) {
    ParseResult<MtpCheckpoint> result;
    auto shard = load_safetensors_shard(path);
    if (!shard.ok()) {
        result.errors = std::move(shard.errors);
        return result;
    }
    if (shard.value.file_size > maximum_bytes) {
        result.errors.emplace_back("the drafter checkpoint at " + path + " is " +
                                   std::to_string(shard.value.file_size) + " bytes, over the " +
                                   std::to_string(maximum_bytes) + " byte limit");
        return result;
    }
    // Exactly one tensor per census entry, nothing else.
    if (shard.value.tensors.size() != std::size(kCensus)) {
        result.errors.emplace_back("the drafter checkpoint has " +
                                   std::to_string(shard.value.tensors.size()) + " tensors, expected " +
                                   std::to_string(std::size(kCensus)));
        return result;
    }
    MtpCheckpoint checkpoint;
    checkpoint.file_size = shard.value.file_size;
    std::string geometry_error;
    if (!geometry_from_shapes(checkpoint.geometry, geometry_error)) {
        result.errors.push_back(std::move(geometry_error));
        return result;
    }
    checkpoint.tensors.reserve(std::size(kCensus));
    for (const auto& file_tensor : shard.value.tensors) {
        const MtpTensorSpec* entry = census_entry(file_tensor.name);
        if (entry == nullptr) {
            result.errors.emplace_back("the drafter checkpoint has an unknown tensor " + file_tensor.name);
            return result;
        }
        if (to_string(file_tensor.dtype) != entry->dtype) {
            result.errors.emplace_back(file_tensor.name + " is " + std::string(to_string(file_tensor.dtype)) +
                                       ", expected " + entry->dtype);
            return result;
        }
        if (static_cast<int>(file_tensor.shape.size()) != entry->rank) {
            result.errors.emplace_back(describe(file_tensor.name, file_tensor.shape) + " has rank " +
                                       std::to_string(file_tensor.shape.size()) + ", expected " +
                                       std::to_string(entry->rank));
            return result;
        }
        std::uint64_t elements = 1;
        for (int dimension = 0; dimension < entry->rank; ++dimension) {
            if (file_tensor.shape[static_cast<std::size_t>(dimension)] !=
                static_cast<std::uint64_t>(entry->dimensions[dimension])) {
                result.errors.emplace_back(describe(file_tensor.name, file_tensor.shape) + " does not match the census");
                return result;
            }
            elements *= static_cast<std::uint64_t>(entry->dimensions[dimension]);
        }
        if (file_tensor.bytes() != elements * 2U) {
            result.errors.emplace_back(file_tensor.name + " is not a BF16 payload of its shape");
            return result;
        }
        auto payload = read_safetensors_tensor(path, file_tensor, file_tensor.bytes());
        if (!payload.ok()) {
            result.errors = std::move(payload.errors);
            return result;
        }
        checkpoint.tensors.push_back({entry, std::move(payload.value)});
    }
    result.value = std::move(checkpoint);
    return result;
}

}  // namespace strata::inkling2
