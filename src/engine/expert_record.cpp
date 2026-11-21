#include "strata/engine/expert_record.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace strata {

namespace {

struct BlockGeometry {
    std::uint64_t weights{};
    std::uint64_t bytes{};
};

[[nodiscard]] BlockGeometry block_geometry(ExpertWeightFormat format) noexcept {
    switch (format) {
        case ExpertWeightFormat::F32: return {1U, 4U};
        case ExpertWeightFormat::F16: return {1U, 2U};
        case ExpertWeightFormat::Bf16: return {1U, 2U};
        case ExpertWeightFormat::Nvfp4: return {64U, 36U};
        case ExpertWeightFormat::Mxfp4: return {32U, 17U};
        case ExpertWeightFormat::Q8_0: return {32U, 34U};
        case ExpertWeightFormat::Q4_K: return {256U, 144U};
        case ExpertWeightFormat::Q5_K: return {256U, 176U};
        case ExpertWeightFormat::Q6_K: return {256U, 210U};
    }
    return {};
}

[[nodiscard]] std::string_view role_name(ExpertTensorRole role) noexcept {
    switch (role) {
        case ExpertTensorRole::Gate: return "gate";
        case ExpertTensorRole::Up: return "up";
        case ExpertTensorRole::GateUp: return "gate_up";
        case ExpertTensorRole::Down: return "down";
        case ExpertTensorRole::Scale: return "scale";
    }
    return "unknown";
}

}  // namespace

std::string_view expert_weight_format_name(ExpertWeightFormat format) noexcept {
    switch (format) {
        case ExpertWeightFormat::F32: return "f32";
        case ExpertWeightFormat::F16: return "f16";
        case ExpertWeightFormat::Bf16: return "bf16";
        case ExpertWeightFormat::Nvfp4: return "nvfp4";
        case ExpertWeightFormat::Mxfp4: return "mxfp4";
        case ExpertWeightFormat::Q8_0: return "q8_0";
        case ExpertWeightFormat::Q4_K: return "q4_k";
        case ExpertWeightFormat::Q5_K: return "q5_k";
        case ExpertWeightFormat::Q6_K: return "q6_k";
    }
    return "unknown";
}

std::uint64_t expert_weight_bytes(ExpertWeightFormat format, std::uint64_t rows,
                                  std::uint64_t columns) noexcept {
    const auto geometry = block_geometry(format);
    if (geometry.weights == 0U || columns % geometry.weights != 0U) return 0U;
    return rows * (columns / geometry.weights) * geometry.bytes;
}

std::size_t ExpertRecordLayout::append(ExpertTensorRole role, ExpertWeightFormat format,
                                       std::uint32_t rows, std::uint32_t columns,
                                       std::uint64_t bytes, std::uint64_t alignment) {
    const std::uint64_t align = alignment == 0U ? 1U : alignment;
    const std::uint64_t offset = (bytes_ + align - 1U) / align * align;
    parts_.push_back(ExpertTensorPart{role, format, rows, columns, offset, bytes});
    bytes_ = offset + bytes;
    return parts_.size() - 1U;
}

const ExpertTensorPart* ExpertRecordLayout::find(ExpertTensorRole role) const noexcept {
    for (const auto& part : parts_)
        if (part.role == role) return &part;
    return nullptr;
}

ValidationResult ExpertRecordLayout::validate() const {
    ValidationResult result;
    if (parts_.empty()) {
        result.errors.emplace_back("expert record layout has no parts");
        return result;
    }
    std::uint64_t end = 0;
    for (const auto& part : parts_) {
        const std::string name(role_name(part.role));
        if (part.bytes == 0U) result.errors.push_back("expert record part " + name + " is empty");
        if (part.offset < end)
            result.errors.push_back("expert record part " + name + " overlaps the previous part");
        end = std::max(end, part.offset + part.bytes);
    }
    if (end > bytes_) result.errors.emplace_back("expert record parts exceed the record size");
    const bool separate = find(ExpertTensorRole::Gate) != nullptr && find(ExpertTensorRole::Up) != nullptr;
    if (!separate && !fused_gate_up())
        result.errors.emplace_back("expert record has neither gate+up nor a fused gate_up part");
    if (separate && fused_gate_up())
        result.errors.emplace_back("expert record has both separate gate/up and a fused gate_up part");
    if (find(ExpertTensorRole::Down) == nullptr)
        result.errors.emplace_back("expert record has no down projection");
    return result;
}

ExpertKeySpace expert_key_space(std::span<const ExpertLayerSpec> layers) noexcept {
    std::uint32_t widest = 0;
    for (const auto& layer : layers) widest = std::max(widest, layer.experts);
    return ExpertKeySpace(widest);
}

ValidationResult validate_expert_layers(std::span<const ExpertLayerSpec> layers,
                                        std::size_t record_classes) {
    ValidationResult result;
    bool routed = false;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        const auto& layer = layers[index];
        if (!layer.routed()) continue;
        routed = true;
        const std::string where = "expert layer " + std::to_string(index);
        if (layer.selected == 0U || layer.selected > layer.experts)
            result.errors.push_back(where + " selects " + std::to_string(layer.selected) + " of " +
                                    std::to_string(layer.experts) + " experts");
        if (layer.passes_per_token == 0U)
            result.errors.push_back(where + " runs zero passes per token");
        if (layer.record_class >= record_classes)
            result.errors.push_back(where + " names record class " +
                                    std::to_string(layer.record_class) + " of " +
                                    std::to_string(record_classes));
    }
    if (!routed) result.errors.emplace_back("no layer has routed experts");
    return result;
}

}  // namespace strata
