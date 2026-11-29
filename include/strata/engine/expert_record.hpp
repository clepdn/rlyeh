#pragma once

// Model-neutral identity, shape and byte layout of routed-expert records.
//
// A routed expert is addressed by (physical layer, expert id). Layers that
// execute more than once per token with shared weights (a looped core block)
// keep one physical identity: the cache stores weights, not executions, so
// every pass of a looped layer reads the same records.
//
// A record is the contiguous byte image of one expert's weights as it lives
// in a pinned-RAM slot and a VRAM slot: the tiers move whole records, so one
// copy moves the expert. Its parts describe where each projection starts and
// which encoding the kernels must decode. Experts of different layers may use
// different encodings (and therefore different record sizes); layers whose
// records share a layout form one record class with its own slot arenas.
//
// Per-expert scalars that a kernel takes by value (for example a per-expert
// global scale per projection, or a per-expert output scale) stay in the
// model's own tables: they are a few bytes, never move between tiers, and are
// indexed by the same (layer, expert). Only scale *tensors* a kernel reads
// from memory belong in the record, as a part with role Scale.

#include "strata/platform/result.hpp"
#include "strata/platform/types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace strata {

// Dense integer key for (layer, expert): layer * stride + expert. The stride
// is at least the largest per-layer expert count, so keys of different
// layers never collide even when layers have different expert counts.
class ExpertKeySpace {
public:
    constexpr ExpertKeySpace() noexcept = default;
    constexpr explicit ExpertKeySpace(std::uint32_t stride) noexcept : stride_(stride) {}

    [[nodiscard]] constexpr std::uint32_t stride() const noexcept { return stride_; }
    [[nodiscard]] constexpr std::int64_t key(int layer, std::uint32_t expert) const noexcept {
        return static_cast<std::int64_t>(layer) * static_cast<std::int64_t>(stride_) +
               static_cast<std::int64_t>(expert);
    }
    [[nodiscard]] constexpr int layer_of(std::int64_t key) const noexcept {
        return stride_ == 0U ? 0 : static_cast<int>(key / static_cast<std::int64_t>(stride_));
    }
    [[nodiscard]] constexpr std::uint32_t expert_of(std::int64_t key) const noexcept {
        return stride_ == 0U ? 0U
                             : static_cast<std::uint32_t>(key % static_cast<std::int64_t>(stride_));
    }
    [[nodiscard]] constexpr ExpertKey unpack(std::int64_t key) const noexcept {
        return ExpertKey{static_cast<std::uint32_t>(layer_of(key)), expert_of(key)};
    }

private:
    std::uint32_t stride_{};
};

// Encodings an expert projection may be stored in. Block formats are listed
// with their block geometry in expert_weight_bytes(); nothing below four bits
// per weight is representable.
enum class ExpertWeightFormat : std::uint8_t {
    F32,
    F16,
    Bf16,
    // E2M1 values with per-16 UE4M3 scales, 36 bytes per 64 weights.
    Nvfp4,
    // E2M1 values with per-32 E8M0 scales, 17 bytes per 32 weights.
    Mxfp4,
    // GGUF Q8_0: 34 bytes per 32 weights.
    Q8_0,
    // GGUF Q4_K: 144 bytes per 256 weights.
    Q4_K,
    // GGUF Q5_K: 176 bytes per 256 weights.
    Q5_K,
    // GGUF Q6_K: 210 bytes per 256 weights.
    Q6_K,
};

[[nodiscard]] std::string_view expert_weight_format_name(ExpertWeightFormat format) noexcept;

// Bytes of one [rows, columns] projection in `format`, with `columns` the
// input (contracted) dimension. Returns 0 when `columns` is not a multiple of
// the format's block length.
[[nodiscard]] std::uint64_t expert_weight_bytes(ExpertWeightFormat format, std::uint64_t rows,
                                                std::uint64_t columns) noexcept;

enum class ExpertTensorRole : std::uint8_t {
    Gate,
    Up,
    // Gate and up fused into one [2 * intermediate, hidden] projection.
    GateUp,
    Down,
    // A scale tensor the kernels read from memory (see the file comment).
    Scale,
};

struct ExpertTensorPart {
    ExpertTensorRole role{ExpertTensorRole::Gate};
    ExpertWeightFormat format{ExpertWeightFormat::Bf16};
    std::uint32_t rows{};
    std::uint32_t columns{};
    // Byte offset inside the record and the part's size.
    std::uint64_t offset{};
    std::uint64_t bytes{};

    friend bool operator==(const ExpertTensorPart&, const ExpertTensorPart&) = default;
};

// Byte layout shared by every record of one record class.
class ExpertRecordLayout {
public:
    // Appends a part at the next offset rounded up to `alignment` (a power of
    // two) and returns its index. `bytes` is the stored size; callers compute
    // it from the checkpoint and may check it against expert_weight_bytes().
    std::size_t append(ExpertTensorRole role, ExpertWeightFormat format, std::uint32_t rows,
                       std::uint32_t columns, std::uint64_t bytes, std::uint64_t alignment = 1U);

    [[nodiscard]] std::span<const ExpertTensorPart> parts() const noexcept { return parts_; }
    [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }
    // First part with `role`, or nullptr.
    [[nodiscard]] const ExpertTensorPart* find(ExpertTensorRole role) const noexcept;
    [[nodiscard]] bool fused_gate_up() const noexcept { return find(ExpertTensorRole::GateUp) != nullptr; }
    // True when every part has a positive size, the parts do not overlap and
    // they fit in bytes(); a gate/up pair or a fused gate_up, and a down part,
    // are both present.
    [[nodiscard]] ValidationResult validate() const;

    friend bool operator==(const ExpertRecordLayout&, const ExpertRecordLayout&) = default;

private:
    std::vector<ExpertTensorPart> parts_;
    std::uint64_t bytes_{};
};

// What the cache needs to know about one physical layer.
struct ExpertLayerSpec {
    // Routed experts in this layer; 0 for a layer without routed experts.
    std::uint32_t experts{};
    // Experts one token selects in one pass (top-k).
    std::uint32_t selected{};
    // Record class (index into the model's record layouts and the tier
    // cache's per-class capacities).
    std::uint32_t record_class{};
    // Times the layer executes per token with the same weights (1 unless the
    // layer belongs to a looped block).
    std::uint32_t passes_per_token{1};

    [[nodiscard]] bool routed() const noexcept { return experts != 0U; }
};

// Key space wide enough for every layer of `layers`.
[[nodiscard]] ExpertKeySpace expert_key_space(std::span<const ExpertLayerSpec> layers) noexcept;

// Checks the specs against `record_classes` classes: selected <= experts,
// passes >= 1, class indices in range, at least one routed layer.
[[nodiscard]] ValidationResult validate_expert_layers(std::span<const ExpertLayerSpec> layers,
                                                      std::size_t record_classes);

}  // namespace strata
