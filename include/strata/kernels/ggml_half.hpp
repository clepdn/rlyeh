#pragma once

// Exact binary16 scale decode and round-to-nearest-even FP16 encoding.

#include <cstdint>

namespace strata {

[[nodiscard]] float ggml_fp16_to_f32(std::uint16_t encoded) noexcept;
[[nodiscard]] std::uint16_t ggml_f32_to_fp16(float value) noexcept;

}  // namespace strata
