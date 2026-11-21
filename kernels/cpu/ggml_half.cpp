// Exact fp16 <-> f32 conversion for the ggml quant kernels. fp16 -> f32
// reproduces ggml_compute_fp16_to_fp32 (llama.cpp @ 29b52d398,
// ggml/src/ggml-impl.h); every binary16 value maps to one f32, so any exact
// transcription agrees bit for bit. f32 -> fp16 is round-to-nearest-even with
// IEEE overflow to infinity (see ggml_half.hpp).

#include "strata/kernels/ggml_half.hpp"

#include <cstring>

namespace strata {

namespace {

std::uint32_t f32_bits(float value) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

float f32_from_bits(std::uint32_t bits) noexcept {
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

}  // namespace

float ggml_fp16_to_f32(std::uint16_t encoded) noexcept {
    const std::uint32_t w = static_cast<std::uint32_t>(encoded) << 16U;
    const std::uint32_t sign = w & 0x8000'0000U;
    const std::uint32_t two_w = w + w;

    const std::uint32_t exp_offset = 0xE0U << 23U;
    const float exp_scale = f32_from_bits(0x0780'0000U);
    const float normalized_value = f32_from_bits((two_w >> 4U) + exp_offset) * exp_scale;

    const std::uint32_t magic_mask = 126U << 23U;
    const float magic_bias = 0.5F;
    const float denormalized_value = f32_from_bits((two_w >> 17U) | magic_mask) - magic_bias;

    const std::uint32_t denormalized_cutoff = 1U << 27U;
    const std::uint32_t result = sign |
        (two_w < denormalized_cutoff ? f32_bits(denormalized_value) : f32_bits(normalized_value));
    return f32_from_bits(result);
}

std::uint16_t ggml_f32_to_fp16(float value) noexcept {
    const std::uint32_t bits = f32_bits(value);
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16U) & 0x8000U);
    const std::uint32_t magnitude = bits & 0x7FFF'FFFFU;

    if (magnitude > 0x7F80'0000U) return 0x7E00U;  // NaN -> canonical
    if (magnitude == 0x7F80'0000U) return static_cast<std::uint16_t>(sign | 0x7C00U);

    const int exponent = static_cast<int>((magnitude >> 23U) & 0xFFU) - 127;
    const std::uint32_t mantissa = magnitude & 0x007F'FFFFU;

    if (exponent > 15) return static_cast<std::uint16_t>(sign | 0x7C00U);  // overflow -> inf

    if (exponent >= -14) {  // normal: keep the high 10 mantissa bits, RNE the rest
        const std::uint32_t high = mantissa >> 13U;
        const std::uint32_t round = mantissa & 0x1FFFU;
        std::uint32_t encoded = (static_cast<std::uint32_t>(exponent + 15) << 10U) + high;
        if (round > 0x1000U || (round == 0x1000U && (high & 1U) != 0U)) ++encoded;
        return static_cast<std::uint16_t>(sign | encoded);  // carry may round up to inf
    }

    // Subnormal or underflow: n = round(significand * 2^(exponent + 1)), the
    // exponent - 24 grid of binary16. exponent <= -26 is every case strictly
    // below half of the smallest subnormal; -25 shifts by exactly 24 and the
    // tie checks decide.
    if (exponent < -25) return sign;
    const int shift = -(exponent + 1);
    const std::uint32_t significand = 0x0080'0000U | mantissa;
    const std::uint32_t half = 1U << (shift - 1);
    const std::uint32_t round = significand & ((half << 1U) - 1U);
    std::uint32_t n = significand >> shift;
    if (round > half || (round == half && (n & 1U) != 0U)) ++n;
    return static_cast<std::uint16_t>(sign | n);
}

}  // namespace strata
