#include "strata/kernels/ggml_half.hpp"

#include <bit>
#include <cstdint>

namespace strata {

float ggml_fp16_to_f32(std::uint16_t encoded) noexcept {
    const auto bits = static_cast<std::uint32_t>(encoded);
    const auto sign = (bits & 0x8000U) << 16U;
    const auto exponent = (bits >> 10U) & 31U;
    const auto mantissa = bits & 1023U;
    std::uint32_t value = sign;
    if (exponent == 0 && mantissa != 0) {
        // Normalize a binary16 subnormal; every one is normal in FP32.
        const int shift = std::countl_zero(mantissa) - 21;
        value |= (static_cast<std::uint32_t>(113 - shift) << 23U) |
                 (((mantissa << shift) & 1023U) << 13U);
    } else if (exponent == 31) {
        value |= 0x7f80'0000U | (mantissa << 13U);
        if (mantissa != 0) value |= 0x0040'0000U;  // quiet NaN
    } else if (exponent != 0) {
        value |= ((exponent + 112U) << 23U) | (mantissa << 13U);
    }
    return std::bit_cast<float>(value);
}

std::uint16_t ggml_f32_to_fp16(float value) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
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
