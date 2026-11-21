// GGML binary16 storage conversion shared by the ggml quant kernels. The
// `d`/`dmin` fields of block_q8_0 and block_q5_K are binary16; dequantization
// converts them once per block. fp16 -> f32 is exact. f32 -> fp16 is
// round-to-nearest-even with IEEE overflow to infinity and canonical NaN
// (0x7e00) -- the behavior of CUDA's __float2half, which ggml's CUDA
// dequantization also goes through. ggml's legacy host ggml_compute_fp32_to_fp16
// maps overflow to the 0x7e00 NaN pattern instead; that difference is out of
// scope for dequantization, where the products of finite scales and integer
// quants stay far inside the binary16 range on real checkpoints.
//
// Both functions live in kernels/cpu/ggml_half.cpp. That keeps the bit-exact
// dequantization oracle (tests/ggml_quant_oracle.hpp), the CPU kernels, and
// any host-side fixture writer on one implementation. The CUDA translation
// unit uses __half2float/__float2half directly; both are exact conversions of
// the same values.
//
// Held here rather than in strata/platform/numerics.hpp because the platform
// header is C++20 (std::bit_cast) and this one is included by the CUDA
// translation unit, which the flint device target builds as C++17.

#ifndef STRATA_KERNELS_GGML_HALF_HPP
#define STRATA_KERNELS_GGML_HALF_HPP

#include <cstdint>

namespace strata {

[[nodiscard]] float ggml_fp16_to_f32(std::uint16_t encoded) noexcept;
[[nodiscard]] std::uint16_t ggml_f32_to_fp16(float value) noexcept;

}  // namespace strata

#endif  // STRATA_KERNELS_GGML_HALF_HPP
