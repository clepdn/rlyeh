#include "strata/models/inkling2/inkling2_kv4.hpp"

#include "strata/kernels/ggml_half.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::inkling2 {
namespace {

constexpr float kInverseRootWidth = 0.08838834764831845F;  // 1 / sqrt(128)

std::uint16_t load_scale(const std::uint8_t* packed, int group) {
    const std::uint8_t* at = packed + kKv4PayloadBytes + 2 * group;
    return static_cast<std::uint16_t>(static_cast<std::uint16_t>(at[0]) |
                                      static_cast<std::uint16_t>(static_cast<std::uint16_t>(at[1]) << 8));
}

void store_scale(std::uint8_t* packed, int group, std::uint16_t bits) {
    std::uint8_t* at = packed + kKv4PayloadBytes + 2 * group;
    at[0] = static_cast<std::uint8_t>(bits & 0xFFU);
    at[1] = static_cast<std::uint8_t>(bits >> 8);
}

// The level of nibble `nibble` (0..15) as a signed integer in -8..7.
int level_of(std::uint32_t nibble) { return static_cast<int>(nibble) - 8; }

}  // namespace

void kv4_rotate(float* vector) noexcept {
    // Radix-2 butterflies with strides 1, 2, 4, ..., 64 over all 128
    // coordinates, then one orthonormal scale. The device applies the same
    // stages (the first five inside a warp, the last two across its four
    // warps) in the same order.
    for (int stride = 1; stride < kKv4VectorWidth; stride <<= 1) {
        for (int base = 0; base < kKv4VectorWidth; base += 2 * stride) {
            for (int i = 0; i < stride; ++i) {
                const float a = vector[base + i];
                const float b = vector[base + i + stride];
                vector[base + i] = a + b;
                vector[base + i + stride] = a - b;
            }
        }
    }
    for (int i = 0; i < kKv4VectorWidth; ++i) vector[i] *= kInverseRootWidth;
}

float kv4_group_scale(const std::uint8_t* packed, int group) noexcept {
    return ggml_fp16_to_f32(load_scale(packed, group));
}

void kv4_quantize(const float* rotated, std::uint8_t* packed) noexcept {
    std::memset(packed, 0, kKv4VectorBytes);
    for (int g = 0; g < kKv4Groups; ++g) {
        const int base = g * kKv4GroupSize;
        float largest = 0.0F;
        for (int i = 0; i < kKv4GroupSize; ++i) largest = std::max(largest, std::fabs(rotated[base + i]));
        const std::uint16_t encoded = ggml_f32_to_fp16(std::max(largest / static_cast<float>(kKv4Levels), 1.0e-7F));
        store_scale(packed, g, encoded);
        // Quantize against the scale the decoder will read back, so a decoded
        // level differs from its input by at most half a step.
        const float scale = ggml_fp16_to_f32(encoded);
        for (int i = 0; i < kKv4GroupSize; ++i) {
            const float normalized = rotated[base + i] / scale;
            const long rounded = std::lrint(normalized);
            const int level = static_cast<int>(std::clamp<long>(rounded, -kKv4Levels, kKv4Levels));
            const auto code = static_cast<std::uint32_t>(level + 8);
            std::uint8_t& byte = packed[(base + i) / 2];
            if ((i & 1) == 0) {
                byte = static_cast<std::uint8_t>(code);
            } else {
                byte = static_cast<std::uint8_t>(byte | static_cast<std::uint8_t>(code << 4));
            }
        }
    }
}

void kv4_dequantize(const std::uint8_t* packed, float* rotated) noexcept {
    for (int g = 0; g < kKv4Groups; ++g) {
        const float scale = kv4_group_scale(packed, g);
        const int base = g * kKv4GroupSize;
        for (int i = 0; i < kKv4GroupSize; ++i) {
            const std::uint8_t byte = packed[(base + i) / 2];
            const auto nibble = static_cast<std::uint32_t>((i & 1) == 0 ? (byte & 0x0FU) : (byte >> 4));
            rotated[base + i] = static_cast<float>(level_of(nibble)) * scale;
        }
    }
}

void kv4_store(const float* vector, std::uint8_t* packed) noexcept {
    float rotated[kKv4VectorWidth];
    std::memcpy(rotated, vector, sizeof(rotated));
    kv4_rotate(rotated);
    kv4_quantize(rotated, packed);
}

void kv4_load(const std::uint8_t* packed, float* vector) noexcept {
    kv4_dequantize(packed, vector);
    kv4_rotate(vector);
}

void kv4_attention_mix(const float* q, const float* bias, const float* keys, const float* values,
                       int first_key, int query, int slots, bool rotated, float* mix) {
    constexpr int table = kAttentionExtent + 1;
    constexpr int group = kAttentionHeads / kAttentionKvHeads;
    constexpr double scale = 1.0 / std::sqrt(static_cast<double>(kAttentionHeadSize));
    const int count = query - first_key + 1;
    std::vector<double> logits(static_cast<std::size_t>(std::max(count, 0)));
    for (int h = 0; h < kAttentionHeads; ++h) {
        float head[kKv4VectorWidth];
        std::memcpy(head, q + static_cast<std::size_t>(h) * kAttentionHeadSize, sizeof(head));
        if (rotated) kv4_rotate(head);
        const int kv_head = h / group;
        const float* row_bias = bias + static_cast<std::size_t>(h) * table;
        for (int i = 0; i < count; ++i) {
            const int position = first_key + i;
            const int slot = position % slots;
            const float* key = keys + (static_cast<std::size_t>(slot) * kAttentionKvHeads + kv_head) * kAttentionHeadSize;
            double dot = 0.0;
            for (int d = 0; d < kAttentionHeadSize; ++d) dot += static_cast<double>(head[d]) * key[d];
            const int distance = std::min(query - position, kAttentionExtent);
            logits[static_cast<std::size_t>(i)] = dot * scale + row_bias[distance];
        }
        // The virtual sink contributes logit 0; it is part of the maximum and
        // of the denominator, but not of the value sum.
        double largest = 0.0;
        for (double value : logits) largest = std::max(largest, value);
        double denominator = std::exp(-largest);
        for (double value : logits) denominator += std::exp(value - largest);
        double acc[kKv4VectorWidth] = {};
        for (int i = 0; i < count; ++i) {
            const int slot = (first_key + i) % slots;
            const float* value = values + (static_cast<std::size_t>(slot) * kAttentionKvHeads + kv_head) * kAttentionHeadSize;
            const double weight = std::exp(logits[static_cast<std::size_t>(i)] - largest);
            for (int d = 0; d < kAttentionHeadSize; ++d) acc[d] += weight * value[d];
        }
        for (int d = 0; d < kAttentionHeadSize; ++d) {
            head[d] = static_cast<float>(acc[d] / denominator);
        }
        if (rotated) kv4_rotate(head);
        std::memcpy(mix + static_cast<std::size_t>(h) * kAttentionHeadSize, head, sizeof(head));
    }
}

}  // namespace strata::inkling2
