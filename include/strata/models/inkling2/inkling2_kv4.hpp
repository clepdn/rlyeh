#pragma once

// Opt-in 4-bit compressed KV cache for the eight full-attention visits of
// Inkling 2 Mini.
//
// The idea (read from erisinky's WHT-KV4 prototype, reimplemented here) is to
// rotate each head's 128-coordinate K/V vector with a normalized
// Walsh-Hadamard transform before quantizing it: the transform spreads a few
// large coordinates over all 128, so a symmetric four-bit grid with one scale
// per group fits the vector much better than it fits the raw vector. The
// transform is orthonormal and symmetric, so it is its own inverse: scores are
// taken from a rotated query (dot(qH, kH) == dot(q, k)), and the value mix is
// rotated back once per head, before the gate.
//
// One stored vector is kKv4VectorBytes bytes:
//   [0, 64)      16 little-endian 32-bit words of nibbles; coordinate d lives
//                in nibble d of byte d/2, low nibble first, and the nibble
//                holds level + 8 so 0 and 15 are the extreme levels;
//   [64, 72)     four little-endian binary16 group scales, group d/32.
// A group's scale is its largest magnitude / kKv4Levels, floored at 1e-7 so an
// all-zero group stays finite. The host code below and the CUDA path share
// these bytes and the same roundings: the scale is computed in F32 from the
// group maximum, the level is F32 round-to-nearest-even, and the stored scale
// is binary16.
//
// Everything declared here is exact, single-threaded host code and is the
// oracle the CUDA path is tested against. The header and its source belong to
// strata_inkling2_device, the target that produces these bytes, so the device
// kernels can include the format without depending upward on strata_models.

#include "strata/models/inkling2/inkling2_attention.hpp"

#include <cstdint>

namespace strata::inkling2 {

inline constexpr int kKv4VectorWidth = kAttentionHeadSize;
inline constexpr int kKv4GroupSize = 32;
inline constexpr int kKv4Groups = kKv4VectorWidth / kKv4GroupSize;
// Symmetric quantization levels -kKv4Levels..kKv4Levels.
inline constexpr int kKv4Levels = 7;
inline constexpr int kKv4PayloadBytes = kKv4VectorWidth / 2;
inline constexpr int kKv4ScaleBytes = kKv4Groups * 2;
inline constexpr int kKv4VectorBytes = kKv4PayloadBytes + kKv4ScaleBytes;

static_assert(kKv4VectorWidth == 128 && kKv4GroupSize == 32);
static_assert(kKv4VectorBytes == 72);

// In-place normalized Walsh-Hadamard transform of `vector`'s 128 coordinates.
// Orthonormal and symmetric, so applying it twice is the identity.
void kv4_rotate(float* vector) noexcept;

// Quantize one head vector already in the rotated domain, and decode one
// stored vector back to the rotated domain.
void kv4_quantize(const float* rotated, std::uint8_t* packed) noexcept;
void kv4_dequantize(const std::uint8_t* packed, float* rotated) noexcept;

// kv4_store = rotate then quantize; kv4_load = dequantize then rotate back
// (the transform is its own inverse).
void kv4_store(const float* vector, std::uint8_t* packed) noexcept;
void kv4_load(const std::uint8_t* packed, float* vector) noexcept;

// The binary16 scale of `group` in a stored vector, as F32.
[[nodiscard]] float kv4_group_scale(const std::uint8_t* packed, int group) noexcept;

// Scalar attention from a KV cache of head vectors, producing the value mix
// before the output gate. `q` is [kAttentionHeads * kAttentionHeadSize] and
// `bias` is [kAttentionHeads * (kAttentionExtent + 1)], indexed by the
// distance min(query - key, kAttentionExtent) as on the device. `keys` and
// `values` hold ring rows [slots][kAttentionHeads*kAttentionHeadSize]; the
// key at position p lives in slot p % slots, and the visible keys are
// first_key..query. With `rotated` the query is rotated and each head's mix is
// rotated back, i.e. `keys`/`values` are dequantized kv4 rows in the rotated
// domain; without it they are ordinary (FP16-rounded) rows. The zero sink
// logit takes part in the softmax normalizer, exactly as the device merge
// does. Accumulation is double and rounded once, so this is an oracle rather
// than a bit-exact twin of the kernels.
void kv4_attention_mix(const float* q, const float* bias, const float* keys, const float* values,
                       int first_key, int query, int slots, bool rotated, float* mix);

}  // namespace strata::inkling2
