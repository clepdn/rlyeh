#pragma once

#include "strata/platform/result.hpp"
#include "strata/platform/worker_pool.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <string>

namespace strata::ggml_quant_cpu {

template <int Width>
ValidationResult validate(const char* name, const void* weights, int rows, int k, const float* out) {
    if (weights == nullptr || out == nullptr || rows <= 0 || k <= 0 || k % Width != 0) {
        return {{std::string(name) + ": invalid shape or null weights/output"}};
    }
    return {};
}

template <typename Block, int Width, typename Decode>
void dequant(const void* weights, int rows, int k, float* out, Decode decode) {
    const auto* bytes = static_cast<const std::byte*>(weights);
    const auto count = static_cast<std::size_t>(rows) * (k / Width);
    for (std::size_t i = 0; i < count; ++i) {
        // `weights` may point into a raw mapped GGUF file or an unaligned host
        // staging buffer, not an array of constructed Block objects.
        Block block;
        std::memcpy(&block, bytes + i * sizeof(Block), sizeof(Block));
        decode(block, out + i * Width);
    }
}

template <typename Block, int Width, typename Decode>
ValidationResult matvec(const void* weights, int rows, int k, const float* x, int m,
                        float* y, HostWorkerPool* workers, Decode decode) {
    if (x == nullptr || m <= 0) return {{"GGML CPU matvec: invalid batch or null activations"}};
    constexpr int tile = 8;
    constexpr int lanes = 8;
    const auto nb = static_cast<std::size_t>(k / Width);
    const auto* bytes = static_cast<const std::byte*>(weights);
    const auto process_rows = [&](std::size_t begin, std::size_t end) {
        for (auto row = begin; row < end; ++row) {
            const auto* blocks = bytes + row * nb * sizeof(Block);
            for (std::size_t first = 0; first < static_cast<std::size_t>(m); first += tile) {
                const auto count = std::min<std::size_t>(tile, static_cast<std::size_t>(m) - first);
                float acc[tile][lanes]{};
                for (std::size_t b = 0; b < nb; ++b) {
                    Block block;
                    std::memcpy(&block, blocks + b * sizeof(Block), sizeof(Block));
                    float values[Width];
                    decode(block, values);
                    for (std::size_t a = 0; a < count; ++a) {
                        const float* xb = x + (first + a) * k + b * Width;
                        // Fixed independent accumulators give the compiler SIMD
                        // lanes without changing the result with thread count.
                        for (int j = 0; j < Width; j += lanes) {
                            for (int l = 0; l < lanes; ++l) {
                                acc[a][l] += values[j + l] * xb[j + l];
                            }
                        }
                    }
                }
                for (std::size_t a = 0; a < count; ++a) {
                    float dot = 0.0F;
                    for (const float v : acc[a]) dot += v;
                    y[(first + a) * rows + row] = dot;
                }
            }
        }
    };

    // The caller owns parallelism and can keep a persistent or pinned pool.
    const auto total = static_cast<std::size_t>(rows);
    const auto tasks = workers == nullptr ? 0U : std::min(workers->size(), total);
    if (tasks <= 1) {
        process_rows(0, total);
        return {};
    }
    return workers->parallel_for(tasks, [&](std::size_t task) {
        process_rows(total * task / tasks, total * (task + 1) / tasks);
    });
}

}  // namespace strata::ggml_quant_cpu
