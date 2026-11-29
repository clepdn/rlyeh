#include "test.hpp"

#include "strata/kernels/ggml_half.hpp"
#include "strata/models/inkling2/inkling2_attention.hpp"
#include "strata/models/inkling2/inkling2_kv4.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

using namespace strata::inkling2;

constexpr int dim = kAttentionHeadSize;
constexpr int heads = kAttentionHeads;
constexpr int kv_heads = kAttentionKvHeads;
constexpr int kv_width = kv_heads * dim;
constexpr int table = kAttentionExtent + 1;

struct Noise {
    std::uint64_t state;

    explicit Noise(std::uint64_t seed) : state(seed) {}

    std::uint32_t next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(state >> 33);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(next() % 1000003) / 1000003.0F;
    }
    // Near-Gaussian by summing six uniforms.
    float normal() {
        float sum = 0.0F;
        for (int i = 0; i < 6; ++i) sum += uniform(-1.0F, 1.0F);
        return sum * 0.70710678F;
    }
};

float round_to_f16(float x) { return strata::ggml_fp16_to_f32(strata::ggml_f32_to_fp16(x)); }

struct Error {
    double nrms{};
    double max_abs{};
};

Error measure(const std::vector<float>& actual, const std::vector<float>& reference) {
    REQUIRE(actual.size() == reference.size());
    double signal = 0.0, noise = 0.0, max_abs = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        REQUIRE(std::isfinite(actual[i]));
        const double delta = static_cast<double>(actual[i]) - reference[i];
        noise += delta * delta;
        signal += static_cast<double>(reference[i]) * reference[i];
        max_abs = std::max(max_abs, std::fabs(delta));
    }
    return {std::sqrt(noise / std::max(signal, 1e-30)), max_abs};
}

// One stored ring for K and one for V, [slots][kKvHeads][kKv4VectorBytes].
struct PackedCache {
    int slots{};
    std::vector<std::uint8_t> keys;
    std::vector<std::uint8_t> values;

    PackedCache(int n, const std::vector<float>& k, const std::vector<float>& v) : slots(n) {
        keys.resize(static_cast<std::size_t>(slots) * kv_width / dim * kKv4VectorBytes);
        values.resize(keys.size());
        for (int slot = 0; slot < slots; ++slot) {
            for (int h = 0; h < kv_heads; ++h) {
                const auto row = static_cast<std::size_t>(slot * kv_heads + h) * dim;
                const auto at = static_cast<std::size_t>(slot * kv_heads + h) * kKv4VectorBytes;
                kv4_store(k.data() + row, keys.data() + at);
                kv4_store(v.data() + row, values.data() + at);
            }
        }
    }

};

std::vector<float> plain_of(const std::vector<std::uint8_t>& packed, int slots, bool unrotated) {
    std::vector<float> out(static_cast<std::size_t>(slots) * kv_width);
    for (int slot = 0; slot < slots; ++slot) {
        for (int h = 0; h < kv_heads; ++h) {
            const auto row = static_cast<std::size_t>(slot * kv_heads + h) * dim;
            const auto at = static_cast<std::size_t>(slot * kv_heads + h) * kKv4VectorBytes;
            if (unrotated) {
                kv4_load(packed.data() + at, out.data() + row);
            } else {
                kv4_dequantize(packed.data() + at, out.data() + row);
            }
        }
    }
    return out;
}

}  // namespace

TEST_CASE("Inkling 2 kv4: the normalized Walsh-Hadamard transform is orthonormal and self-inverse") {
    Noise noise(0x9e3779b97f4a7c15ULL);
    std::vector<float> a(kKv4VectorWidth), b(kKv4VectorWidth);
    for (int trial = 0; trial < 32; ++trial) {
        for (int i = 0; i < kKv4VectorWidth; ++i) {
            a[i] = noise.normal();
            b[i] = noise.normal();
        }
        double dot = 0.0, norm = 0.0;
        for (int i = 0; i < kKv4VectorWidth; ++i) {
            dot += static_cast<double>(a[i]) * b[i];
            norm += static_cast<double>(a[i]) * a[i];
        }
        const auto rotated_a = a;
        auto rotated_b = b;
        kv4_rotate(rotated_b.data());
        auto both = a;
        kv4_rotate(both.data());
        double rotated_dot = 0.0;
        for (int i = 0; i < kKv4VectorWidth; ++i) rotated_dot += static_cast<double>(both[i]) * rotated_b[i];
        REQUIRE_NEAR(rotated_dot, dot, 1e-3 * std::max(1.0, std::sqrt(norm)));

        auto twice = rotated_b;
        kv4_rotate(twice.data());
        for (int i = 0; i < kKv4VectorWidth; ++i) REQUIRE_NEAR(twice[i], b[i], 1e-5);
    }

    // A constant vector lands entirely on the zero-frequency coordinate, and
    // the transform of the transform restores it.
    std::vector<float> flat(kKv4VectorWidth, 3.0F);
    kv4_rotate(flat.data());
    REQUIRE_NEAR(flat[0], 3.0F * std::sqrt(128.0), 1e-4);
    for (int i = 1; i < kKv4VectorWidth; ++i) REQUIRE_NEAR(flat[i], 0.0F, 1e-5);
    kv4_rotate(flat.data());
    for (int i = 0; i < kKv4VectorWidth; ++i) REQUIRE_NEAR(flat[i], 3.0F, 1e-5);
}

TEST_CASE("Inkling 2 kv4: four-bit round trip stays within half a group step") {
    Noise noise(0x2545f4914f6cdd1dULL);
    std::vector<float> vector(kKv4VectorWidth);
    std::vector<float> rotated(kKv4VectorWidth);
    std::vector<float> decoded(kKv4VectorWidth);
    std::vector<float> back(kKv4VectorWidth);
    std::uint8_t packed[kKv4VectorBytes];
    double worst_nrms = 0.0;
    for (int trial = 0; trial < 200; ++trial) {
        for (int i = 0; i < kKv4VectorWidth; ++i) vector[i] = noise.normal() * 0.5F;
        kv4_store(vector.data(), packed);
        rotated = vector;
        kv4_rotate(rotated.data());
        kv4_dequantize(packed, decoded.data());
        for (int g = 0; g < kKv4Groups; ++g) {
            const double scale = kv4_group_scale(packed, g);
            REQUIRE(scale > 0.0);
            for (int i = 0; i < kKv4GroupSize; ++i) {
                const int at = g * kKv4GroupSize + i;
                REQUIRE(std::fabs(rotated[at] - decoded[at]) <= 0.5 * scale + 1e-6);
            }
        }
        kv4_load(packed, back.data());
        worst_nrms = std::max(worst_nrms, measure(back, vector).nrms);
    }
    std::cout << "  kv4 gaussian round-trip nrms <= " << worst_nrms << '\n';
    REQUIRE(worst_nrms < 0.14);

    // An all-zero vector survives exactly: its scale is the floor, not a
    // division by zero.
    std::fill(vector.begin(), vector.end(), 0.0F);
    kv4_store(vector.data(), packed);
    kv4_load(packed, back.data());
    for (int i = 0; i < kKv4VectorWidth; ++i) REQUIRE(back[i] == 0.0F);
}

TEST_CASE("Inkling 2 kv4: rotation caps the error of a heavy-tailed vector") {
    // A coordinate distribution with a few large values is what raw four-bit
    // quantization handles worst, because one large value sets the step for
    // its whole group. The rotation spreads it, so the relative error stops
    // depending on how heavy the tail is.
    Noise noise(0x6a09e667f3bcc909ULL);
    std::vector<float> vector(kKv4VectorWidth);
    std::vector<float> back(kKv4VectorWidth);
    std::uint8_t packed[kKv4VectorBytes];
    double rotated_worst = 0.0, raw_worst = 0.0;
    for (int trial = 0; trial < 128; ++trial) {
        for (int i = 0; i < kKv4VectorWidth; ++i) vector[i] = noise.normal() * 0.2F;
        vector[static_cast<std::size_t>(noise.next() % kKv4VectorWidth)] = 1.2F;
        vector[static_cast<std::size_t>(noise.next() % kKv4VectorWidth)] = -0.9F;
        kv4_store(vector.data(), packed);
        kv4_load(packed, back.data());
        rotated_worst = std::max(rotated_worst, measure(back, vector).nrms);

        kv4_quantize(vector.data(), packed);
        kv4_dequantize(packed, back.data());
        raw_worst = std::max(raw_worst, measure(back, vector).nrms);
    }
    std::cout << "  kv4 heavy-tail nrms: rotated " << rotated_worst << ", raw " << raw_worst << '\n';
    REQUIRE(rotated_worst < 0.14);
    REQUIRE(rotated_worst < raw_worst);
}

TEST_CASE("Inkling 2 kv4: attention from the compressed cache matches its unrotated form") {
    // The same stored bytes read in the rotated domain (rotate q, unrotate the
    // mix) and in the original domain (rotate the dequantized rows) must agree
    // to rounding: any sign, order, or index mistake in the transform
    // bookkeeping breaks this.
    constexpr int slots = 37;
    constexpr int query = 200;
    Noise noise(0xbb67ae8584caa73bULL);
    std::vector<float> q(static_cast<std::size_t>(heads) * dim);
    std::vector<float> bias(static_cast<std::size_t>(heads) * table);
    std::vector<float> keys(static_cast<std::size_t>(slots) * kv_width);
    std::vector<float> values(keys.size());
    for (auto& x : q) x = noise.normal();
    for (auto& x : bias) x = 0.3F * noise.normal();
    for (auto& x : keys) x = round_to_f16(noise.normal() * 0.4F);
    for (auto& x : values) x = round_to_f16(noise.normal() * 0.4F);

    PackedCache cache(slots, keys, values);
    const auto rotated_keys = plain_of(cache.keys, slots, false);
    const auto rotated_values = plain_of(cache.values, slots, false);
    const auto plain_keys = plain_of(cache.keys, slots, true);
    const auto plain_values = plain_of(cache.values, slots, true);

    std::vector<float> mix_rotated(static_cast<std::size_t>(heads) * dim);
    std::vector<float> mix_plain(mix_rotated.size());
    const int first = query - 1023 > 0 ? query - 1023 : 0;
    for (const int begin : {0, first}) {
        kv4_attention_mix(q.data(), bias.data(), rotated_keys.data(), rotated_values.data(), begin, query,
                          slots, true, mix_rotated.data());
        kv4_attention_mix(q.data(), bias.data(), plain_keys.data(), plain_values.data(), begin, query,
                          slots, false, mix_plain.data());
        const auto diff = measure(mix_rotated, mix_plain);
        REQUIRE(diff.nrms < 1e-6);
    }
}

TEST_CASE("Inkling 2 kv4: compressed attention tracks FP16 attention on synthetic keys") {
    constexpr int slots = 1151;
    constexpr int query = 1100;
    Noise noise(0x3c6ef372fe94f82bULL);
    std::vector<float> q(static_cast<std::size_t>(heads) * dim);
    std::vector<float> bias(static_cast<std::size_t>(heads) * table);
    std::vector<float> keys(static_cast<std::size_t>(slots) * kv_width);
    std::vector<float> values(keys.size());
    for (auto& x : q) x = 1.2F * noise.normal();
    for (auto& x : bias) x = 0.4F * noise.normal();
    for (auto& x : keys) x = round_to_f16(noise.normal() * 0.6F);
    for (auto& x : values) x = round_to_f16(noise.normal() * 0.6F);

    PackedCache cache(slots, keys, values);
    const auto rotated_keys = plain_of(cache.keys, slots, false);
    const auto rotated_values = plain_of(cache.values, slots, false);

    std::vector<float> compressed(static_cast<std::size_t>(heads) * dim);
    std::vector<float> exact(compressed.size());
    for (const int begin : {0, query - 1023}) {
        kv4_attention_mix(q.data(), bias.data(), rotated_keys.data(), rotated_values.data(), begin, query,
                          slots, true, compressed.data());
        kv4_attention_mix(q.data(), bias.data(), keys.data(), values.data(), begin, query, slots, false,
                          exact.data());
        const auto diff = measure(compressed, exact);
        std::cout << "  kv4 attention vs FP16 (first key " << begin << "): nrms " << diff.nrms
                  << ", max abs " << diff.max_abs << '\n';
        // The four-bit value noise dominates: a weighted average of quantized
        // values does not average the quantization error away.
        REQUIRE(diff.nrms < 0.17);
        REQUIRE(diff.max_abs < 0.05);
    }
}

#if defined(STRATA_HAS_INKLING2_ATTENTION_CUDA)

#include "strata/kernels/ggml_q8_0.hpp"

#include <cuda_runtime_api.h>

#include <memory>
#include <stdexcept>
#include <string>

namespace {

constexpr int gpu_emb = kAttentionEmbedding;
constexpr int gpu_q_width = heads * dim;
constexpr int gpu_kv_width = kv_heads * dim;
constexpr int gpu_rel = kAttentionRelative;
constexpr int gpu_table = kAttentionExtent + 1;

void gpu(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Stream {
    cudaStream_t handle{};
    Stream() { gpu(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(handle); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

struct DeviceBytes {
    void* pointer{};
    explicit DeviceBytes(std::size_t bytes) { gpu(cudaMalloc(&pointer, bytes)); }
    ~DeviceBytes() { cudaFree(pointer); }
    DeviceBytes(const DeviceBytes&) = delete;
    DeviceBytes& operator=(const DeviceBytes&) = delete;
    float* floats() const { return static_cast<float*>(pointer); }
};

// Random native-format weights, one matrix per projection, so a swapped
// operand cannot go unnoticed.
struct RandomWeights {
    std::vector<std::unique_ptr<DeviceBytes>> storage;
    std::uint64_t seed;

    explicit RandomWeights(std::uint64_t s) : seed(s) {}

    std::uint32_t next() {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(seed >> 33);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(next() % 1000003) / 1000003.0F;
    }
    template <typename T>
    const T* upload(const std::vector<T>& host) {
        storage.push_back(std::make_unique<DeviceBytes>(host.size() * sizeof(T)));
        gpu(cudaMemcpy(storage.back()->pointer, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
        return static_cast<const T*>(storage.back()->pointer);
    }
    const void* q8(int rows, int columns) {
        std::vector<strata::GgmlBlockQ8_0> w(static_cast<std::size_t>(rows) * columns / 32);
        for (auto& b : w) {
            b.d = strata::ggml_f32_to_fp16(uniform(0.0005F, 0.004F));
            for (auto& q : b.qs) q = static_cast<std::int8_t>(static_cast<int>(next() % 255) - 127);
        }
        return upload(w);
    }
    const float* floats(std::size_t n, float lo, float hi) {
        std::vector<float> v(n);
        for (auto& x : v) x = uniform(lo, hi);
        return upload(v);
    }
    const std::uint16_t* bf16(std::size_t n, float scale) {
        std::vector<std::uint16_t> v(n);
        for (auto& x : v) {
            const float f = uniform(-scale, scale);
            std::uint32_t bits;
            std::memcpy(&bits, &f, sizeof(bits));
            x = static_cast<std::uint16_t>(bits >> 16);
        }
        return upload(v);
    }
    AttentionWeights block(bool full) {
        AttentionWeights w;
        w.q_norm = floats(gpu_emb, 0.5F, 1.5F);
        w.k_norm = full ? floats(gpu_emb, 0.5F, 1.5F) : w.q_norm;
        w.v_norm = full ? floats(gpu_emb, 0.5F, 1.5F) : w.q_norm;
        w.q = q8(gpu_q_width, gpu_emb);
        w.k = q8(gpu_kv_width, gpu_emb);
        w.v = q8(gpu_kv_width, gpu_emb);
        w.rel = q8(heads * gpu_rel, gpu_emb);
        w.gate = q8(gpu_q_width, gpu_emb);
        w.output = q8(gpu_emb, gpu_q_width);
        w.sink = bf16(static_cast<std::size_t>(heads) * gpu_emb, 0.05F);
        w.k_dynamic = full ? bf16(32U * gpu_emb, 0.05F) : nullptr;
        w.v_dynamic = full ? bf16(32U * gpu_emb, 0.05F) : nullptr;
        w.k_conv = floats(4U * gpu_kv_width, -0.6F, 0.6F);
        w.v_conv = floats(4U * gpu_kv_width, -0.6F, 0.6F);
        w.post_conv = floats(4U * gpu_emb, -0.6F, 0.6F);
        w.q_clip = floats(static_cast<std::size_t>(gpu_q_width), 0.5F, 2.0F);
        w.rel_clip = floats(static_cast<std::size_t>(heads) * gpu_rel, 0.5F, 2.0F);
        w.rel_bias = floats(static_cast<std::size_t>(kAttentionExtent) * gpu_rel, -0.5F, 0.5F);
        return w;
    }
};

template <typename T>
std::vector<T> download_raw(const T* device, std::size_t count, cudaStream_t stream) {
    std::vector<T> result(count);
    if (count != 0) {
        gpu(cudaMemcpyAsync(result.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
        gpu(cudaStreamSynchronize(stream));
    }
    return result;
}

// One instance's run over a chunk schedule. The trace of the final chunk and
// the whole ring are kept.
struct Outcome {
    int position{};
    int tokens{};
    int slots{};
    bool full{};
    bool compressed{};
    std::vector<float> q;      // [tokens, 24, 128]
    std::vector<float> bias;   // [tokens, 24, 1025]
    std::vector<float> mix;    // [tokens, 24, 128]
    std::vector<float> out;    // [tokens, 2304]
    std::vector<float> k;      // [tokens, 8, 128], before FP16 rounding
    std::vector<float> v;
    std::vector<std::uint8_t> keys4;  // the whole ring, four-bit rows
    std::vector<std::uint8_t> values4;
    std::vector<float> keys;          // the whole ring, FP16 rows as F32
    std::vector<float> values;
};

Outcome run_schedule(bool kv4, const AttentionWeights& w, int context, int max_chunk, bool full,
                     const std::vector<int>& chunks, std::uint64_t seed, cudaStream_t stream) {
    Inkling2Attention attn;
    std::string error;
    if (!attn.initialize(context, max_chunk, stream, error, kv4)) throw std::runtime_error(error);
    DeviceBytes input(3U * gpu_emb * static_cast<std::size_t>(max_chunk) * sizeof(float));
    DeviceBytes output(static_cast<std::size_t>(gpu_emb) * max_chunk * sizeof(float));
    const int visit = full ? 5 : 4;
    std::uint64_t state = seed;
    int position = 0;
    Outcome result;
    for (const int n : chunks) {
        std::vector<float> x(3U * gpu_emb * static_cast<std::size_t>(n));
        for (auto& value : x) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            value = -2.0F + 4.0F * static_cast<float>((state >> 33) % 1000003) / 1000003.0F;
        }
        gpu(cudaMemcpyAsync(input.floats(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        const float* xq = input.floats();
        const float* xk = input.floats() + static_cast<std::size_t>(gpu_emb) * n;
        const float* xv = input.floats() + 2U * static_cast<std::size_t>(gpu_emb) * n;
        AttentionTrace trace;
        if (!attn.forward(visit, position, n, w, {xq, xk, xv}, output.floats(), error, &trace)) {
            throw std::runtime_error(error);
        }
        result.position = position;
        result.tokens = n;
        result.full = full;
        result.slots = trace.cache_slots;
        result.compressed = trace.keys4 != nullptr;
        REQUIRE(result.compressed == (kv4 && full));
        result.q = download_raw(trace.q, static_cast<std::size_t>(n) * gpu_q_width, stream);
        result.bias = download_raw(trace.bias, static_cast<std::size_t>(n) * heads * gpu_table, stream);
        result.mix = download_raw(trace.value_mix, static_cast<std::size_t>(n) * gpu_q_width, stream);
        result.out = download_raw(output.floats(), static_cast<std::size_t>(n) * gpu_emb, stream);
        result.k = download_raw(trace.k, static_cast<std::size_t>(n) * gpu_kv_width, stream);
        result.v = download_raw(trace.v, static_cast<std::size_t>(n) * gpu_kv_width, stream);
        if (trace.keys4 != nullptr) {
            const auto bytes = static_cast<std::size_t>(trace.cache_slots) * kv_heads * kKv4VectorBytes;
            result.keys4 = download_raw(trace.keys4, bytes, stream);
            result.values4 = download_raw(trace.values4, bytes, stream);
            result.keys.clear();
            result.values.clear();
        } else {
            const auto elements = static_cast<std::size_t>(trace.cache_slots) * gpu_kv_width;
            const auto half_keys = download_raw(trace.keys, elements, stream);
            const auto half_values = download_raw(trace.values, elements, stream);
            result.keys.resize(elements);
            result.values.resize(elements);
            for (std::size_t i = 0; i < elements; ++i) {
                result.keys[i] = strata::ggml_fp16_to_f32(half_keys[i]);
                result.values[i] = strata::ggml_fp16_to_f32(half_values[i]);
            }
        }
        position += n;
    }
    return result;
}

// The dequantized rotated ring in the oracle's [slots][kv_head][128] layout.
// `binary16` rounds each value the way the tensor-core prefill tile does when
// it stages a compressed row; the decode and FP32 split kernels keep F32.
std::vector<float> rotated_ring(const std::vector<std::uint8_t>& packed, int slots, bool binary16 = false) {
    std::vector<float> out(static_cast<std::size_t>(slots) * gpu_kv_width);
    for (int slot = 0; slot < slots; ++slot) {
        for (int h = 0; h < kv_heads; ++h) {
            const auto at = static_cast<std::size_t>(slot * kv_heads + h) * kKv4VectorBytes;
            float* row = out.data() + static_cast<std::size_t>(slot * kv_heads + h) * dim;
            kv4_dequantize(packed.data() + at, row);
            if (binary16) {
                for (int d = 0; d < dim; ++d) row[d] = round_to_f16(row[d]);
            }
        }
    }
    return out;
}

std::vector<float> oracle_mix(const Outcome& outcome, int token, bool binary16 = false) {
    const int position = outcome.position + token;
    const int first = outcome.full ? 0 : (position > kAttentionExtent - 1 ? position - kAttentionExtent + 1 : 0);
    std::vector<float> mix(static_cast<std::size_t>(heads) * dim);
    const std::vector<float> keys =
        outcome.compressed ? rotated_ring(outcome.keys4, outcome.slots, binary16) : outcome.keys;
    const std::vector<float> values =
        outcome.compressed ? rotated_ring(outcome.values4, outcome.slots, binary16) : outcome.values;
    kv4_attention_mix(outcome.q.data() + static_cast<std::size_t>(token) * gpu_q_width,
                      outcome.bias.data() + static_cast<std::size_t>(token) * heads * gpu_table, keys.data(),
                      values.data(), first, position, outcome.slots, outcome.compressed, mix.data());
    return mix;
}

std::vector<float> slice(const std::vector<float>& x, std::size_t offset, std::size_t count) {
    return std::vector<float>(x.begin() + static_cast<std::ptrdiff_t>(offset),
                              x.begin() + static_cast<std::ptrdiff_t>(offset + count));
}

bool tensor_cores() {
    int device = 0;
    cudaDeviceProp props{};
    if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&props, device) != cudaSuccess) return false;
    return props.major > 7 || (props.major == 7 && props.minor >= 5);
}

double worst_token_error(const Outcome& outcome, double& max_abs, bool binary16 = false) {
    double worst = 0.0;
    max_abs = 0.0;
    for (int t = 0; t < outcome.tokens; ++t) {
        const auto expected = oracle_mix(outcome, t, binary16);
        const auto actual = slice(outcome.mix, static_cast<std::size_t>(t) * gpu_q_width,
                                  static_cast<std::size_t>(heads) * dim);
        const auto diff = measure(actual, expected);
        worst = std::max(worst, diff.nrms);
        max_abs = std::max(max_abs, diff.max_abs);
    }
    return worst;
}

}  // namespace
#endif  // STRATA_HAS_INKLING2_ATTENTION_CUDA

TEST_CASE("Inkling 2 CUDA attention: compressed KV stores the host's four-bit rows") {
#if defined(STRATA_HAS_INKLING2_ATTENTION_CUDA)
    if (!Inkling2Attention::cuda_available()) SKIP("no CUDA device for the Inkling 2 attention kernels");
    const Stream stream;
    RandomWeights weights(0x51ed270bULL);
    const auto block = weights.block(true);
    const Outcome outcome = run_schedule(true, block, 64, 32, true, {8, 8, 4, 1, 32}, 0xabcdef123ULL, stream.handle);
    REQUIRE(outcome.compressed);
    REQUIRE(outcome.slots == 64);
    for (int t = 0; t < outcome.tokens; ++t) {
        for (int h = 0; h < kv_heads; ++h) {
            const auto slot = static_cast<std::size_t>((outcome.position + t) % outcome.slots);
            const auto row = static_cast<std::size_t>(slot * kv_heads + h) * kKv4VectorBytes;
            for (int is_v = 0; is_v < 2; ++is_v) {
                std::vector<float> source(dim);
                for (int d = 0; d < dim; ++d) {
                    const auto at = static_cast<std::size_t>(t * gpu_kv_width + h * dim + d);
                    source[d] = round_to_f16((is_v ? outcome.v : outcome.k)[at]);
                }
                std::vector<std::uint8_t> packed(kKv4VectorBytes);
                kv4_store(source.data(), packed.data());
                const auto& ring = is_v ? outcome.values4 : outcome.keys4;
                REQUIRE(std::memcmp(ring.data() + row, packed.data(), kKv4VectorBytes) == 0);
            }
        }
    }
#else
    SKIP("Inkling 2 CUDA device target was not built");
#endif
}

TEST_CASE("Inkling 2 CUDA attention: compressed attention matches the host oracle") {
#if defined(STRATA_HAS_INKLING2_ATTENTION_CUDA)
    if (!Inkling2Attention::cuda_available()) SKIP("no CUDA device for the Inkling 2 attention kernels");
    const Stream stream;
    RandomWeights weights(0x9e3779b9ULL);
    const auto full = weights.block(true);
    const auto sliding = weights.block(false);
    // Decode (1), the FP32 split kernel (4), and the tensor-core prefill tile
    // (32) all read the ring.
    const std::vector<int> chunks{8, 8, 4, 1, 32};
    for (const bool use_full : {true, false}) {
        const auto& block = use_full ? full : sliding;
        for (const bool kv4 : {false, true}) {
            const Outcome outcome =
                run_schedule(kv4, block, 64, 32, use_full, chunks, 0x1234567890ULL, stream.handle);
            // A multi-token full visit runs the tensor-core tile on SM75 and
            // newer; that tile holds the dequantized row as binary16, so the
            // oracle rounds the same way. Decode and the FP32 split kernel read
            // the F32 dequantized value directly.
            const bool tile = kv4 && use_full && outcome.tokens >= 8 && tensor_cores();
            double max_abs = 0.0, tile_abs = 0.0;
            const double worst = worst_token_error(outcome, max_abs);
            const double tile_worst = tile ? worst_token_error(outcome, tile_abs, true) : worst;
            std::cout << "  " << (use_full ? "full" : "sliding") << (kv4 ? " kv4" : " fp16")
                      << " value mix vs oracle: nrms " << worst << ", max abs " << max_abs;
            if (tile) std::cout << " (tile-rounded oracle nrms " << tile_worst << ")";
            std::cout << '\n';
            const double bound = tile ? 2.0e-3 : 1.0e-4;
            REQUIRE(worst < bound);
            REQUIRE(tile_worst < 1e-4);
        }
    }
#else
    SKIP("Inkling 2 CUDA device target was not built");
#endif
}

TEST_CASE("Inkling 2 CUDA attention: compressed decode stays close to exact FP16") {
#if defined(STRATA_HAS_INKLING2_ATTENTION_CUDA)
    if (!Inkling2Attention::cuda_available()) SKIP("no CUDA device for the Inkling 2 attention kernels");
    const Stream stream;
    RandomWeights weights(0x6a09e667ULL);
    const auto block = weights.block(true);
    const std::vector<int> chunks{16, 8, 1};
    const Outcome exact = run_schedule(false, block, 64, 32, true, chunks, 0xfeedfaceULL, stream.handle);
    const Outcome kv4 = run_schedule(true, block, 64, 32, true, chunks, 0xfeedfaceULL, stream.handle);
    const auto mix = measure(kv4.mix, exact.mix);
    const auto out = measure(kv4.out, exact.out);
    std::cout << "  kv4 vs FP16: value mix nrms " << mix.nrms << " (max abs " << mix.max_abs
              << "), attention output nrms " << out.nrms << '\n';
    // The four-bit value noise dominates: ~12% on the host's synthetic keys and
    // ~20% with these random Q8_0 projections (measured below). The output
    // bound also carries the random output projection.
    REQUIRE(mix.nrms < 0.3);
    REQUIRE(out.nrms < 0.5);
#else
    SKIP("Inkling 2 CUDA device target was not built");
#endif
}

TEST_CASE("Inkling 2 CUDA attention: a compressed state snapshot restores an exact prefix") {
#if defined(STRATA_HAS_INKLING2_ATTENTION_CUDA)
    if (!Inkling2Attention::cuda_available()) SKIP("no CUDA device for the Inkling 2 attention kernels");
    // A prompt-boundary snapshot has to carry the four-bit rows of a
    // compressed visit, and it must cost 72 bytes per head vector, not 256.
    constexpr int context = 160;
    constexpr int batch = 32;
    constexpr int prefix = 128;
    const Stream stream;
    RandomWeights weights(0x5a17f00dULL);
    const AttentionWeights sliding = weights.block(false);  // visit 0
    const AttentionWeights full = weights.block(true);      // visit 5
    std::string error;
    DeviceBytes input(static_cast<std::size_t>(batch * gpu_emb) * sizeof(float));
    DeviceBytes output(static_cast<std::size_t>(batch * gpu_emb) * sizeof(float));

    const auto step = [&](Inkling2Attention& attn, int pos, int n) {
        std::vector<float> x(static_cast<std::size_t>(gpu_emb) * n);
        for (int j = 0; j < n; ++j) {
            for (int c = 0; c < gpu_emb; ++c) {
                const float t = static_cast<float>(pos + j);
                const float d = static_cast<float>(c);
                x[static_cast<std::size_t>(j * gpu_emb + c)] =
                    std::sin(0.017F * t + 0.071F * d) + 0.3F * std::cos(0.043F * t + 0.009F * d);
            }
        }
        gpu(cudaMemcpyAsync(input.floats(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice,
                            stream.handle));
        for (const auto* w : {&sliding, &full}) {
            if (!attn.forward(w == &full ? 5 : 0, pos, n, *w, {input.floats(), input.floats(), input.floats()},
                              output.floats(), error)) {
                throw std::runtime_error(error);
            }
        }
    };

    Inkling2Attention compressed;
    if (!compressed.initialize(context, batch, stream.handle, error, true)) throw std::runtime_error(error);
    for (int pos = 0; pos < prefix; pos += batch) step(compressed, pos, batch);
    const auto bytes_at_prefix = compressed.state_bytes(0, prefix);
    const auto bytes_after = compressed.state_bytes(0, prefix + batch);
    REQUIRE(bytes_at_prefix != 0U);
    // Only the eight compressed full visits grow with a longer prefix; each
    // costs kKvHeads * kKv4VectorBytes per token instead of kKvWidth halves.
    REQUIRE(bytes_after - bytes_at_prefix ==
            2U * static_cast<std::size_t>(8) * batch * kv_heads * kKv4VectorBytes);
    Inkling2Attention exact;
    if (!exact.initialize(context, batch, stream.handle, error, false)) throw std::runtime_error(error);
    for (int pos = 0; pos < prefix; pos += batch) step(exact, pos, batch);
    REQUIRE(exact.state_bytes(0, prefix + batch) - exact.state_bytes(0, prefix) ==
            2U * static_cast<std::size_t>(8) * batch * kv_heads * dim * sizeof(std::uint16_t));

    std::vector<std::byte> snapshot(bytes_at_prefix);
    if (!compressed.save_state(snapshot, 0, prefix, error)) throw std::runtime_error(error);
    // The right buffer for another position, and a wrong-sized buffer, are
    // refused rather than partly used.
    REQUIRE(!compressed.save_state(snapshot, 0, prefix + 1, error));
    std::vector<std::byte> wrong(bytes_at_prefix + 4U);
    REQUIRE(!compressed.restore_state(wrong, 0, prefix, error));

    step(compressed, prefix, 1);
    std::vector<float> uninterrupted = download_raw(output.floats(), gpu_emb, stream.handle);
    if (!compressed.restore_state(snapshot, 0, prefix, error)) throw std::runtime_error(error);
    step(compressed, prefix, 1);
    const auto restored = download_raw(output.floats(), gpu_emb, stream.handle);
    REQUIRE(restored == uninterrupted);

    // The state a restored run reaches must be the state the prefix leads to,
    // which can only hold if the four-bit rows were restored, not recomputed.
    const auto bytes_at_next = compressed.state_bytes(0, prefix + 1);
    std::vector<std::byte> again(bytes_at_next);
    if (!compressed.save_state(again, 0, prefix + 1, error)) throw std::runtime_error(error);
    if (!compressed.restore_state(snapshot, 0, prefix, error)) throw std::runtime_error(error);
    step(compressed, prefix, 1);
    std::vector<std::byte> replayed(bytes_at_next);
    if (!compressed.save_state(replayed, 0, prefix + 1, error)) throw std::runtime_error(error);
    REQUIRE(replayed == again);
#else
    SKIP("Inkling 2 CUDA device target was not built");
#endif
}
