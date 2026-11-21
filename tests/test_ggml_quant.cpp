#include "test.hpp"

#include "strata/kernels/ggml_half.hpp"
#include "strata/kernels/ggml_q5_k.hpp"
#include "strata/kernels/ggml_q8_0.hpp"
#include "strata/kernels/ggml_quant_device.hpp"
#include "strata/platform/worker_pool.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if STRATA_HAS_GGML_CUDA
#include <cuda_runtime_api.h>
#endif

namespace {

using namespace strata;

// Independent finite binary16 conversion, and the loops of
// dequantize_row_q8_0 / dequantize_row_q5_K from llama.cpp (29b52d398,
// ggml/src/ggml-quants.c). Deliberately do not use the implementation's
// group decoder or half helper, and compile without FP contraction.
float oracle_half(std::uint16_t bits) {
    const int e = (bits >> 10) & 31;
    const int m = bits & 1023;
    REQUIRE(e < 31);
    const float f = std::ldexp(static_cast<float>(e == 0 ? m : m + 1024), e == 0 ? -24 : e - 25);
    return (bits & 0x8000) != 0 ? -f : f;
}

void oracle(const GgmlBlockQ8_0& b, float* y) {
    const float d = oracle_half(b.d);
    for (int j = 0; j < 32; ++j) *y++ = b.qs[j] * d;
}

void oracle_scale_min(int j, const std::uint8_t* q, std::uint8_t& sc, std::uint8_t& mn) {
    if (j < 4) {
        sc = q[j] & 63;
        mn = q[j + 4] & 63;
    } else {
        sc = static_cast<std::uint8_t>((q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4));
        mn = static_cast<std::uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void oracle(const GgmlBlockQ5_K& b, float* y) {
    const auto* ql = b.qs;
    const auto* qh = b.qh;
    const float d = oracle_half(b.d);
    const float min = oracle_half(b.dmin);
    std::uint8_t sc, mn;
    unsigned u1 = 1, u2 = 2;
    for (int is = 0; is < 8; is += 2) {
        oracle_scale_min(is + 0, b.scales, sc, mn);
        const float d1 = d * sc, m1 = min * mn;
        oracle_scale_min(is + 1, b.scales, sc, mn);
        const float d2 = d * sc, m2 = min * mn;
        for (int l = 0; l < 32; ++l) {
            *y++ = d1 * static_cast<float>((ql[l] & 0xf) + (qh[l] & u1 ? 16 : 0)) - m1;
        }
        for (int l = 0; l < 32; ++l) {
            *y++ = d2 * static_cast<float>((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
        }
        ql += 32;
        u1 <<= 2;
        u2 <<= 2;
    }
}

struct Q8 {
    using Block = GgmlBlockQ8_0;
    static constexpr int width = 32;
    static constexpr auto dequant = ggml_q8_0_dequantize_rows;
    static constexpr auto matvec = ggml_q8_0_matvec;
    static constexpr auto dequant_device = ggml_q8_0_dequantize_rows_f32_device;
    static constexpr auto dequant_half_device = ggml_q8_0_dequantize_rows_f16_device;
    static constexpr auto matvec_device = ggml_q8_0_matvec_device;
};

struct Q5 {
    using Block = GgmlBlockQ5_K;
    static constexpr int width = 256;
    static constexpr auto dequant = ggml_q5_k_dequantize_rows;
    static constexpr auto matvec = ggml_q5_k_matvec;
    static constexpr auto dequant_device = ggml_q5_k_dequantize_rows_f32_device;
    static constexpr auto dequant_half_device = ggml_q5_k_dequantize_rows_f16_device;
    static constexpr auto matvec_device = ggml_q5_k_matvec_device;
};

// Include signed zero, subnormals at both ends, transitions, distinct finite
// large scales, and negative d/dmin. Nonfinite payloads are not test weights.
constexpr std::array<std::uint16_t, 16> edge = {
    0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400,
    0x3c00, 0xbc00, 0x3555, 0xb555, 0x7bff, 0xfbff, 0x7321, 0xf323,
};

std::uint16_t random_half(std::mt19937& rng, std::size_t i, bool edges) {
    if (edges && i < edge.size()) return edge[i];
    const auto bits = static_cast<std::uint16_t>(rng());
    if (edges) return static_cast<std::uint16_t>((bits & 0x7c00U) == 0x7c00U ? bits ^ 0x0400U : bits);
    return static_cast<std::uint16_t>((bits & 0x87ffU) | 0x2400U);
}

// Across 4096 super-blocks every slot sees all (scale, min) pairs, including
// all high-bit combinations in the four non-contiguous pairs.
void packed_scales(std::uint8_t* p, std::size_t i) {
    std::uint8_t sc[8], mn[8];
    for (unsigned g = 0; g < 8; ++g) {
        sc[g] = static_cast<std::uint8_t>((i + 13 * g) & 63);
        mn[g] = static_cast<std::uint8_t>(((i >> 6) + 23 * g) & 63);
    }
    for (int j = 0; j < 4; ++j) {
        p[j] = static_cast<std::uint8_t>(sc[j] | ((sc[j + 4] & 0x30) << 2));
        p[j + 4] = static_cast<std::uint8_t>(mn[j] | ((mn[j + 4] & 0x30) << 2));
        p[j + 8] = static_cast<std::uint8_t>((sc[j + 4] & 15) | ((mn[j + 4] & 15) << 4));
    }
}

template <typename Q>
std::vector<typename Q::Block> random_blocks(int rows, int k, bool edges) {
    std::mt19937 rng(2026);
    std::vector<typename Q::Block> weights(static_cast<std::size_t>(rows) * (k / Q::width));
    for (std::size_t i = 0; i < weights.size(); ++i) {
        auto& b = weights[i];
        b.d = random_half(rng, i, edges);
        if constexpr (Q::width == 32) {
            for (auto& q : b.qs) q = static_cast<std::int8_t>(rng());
            b.qs[0] = -128;
            b.qs[1] = 127;
            b.qs[2] = 0;
        } else {
            b.dmin = random_half(rng, i < edge.size() ? (i + 11) % edge.size() : i, edges);
            if (!edges && i < 4096) packed_scales(b.scales, i);
            else for (auto& q : b.scales) q = static_cast<std::uint8_t>(rng());
            for (auto& q : b.qh) q = static_cast<std::uint8_t>(rng());
            for (auto& q : b.qs) q = static_cast<std::uint8_t>(rng());
        }
    }
    return weights;
}

template <typename Q>
std::vector<float> reference(const std::vector<typename Q::Block>& weights) {
    std::vector<float> y(weights.size() * Q::width);
    for (std::size_t i = 0; i < weights.size(); ++i) oracle(weights[i], y.data() + i * Q::width);
    return y;
}

void require_bit_exact(const std::vector<float>& actual, const std::vector<float>& expected) {
    REQUIRE(actual.size() == expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(actual[i]) != std::bit_cast<std::uint32_t>(expected[i])) {
            throw std::runtime_error("dequant mismatch at element " + std::to_string(i));
        }
    }
}

template <typename Q>
void cpu_dequant(const std::vector<typename Q::Block>& weights, int rows, int k) {
    // Also cover unaligned storage and the effective type of raw file bytes.
    const auto bytes = weights.size() * sizeof(typename Q::Block);
    std::vector<std::byte> unaligned(bytes + 1);
    std::memcpy(unaligned.data() + 1, weights.data(), bytes);
    std::vector<float> y(static_cast<std::size_t>(rows) * k);
    REQUIRE(Q::dequant(unaligned.data() + 1, rows, k, y.data()).ok());
    require_bit_exact(y, reference<Q>(weights));
}

std::vector<float> activations(int m, int k) {
    std::mt19937 rng(93201);
    std::vector<float> x(static_cast<std::size_t>(m) * k);
    for (float& v : x) v = static_cast<float>(static_cast<int>(rng() % 2049U) - 1024) / 1024.0F;
    return x;
}

void require_matvec(const std::vector<float>& actual, const std::vector<float>& weights,
                     int rows, int k, const std::vector<float>& x, int m) {
    for (int a = 0; a < m; ++a) {
        for (int r = 0; r < rows; ++r) {
            float ref = 0.0F, sum_abs = 0.0F;
            for (int j = 0; j < k; ++j) {
                const float w = weights[r * k + j], v = x[a * k + j];
                ref = std::fma(w, v, ref);
                sum_abs += std::abs(w * v);
            }
            // FP32 order differs across scalar, CPU lane, and CUDA warp sums.
            // A sum(|W_j*x_j|) denominator remains meaningful under cancellation.
            REQUIRE(std::abs(actual[a * rows + r] - ref) <= 1e-6F + 1e-5F * sum_abs);
        }
    }
}

template <typename Q>
void cpu_matvec(int k) {
    constexpr int rows = 17, m = 11;  // includes the host activation tile tail
    const auto w = random_blocks<Q>(rows, k, false);
    const auto x = activations(m, k);
    std::vector<float> serial(m * rows), parallel(m * rows);
    HostWorkerPool pool(3);
    REQUIRE(Q::matvec(w.data(), rows, k, x.data(), m, serial.data(), nullptr).ok());
    REQUIRE(Q::matvec(w.data(), rows, k, x.data(), m, parallel.data(), &pool).ok());
    require_bit_exact(parallel, serial);
    require_matvec(serial, reference<Q>(w), rows, k, x, m);
    REQUIRE(!Q::matvec(w.data(), rows, k - 1, x.data(), m, serial.data(), nullptr).ok());
    REQUIRE(!Q::matvec(w.data(), rows, k, nullptr, m, serial.data(), nullptr).ok());
    REQUIRE(!Q::matvec(w.data(), rows, k, x.data(), 0, serial.data(), nullptr).ok());
    REQUIRE(!Q::dequant(w.data(), rows, k, nullptr).ok());
}

constexpr const char* checkpoint_name = "Inkling-2-Mini-UD-Q4_K_M.gguf";
constexpr std::uint64_t checkpoint_size = 16'610'543'328ULL;
constexpr int sample_rows = 7;
constexpr int packing_rows = 1031, packing_k = 4 * Q5::width;

// Fixture table for the pinned file; this does not depend on the product
// GGUF loader understanding every other tensor in the checkpoint.
// Absolute offsets are from the GGUF-v3 tensor descriptors. Verify size and
// a per-tensor marker before interpreting these bytes as the named tensor.
struct Sample {
    const char* tensor;
    std::uint64_t offset;
    int k;
    std::array<std::uint8_t, 8> prefix;
};
constexpr Sample gate_up{"blk.20.ffn_gate_up_exps.weight", 13'568'593'632ULL, 2304,
                         {0x82, 0x03, 0x0f, 0x14, 0xff, 0xf1, 0xaf, 0x7e}};
constexpr Sample down{"blk.20.ffn_down_exps.weight", 13'206'441'696ULL, 1152,
                      {0x8b, 0x11, 0xcc, 0xbb, 0x7f, 0x4b, 0xf8, 0x0e}};
constexpr Sample embedding{"token_embd.weight", 504'546'016ULL, 2304,
                           {0xb1, 0x24, 0x13, 0x1e, 0xf0, 0xd8, 0x10, 0xc6}};

std::filesystem::path checkpoint_path() {
    const char* override = std::getenv("STRATA_INKLING2_GGUF");
    const char* home = std::getenv("HOME");
    const std::filesystem::path path = override != nullptr ? std::filesystem::path(override)
        : (home != nullptr ? std::filesystem::path(home) : std::filesystem::path(".")) /
              "models" / "inkling2" / checkpoint_name;
    if (!std::filesystem::exists(path)) SKIP("Inkling 2 Mini check requires GGUF at " + path.string());
    REQUIRE(std::filesystem::file_size(path) == checkpoint_size);
    return path;
}

template <typename Q>
std::vector<typename Q::Block> read_sample(const std::filesystem::path& path, const Sample& sample) {
    std::ifstream in(path, std::ios::binary);
    std::vector<typename Q::Block> w(static_cast<std::size_t>(sample_rows) * (sample.k / Q::width));
    in.seekg(static_cast<std::streamoff>(sample.offset));
    in.read(reinterpret_cast<char*>(w.data()), static_cast<std::streamsize>(w.size() * sizeof(w[0])));
    if (!in || std::memcmp(w.data(), sample.prefix.data(), sample.prefix.size()) != 0) {
        throw std::runtime_error(std::string("checkpoint fixture does not match ") + sample.tensor);
    }
    return w;
}

}  // namespace

TEST_CASE("GGML CPU dequant matches ggml bit for bit on random and edge blocks") {
    cpu_dequant<Q8>(random_blocks<Q8>(37, 96, true), 37, 96);
    cpu_dequant<Q5>(random_blocks<Q5>(37, 768, true), 37, 768);
    cpu_dequant<Q5>(random_blocks<Q5>(packing_rows, packing_k, false), packing_rows, packing_k);
}

TEST_CASE("GGML CPU matvec matches FP32 reference and is bit-stable across thread counts") {
    cpu_matvec<Q8>(1152);
    cpu_matvec<Q5>(2304);
}

TEST_CASE("GGML CPU dequant matches ggml on Inkling 2 Mini checkpoint tensor bytes") {
    const auto path = checkpoint_path();
    cpu_dequant<Q5>(read_sample<Q5>(path, gate_up), sample_rows, gate_up.k);
    cpu_dequant<Q8>(read_sample<Q8>(path, down), sample_rows, down.k);
    cpu_dequant<Q8>(read_sample<Q8>(path, embedding), sample_rows, embedding.k);
}

#if STRATA_HAS_GGML_CUDA
namespace {

void cuda_ok(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void kernel_ok(bool ok, const std::string& error) {
    if (!ok) throw std::runtime_error(error);
}

void sm75_or_skip() {
    const int count = ggml_quant_device_count();
    if (count == 0) SKIP("no visible CUDA device");
    std::string error;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        cuda_ok(cudaGetDeviceProperties(&prop, i));
        if (prop.major > 7 || (prop.major == 7 && prop.minor >= 5)) {
            int major = 0, minor = 0;
            kernel_ok(ggml_quant_device_initialize(i, major, minor, error), error);
            REQUIRE(major == prop.major && minor == prop.minor);
            return;
        }
    }
    SKIP("GGML CUDA tests require SM75 or newer");
}

struct Stream {
    cudaStream_t value = nullptr;
    Stream() { cuda_ok(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

template <typename T>
struct DeviceBuffer {
    T* data = nullptr;
    explicit DeviceBuffer(std::size_t n) { cuda_ok(cudaMalloc(reinterpret_cast<void**>(&data), n * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void upload(const std::vector<T>& a, cudaStream_t stream) {
        cuda_ok(cudaMemcpyAsync(data, a.data(), a.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
    void download(std::vector<T>& a, cudaStream_t stream) {
        cuda_ok(cudaMemcpyAsync(a.data(), data, a.size() * sizeof(T), cudaMemcpyDeviceToHost, stream));
        cuda_ok(cudaStreamSynchronize(stream));
    }
};

template <typename Q>
void cuda_dequant(const std::vector<typename Q::Block>& w, int rows, int k) {
    const auto expected = reference<Q>(w);
    Stream stream;
    DeviceBuffer<typename Q::Block> wd(w.size());
    DeviceBuffer<float> yd(expected.size());
    DeviceBuffer<std::uint16_t> hd(expected.size());
    wd.upload(w, stream.value);
    std::vector<float> y(expected.size());
    std::vector<std::uint16_t> h(expected.size());
    std::string error;
    kernel_ok(Q::dequant_device(wd.data, rows, k, yd.data, stream.value, error), error);
    kernel_ok(Q::dequant_half_device(wd.data, rows, k, hd.data, stream.value, error), error);
    yd.download(y, stream.value);
    hd.download(h, stream.value);
    require_bit_exact(y, expected);
    for (std::size_t i = 0; i < h.size(); ++i) REQUIRE(h[i] == ggml_f32_to_fp16(expected[i]));
}

template <typename Q>
void cuda_matvec(int k) {
    constexpr int rows = 17, max_m = 8;
    const auto w = random_blocks<Q>(rows, k, false);
    const auto x = activations(max_m, k);
    const auto dense = reference<Q>(w);
    Stream stream;
    DeviceBuffer<typename Q::Block> wd(w.size());
    DeviceBuffer<float> xd(x.size()), yd(max_m * rows);
    wd.upload(w, stream.value);
    xd.upload(x, stream.value);
    std::string error;
    std::vector<float> first;
    for (int m = 1; m <= max_m; ++m) {
        std::vector<float> y(static_cast<std::size_t>(m) * rows);
        kernel_ok(Q::matvec_device(wd.data, rows, k, xd.data, m, yd.data, stream.value, error), error);
        yd.download(y, stream.value);
        require_matvec(y, dense, rows, k, x, m);
        if (m == 1) first = y;
        else require_bit_exact(std::vector<float>(y.begin(), y.begin() + rows), first);
    }
    REQUIRE(!Q::matvec_device(wd.data, rows, k, xd.data, 9, yd.data, stream.value, error));
    REQUIRE(!Q::matvec_device(wd.data, rows, k, xd.data + 1, 1, yd.data, stream.value, error));
}

}  // namespace
#endif

TEST_CASE("GGML CUDA dequant matches ggml bit for bit on random and edge blocks") {
#if STRATA_HAS_GGML_CUDA
    sm75_or_skip();
    cuda_dequant<Q8>(random_blocks<Q8>(37, 96, true), 37, 96);
    cuda_dequant<Q5>(random_blocks<Q5>(37, 768, true), 37, 768);
    cuda_dequant<Q5>(random_blocks<Q5>(packing_rows, packing_k, false), packing_rows, packing_k);
#else
    SKIP("CUDA support not built");
#endif
}

TEST_CASE("GGML CUDA matvec matches FP32 reference for every decode batch size") {
#if STRATA_HAS_GGML_CUDA
    sm75_or_skip();
    cuda_matvec<Q5>(2304);
    cuda_matvec<Q8>(1152);
    cuda_matvec<Q8>(160);  // masked final visit, unlike the production widths
#else
    SKIP("CUDA support not built");
#endif
}

TEST_CASE("GGML CUDA dequant matches ggml on Inkling 2 Mini checkpoint tensor bytes") {
#if STRATA_HAS_GGML_CUDA
    const auto path = checkpoint_path();
    sm75_or_skip();
    cuda_dequant<Q5>(read_sample<Q5>(path, gate_up), sample_rows, gate_up.k);
    cuda_dequant<Q8>(read_sample<Q8>(path, down), sample_rows, down.k);
    cuda_dequant<Q8>(read_sample<Q8>(path, embedding), sample_rows, embedding.k);
#else
    SKIP("CUDA support not built");
#endif
}
