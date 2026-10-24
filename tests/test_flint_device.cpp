// Device-side regression coverage for the Flint kernels: every case compares
// against a host transcription of the reference math (wheel model.py), so the
// attention sink, the inclusive sliding window with ring wraparound, BF16
// weight decoding, sigmoid routing and full-head NeoX RoPE are checked against
// something independent of the kernel code.

#include "test.hpp"

#include "strata/models/flint/flint_device.hpp"
#include "strata/models/flint/flint_routing.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace dev = strata::flint::dev;

bool cuda_device_present() {
    if (!dev::available() || dev::device_count() <= 0) return false;
    std::string error;
    // Another suite can leave a CUDA error latched on this thread (the probe
    // below would then trip on it); drain it so this test decides on its own.
    (void)dev::check(error);
    return dev::initialize(0, error);
}

float bf16_value(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16U;
    float f = 0.0F;
    std::memcpy(&f, &u, 4);
    return f;
}

std::uint16_t to_bf16(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>(u >> 16U);
}

std::vector<float> random_vector(std::size_t n, std::mt19937& rng, float scale = 1.0F) {
    std::normal_distribution<float> dist(0.0F, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

template <class T>
struct DeviceBuffer {
    T* pointer{};

    explicit DeviceBuffer(std::size_t count) {
        pointer = static_cast<T*>(dev::device_alloc(count * sizeof(T)));
        REQUIRE(pointer != nullptr);
    }
    ~DeviceBuffer() {
        if (pointer != nullptr) dev::device_free(pointer);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void upload(const std::vector<T>& host, dev::Stream stream) {
        REQUIRE(dev::copy_h2d(pointer, host.data(), host.size() * sizeof(T), stream));
    }
    void download(std::vector<T>& host, dev::Stream stream) const {
        REQUIRE(dev::copy_d2h(host.data(), pointer, host.size() * sizeof(T), stream));
        REQUIRE(dev::stream_synchronize(stream));
    }
};

struct DeviceStream {
    dev::Stream stream{dev::stream_create()};
    DeviceStream() { REQUIRE(stream != nullptr); }
    ~DeviceStream() { dev::stream_destroy(stream); }
    DeviceStream(const DeviceStream&) = delete;
    DeviceStream& operator=(const DeviceStream&) = delete;
};

// The split-KV decode workspace: shared by every layer of a stream and zeroed
// once, because the fold's completion counters live at its end and each launch
// leaves them zeroed.
struct AttentionScratch {
    std::size_t count;
    DeviceBuffer<float> buffer;

    AttentionScratch(int q_heads, int kv_heads, dev::Stream stream)
        : count(dev::attention_scratch_floats(q_heads, kv_heads)), buffer(count) {
        REQUIRE(count > 0);
        REQUIRE(dev::memset_async(buffer.pointer, 0, count * sizeof(float), stream));
    }
    [[nodiscard]] float* pointer() const { return buffer.pointer; }
};

// Sets an environment variable for one test and restores the process state on
// exit (the suites run in one process, in order).
struct ScopedEnv {
    std::string name;
    bool had_value{false};
    std::string previous;

    ScopedEnv(const char* key, const char* value) : name(key) {
        if (const char* old = std::getenv(key)) {
            had_value = true;
            previous = old;
        }
        setenv(key, value, 1);
    }
    ~ScopedEnv() {
        if (had_value) {
            setenv(name.c_str(), previous.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
};

std::vector<float> cpu_linear(const std::vector<std::uint16_t>& w, const std::vector<float>& x,
                              int rows, int columns) {
    std::vector<float> y(static_cast<std::size_t>(rows), 0.0F);
    for (int n = 0; n < rows; ++n) {
        double acc = 0.0;
        for (int k = 0; k < columns; ++k) {
            acc += static_cast<double>(bf16_value(w[static_cast<std::size_t>(n) * columns + k])) * x[k];
        }
        y[n] = static_cast<float>(acc);
    }
    return y;
}

// ---------------------------------------------------------- NVFP4 oracle ----
// Host transcription of llama.cpp's GGML block_nvfp4 dequantisation:
// 36 bytes per 64 values, uint8 d[4] (one UE4M3 scale per 16 values) then
// uint8 qs[32]; the low nibble of qs[s*8 + j] is value s*16 + j, the high
// nibble value s*16 + j + 8.
constexpr int kNvfp4BlockBytes = 36;

// ggml_ue4m3_to_fp32: 0x00 and 0x7F are zero, a zero exponent is subnormal
// with an implicit 2^-9, and the stored scale is doubled.
float ue4m3_value(std::uint8_t d) {
    if (d == 0x00U || d == 0x7FU) return 0.0F;
    const int e = (d >> 3) & 0xF;
    const int m = d & 0x7;
    const double raw = e == 0 ? static_cast<double>(m) * std::ldexp(1.0, -9)
                              : (1.0 + static_cast<double>(m) / 8.0) * std::ldexp(1.0, e - 7);
    return static_cast<float>(raw * 0.5);
}

// llama.cpp's kvalues_fp4 table == 2 * E2M1 (code 8 is negative zero). The
// contract's verified effective weight is kvalues_fp4[nibble] *
// ggml_ue4m3_to_fp32(d), and ue4m3_value() already carries the factor 0.5 of
// that function, so the pair multiplies out to E2M1 * raw -- the dequantised
// weight (the 2 * 0.5 cancels).
constexpr float kKvaluesFp4[16] = {0.0F,  1.0F,  2.0F,  3.0F,  4.0F,  6.0F,  8.0F,  12.0F,
                                   0.0F, -1.0F, -2.0F, -3.0F, -4.0F, -6.0F, -8.0F, -12.0F};

struct Nvfp4Dot {
    std::vector<float> value;       // dequantised dot per row, global_scale applied
    std::vector<double> magnitude;  // sum of |term| per row: the FP32 error scale
};

Nvfp4Dot cpu_linear_nvfp4(const std::vector<std::uint8_t>& blocks, const std::vector<float>& x,
                          int rows, int columns, float global_scale) {
    const int per_row = columns / 64;
    Nvfp4Dot result;
    result.value.assign(static_cast<std::size_t>(rows), 0.0F);
    result.magnitude.assign(static_cast<std::size_t>(rows), 0.0);
    for (int n = 0; n < rows; ++n) {
        double acc = 0.0, magnitude = 0.0;
        for (int b = 0; b < per_row; ++b) {
            const std::uint8_t* block =
                blocks.data() + (static_cast<std::size_t>(n) * per_row + b) * kNvfp4BlockBytes;
            for (int s = 0; s < 4; ++s) {
                const double scale = ue4m3_value(block[s]);
                const int base = b * 64 + s * 16;
                for (int j = 0; j < 8; ++j) {
                    const std::uint8_t byte = block[4 + s * 8 + j];
                    const double lo = static_cast<double>(kKvaluesFp4[byte & 0xFU]) * scale;
                    const double hi = static_cast<double>(kKvaluesFp4[byte >> 4U]) * scale;
                    acc += lo * x[base + j];
                    acc += hi * x[base + j + 8];
                    magnitude += std::fabs(lo * x[base + j]) + std::fabs(hi * x[base + j + 8]);
                }
            }
        }
        result.value[static_cast<std::size_t>(n)] = static_cast<float>(acc) * global_scale;
        result.magnitude[static_cast<std::size_t>(n)] = magnitude * std::fabs(global_scale);
    }
    return result;
}

// NVFP4 blocks whose four sub-block scales are all `d`: the dequantised weights
// are then bounded by 6 * ue4m3_value(d), which lets a test bound the FP16
// activation-rounding error from the host-side row norm instead of dequantising
// the whole matrix.
std::vector<std::uint8_t> nvfp4_blocks_fixed_scale(int rows, int columns, std::mt19937& rng,
                                                   std::uint8_t d) {
    const int per_row = columns / 64;
    std::vector<std::uint8_t> blocks(static_cast<std::size_t>(rows) * per_row * kNvfp4BlockBytes);
    std::uniform_int_distribution<int> byte(0, 255);
    for (int n = 0; n < rows; ++n) {
        for (int b = 0; b < per_row; ++b) {
            std::uint8_t* block =
                blocks.data() + (static_cast<std::size_t>(n) * per_row + b) * kNvfp4BlockBytes;
            for (int s = 0; s < 4; ++s) block[s] = d;
            for (int i = 4; i < kNvfp4BlockBytes; ++i) {
                block[i] = static_cast<std::uint8_t>(byte(rng));
            }
        }
    }
    return blocks;
}

// FP32 accumulation against a double oracle: rounding scales with the sum of
// the term magnitudes, not with the result, so a row that cancels down to a
// small value needs the wider bound.
float nvfp4_tolerance(const Nvfp4Dot& expected, int n) {
    const double magnitude = expected.magnitude[static_cast<std::size_t>(n)];
    return static_cast<float>(1e-5 * std::max(1.0, std::fabs(static_cast<double>(
                                                   expected.value[static_cast<std::size_t>(n)]))) +
                              1e-6 * magnitude);
}

// Random blocks with the scale codes llama.cpp special-cases forced into the
// first two blocks of every row: 0x00/0x7F (zero), UE4M3 subnormals, and
// nibble patterns that are all negative zeros or all zeros.
std::vector<std::uint8_t> random_nvfp4_blocks(int rows, int columns, std::mt19937& rng) {
    const int per_row = columns / 64;
    std::vector<std::uint8_t> blocks(static_cast<std::size_t>(rows) * per_row * kNvfp4BlockBytes);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& b : blocks) b = static_cast<std::uint8_t>(byte(rng));
    const std::uint8_t edge[8] = {0x00, 0x7F, 0x01, 0x03, 0x07, 0x3F, 0x40, 0x7E};
    for (int n = 0; n < rows; ++n) {
        for (int b = 0; b < per_row && b < 2; ++b) {
            std::uint8_t* block =
                blocks.data() + (static_cast<std::size_t>(n) * per_row + b) * kNvfp4BlockBytes;
            for (int s = 0; s < 4; ++s) block[s] = edge[(2 * n + b + s) % 8];
            block[4] = 0x88;  // both nibbles are negative zero
            block[5] = 0x00;
            block[6] = 0xF8;  // 0x8 / 0xF
            block[7] = 0x0F;  // 0xF / 0x0
        }
    }
    return blocks;
}

dev::Linear nvfp4_linear(int rows, int columns, const void* weight, float global_scale) {
    dev::Linear linear;
    linear.rows = rows;
    linear.columns = columns;
    linear.kind = dev::WeightKind::Nvfp4;
    linear.weight = weight;
    linear.global_scale = global_scale;
    return linear;
}

std::vector<float> cpu_rms_norm(const std::vector<float>& x, const std::vector<std::uint16_t>& w,
                                int groups, int dimension, float eps) {
    std::vector<float> y(x.size(), 0.0F);
    for (int g = 0; g < groups; ++g) {
        double sum = 0.0;
        for (int d = 0; d < dimension; ++d) {
            const double v = x[static_cast<std::size_t>(g) * dimension + d];
            sum += v * v;
        }
        const double rstd = 1.0 / std::sqrt(sum / dimension + eps);
        for (int d = 0; d < dimension; ++d) {
            const std::size_t at = static_cast<std::size_t>(g) * dimension + d;
            y[at] = static_cast<float>(x[at] * rstd * bf16_value(w[d]));
        }
    }
    return y;
}

// NeoX split-half over every head, angle in double as the kernel does.
std::vector<float> cpu_rope(const std::vector<float>& q, const std::vector<float>& k, int q_heads,
                            int kv_heads, int head_dim, int position, double theta) {
    std::vector<float> out(q.size() + k.size());
    const int pairs = head_dim / 2;
    for (int h = 0; h < q_heads + kv_heads; ++h) {
        const std::vector<float>& src = h < q_heads ? q : k;
        const int head = h < q_heads ? h : h - q_heads;
        for (int i = 0; i < pairs; ++i) {
            const double inv = std::pow(theta, -2.0 * i / head_dim);
            double s = 0.0, c = 0.0;
            const double angle = position * inv;
            s = std::sin(angle);
            c = std::cos(angle);
            const float a = src[static_cast<std::size_t>(head) * head_dim + i];
            const float b = src[static_cast<std::size_t>(head) * head_dim + i + pairs];
            out[static_cast<std::size_t>(h) * head_dim + i] =
                static_cast<float>(static_cast<double>(a) * c - static_cast<double>(b) * s);
            out[static_cast<std::size_t>(h) * head_dim + i + pairs] =
                static_cast<float>(static_cast<double>(b) * c + static_cast<double>(a) * s);
        }
    }
    return out;
}

// Reference attention for one token: appends bf16 K/V to the ring, softmaxes
// over the visible window plus the learned sink (value contribution zero).
std::vector<float> cpu_attention(const std::vector<float>& q, const std::vector<float>& k,
                                 const std::vector<float>& v,
                                 const std::vector<std::uint16_t>& sinks, int q_heads,
                                 int kv_heads, int head_dim, int position, int capacity,
                                 int window, std::vector<std::uint16_t>& k_cache,
                                 std::vector<std::uint16_t>& v_cache) {
    const int row_now = position % capacity;
    for (int hh = 0; hh < kv_heads; ++hh) {
        for (int d = 0; d < head_dim; ++d) {
            const std::size_t cache_at =
                (static_cast<std::size_t>(hh) * capacity + row_now) * head_dim + d;
            k_cache[cache_at] = to_bf16(k[static_cast<std::size_t>(hh) * head_dim + d]);
            v_cache[cache_at] = to_bf16(v[static_cast<std::size_t>(hh) * head_dim + d]);
        }
    }
    int start = 0;
    if (window > 0) start = std::max(0, position - window + 1);
    if (position - start + 1 > capacity) start = position - capacity + 1;
    const int group = q_heads / kv_heads;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    std::vector<float> out(static_cast<std::size_t>(q_heads) * head_dim, 0.0F);
    for (int h = 0; h < q_heads; ++h) {
        const int kvh = h / group;
        std::vector<double> scores;
        std::vector<int> rows;
        for (int p = start; p <= position; ++p) {
            const int row = p % capacity;
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                const std::size_t at =
                    (static_cast<std::size_t>(kvh) * capacity + row) * head_dim + d;
                dot += static_cast<double>(q[static_cast<std::size_t>(h) * head_dim + d]) *
                       bf16_value(k_cache[at]);
            }
            scores.push_back(dot * scale);
            rows.push_back(row);
        }
        double sink = -std::numeric_limits<double>::infinity();
        if (!sinks.empty()) sink = bf16_value(sinks[static_cast<std::size_t>(h)]);
        double top = sink;
        for (double s : scores) top = std::max(top, s);
        std::vector<double> weights;
        double denominator = 0.0;
        for (double s : scores) {
            weights.push_back(std::exp(s - top));
            denominator += weights.back();
        }
        if (!sinks.empty()) denominator += std::exp(sink - top);
        for (int d = 0; d < head_dim; ++d) {
            double acc = 0.0;
            for (std::size_t j = 0; j < rows.size(); ++j) {
                const std::size_t at =
                    (static_cast<std::size_t>(kvh) * capacity + rows[j]) * head_dim + d;
                acc += weights[j] * bf16_value(v_cache[at]);
            }
            out[static_cast<std::size_t>(h) * head_dim + d] =
                static_cast<float>(acc / denominator);
        }
    }
    return out;
}

}  // namespace

TEST_CASE("Flint device BF16 linear decodes weights in registers on both load paths") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(7);

    for (const int columns : {64, 576, 13}) {
        const int rows = 9;
        std::vector<std::uint16_t> weights(static_cast<std::size_t>(rows) * columns);
        const std::vector<float> raw = random_vector(weights.size(), rng, 0.25F);
        for (std::size_t i = 0; i < weights.size(); ++i) weights[i] = to_bf16(raw[i]);
        const std::vector<float> x = random_vector(static_cast<std::size_t>(columns), rng);

        DeviceBuffer<std::uint16_t> device_weights(weights.size());
        DeviceBuffer<float> device_x(x.size());
        DeviceBuffer<float> device_y(static_cast<std::size_t>(rows));
        device_weights.upload(weights, stream.stream);
        device_x.upload(x, stream.stream);

        const dev::Linear shape{rows, columns, dev::WeightKind::Bf16, device_weights.pointer};
        dev::linear(shape, device_x.pointer, device_y.pointer, stream.stream);
        std::vector<float> y(static_cast<std::size_t>(rows), 0.0F);
        device_y.download(y, stream.stream);

        const std::vector<float> expected = cpu_linear(weights, x, rows, columns);
        for (int n = 0; n < rows; ++n) REQUIRE_NEAR(y[n], expected[n], 1e-5F);
    }
}

TEST_CASE("Flint device NVFP4 linear matches the host dequant oracle across shapes") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(41);

    struct Shape {
        int rows;
        int columns;
    };
    // K covers the model's 512 (ffn_down), 2048 (attention/expert) and 6144
    // (dense ffn) widths plus the minimum legal 64; N covers a single row, a
    // partial warp block and a full expert/attention projection.
    for (const Shape shape : {Shape{1, 64}, Shape{7, 2048}, Shape{33, 512}, Shape{512, 2048},
                              Shape{512, 6144}}) {
        const std::vector<std::uint8_t> blocks = random_nvfp4_blocks(shape.rows, shape.columns, rng);
        const std::vector<float> x = random_vector(static_cast<std::size_t>(shape.columns), rng);
        const float global_scale = 0.375F;

        DeviceBuffer<std::uint8_t> device_blocks(blocks.size());
        DeviceBuffer<float> device_x(x.size());
        DeviceBuffer<float> device_y(static_cast<std::size_t>(shape.rows));
        device_blocks.upload(blocks, stream.stream);
        device_x.upload(x, stream.stream);

        const dev::Linear shape_linear =
            nvfp4_linear(shape.rows, shape.columns, device_blocks.pointer, global_scale);
        dev::linear(shape_linear, device_x.pointer, device_y.pointer, stream.stream);
        std::vector<float> y(static_cast<std::size_t>(shape.rows), 0.0F);
        device_y.download(y, stream.stream);

        const Nvfp4Dot oracle = cpu_linear_nvfp4(blocks, x, shape.rows, shape.columns, global_scale);
        for (int n = 0; n < shape.rows; ++n) {
            REQUIRE_NEAR(y[n], oracle.value[static_cast<std::size_t>(n)],
                         nvfp4_tolerance(oracle, n));
        }
    }
}

TEST_CASE("Flint device NVFP4 decodes every E2M1 code and the UE4M3 edge scales") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;

    const int rows = 3, columns = 64;
    // Sub-block s uses scale edge[s]: normal, UE4M3 subnormal, 0x7F (NaN
    // pattern) and 0x00, so the last two sub-blocks must contribute nothing.
    const std::uint8_t edge[4] = {0x3F, 0x01, 0x7F, 0x00};
    std::vector<std::uint8_t> blocks(static_cast<std::size_t>(rows) * kNvfp4BlockBytes, 0);
    for (int n = 0; n < rows; ++n) {
        std::uint8_t* block = blocks.data() + static_cast<std::size_t>(n) * kNvfp4BlockBytes;
        for (int s = 0; s < 4; ++s) {
            block[s] = edge[s];
            // Walk all 16 codes: the low nibble of byte j is column j, the high
            // nibble column j + 8, so every code lands on a distinct column.
            for (int j = 0; j < 8; ++j) {
                block[4 + s * 8 + j] = static_cast<std::uint8_t>(((j << 4) | (15 - j)) & 0xFF);
            }
        }
        // Row 1: the same block with every nibble a negative zero.
        if (n == 1) {
            for (int i = 4; i < kNvfp4BlockBytes; ++i) block[i] = 0x88;
        }
        // Row 2: zero pairs.
        if (n == 2) {
            for (int i = 4; i < kNvfp4BlockBytes; ++i) block[i] = 0x00;
        }
    }
    // Distinct, signed activations make a column permutation visible.
    std::vector<float> x(static_cast<std::size_t>(columns));
    for (int k = 0; k < columns; ++k) {
        x[static_cast<std::size_t>(k)] = (k % 2 == 0 ? 1.0F : -1.0F) * (0.5F + static_cast<float>(k % 7));
    }

    DeviceBuffer<std::uint8_t> device_blocks(blocks.size());
    DeviceBuffer<float> device_x(x.size());
    DeviceBuffer<float> device_y(static_cast<std::size_t>(rows));
    device_blocks.upload(blocks, stream.stream);
    device_x.upload(x, stream.stream);

    const dev::Linear linear = nvfp4_linear(rows, columns, device_blocks.pointer, 1.0F);
    dev::linear(linear, device_x.pointer, device_y.pointer, stream.stream);
    std::vector<float> y(static_cast<std::size_t>(rows), 0.0F);
    device_y.download(y, stream.stream);

    const Nvfp4Dot expected = cpu_linear_nvfp4(blocks, x, rows, columns, 1.0F);
    REQUIRE(std::fabs(expected.value[0]) > 1e-3F);  // the normal-scale row is not trivial
    for (int n = 0; n < rows; ++n) {
        REQUIRE_NEAR(y[n], expected.value[static_cast<std::size_t>(n)],
                     nvfp4_tolerance(expected, n));
    }
    // Zero scales and negative zeros decode to zero, not to garbage or NaN.
    REQUIRE(std::fabs(y[1]) < 1e-6F);
    REQUIRE(std::fabs(y[2]) < 1e-6F);
}

TEST_CASE("Flint device NVFP4 linear handles an x that is not 16-byte aligned") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(43);

    const int rows = 5, columns = 512;
    const std::vector<std::uint8_t> blocks = random_nvfp4_blocks(rows, columns, rng);
    const std::vector<float> x = random_vector(static_cast<std::size_t>(columns), rng);
    // One leading float: the device pointer is 4-byte but not 16-byte aligned,
    // which must select the scalar activation load path.
    std::vector<float> padded(x.size() + 1, 0.0F);
    std::copy(x.begin(), x.end(), padded.begin() + 1);

    DeviceBuffer<std::uint8_t> device_blocks(blocks.size());
    DeviceBuffer<float> device_x(padded.size());
    DeviceBuffer<float> device_y(static_cast<std::size_t>(rows));
    device_blocks.upload(blocks, stream.stream);
    device_x.upload(padded, stream.stream);

    const dev::Linear linear = nvfp4_linear(rows, columns, device_blocks.pointer, 1.25F);
    dev::linear(linear, device_x.pointer + 1, device_y.pointer, stream.stream);
    std::vector<float> y(static_cast<std::size_t>(rows), 0.0F);
    device_y.download(y, stream.stream);

    const Nvfp4Dot expected = cpu_linear_nvfp4(blocks, x, rows, columns, 1.25F);
    for (int n = 0; n < rows; ++n) {
        REQUIRE_NEAR(y[n], expected.value[static_cast<std::size_t>(n)],
                     nvfp4_tolerance(expected, n));
    }
}

TEST_CASE("Flint device NVFP4 rejects columns that are not a multiple of 64") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::string error;
    REQUIRE(dev::stream_synchronize(stream.stream));
    (void)dev::check(error);  // drain anything an earlier case left behind

    const int rows = 2, columns = 96;  // 96 = 64 + 32
    const std::vector<std::uint8_t> blocks(
        static_cast<std::size_t>(rows) * (columns / 64) * kNvfp4BlockBytes, 0x3F);
    const std::vector<float> x(static_cast<std::size_t>(columns), 1.0F);
    const std::vector<float> poison(static_cast<std::size_t>(rows), 5.0F);

    DeviceBuffer<std::uint8_t> device_blocks(blocks.size());
    DeviceBuffer<float> device_x(x.size());
    DeviceBuffer<float> device_y(static_cast<std::size_t>(rows));
    device_blocks.upload(blocks, stream.stream);
    device_x.upload(x, stream.stream);
    device_y.upload(poison, stream.stream);

    dev::linear(nvfp4_linear(rows, columns, device_blocks.pointer, 1.0F), device_x.pointer,
                device_y.pointer, stream.stream);
    REQUIRE(!dev::check(error));
    REQUIRE(error.find("linear") != std::string::npos);
    REQUIRE(error.find("multiple of 64") != std::string::npos);
    REQUIRE(dev::check(error));  // reported exactly once

    std::vector<float> y(static_cast<std::size_t>(rows), 0.0F);
    device_y.download(y, stream.stream);
    for (const float value : y) REQUIRE(value == 5.0F);  // no launch, no write

    // The nibble bytes are read as u32, so a pointer that is not 4-byte
    // aligned is rejected the same way.
    const int aligned_columns = 64;
    const std::vector<std::uint8_t> one_block(kNvfp4BlockBytes, 0x3F);
    const std::vector<float> one_x(static_cast<std::size_t>(aligned_columns), 1.0F);
    DeviceBuffer<std::uint8_t> device_one(one_block.size() + 1);
    DeviceBuffer<float> device_one_x(one_x.size());
    device_one.upload(one_block, stream.stream);
    device_one_x.upload(one_x, stream.stream);
    dev::linear(nvfp4_linear(1, aligned_columns, device_one.pointer + 1, 1.0F),
                device_one_x.pointer, device_y.pointer, stream.stream);
    REQUIRE(!dev::check(error));
    REQUIRE(error.find("4-byte aligned") != std::string::npos);

    // A legal NVFP4 call still launches and leaves check() clean.
    dev::linear(nvfp4_linear(1, aligned_columns, device_one.pointer, 1.0F), device_one_x.pointer,
                device_y.pointer, stream.stream);
    REQUIRE(dev::check(error));
    device_y.download(y, stream.stream);
    const Nvfp4Dot expected = cpu_linear_nvfp4(one_block, one_x, 1, aligned_columns, 1.0F);
    REQUIRE_NEAR(y[0], expected.value[0], nvfp4_tolerance(expected, 0));
}

TEST_CASE("Flint device grouped RMSNorm matches the host and is safe in place") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(11);

    struct Shape {
        int groups;
        int dimension;
    };
    for (const Shape shape : {Shape{4, 64}, Shape{1, 256}, Shape{7, 128}}) {
        const std::vector<float> x = random_vector(static_cast<std::size_t>(shape.groups) * shape.dimension, rng);
        std::vector<std::uint16_t> weight(static_cast<std::size_t>(shape.dimension));
        const std::vector<float> raw_weight = random_vector(weight.size(), rng, 0.5F);
        for (std::size_t i = 0; i < weight.size(); ++i) weight[i] = to_bf16(raw_weight[i] + 1.0F);
        const float eps = 1e-6F;
        const std::vector<float> expected = cpu_rms_norm(x, weight, shape.groups, shape.dimension, eps);

        DeviceBuffer<float> device_x(x.size());
        DeviceBuffer<std::uint16_t> device_weight(weight.size());
        device_x.upload(x, stream.stream);
        device_weight.upload(weight, stream.stream);

        // Separate destination, then the x == y form on the same buffer.
        {
            DeviceBuffer<float> device_y(x.size());
            dev::rms_norm(device_x.pointer, device_y.pointer, device_weight.pointer, shape.groups,
                          shape.dimension, eps, stream.stream);
            std::vector<float> y(x.size());
            device_y.download(y, stream.stream);
            for (std::size_t i = 0; i < y.size(); ++i) REQUIRE_NEAR(y[i], expected[i], 1e-5F);
        }
        dev::rms_norm(device_x.pointer, device_x.pointer, device_weight.pointer, shape.groups,
                      shape.dimension, eps, stream.stream);
        std::vector<float> in_place(x.size());
        device_x.download(in_place, stream.stream);
        for (std::size_t i = 0; i < in_place.size(); ++i) REQUIRE_NEAR(in_place[i], expected[i], 1e-5F);
    }
}

TEST_CASE("Flint device RoPE rotates full heads in NeoX pairs, including long positions") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(13);

    const int q_heads = 5, kv_heads = 2, head_dim = 16;
    const std::vector<float> q = random_vector(static_cast<std::size_t>(q_heads) * head_dim, rng);
    const std::vector<float> k = random_vector(static_cast<std::size_t>(kv_heads) * head_dim, rng);
    DeviceBuffer<float> device_q(q.size());
    DeviceBuffer<float> device_k(k.size());

    for (const int position : {0, 1, 37, 3000}) {
        device_q.upload(q, stream.stream);
        device_k.upload(k, stream.stream);
        dev::rope(device_q.pointer, device_k.pointer, q_heads, kv_heads, head_dim, position,
                  10000.0F, stream.stream);
        std::vector<float> out_q(q.size()), out_k(k.size());
        device_q.download(out_q, stream.stream);
        device_k.download(out_k, stream.stream);

        const std::vector<float> expected = cpu_rope(q, k, q_heads, kv_heads, head_dim, position, 10000.0);
        for (std::size_t i = 0; i < out_q.size(); ++i) REQUIRE_NEAR(out_q[i], expected[i], 1e-6F);
        for (std::size_t i = 0; i < out_k.size(); ++i) {
            REQUIRE_NEAR(out_k[i], expected[out_q.size() + i], 1e-6F);
        }
    }
}

TEST_CASE("Flint device attention: learned sink, inclusive window and ring wraparound") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(17);

    const int q_heads = 4, kv_heads = 2, head_dim = 64;
    const int capacity = 4, window = 3;
    const int tokens = 10;

    std::vector<std::uint16_t> k_cache(static_cast<std::size_t>(kv_heads) * capacity * head_dim, 0);
    std::vector<std::uint16_t> v_cache(k_cache.size(), 0);
    std::vector<std::uint16_t> host_k_cache = k_cache, host_v_cache = v_cache;

    DeviceBuffer<std::uint16_t> device_k_cache(k_cache.size());
    DeviceBuffer<std::uint16_t> device_v_cache(v_cache.size());
    device_k_cache.upload(k_cache, stream.stream);
    device_v_cache.upload(v_cache, stream.stream);

    std::vector<std::uint16_t> sinks(static_cast<std::size_t>(q_heads));
    const std::vector<float> raw_sinks = random_vector(sinks.size(), rng, 1.5F);
    for (std::size_t i = 0; i < sinks.size(); ++i) sinks[i] = to_bf16(raw_sinks[i]);
    DeviceBuffer<std::uint16_t> device_sinks(sinks.size());
    device_sinks.upload(sinks, stream.stream);

    DeviceBuffer<float> device_q(static_cast<std::size_t>(q_heads) * head_dim);
    DeviceBuffer<float> device_k(static_cast<std::size_t>(kv_heads) * head_dim);
    DeviceBuffer<float> device_v(static_cast<std::size_t>(kv_heads) * head_dim);
    DeviceBuffer<float> device_out(static_cast<std::size_t>(q_heads) * head_dim);
    AttentionScratch scratch(q_heads, kv_heads, stream.stream);

    for (int position = 0; position < tokens; ++position) {
        const std::vector<float> q =
            random_vector(static_cast<std::size_t>(q_heads) * head_dim, rng, 0.5F);
        const std::vector<float> k = random_vector(static_cast<std::size_t>(kv_heads) * head_dim, rng, 0.5F);
        const std::vector<float> v = random_vector(static_cast<std::size_t>(kv_heads) * head_dim, rng, 0.5F);
        device_q.upload(q, stream.stream);
        device_k.upload(k, stream.stream);
        device_v.upload(v, stream.stream);

        dev::attention(device_q.pointer, device_k.pointer, device_v.pointer, device_sinks.pointer,
                       device_k_cache.pointer, device_v_cache.pointer, q_heads, kv_heads, head_dim,
                       position, capacity, window, device_out.pointer, scratch.pointer(),
                       stream.stream);
        std::vector<float> out(static_cast<std::size_t>(q_heads) * head_dim, 0.0F);
        device_out.download(out, stream.stream);

        const std::vector<float> expected = cpu_attention(q, k, v, sinks, q_heads, kv_heads, head_dim,
                                                           position, capacity, window, host_k_cache,
                                                           host_v_cache);
        for (std::size_t i = 0; i < out.size(); ++i) REQUIRE_NEAR(out[i], expected[i], 2e-5F);
    }
}

TEST_CASE("Flint device attention with a dominant sink contributes almost no value") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(19);

    const int q_heads = 2, kv_heads = 1, head_dim = 32, capacity = 8;
    std::vector<std::uint16_t> k_cache(static_cast<std::size_t>(kv_heads) * capacity * head_dim, 0);
    std::vector<std::uint16_t> v_cache(k_cache.size(), 0);
    std::vector<std::uint16_t> host_k = k_cache, host_v = v_cache;

    DeviceBuffer<std::uint16_t> device_k_cache(k_cache.size());
    DeviceBuffer<std::uint16_t> device_v_cache(v_cache.size());
    device_k_cache.upload(k_cache, stream.stream);
    device_v_cache.upload(v_cache, stream.stream);

    std::vector<std::uint16_t> sinks(static_cast<std::size_t>(q_heads), to_bf16(30.0F));
    DeviceBuffer<std::uint16_t> device_sinks(sinks.size());
    device_sinks.upload(sinks, stream.stream);

    DeviceBuffer<float> device_q(static_cast<std::size_t>(q_heads) * head_dim);
    DeviceBuffer<float> device_k(static_cast<std::size_t>(kv_heads) * head_dim);
    DeviceBuffer<float> device_v(static_cast<std::size_t>(kv_heads) * head_dim);
    DeviceBuffer<float> device_out(static_cast<std::size_t>(q_heads) * head_dim);
    AttentionScratch scratch(q_heads, kv_heads, stream.stream);

    for (int position = 0; position < 6; ++position) {
        const std::vector<float> q =
            random_vector(static_cast<std::size_t>(q_heads) * head_dim, rng, 1.0F);
        const std::vector<float> k = random_vector(static_cast<std::size_t>(kv_heads) * head_dim, rng, 1.0F);
        const std::vector<float> v = random_vector(static_cast<std::size_t>(kv_heads) * head_dim, rng, 1.0F);
        device_q.upload(q, stream.stream);
        device_k.upload(k, stream.stream);
        device_v.upload(v, stream.stream);
        dev::attention(device_q.pointer, device_k.pointer, device_v.pointer, device_sinks.pointer,
                       device_k_cache.pointer, device_v_cache.pointer, q_heads, kv_heads, head_dim,
                       position, capacity, 0, device_out.pointer, scratch.pointer(),
                       stream.stream);
        std::vector<float> out(static_cast<std::size_t>(q_heads) * head_dim, 0.0F);
        device_out.download(out, stream.stream);
        const std::vector<float> expected = cpu_attention(q, k, v, sinks, q_heads, kv_heads, head_dim,
                                                          position, capacity, 0, host_k, host_v);
        for (std::size_t i = 0; i < out.size(); ++i) {
            REQUIRE_NEAR(out[i], expected[i], 1e-7F);
            REQUIRE(std::fabs(out[i]) < 1e-5F);
        }
    }
}

TEST_CASE("Flint device full attention without sinks matches the host reference") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(23);

    const int q_heads = 4, kv_heads = 2, head_dim = 128;
    const int capacity = 9;
    std::vector<std::uint16_t> k_cache(static_cast<std::size_t>(kv_heads) * capacity * head_dim, 0);
    std::vector<std::uint16_t> v_cache(k_cache.size(), 0);
    std::vector<std::uint16_t> host_k = k_cache, host_v = v_cache;
    DeviceBuffer<std::uint16_t> device_k_cache(k_cache.size());
    DeviceBuffer<std::uint16_t> device_v_cache(v_cache.size());
    device_k_cache.upload(k_cache, stream.stream);
    device_v_cache.upload(v_cache, stream.stream);

    DeviceBuffer<float> device_q(static_cast<std::size_t>(q_heads) * head_dim);
    DeviceBuffer<float> device_k(static_cast<std::size_t>(kv_heads) * head_dim);
    DeviceBuffer<float> device_v(static_cast<std::size_t>(kv_heads) * head_dim);
    DeviceBuffer<float> device_out(static_cast<std::size_t>(q_heads) * head_dim);
    AttentionScratch scratch(q_heads, kv_heads, stream.stream);

    for (int position = 0; position < capacity; ++position) {
        const std::vector<float> q =
            random_vector(static_cast<std::size_t>(q_heads) * head_dim, rng, 0.35F);
        const std::vector<float> k = random_vector(static_cast<std::size_t>(kv_heads) * head_dim, rng, 0.35F);
        const std::vector<float> v = random_vector(static_cast<std::size_t>(kv_heads) * head_dim, rng, 0.35F);
        device_q.upload(q, stream.stream);
        device_k.upload(k, stream.stream);
        device_v.upload(v, stream.stream);
        dev::attention(device_q.pointer, device_k.pointer, device_v.pointer, nullptr,
                       device_k_cache.pointer, device_v_cache.pointer, q_heads, kv_heads, head_dim,
                       position, capacity, 0, device_out.pointer, scratch.pointer(),
                       stream.stream);
        std::vector<float> out(static_cast<std::size_t>(q_heads) * head_dim, 0.0F);
        device_out.download(out, stream.stream);
        const std::vector<std::uint16_t> no_sinks;
        const std::vector<float> expected = cpu_attention(q, k, v, no_sinks, q_heads, kv_heads,
                                                          head_dim, position, capacity, 0, host_k,
                                                          host_v);
        for (std::size_t i = 0; i < out.size(); ++i) REQUIRE_NEAR(out[i], expected[i], 2e-5F);
    }
}

namespace {

// Cheap deterministic tape for the large caches: an xorshift stream mapped to
// [-1, 1). Used where a normal distribution over millions of entries would
// dominate the test's run time.
struct Tape {
    std::uint32_t state{2463534242U};

    std::uint32_t next() {
        state ^= state << 13U;
        state ^= state >> 17U;
        state ^= state << 5U;
        return state;
    }
    float unit() { return static_cast<float>(next() >> 8U) / 8388608.0F - 1.0F; }
    std::vector<float> floats(std::size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = unit();
        return v;
    }
    std::vector<std::uint16_t> bf16(std::size_t n) {
        std::vector<std::uint16_t> v(n);
        for (auto& x : v) x = to_bf16(unit());
        return v;
    }
};

float max_abs_gap(const std::vector<float>& got, const std::vector<float>& want) {
    float gap = 0.0F;
    for (std::size_t i = 0; i < got.size(); ++i) gap = std::max(gap, std::fabs(got[i] - want[i]));
    return gap;
}

float max_abs_value(const std::vector<float>& v) {
    float top = 0.0F;
    for (float x : v) top = std::max(top, std::fabs(x));
    return top;
}

}  // namespace

// The model's decode shape (32 query heads over 4 KV heads) against the host
// reference: short positions, a sliding window that wraps its ring, a ring
// filled exactly to capacity, more splits than visible positions, and a 20k
// full-attention context.
TEST_CASE("Flint device split-KV decode attention matches the host reference") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    const int q_heads = 32, kv_heads = 4, head_dim = 128;

    struct Case {
        int position;
        int capacity;
        int window;
        bool sinks;
        float tolerance;
    };
    // {25, 32768} keeps only 26 of the kernel's 64 splits busy; {20000, 4096}
    // makes every visible row a ring wrap; {4096, 4096} appends onto the oldest
    // visible row.
    for (const Case c : {Case{25, 4096, 0, true, 2e-5F}, Case{25, 32768, 0, false, 2e-5F},
                         Case{517, 4096, 513, true, 2e-5F}, Case{600, 513, 513, true, 2e-5F},
                         Case{1222, 4096, 0, true, 2e-5F}, Case{4096, 4096, 0, false, 2e-5F},
                         Case{20000, 4096, 0, true, 1e-4F}, Case{20000, 32768, 0, false, 1e-4F}}) {
        Tape tape;
        const std::size_t cache = static_cast<std::size_t>(kv_heads) * c.capacity * head_dim;
        std::vector<std::uint16_t> host_k = tape.bf16(cache);
        std::vector<std::uint16_t> host_v = tape.bf16(cache);
        std::vector<std::uint16_t> k_cache = host_k, v_cache = host_v;
        DeviceBuffer<std::uint16_t> device_k_cache(cache), device_v_cache(cache);
        device_k_cache.upload(k_cache, stream.stream);
        device_v_cache.upload(v_cache, stream.stream);

        std::vector<std::uint16_t> sinks(static_cast<std::size_t>(q_heads), to_bf16(0.0F));
        if (c.sinks) {
            const std::vector<float> raw = tape.floats(sinks.size());
            for (std::size_t i = 0; i < sinks.size(); ++i) sinks[i] = to_bf16(raw[i]);
        }
        DeviceBuffer<std::uint16_t> device_sinks(sinks.size());
        device_sinks.upload(sinks, stream.stream);

        const std::size_t q_count = static_cast<std::size_t>(q_heads) * head_dim;
        const std::size_t kv_count = static_cast<std::size_t>(kv_heads) * head_dim;
        const std::vector<float> q = tape.floats(q_count);
        const std::vector<float> k = tape.floats(kv_count);
        const std::vector<float> v = tape.floats(kv_count);
        DeviceBuffer<float> device_q(q_count), device_k(kv_count), device_v(kv_count);
        DeviceBuffer<float> device_out(q_count);
        device_q.upload(q, stream.stream);
        device_k.upload(k, stream.stream);
        device_v.upload(v, stream.stream);
        AttentionScratch scratch(q_heads, kv_heads, stream.stream);

        dev::attention(device_q.pointer, device_k.pointer, device_v.pointer,
                       c.sinks ? device_sinks.pointer : nullptr, device_k_cache.pointer,
                       device_v_cache.pointer, q_heads, kv_heads, head_dim, c.position,
                       c.capacity, c.window, device_out.pointer, scratch.pointer(), stream.stream);
        std::string error;
        REQUIRE(dev::check(error));
        std::vector<float> out(q_count, 0.0F);
        device_out.download(out, stream.stream);

        const std::vector<float> expected = cpu_attention(
            q, k, v, c.sinks ? sinks : std::vector<std::uint16_t>{}, q_heads, kv_heads, head_dim,
            c.position, c.capacity, c.window, k_cache, v_cache);
        const float gap = max_abs_gap(out, expected);
        std::cout << "  [split-kv] pos " << c.position << " cap " << c.capacity << " window "
                  << c.window << (c.sinks ? " sink" : " no-sink") << ": max |err| " << gap
                  << " on scale " << max_abs_value(expected) << std::endl;
        REQUIRE(gap <= c.tolerance);
        // The ring holds the same bytes the host reference produced.
        std::vector<std::uint16_t> got(cache);
        device_k_cache.download(got, stream.stream);
        REQUIRE(got == k_cache);
        device_v_cache.download(got, stream.stream);
        REQUIRE(got == v_cache);
    }
}

// The decode path must agree with the prefill kernel it replaced, which is the
// independent implementation of the same contract (different warp split, no
// split-KV partials).
TEST_CASE("Flint device split-KV decode attention equals the per-head kernel") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    const int q_heads = 32, kv_heads = 4, head_dim = 128;

    struct Case {
        int position;
        int capacity;
        int window;
        bool sinks;
    };
    for (const Case c : {Case{25, 4096, 0, false}, Case{517, 4096, 513, true},
                         Case{3000, 32768, 0, true}}) {
        Tape tape;
        const std::size_t cache = static_cast<std::size_t>(kv_heads) * c.capacity * head_dim;
        const std::vector<std::uint16_t> zeros(cache, 0);
        DeviceBuffer<std::uint16_t> kc_new(cache), vc_new(cache), kc_old(cache), vc_old(cache);
        for (auto* buffer : {&kc_new, &vc_new, &kc_old, &vc_old})
            buffer->upload(zeros, stream.stream);

        std::vector<std::uint16_t> sinks(static_cast<std::size_t>(q_heads), to_bf16(0.0F));
        if (c.sinks) {
            const std::vector<float> raw = tape.floats(sinks.size());
            for (std::size_t i = 0; i < sinks.size(); ++i) sinks[i] = to_bf16(raw[i]);
        }
        DeviceBuffer<std::uint16_t> device_sinks(sinks.size());
        device_sinks.upload(sinks, stream.stream);

        const std::size_t q_count = static_cast<std::size_t>(q_heads) * head_dim;
        const std::size_t kv_count = static_cast<std::size_t>(kv_heads) * head_dim;
        DeviceBuffer<float> device_q(q_count), device_k(kv_count), device_v(kv_count);
        DeviceBuffer<float> out_new(q_count), out_old(q_count);
        AttentionScratch scratch(q_heads, kv_heads, stream.stream);
        const std::uint16_t* sink_pointer = c.sinks ? device_sinks.pointer : nullptr;

        // Warm both rings identically up to the tested position, one token at a
        // time, with the prefill kernel on both.
        for (int position = 0; position < c.position; ++position) {
            device_q.upload(tape.floats(q_count), stream.stream);
            device_k.upload(tape.floats(kv_count), stream.stream);
            device_v.upload(tape.floats(kv_count), stream.stream);
            dev::attention_batched(device_q.pointer, device_k.pointer, device_v.pointer,
                                   sink_pointer, kc_new.pointer, vc_new.pointer, q_heads, kv_heads,
                                   head_dim, position, 1, c.capacity, c.window, out_new.pointer,
                                   stream.stream);
            dev::attention_batched(device_q.pointer, device_k.pointer, device_v.pointer,
                                   sink_pointer, kc_old.pointer, vc_old.pointer, q_heads, kv_heads,
                                   head_dim, position, 1, c.capacity, c.window, out_old.pointer,
                                   stream.stream);
        }
        device_q.upload(tape.floats(q_count), stream.stream);
        device_k.upload(tape.floats(kv_count), stream.stream);
        device_v.upload(tape.floats(kv_count), stream.stream);
        dev::attention(device_q.pointer, device_k.pointer, device_v.pointer, sink_pointer,
                       kc_new.pointer, vc_new.pointer, q_heads, kv_heads, head_dim, c.position,
                       c.capacity, c.window, out_new.pointer, scratch.pointer(), stream.stream);
        dev::attention_batched(device_q.pointer, device_k.pointer, device_v.pointer, sink_pointer,
                               kc_old.pointer, vc_old.pointer, q_heads, kv_heads, head_dim,
                               c.position, 1, c.capacity, c.window, out_old.pointer,
                               stream.stream);
        std::string error;
        REQUIRE(dev::check(error));
        std::vector<float> fresh(q_count, 0.0F), old(q_count, 0.0F);
        out_new.download(fresh, stream.stream);
        out_old.download(old, stream.stream);
        const float gap = max_abs_gap(fresh, old);
        std::cout << "  [split-kv vs per-head] pos " << c.position << " cap " << c.capacity
                  << " window " << c.window << ": max |err| " << gap << " on scale "
                  << max_abs_value(old) << std::endl;
        REQUIRE(gap <= 2e-5F);
        std::vector<std::uint16_t> a(cache), b(cache);
        kc_new.download(a, stream.stream);
        kc_old.download(b, stream.stream);
        REQUIRE(a == b);
        vc_new.download(a, stream.stream);
        vc_old.download(b, stream.stream);
        REQUIRE(a == b);
    }
}

// Micro-benchmark of the decode attention slot, old kernel against the split-KV
// kernel, with the model's shape and the runtime's capacities. Off by default
// because it touches tens of megabytes of cache and takes seconds.
TEST_CASE("Flint device attention benchmark (STRATA_FLINT_ATTENTION_BENCH)") {
    if (std::getenv("STRATA_FLINT_ATTENTION_BENCH") == nullptr)
        SKIP("set STRATA_FLINT_ATTENTION_BENCH=1 to run the attention micro-benchmark");
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    const int q_heads = 32, kv_heads = 4, head_dim = 128;

    struct Bench {
        const char* label;
        int position;
        int capacity;
        int window;
        int iterations;
    };
    for (const Bench b : {Bench{"pos 25 full", 25, 4096, 0, 2000},
                          Bench{"pos 25 window 513", 25, 513, 513, 2000},
                          Bench{"pos 512 window 513", 512, 4096, 513, 1000},
                          Bench{"pos 1222 full", 1222, 32768, 0, 300},
                          Bench{"pos 16000 full", 16000, 32768, 0, 10},
                          Bench{"pos 32000 full", 32000, 32768, 0, 5}}) {
        Tape tape;
        const std::size_t cache = static_cast<std::size_t>(kv_heads) * b.capacity * head_dim;
        DeviceBuffer<std::uint16_t> k_cache(cache), v_cache(cache);
        k_cache.upload(tape.bf16(cache), stream.stream);
        v_cache.upload(tape.bf16(cache), stream.stream);
        std::vector<std::uint16_t> sinks(static_cast<std::size_t>(q_heads), to_bf16(0.5F));
        DeviceBuffer<std::uint16_t> device_sinks(sinks.size());
        device_sinks.upload(sinks, stream.stream);
        const std::size_t q_count = static_cast<std::size_t>(q_heads) * head_dim;
        const std::size_t kv_count = static_cast<std::size_t>(kv_heads) * head_dim;
        DeviceBuffer<float> device_q(q_count), device_k(kv_count), device_v(kv_count);
        DeviceBuffer<float> device_out(q_count);
        device_q.upload(tape.floats(q_count), stream.stream);
        device_k.upload(tape.floats(kv_count), stream.stream);
        device_v.upload(tape.floats(kv_count), stream.stream);
        AttentionScratch scratch(q_heads, kv_heads, stream.stream);

        const int visible = b.window > 0 ? std::min(b.window, b.position + 1)
                                         : std::min(b.capacity, b.position + 1);
        const double unique_bytes = static_cast<double>(kv_heads) * visible * head_dim * 2 * 2;

        // New: split-KV decode. Old: the per-head kernel, reached through the
        // prefill entry point with a single row so both pay one append launch.
        const auto time = [&](bool split) {
            const auto body = [&] {
                if (split) {
                    dev::attention(device_q.pointer, device_k.pointer, device_v.pointer,
                                   device_sinks.pointer, k_cache.pointer, v_cache.pointer,
                                   q_heads, kv_heads, head_dim, b.position, b.capacity, b.window,
                                   device_out.pointer, scratch.pointer(), stream.stream);
                } else {
                    dev::attention_batched(device_q.pointer, device_k.pointer, device_v.pointer,
                                           device_sinks.pointer, k_cache.pointer, v_cache.pointer,
                                           q_heads, kv_heads, head_dim, b.position, 1, b.capacity,
                                           b.window, device_out.pointer, stream.stream);
                }
            };
            body();  // warm up (first touch of the caches)
            float best = 1.0e30F;
            for (int round = 0; round < 3; ++round) {
                dev::Event begin = dev::event_create(true);
                dev::Event end = dev::event_create(true);
                REQUIRE(begin != nullptr && end != nullptr);
                REQUIRE(dev::event_record(begin, stream.stream));
                for (int i = 0; i < b.iterations; ++i) body();
                REQUIRE(dev::event_record(end, stream.stream));
                REQUIRE(dev::event_synchronize(end));
                const float ms =
                    dev::event_elapsed_ms(begin, end) / static_cast<float>(b.iterations);
                best = std::min(best, ms);
                dev::event_destroy(begin);
                dev::event_destroy(end);
            }
            return best;
        };
        const float old_ms = time(false);
        const float new_ms = time(true);
        std::string error;
        REQUIRE(dev::check(error));
        const auto gbs = [&](float ms) {
            return unique_bytes / (static_cast<double>(ms) * 1.0e6);
        };
        std::cout << "  [bench] " << b.label << ": old " << old_ms * 1000.0F << " us ("
                  << gbs(old_ms) << " GB/s), new " << new_ms * 1000.0F << " us (" << gbs(new_ms)
                  << " GB/s), " << unique_bytes / 1.0e6 << " MB unique KV, " << (old_ms / new_ms)
                  << "x" << std::endl;
        REQUIRE(new_ms > 0.0F);
    }
}

TEST_CASE("Flint device router returns descending raw sigmoid scores with low-id ties") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;

    // Duplicated logits make ties explicit: ids must come out in ascending
    // order among equals and scores must stay unnormalized sigmoids.
    const std::vector<float> logits = {0.5F, 2.0F, 0.5F, -1.0F, 2.0F, 3.5F, 0.5F, -4.0F};
    const int experts = static_cast<int>(logits.size());
    DeviceBuffer<float> device_logits(logits.size());
    DeviceBuffer<int> device_ids(static_cast<std::size_t>(experts));
    DeviceBuffer<float> device_scores(static_cast<std::size_t>(experts));
    device_logits.upload(logits, stream.stream);
    dev::router_topk(device_logits.pointer, experts, 5, device_ids.pointer, device_scores.pointer,
                     stream.stream);
    std::vector<int> ids(5, -1);
    std::vector<float> scores(5, 0.0F);
    device_ids.download(ids, stream.stream);
    device_scores.download(scores, stream.stream);

    const std::vector<int> expected_ids = {5, 1, 4, 0, 2};
    for (int i = 0; i < 5; ++i) {
        REQUIRE(ids[i] == expected_ids[i]);
        REQUIRE_NEAR(scores[i], 1.0F / (1.0F + std::exp(-logits[ids[i]])), 1e-6F);
    }
    // The three-way tie at 0.5 continues in id order.
    dev::router_topk(device_logits.pointer, experts, experts, device_ids.pointer,
                     device_scores.pointer, stream.stream);
    std::vector<int> all_ids(experts, -1);
    std::vector<float> all_scores(experts, 0.0F);
    device_ids.download(all_ids, stream.stream);
    device_scores.download(all_scores, stream.stream);
    REQUIRE(all_ids[3] == 0 && all_ids[4] == 2 && all_ids[5] == 6);
    for (int i = 0; i < experts; ++i) {
        if (i + 1 < experts) REQUIRE(all_scores[i] >= all_scores[i + 1]);
    }
}

TEST_CASE("Flint device router handles 256 experts and 32 candidates") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(29);
    const std::vector<float> logits = random_vector(256, rng, 2.0F);
    DeviceBuffer<float> device_logits(logits.size());
    DeviceBuffer<int> device_ids(32);
    DeviceBuffer<float> device_scores(32);
    device_logits.upload(logits, stream.stream);
    dev::router_topk(device_logits.pointer, 256, 32, device_ids.pointer, device_scores.pointer,
                     stream.stream);
    std::vector<int> ids(32, -1);
    std::vector<float> scores(32, 0.0F);
    device_ids.download(ids, stream.stream);
    device_scores.download(scores, stream.stream);

    std::vector<int> seen(256, 0);
    for (int i = 0; i < 32; ++i) {
        REQUIRE(ids[i] >= 0 && ids[i] < 256);
        REQUIRE(seen[ids[i]] == 0);
        seen[ids[i]] = 1;
        REQUIRE_NEAR(scores[i], 1.0F / (1.0F + std::exp(-logits[ids[i]])), 1e-6F);
        if (i > 0) REQUIRE(scores[i - 1] >= scores[i]);
    }
}

TEST_CASE("Flint device silu_mul, add_scaled and embedding match the host") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(31);

    const int width = 100;
    const std::vector<float> gate = random_vector(width, rng);
    const std::vector<float> up = random_vector(width, rng);
    DeviceBuffer<float> device_gate(gate.size());
    DeviceBuffer<float> device_up(up.size());
    DeviceBuffer<float> device_out(up.size());
    device_gate.upload(gate, stream.stream);
    device_up.upload(up, stream.stream);
    dev::silu_mul(device_gate.pointer, device_up.pointer, device_out.pointer, width, stream.stream);
    std::vector<float> out(gate.size(), 0.0F);
    device_out.download(out, stream.stream);
    for (int i = 0; i < width; ++i) {
        const double expected = (gate[i] / (1.0 + std::exp(-gate[i]))) * up[i];
        REQUIRE_NEAR(out[i], static_cast<float>(expected), 1e-5F);
    }

    std::vector<float> accumulator = random_vector(width, rng);
    const std::vector<float> addend = random_vector(width, rng);
    std::vector<float> scaled(width, 0.0F);
    for (int i = 0; i < width; ++i) scaled[i] = accumulator[i] + 0.75F * addend[i];
    DeviceBuffer<float> device_y(accumulator.size());
    DeviceBuffer<float> device_x(addend.size());
    device_y.upload(accumulator, stream.stream);
    device_x.upload(addend, stream.stream);
    dev::add_scaled(device_x.pointer, device_y.pointer, 0.75F, width, stream.stream);
    device_y.download(accumulator, stream.stream);
    for (int i = 0; i < width; ++i) REQUIRE_NEAR(accumulator[i], scaled[i], 1e-5F);

    const int vocabulary = 6, hidden = 37, token = 4;
    std::vector<std::uint16_t> table(static_cast<std::size_t>(vocabulary) * hidden);
    const std::vector<float> raw_table = random_vector(table.size(), rng);
    for (std::size_t i = 0; i < table.size(); ++i) table[i] = to_bf16(raw_table[i]);
    DeviceBuffer<std::uint16_t> device_table(table.size());
    DeviceBuffer<float> device_row(hidden);
    device_table.upload(table, stream.stream);
    dev::embedding(device_table.pointer, vocabulary, token, hidden, device_row.pointer,
                   stream.stream);
    std::vector<float> row(hidden, 0.0F);
    device_row.download(row, stream.stream);
    for (int d = 0; d < hidden; ++d) {
        REQUIRE_NEAR(row[d], bf16_value(table[static_cast<std::size_t>(token) * hidden + d]), 0.0F);
    }
}

TEST_CASE("Flint device rejects structurally invalid arguments through check()") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    REQUIRE(dev::stream_synchronize(stream.stream));
    std::string error;
    (void)dev::check(error);  // drain anything an earlier case left behind

    const int q_heads = 3, kv_heads = 2, head_dim = 8, capacity = 4;
    const std::size_t cache_count = static_cast<std::size_t>(kv_heads) * capacity * head_dim;
    const std::size_t q_count = static_cast<std::size_t>(q_heads) * head_dim;
    const std::size_t kv_count = static_cast<std::size_t>(kv_heads) * head_dim;
    const std::vector<std::uint16_t> zero_cache(cache_count, 0);
    const std::vector<float> q_zeros(q_count, 0.0F);
    const std::vector<float> kv_zeros(kv_count, 0.0F);
    const std::vector<float> poison(q_count, 5.0F);

    DeviceBuffer<std::uint16_t> device_k_cache(cache_count);
    DeviceBuffer<std::uint16_t> device_v_cache(cache_count);
    DeviceBuffer<float> device_q(q_count);
    DeviceBuffer<float> device_kv(kv_count);
    DeviceBuffer<float> device_out(q_count);
    DeviceBuffer<float> device_scratch(dev::attention_scratch_floats(q_heads, kv_heads));
    device_k_cache.upload(zero_cache, stream.stream);
    device_v_cache.upload(zero_cache, stream.stream);
    device_q.upload(q_zeros, stream.stream);
    device_kv.upload(kv_zeros, stream.stream);
    device_out.upload(poison, stream.stream);

    // q_heads (3) is not a multiple of kv_heads (2): rejected before any launch.
    dev::attention(device_q.pointer, device_kv.pointer, device_kv.pointer, nullptr,
                   device_k_cache.pointer, device_v_cache.pointer, q_heads, kv_heads, head_dim, 0,
                   capacity, 0, device_out.pointer, device_scratch.pointer, stream.stream);
    REQUIRE(!dev::check(error));
    REQUIRE(error.find("attention") != std::string::npos);
    REQUIRE(dev::last_error().find("attention") != std::string::npos);
    REQUIRE(dev::check(error));  // a pending rejection is reported exactly once

    // Rejected calls must not touch their outputs or the KV cache.
    std::vector<float> out(q_count, 0.0F);
    device_out.download(out, stream.stream);
    for (float v : out) REQUIRE(v == 5.0F);
    std::vector<std::uint16_t> cache(cache_count, 1);
    device_k_cache.download(cache, stream.stream);
    for (std::uint16_t v : cache) REQUIRE(v == 0);

    // rope with an odd head_dim is rejected the same way.
    dev::rope(device_q.pointer, device_kv.pointer, q_heads, kv_heads, 7, 0, 10000.0F, stream.stream);
    REQUIRE(!dev::check(error));
    REQUIRE(error.find("rope") != std::string::npos);

    // router_topk cannot return more candidates than experts.
    const std::vector<float> logits(4, 0.5F);
    DeviceBuffer<float> device_logits(logits.size());
    DeviceBuffer<int> device_ids(8);
    DeviceBuffer<float> device_scores(8);
    device_logits.upload(logits, stream.stream);
    dev::router_topk(device_logits.pointer, 4, 8, device_ids.pointer, device_scores.pointer,
                     stream.stream);
    REQUIRE(!dev::check(error));
    REQUIRE(error.find("router_topk") != std::string::npos);

    // A valid call after the rejections still launches and leaves check() clean.
    const std::vector<float> gate(37, 0.25F), up(37, -1.5F);
    DeviceBuffer<float> device_gate(gate.size());
    DeviceBuffer<float> device_up(up.size());
    DeviceBuffer<float> device_product(up.size());
    device_gate.upload(gate, stream.stream);
    device_up.upload(up, stream.stream);
    dev::silu_mul(device_gate.pointer, device_up.pointer, device_product.pointer, 37, stream.stream);
    std::vector<float> product(up.size(), 0.0F);
    device_product.download(product, stream.stream);
    REQUIRE_NEAR(product[0], static_cast<float>(0.25 / (1.0 + std::exp(-0.25)) * -1.5), 1e-5F);
    REQUIRE(dev::check(error));
}

TEST_CASE("Flint device recovers from an oversized allocation without poisoning check()") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::string error;
    REQUIRE(dev::stream_synchronize(stream.stream));
    (void)dev::check(error);  // drain anything an earlier case left behind

    std::size_t free_bytes = 0, total_bytes = 0;
    dev::device_memory(free_bytes, total_bytes);
    REQUIRE(total_bytes > 0);

    // Four times the device's total memory is never satisfiable, so the failure
    // is deterministic whatever else is resident. The runtime recovers from an
    // oversized request by shrinking it and retrying, so the synchronous
    // allocation failure must not stay latched for the next check() even
    // though last_error() keeps the diagnostic.
    const std::size_t impossible = total_bytes * 4U;
    void* oversized = dev::device_alloc(impossible);
    if (oversized != nullptr) {
        // An oversubscribing driver can satisfy the request; the scenario
        // cannot be reproduced here.
        dev::device_free(oversized);
        SKIP("this device oversubscribes cudaMalloc");
    }
    REQUIRE(dev::last_error().find("cudaMalloc") != std::string::npos);
    // The expected allocation failure must not be latched as the thread's last
    // error: check() is what reset()/initialize() probe with.
    REQUIRE(dev::check(error));

    // A following allocation, kernel and check() must all be clean.
    const std::vector<float> gate(37, 0.25F), up(37, -1.5F);
    DeviceBuffer<float> device_gate(gate.size());
    DeviceBuffer<float> device_up(up.size());
    DeviceBuffer<float> device_product(up.size());
    device_gate.upload(gate, stream.stream);
    device_up.upload(up, stream.stream);
    dev::silu_mul(device_gate.pointer, device_up.pointer, device_product.pointer, 37, stream.stream);
    std::vector<float> product(up.size(), 0.0F);
    device_product.download(product, stream.stream);
    REQUIRE_NEAR(product[0], static_cast<float>(0.25 / (1.0 + std::exp(-0.25)) * -1.5), 1e-5F);
    REQUIRE(dev::check(error));
    // The failure stays readable as a diagnostic even though check() is clean.
    REQUIRE(dev::last_error().find("cudaMalloc") != std::string::npos);
}

TEST_CASE("Flint device embedding rejects ids at or past the vocabulary without a launch") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::string error;
    REQUIRE(dev::stream_synchronize(stream.stream));
    (void)dev::check(error);  // drain anything an earlier case left behind

    const int vocabulary = 5, hidden = 37;
    std::vector<std::uint16_t> table(static_cast<std::size_t>(vocabulary) * hidden, to_bf16(1.0F));
    DeviceBuffer<std::uint16_t> device_table(table.size());
    DeviceBuffer<float> device_row(hidden);
    device_table.upload(table, stream.stream);
    const std::vector<float> poison(hidden, 7.0F);
    device_row.upload(poison, stream.stream);

    // The id at the vocabulary bound would read a sixth row the table does not
    // have; it is rejected before the kernel launches.
    dev::embedding(device_table.pointer, vocabulary, vocabulary, hidden, device_row.pointer,
                   stream.stream);
    REQUIRE(!dev::check(error));
    REQUIRE(error.find("embedding") != std::string::npos);
    REQUIRE(error.find("outside vocabulary 5") != std::string::npos);
    REQUIRE(dev::last_error().find("embedding") != std::string::npos);
    REQUIRE(dev::check(error));  // a pending rejection is reported exactly once

    std::vector<float> row(hidden, 0.0F);
    device_row.download(row, stream.stream);
    for (const float value : row) REQUIRE(value == 7.0F);  // nothing was written

    // The last real id still reads its row.
    dev::embedding(device_table.pointer, vocabulary, vocabulary - 1, hidden, device_row.pointer,
                   stream.stream);
    REQUIRE(dev::check(error));
    device_row.download(row, stream.stream);
    for (int d = 0; d < hidden; ++d) {
        REQUIRE_NEAR(row[d], bf16_value(table[static_cast<std::size_t>(vocabulary - 1) * hidden + d]),
                     0.0F);
    }
}

TEST_CASE("Flint device availability matches the build and the hardware") {
    if (!dev::available()) {
        // Built without CUDA: no device can be initialized, check() never passes,
        // and no arithmetic entry point computes on the host.
        std::string error;
        REQUIRE(dev::device_count() == 0);
        REQUIRE(!dev::initialize(0, error));
        REQUIRE(!error.empty());
        REQUIRE(!dev::check(error));
        REQUIRE(!dev::last_error().empty());
        return;
    }
    // The CUDA backend is compiled, but this machine may have no visible device
    // or one older than SM75; that is an environment condition, not a failure.
    if (!cuda_device_present()) SKIP("CUDA backend built, but no SM75+ device initialized");
    REQUIRE(dev::device_count() > 0);
    std::string error;
    REQUIRE(dev::initialize(0, error));
    REQUIRE(error.empty());
}

// ------------------------------------------------------- batched prefill ----
TEST_CASE("Flint device BF16 linear_batched matches a loop of linear() across M") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(101);
    // BF16 weights are not always FP16-representable, so the batched BF16
    // projection must stay on the exact FP32 path whatever the selector says.
    const ScopedEnv math("STRATA_FLINT_PREFILL_MATH", "fp16");

    struct Shape {
        int rows;
        int columns;
    };
    // K covers the model widths and a tail that is not a multiple of the
    // 64-wide K tile; N covers partial output tiles.
    for (const Shape shape : {Shape{64, 576}, Shape{37, 37}, Shape{129, 1024}}) {
        std::vector<std::uint16_t> weights(static_cast<std::size_t>(shape.rows) * shape.columns);
        const std::vector<float> raw_weights = random_vector(weights.size(), rng, 0.05F);
        for (std::size_t i = 0; i < weights.size(); ++i) weights[i] = to_bf16(raw_weights[i]);
        DeviceBuffer<std::uint16_t> device_weights(weights.size());
        device_weights.upload(weights, stream.stream);

        const float global_scale = 1.75F;
        const dev::Linear linear{shape.rows, shape.columns, dev::WeightKind::Bf16,
                                 device_weights.pointer, global_scale};
        for (const int m : {1, 7, 64, 256}) {
            const std::vector<float> x =
                random_vector(static_cast<std::size_t>(m) * shape.columns, rng);
            const std::size_t out_count = static_cast<std::size_t>(m) * shape.rows;
            DeviceBuffer<float> device_x(x.size());
            DeviceBuffer<float> batched(out_count);
            DeviceBuffer<float> looped(out_count);
            device_x.upload(x, stream.stream);
            dev::linear_batched(linear, device_x.pointer, batched.pointer, m, stream.stream);
            for (int r = 0; r < m; ++r) {
                dev::linear(linear, device_x.pointer + static_cast<std::size_t>(r) * shape.columns,
                            looped.pointer + static_cast<std::size_t>(r) * shape.rows, stream.stream);
            }
            std::vector<float> y_batched(out_count, 0.0F), y_looped(out_count, 0.0F);
            batched.download(y_batched, stream.stream);
            looped.download(y_looped, stream.stream);
            for (std::size_t i = 0; i < out_count; ++i) {
                REQUIRE_NEAR(y_batched[i], y_looped[i], 1e-4F);
            }
        }
    }
}

TEST_CASE("Flint device NVFP4 linear_batched matches a loop of linear() in both math modes") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(103);

    struct Shape {
        int rows;
        int columns;
    };
    // Fixed 0x3F sub-block scale: the dequantised weight magnitude is bounded by
    // 6 * ue4m3_value(0x3F) = 5.625, which bounds the FP16 activation rounding
    // error from the row norm without dequantising the matrix on the host.
    constexpr float kWeightBound = 5.625F;
    for (const char* mode : {"fp16", "fp32"}) {
        const ScopedEnv math("STRATA_FLINT_PREFILL_MATH", mode);
        const bool fp16 = std::strcmp(mode, "fp16") == 0;
        for (const Shape shape : {Shape{512, 2048}, Shape{64, 64}, Shape{97, 512}}) {
            const std::vector<std::uint8_t> blocks =
                nvfp4_blocks_fixed_scale(shape.rows, shape.columns, rng, 0x3F);
            DeviceBuffer<std::uint8_t> device_blocks(blocks.size());
            device_blocks.upload(blocks, stream.stream);
            const float global_scale = 0.375F;
            const dev::Linear linear = nvfp4_linear(shape.rows, shape.columns,
                                                    device_blocks.pointer, global_scale);
            for (const int m : {1, 7, 64, 256}) {
                const std::vector<float> x =
                    random_vector(static_cast<std::size_t>(m) * shape.columns, rng);
                const std::size_t out_count = static_cast<std::size_t>(m) * shape.rows;
                DeviceBuffer<float> device_x(x.size());
                DeviceBuffer<float> batched(out_count);
                DeviceBuffer<float> looped(out_count);
                device_x.upload(x, stream.stream);
                dev::linear_batched(linear, device_x.pointer, batched.pointer, m, stream.stream);
                for (int r = 0; r < m; ++r) {
                    dev::linear(linear,
                                device_x.pointer + static_cast<std::size_t>(r) * shape.columns,
                                looped.pointer + static_cast<std::size_t>(r) * shape.rows,
                                stream.stream);
                }
                std::vector<float> y_batched(out_count, 0.0F), y_looped(out_count, 0.0F);
                batched.download(y_batched, stream.stream);
                looped.download(y_looped, stream.stream);
                for (int r = 0; r < m; ++r) {
                    double row_norm = 0.0;
                    for (int k = 0; k < shape.columns; ++k) {
                        row_norm += std::fabs(static_cast<double>(
                            x[static_cast<std::size_t>(r) * shape.columns + k]));
                    }
                    for (int n = 0; n < shape.rows; ++n) {
                        const std::size_t at = static_cast<std::size_t>(r) * shape.rows + n;
                        // FP16 activation rounding is bounded by 2^-11 of the
                        // term magnitude; the FP32 path only accumulates in a
                        // different order.
                        const double bound =
                            (fp16 ? 4.0e-3 : 4.0e-6) * kWeightBound * row_norm +
                            1e-4 * (1.0 + std::fabs(static_cast<double>(y_looped[at])));
                        REQUIRE_NEAR(y_batched[at], y_looped[at],
                                     static_cast<float>(bound));
                    }
                }
            }
        }
    }
}

TEST_CASE("Flint device FP16 NVFP4 linear_batched stays finite and accurate for extreme rows") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(107);

    const int rows = 64, columns = 256, m = 8;
    const std::vector<std::uint8_t> blocks = nvfp4_blocks_fixed_scale(rows, columns, rng, 0x3F);
    // Hidden norms around 2e4 and unnormalised down-projection inputs occur in
    // this model, so the FP16 path must scale per row rather than clip.
    const float row_scale[m] = {1.0F, 6.0e4F, 1.0e6F, 3.0e28F,
                                1.0e-3F, 1.0e-20F, 0.0F, -1.0e5F};
    std::vector<float> x(static_cast<std::size_t>(m) * columns);
    for (int r = 0; r < m; ++r) {
        const std::vector<float> row = random_vector(static_cast<std::size_t>(columns), rng);
        for (int k = 0; k < columns; ++k) {
            x[static_cast<std::size_t>(r) * columns + k] = row[k] * row_scale[r];
        }
    }
    DeviceBuffer<std::uint8_t> device_blocks(blocks.size());
    DeviceBuffer<float> device_x(x.size());
    DeviceBuffer<float> fp16_out(static_cast<std::size_t>(m) * rows);
    DeviceBuffer<float> fp32_out(static_cast<std::size_t>(m) * rows);
    device_blocks.upload(blocks, stream.stream);
    device_x.upload(x, stream.stream);
    const dev::Linear linear = nvfp4_linear(rows, columns, device_blocks.pointer, 0.5F);
    {
        const ScopedEnv math("STRATA_FLINT_PREFILL_MATH", "fp32");
        dev::linear_batched(linear, device_x.pointer, fp32_out.pointer, m, stream.stream);
    }
    {
        const ScopedEnv math("STRATA_FLINT_PREFILL_MATH", "fp16");
        dev::linear_batched(linear, device_x.pointer, fp16_out.pointer, m, stream.stream);
    }
    std::vector<float> y32(static_cast<std::size_t>(m) * rows, 0.0F);
    std::vector<float> y16(y32.size(), 0.0F);
    fp32_out.download(y32, stream.stream);
    fp16_out.download(y16, stream.stream);
    for (int r = 0; r < m; ++r) {
        double row_norm = 0.0;
        for (int k = 0; k < columns; ++k) {
            row_norm += std::fabs(static_cast<double>(x[static_cast<std::size_t>(r) * columns + k]));
        }
        for (int n = 0; n < rows; ++n) {
            const std::size_t at = static_cast<std::size_t>(r) * rows + n;
            REQUIRE(std::isfinite(y16[at]));
            REQUIRE(std::isfinite(y32[at]));
            const double bound = 4.0e-3 * 5.625 * row_norm +
                                 1e-4 * (1.0 + std::fabs(static_cast<double>(y32[at])));
            REQUIRE_NEAR(y16[at], y32[at], static_cast<float>(bound));
        }
    }
}

TEST_CASE("Flint device embedding_batched matches embedding() and rejects bad ids") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(109);

    const int vocabulary = 17, hidden = 37, m = 5;
    std::vector<std::uint16_t> table(static_cast<std::size_t>(vocabulary) * hidden);
    const std::vector<float> raw_table = random_vector(table.size(), rng);
    for (std::size_t i = 0; i < table.size(); ++i) table[i] = to_bf16(raw_table[i]);
    const std::vector<int> tokens = {0, 5, 16, 5, 1};
    DeviceBuffer<std::uint16_t> device_table(table.size());
    DeviceBuffer<int> device_tokens(tokens.size());
    DeviceBuffer<float> batched(static_cast<std::size_t>(m) * hidden);
    DeviceBuffer<float> looped(static_cast<std::size_t>(m) * hidden);
    device_table.upload(table, stream.stream);
    device_tokens.upload(tokens, stream.stream);
    dev::embedding_batched(device_table.pointer, vocabulary, device_tokens.pointer, m, hidden,
                           batched.pointer, stream.stream);
    for (int r = 0; r < m; ++r) {
        dev::embedding(device_table.pointer, vocabulary, tokens[static_cast<std::size_t>(r)], hidden,
                       looped.pointer + static_cast<std::size_t>(r) * hidden, stream.stream);
    }
    std::vector<float> y_batched(static_cast<std::size_t>(m) * hidden, 0.0F);
    std::vector<float> y_looped(y_batched.size(), 0.0F);
    batched.download(y_batched, stream.stream);
    looped.download(y_looped, stream.stream);
    for (std::size_t i = 0; i < y_batched.size(); ++i) REQUIRE_NEAR(y_batched[i], y_looped[i], 0.0F);

    // A bad id is rejected before any launch: the output keeps its poison.
    std::string error;
    (void)dev::check(error);  // drain anything an earlier case left behind
    const std::vector<int> bad_tokens = {3, vocabulary};
    DeviceBuffer<int> device_bad(bad_tokens.size());
    DeviceBuffer<float> poisoned(static_cast<std::size_t>(bad_tokens.size()) * hidden);
    const std::vector<float> poison(bad_tokens.size() * hidden, 7.0F);
    device_bad.upload(bad_tokens, stream.stream);
    poisoned.upload(poison, stream.stream);
    dev::embedding_batched(device_table.pointer, vocabulary, device_bad.pointer,
                           static_cast<int>(bad_tokens.size()), hidden, poisoned.pointer,
                           stream.stream);
    REQUIRE(!dev::check(error));
    REQUIRE(error.find("embedding_batched") != std::string::npos);
    REQUIRE(error.find("outside vocabulary 17") != std::string::npos);
    std::vector<float> untouched(poison.size(), 0.0F);
    poisoned.download(untouched, stream.stream);
    for (const float value : untouched) REQUIRE(value == 7.0F);
}

TEST_CASE("Flint device rope_batched rotates each row at position0 + r") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(113);

    const int q_heads = 4, kv_heads = 2, head_dim = 64, m = 12, position0 = 501;
    const std::vector<float> q = random_vector(static_cast<std::size_t>(m) * q_heads * head_dim, rng);
    const std::vector<float> k = random_vector(static_cast<std::size_t>(m) * kv_heads * head_dim, rng);
    DeviceBuffer<float> batched_q(q.size());
    DeviceBuffer<float> batched_k(k.size());
    DeviceBuffer<float> looped_q(q.size());
    DeviceBuffer<float> looped_k(k.size());
    batched_q.upload(q, stream.stream);
    batched_k.upload(k, stream.stream);
    looped_q.upload(q, stream.stream);
    looped_k.upload(k, stream.stream);
    dev::rope_batched(batched_q.pointer, batched_k.pointer, m, q_heads, kv_heads, head_dim,
                      position0, 10000.0F, stream.stream);
    for (int r = 0; r < m; ++r) {
        dev::rope(looped_q.pointer + static_cast<std::size_t>(r) * q_heads * head_dim,
                  looped_k.pointer + static_cast<std::size_t>(r) * kv_heads * head_dim, q_heads,
                  kv_heads, head_dim, position0 + r, 10000.0F, stream.stream);
    }
    std::vector<float> got_q(q.size(), 0.0F), got_k(k.size(), 0.0F);
    std::vector<float> want_q(q.size(), 0.0F), want_k(k.size(), 0.0F);
    batched_q.download(got_q, stream.stream);
    batched_k.download(got_k, stream.stream);
    looped_q.download(want_q, stream.stream);
    looped_k.download(want_k, stream.stream);
    for (std::size_t i = 0; i < q.size(); ++i) REQUIRE_NEAR(got_q[i], want_q[i], 0.0F);
    for (std::size_t i = 0; i < k.size(); ++i) REQUIRE_NEAR(got_k[i], want_k[i], 0.0F);
}

TEST_CASE("Flint device attention_batched equals attention() over ring wraps and window edges") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(127);

    struct Case {
        int q_heads;
        int kv_heads;
        int head_dim;
        int capacity;
        int window;
        int position0;
        int m;
        bool sinks;
    };
    // Sliding window crossing the ring, full attention with capacity exactly
    // position0 + m, a chunk whose capacity is exactly window + m - 1, and a
    // chunk starting at position 0. The 128 cases run the serial op through the
    // split-KV decode kernel while the chunk op stays on the per-head kernel, so
    // they pin the two implementations together at the 2e-5 tolerance rather
    // than bit for bit.
    for (const Case c : {Case{4, 2, 64, 8, 3, 6, 5, true}, Case{4, 2, 64, 10, 0, 4, 6, false},
                         Case{2, 1, 32, 11, 4, 7, 8, true}, Case{2, 1, 32, 16, 0, 0, 9, false},
                         Case{8, 2, 128, 12, 5, 6, 5, true}, Case{4, 2, 128, 64, 0, 40, 8, false}}) {
        const std::size_t cache_count =
            static_cast<std::size_t>(c.kv_heads) * c.capacity * c.head_dim;
        std::vector<std::uint16_t> zero_cache(cache_count, 0);
        DeviceBuffer<std::uint16_t> serial_k(cache_count), serial_v(cache_count);
        DeviceBuffer<std::uint16_t> batch_k(cache_count), batch_v(cache_count);
        serial_k.upload(zero_cache, stream.stream);
        serial_v.upload(zero_cache, stream.stream);
        batch_k.upload(zero_cache, stream.stream);
        batch_v.upload(zero_cache, stream.stream);

        std::vector<std::uint16_t> sinks(static_cast<std::size_t>(c.q_heads), 0);
        if (c.sinks) {
            const std::vector<float> raw_sinks = random_vector(sinks.size(), rng, 1.5F);
            for (std::size_t i = 0; i < sinks.size(); ++i) sinks[i] = to_bf16(raw_sinks[i]);
        }
        DeviceBuffer<std::uint16_t> device_sinks(sinks.size());
        device_sinks.upload(sinks, stream.stream);
        const std::uint16_t* sink_pointer = c.sinks ? device_sinks.pointer : nullptr;

        const std::size_t q_count = static_cast<std::size_t>(c.q_heads) * c.head_dim;
        const std::size_t kv_count = static_cast<std::size_t>(c.kv_heads) * c.head_dim;
        DeviceBuffer<float> device_q(q_count), device_k(kv_count), device_v(kv_count);
        DeviceBuffer<float> out(q_count);
        AttentionScratch scratch(c.q_heads, c.kv_heads, stream.stream);

        // Warm every ring identically on both cache pairs, with the serial op.
        for (int position = 0; position < c.position0; ++position) {
            const std::vector<float> q = random_vector(q_count, rng, 0.5F);
            const std::vector<float> k = random_vector(kv_count, rng, 0.5F);
            const std::vector<float> v = random_vector(kv_count, rng, 0.5F);
            device_q.upload(q, stream.stream);
            device_k.upload(k, stream.stream);
            device_v.upload(v, stream.stream);
            dev::attention(device_q.pointer, device_k.pointer, device_v.pointer, sink_pointer,
                           serial_k.pointer, serial_v.pointer, c.q_heads, c.kv_heads, c.head_dim,
                           position, c.capacity, c.window, out.pointer, scratch.pointer(),
                           stream.stream);
            dev::attention(device_q.pointer, device_k.pointer, device_v.pointer, sink_pointer,
                           batch_k.pointer, batch_v.pointer, c.q_heads, c.kv_heads, c.head_dim,
                           position, c.capacity, c.window, out.pointer, scratch.pointer(),
                           stream.stream);
        }

        // The chunk: serial appends and computes one row at a time, batched
        // appends the whole chunk first and then computes every row.
        const std::vector<float> q_chunk =
            random_vector(static_cast<std::size_t>(c.m) * q_count, rng, 0.5F);
        const std::vector<float> k_chunk =
            random_vector(static_cast<std::size_t>(c.m) * kv_count, rng, 0.5F);
        const std::vector<float> v_chunk =
            random_vector(static_cast<std::size_t>(c.m) * kv_count, rng, 0.5F);
        DeviceBuffer<float> device_q_chunk(q_chunk.size()), device_k_chunk(k_chunk.size()),
            device_v_chunk(v_chunk.size());
        DeviceBuffer<float> serial_out(q_chunk.size()), batch_out(q_chunk.size());
        device_q_chunk.upload(q_chunk, stream.stream);
        device_k_chunk.upload(k_chunk, stream.stream);
        device_v_chunk.upload(v_chunk, stream.stream);

        for (int r = 0; r < c.m; ++r) {
            dev::attention(device_q_chunk.pointer + static_cast<std::size_t>(r) * q_count,
                           device_k_chunk.pointer + static_cast<std::size_t>(r) * kv_count,
                           device_v_chunk.pointer + static_cast<std::size_t>(r) * kv_count,
                           sink_pointer, serial_k.pointer, serial_v.pointer, c.q_heads, c.kv_heads,
                           c.head_dim, c.position0 + r, c.capacity, c.window,
                           serial_out.pointer + static_cast<std::size_t>(r) * q_count,
                           scratch.pointer(), stream.stream);
        }
        dev::attention_batched(device_q_chunk.pointer, device_k_chunk.pointer,
                               device_v_chunk.pointer, sink_pointer, batch_k.pointer,
                               batch_v.pointer, c.q_heads, c.kv_heads, c.head_dim, c.position0,
                               c.m, c.capacity, c.window, batch_out.pointer, stream.stream);
        std::vector<float> y_serial(q_chunk.size(), 0.0F), y_batched(q_chunk.size(), 0.0F);
        serial_out.download(y_serial, stream.stream);
        batch_out.download(y_batched, stream.stream);
        for (std::size_t i = 0; i < y_serial.size(); ++i) {
            REQUIRE_NEAR(y_batched[i], y_serial[i], 2e-5F);
        }
        std::vector<std::uint16_t> cache_serial(cache_count), cache_batched(cache_count);
        serial_k.download(cache_serial, stream.stream);
        batch_k.download(cache_batched, stream.stream);
        REQUIRE(cache_serial == cache_batched);
        serial_v.download(cache_serial, stream.stream);
        batch_v.download(cache_batched, stream.stream);
        REQUIRE(cache_serial == cache_batched);
    }
}

TEST_CASE("Flint device router_topk_batched matches router_topk() per row") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;

    const int m = 6, experts = 24, candidates = 8;
    std::mt19937 rng(131);
    std::vector<float> logits(static_cast<std::size_t>(m) * experts);
    for (int r = 0; r < m; ++r) {
        for (int e = 0; e < experts; ++e) {
            // Quantised values create the ties the low-id rule resolves.
            logits[static_cast<std::size_t>(r) * experts + e] =
                static_cast<float>((static_cast<int>(rng() % 9) - 4)) * 0.5F;
        }
    }
    DeviceBuffer<float> device_logits(logits.size());
    DeviceBuffer<int> batch_ids(static_cast<std::size_t>(m) * candidates);
    DeviceBuffer<float> batch_scores(static_cast<std::size_t>(m) * candidates);
    DeviceBuffer<int> loop_ids(static_cast<std::size_t>(m) * candidates);
    DeviceBuffer<float> loop_scores(static_cast<std::size_t>(m) * candidates);
    device_logits.upload(logits, stream.stream);
    dev::router_topk_batched(device_logits.pointer, m, experts, candidates, batch_ids.pointer,
                             batch_scores.pointer, stream.stream);
    for (int r = 0; r < m; ++r) {
        dev::router_topk(device_logits.pointer + static_cast<std::size_t>(r) * experts, experts,
                         candidates,
                         loop_ids.pointer + static_cast<std::size_t>(r) * candidates,
                         loop_scores.pointer + static_cast<std::size_t>(r) * candidates,
                         stream.stream);
    }
    std::vector<int> ids_batched(static_cast<std::size_t>(m) * candidates, -1);
    std::vector<int> ids_looped(ids_batched.size(), -1);
    std::vector<float> scores_batched(static_cast<std::size_t>(m) * candidates, 0.0F);
    std::vector<float> scores_looped(scores_batched.size(), 0.0F);
    batch_ids.download(ids_batched, stream.stream);
    loop_ids.download(ids_looped, stream.stream);
    batch_scores.download(scores_batched, stream.stream);
    loop_scores.download(scores_looped, stream.stream);
    for (std::size_t i = 0; i < ids_batched.size(); ++i) {
        REQUIRE(ids_batched[i] == ids_looped[i]);
        REQUIRE(scores_batched[i] == scores_looped[i]);
    }
}

TEST_CASE("Flint device gather_rows and scatter_add_rows move and accumulate rows") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(137);

    const int source_rows = 5, r = 4, hidden = 37;
    const std::vector<float> source =
        random_vector(static_cast<std::size_t>(source_rows) * hidden, rng);
    const std::vector<int> rows = {3, 0, 4, 1};
    const std::vector<float> weights = {0.5F, -1.0F, 2.0F, 0.25F};
    const std::vector<float> initial =
        random_vector(static_cast<std::size_t>(source_rows) * hidden, rng, 0.5F);
    DeviceBuffer<float> device_source(source.size());
    DeviceBuffer<int> device_rows(rows.size());
    DeviceBuffer<int> device_rows_again(rows.size());
    DeviceBuffer<float> device_weights(weights.size());
    DeviceBuffer<float> device_destination(initial.size());
    DeviceBuffer<float> device_gathered(static_cast<std::size_t>(r) * hidden);
    device_source.upload(source, stream.stream);
    device_rows.upload(rows, stream.stream);
    device_rows_again.upload(rows, stream.stream);
    device_weights.upload(weights, stream.stream);
    device_destination.upload(initial, stream.stream);

    dev::gather_rows(device_source.pointer, device_rows.pointer, r, hidden,
                     device_gathered.pointer, stream.stream);
    std::vector<float> gathered(static_cast<std::size_t>(r) * hidden, 0.0F);
    device_gathered.download(gathered, stream.stream);
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < hidden; ++j) {
            REQUIRE(gathered[static_cast<std::size_t>(i) * hidden + j] ==
                    source[static_cast<std::size_t>(rows[static_cast<std::size_t>(i)]) * hidden + j]);
        }
    }

    // Two stream-ordered calls exercise the accumulation and the contract's
    // "rows may repeat across calls".
    dev::scatter_add_rows(device_source.pointer, device_rows.pointer, device_weights.pointer, r,
                          hidden, device_destination.pointer, stream.stream);
    dev::scatter_add_rows(device_source.pointer, device_rows_again.pointer,
                          device_weights.pointer, r, hidden, device_destination.pointer,
                          stream.stream);
    std::vector<float> destination(initial.size(), 0.0F);
    device_destination.download(destination, stream.stream);
    std::vector<double> expected(initial.begin(), initial.end());
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < r; ++i) {
            for (int j = 0; j < hidden; ++j) {
                expected[static_cast<std::size_t>(rows[static_cast<std::size_t>(i)]) * hidden + j] +=
                    static_cast<double>(weights[static_cast<std::size_t>(i)]) *
                    source[static_cast<std::size_t>(i) * hidden + j];
            }
        }
    }
    for (std::size_t i = 0; i < destination.size(); ++i) {
        REQUIRE_NEAR(destination[i], static_cast<float>(expected[i]), 2e-6F);
    }
}

TEST_CASE("Flint device rejects batched prefill arguments through check()") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::string error;
    REQUIRE(dev::stream_synchronize(stream.stream));
    (void)dev::check(error);  // drain anything an earlier case left behind

    const int q_heads = 2, kv_heads = 1, head_dim = 32;
    const int capacity = 10, window = 4, position0 = 7, m = 8;  // needs 11 rows
    const std::size_t cache_count = static_cast<std::size_t>(kv_heads) * (window + m - 1) * head_dim;
    const std::size_t q_count = static_cast<std::size_t>(q_heads) * head_dim;
    const std::size_t kv_count = static_cast<std::size_t>(kv_heads) * head_dim;
    const std::vector<std::uint16_t> zero_cache(cache_count, 0);
    DeviceBuffer<std::uint16_t> k_cache(cache_count), v_cache(cache_count);
    DeviceBuffer<float> q(static_cast<std::size_t>(m) * q_count);
    DeviceBuffer<float> kv(static_cast<std::size_t>(m) * kv_count);
    DeviceBuffer<float> out(static_cast<std::size_t>(m) * q_count);
    k_cache.upload(zero_cache, stream.stream);
    v_cache.upload(zero_cache, stream.stream);
    const std::vector<float> q_zeros(static_cast<std::size_t>(m) * q_count, 0.0F);
    const std::vector<float> kv_zeros(static_cast<std::size_t>(m) * kv_count, 0.0F);
    const std::vector<float> poison(static_cast<std::size_t>(m) * q_count, 5.0F);
    q.upload(q_zeros, stream.stream);
    kv.upload(kv_zeros, stream.stream);
    out.upload(poison, stream.stream);

    // A chunk that would overwrite a key its first row still needs is rejected
    // before any launch, and the cache and output are untouched.
    dev::attention_batched(q.pointer, kv.pointer, kv.pointer, nullptr, k_cache.pointer,
                           v_cache.pointer, q_heads, kv_heads, head_dim, position0, m, capacity,
                           window, out.pointer, stream.stream);
    REQUIRE(!dev::check(error));
    REQUIRE(error.find("attention_batched") != std::string::npos);
    REQUIRE(dev::check(error));  // reported exactly once
    std::vector<float> untouched(poison.size(), 0.0F);
    out.download(untouched, stream.stream);
    for (const float value : untouched) REQUIRE(value == 5.0F);
    std::vector<std::uint16_t> cache(cache_count, 1);
    k_cache.download(cache, stream.stream);
    for (const std::uint16_t value : cache) REQUIRE(value == 0);

    // The same chunk fits once capacity covers window + m - 1.
    dev::attention_batched(q.pointer, kv.pointer, kv.pointer, nullptr, k_cache.pointer,
                           v_cache.pointer, q_heads, kv_heads, head_dim, position0, m,
                           window + m - 1, window, out.pointer, stream.stream);
    REQUIRE(dev::check(error));

    // Unknown math selector values are rejected rather than silently changing
    // numerical behaviour.
    {
        const ScopedEnv math("STRATA_FLINT_PREFILL_MATH", "fp64");
        const std::vector<std::uint8_t> blocks(kNvfp4BlockBytes, 0x3F);
        DeviceBuffer<std::uint8_t> device_blocks(blocks.size());
        DeviceBuffer<float> device_x(64), device_y(64);
        device_blocks.upload(blocks, stream.stream);
        dev::linear_batched(nvfp4_linear(1, 64, device_blocks.pointer, 1.0F), device_x.pointer,
                            device_y.pointer, 2, stream.stream);
        REQUIRE(!dev::check(error));
        REQUIRE(error.find("STRATA_FLINT_PREFILL_MATH") != std::string::npos);
    }
}

// ------------------------------------------------- decode fast-path seam ----
namespace {

namespace flint = strata::flint;

static_assert(dev::kTierNone == static_cast<std::uint8_t>(flint::ResidencyTier::None));
static_assert(dev::kTierRam == static_cast<std::uint8_t>(flint::ResidencyTier::Ram));
static_assert(dev::kTierVram == static_cast<std::uint8_t>(flint::ResidencyTier::Vram));
static_assert(dev::kSubstituteOff == static_cast<std::uint8_t>(flint::SubstitutionMode::Off));
static_assert(dev::kSubstituteSsd == static_cast<std::uint8_t>(flint::SubstitutionMode::Ssd));
static_assert(dev::kSubstituteVram == static_cast<std::uint8_t>(flint::SubstitutionMode::Vram));

// Pinned host memory a kernel reads through host_device_pointer().
struct PinnedBuffer {
    void* host{};
    void* device{};
    std::size_t bytes{};

    explicit PinnedBuffer(std::size_t size) : bytes(size) {
        host = dev::host_alloc_pinned(size);
        REQUIRE(host != nullptr);
        device = dev::host_device_pointer(host);
        REQUIRE(device != nullptr);
    }
    ~PinnedBuffer() { dev::host_free_pinned(host); }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
};

std::size_t table_size(int rows, int columns) {
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(columns);
}

template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

std::vector<std::uint16_t> random_bf16(std::size_t n, std::mt19937& rng, float scale) {
    const std::vector<float> raw = random_vector(n, rng, scale);
    std::vector<std::uint16_t> out(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = to_bf16(raw[i]);
    return out;
}

// One expert record laid out like the runtime's arena (gate | up | down).
struct ExpertLayout {
    dev::WeightKind kind{};
    int hidden{};
    int intermediate{};
    std::size_t gate_bytes{};
    std::size_t down_bytes{};
    std::size_t record_bytes{};
};

ExpertLayout expert_layout(dev::WeightKind kind, int hidden, int intermediate) {
    ExpertLayout layout;
    layout.kind = kind;
    layout.hidden = hidden;
    layout.intermediate = intermediate;
    if (kind == dev::WeightKind::Nvfp4) {
        layout.gate_bytes = static_cast<std::size_t>(intermediate) * (hidden / 64) * kNvfp4BlockBytes;
        layout.down_bytes = static_cast<std::size_t>(hidden) * (intermediate / 64) * kNvfp4BlockBytes;
    } else {
        layout.gate_bytes = static_cast<std::size_t>(intermediate) * hidden * 2U;
        layout.down_bytes = layout.gate_bytes;
    }
    layout.record_bytes = 2U * layout.gate_bytes + layout.down_bytes;
    return layout;
}

std::vector<std::uint8_t> random_record(const ExpertLayout& layout, std::mt19937& rng) {
    std::vector<std::uint8_t> record(layout.record_bytes);
    auto fill = [&](std::size_t offset, int rows, int columns) {
        if (layout.kind == dev::WeightKind::Nvfp4) {
            const auto blocks = nvfp4_blocks_fixed_scale(rows, columns, rng, 0x30);
            std::memcpy(record.data() + offset, blocks.data(), blocks.size());
        } else {
            const auto w = random_bf16(static_cast<std::size_t>(rows) * columns, rng,
                                       1.0F / std::sqrt(static_cast<float>(columns)));
            std::memcpy(record.data() + offset, w.data(), w.size() * 2U);
        }
    };
    fill(0, layout.intermediate, layout.hidden);
    fill(layout.gate_bytes, layout.intermediate, layout.hidden);
    fill(2U * layout.gate_bytes, layout.hidden, layout.intermediate);
    return record;
}

dev::ExpertWeights expert_entry(const ExpertLayout& layout, const std::uint8_t* base,
                                std::mt19937& rng) {
    std::uniform_real_distribution<float> scale(0.5F, 1.5F);
    dev::ExpertWeights e;
    e.gate = base;
    e.up = base + layout.gate_bytes;
    e.down = base + 2U * layout.gate_bytes;
    e.gate_scale = layout.kind == dev::WeightKind::Nvfp4 ? scale(rng) : 1.0F;
    e.up_scale = layout.kind == dev::WeightKind::Nvfp4 ? scale(rng) : 1.0F;
    e.down_scale = layout.kind == dev::WeightKind::Nvfp4 ? scale(rng) : 1.0F;
    return e;
}

dev::Linear entry_linear(const ExpertLayout& layout, const void* weight, float scale, bool down) {
    dev::Linear linear;
    linear.rows = down ? layout.hidden : layout.intermediate;
    linear.columns = down ? layout.intermediate : layout.hidden;
    linear.kind = layout.kind;
    linear.weight = weight;
    linear.global_scale = scale;
    return linear;
}

// The decode MoE sequence the runtime ran before the fused kernels: memset,
// per rank gate/up/silu/down/add_scaled, then shared and residual adds.
void unfused_moe(const ExpertLayout& layout, const std::vector<dev::ExpertWeights>& entries,
                 const std::vector<float>& weights, const float* x, const float* shared,
                 float* residual, float* mid, float* gate, float* up, float* out, float* routed,
                 dev::Stream stream) {
    const int hidden = layout.hidden;
    const int intermediate = layout.intermediate;
    REQUIRE(dev::memset_async(routed, 0, static_cast<std::size_t>(hidden) * sizeof(float), stream));
    for (std::size_t r = 0; r < entries.size(); ++r) {
        const auto& e = entries[r];
        float* mid_r = mid + r * static_cast<std::size_t>(intermediate);
        dev::linear(entry_linear(layout, e.gate, e.gate_scale, false), x, gate, stream);
        dev::linear(entry_linear(layout, e.up, e.up_scale, false), x, up, stream);
        dev::silu_mul(gate, up, mid_r, intermediate, stream);
        dev::linear(entry_linear(layout, e.down, e.down_scale, true), mid_r, out, stream);
        dev::add_scaled(out, routed, weights.empty() ? 1.0F : weights[r], hidden, stream);
    }
    if (shared != nullptr) dev::add_scaled(shared, routed, 1.0F, hidden, stream);
    dev::add_scaled(routed, residual, 1.0F, hidden, stream);
}

struct FusedCase {
    dev::WeightKind kind{};
    int hidden{};
    int intermediate{};
    int ranks{};
    bool zero_copy{};
    bool misaligned_x{};
    bool misaligned_weight{};  // BF16 only: rank 1 takes the scalar load path
    bool dense{};              // no rank weights and no shared vector
};

void check_fused_case(const FusedCase& c, std::mt19937& rng) {
    DeviceStream stream;
    const ExpertLayout layout = expert_layout(c.kind, c.hidden, c.intermediate);
    const std::size_t stride = layout.record_bytes + 64U;  // room to misalign a record
    const std::size_t arena_bytes = stride * static_cast<std::size_t>(c.ranks);
    std::vector<std::uint8_t> arena(arena_bytes, 0);
    std::vector<std::size_t> offsets;
    for (int r = 0; r < c.ranks; ++r) {
        std::size_t offset = static_cast<std::size_t>(r) * stride;
        if (c.misaligned_weight && r == 1) offset += 2U;  // one BF16 element
        const auto record = random_record(layout, rng);
        std::memcpy(arena.data() + offset, record.data(), record.size());
        offsets.push_back(offset);
    }
    DeviceBuffer<std::uint8_t> vram(arena_bytes);
    vram.upload(arena, stream.stream);
    std::unique_ptr<PinnedBuffer> pinned;
    const std::uint8_t* base = vram.pointer;
    if (c.zero_copy) {
        pinned = std::make_unique<PinnedBuffer>(arena_bytes);
        std::memcpy(pinned->host, arena.data(), arena_bytes);
        base = static_cast<const std::uint8_t*>(pinned->device);
    }
    std::vector<dev::ExpertWeights> fused_entries, reference_entries;
    for (int r = 0; r < c.ranks; ++r) {
        std::mt19937 scale_rng(static_cast<unsigned>(1000 + r));
        fused_entries.push_back(expert_entry(layout, base + offsets[r], scale_rng));
        std::mt19937 same_rng(static_cast<unsigned>(1000 + r));
        reference_entries.push_back(expert_entry(layout, vram.pointer + offsets[r], same_rng));
    }
    std::vector<float> weights;
    if (!c.dense) {
        std::uniform_real_distribution<float> w(0.05F, 0.4F);
        for (int r = 0; r < c.ranks; ++r) weights.push_back(w(rng));
    }

    const std::size_t x_offset = c.misaligned_x ? 1U : 0U;
    std::vector<float> x(static_cast<std::size_t>(c.hidden) + 4U, 0.0F);
    const auto xv = random_vector(static_cast<std::size_t>(c.hidden), rng, 1.0F);
    std::copy(xv.begin(), xv.end(), x.begin() + static_cast<std::ptrdiff_t>(x_offset));
    const auto shared = random_vector(static_cast<std::size_t>(c.hidden), rng, 1.0F);
    const auto residual = random_vector(static_cast<std::size_t>(c.hidden), rng, 4.0F);

    DeviceBuffer<float> d_x(x.size());
    DeviceBuffer<float> d_shared(shared.size());
    DeviceBuffer<float> d_residual_a(residual.size()), d_residual_b(residual.size());
    const std::size_t mid_size = static_cast<std::size_t>(c.ranks) * c.intermediate;
    DeviceBuffer<float> d_mid_a(mid_size), d_mid_b(mid_size);
    DeviceBuffer<float> d_gate(c.intermediate), d_up(c.intermediate), d_out(c.hidden),
        d_routed(c.hidden);
    DeviceBuffer<float> d_weights(std::max<std::size_t>(1U, weights.size()));
    DeviceBuffer<dev::ExpertWeights> d_entries(fused_entries.size());
    d_x.upload(x, stream.stream);
    d_shared.upload(shared, stream.stream);
    d_residual_a.upload(residual, stream.stream);
    d_residual_b.upload(residual, stream.stream);
    if (!weights.empty()) d_weights.upload(weights, stream.stream);
    d_entries.upload(fused_entries, stream.stream);
    const float* xp = d_x.pointer + x_offset;

    unfused_moe(layout, reference_entries, weights, xp, c.dense ? nullptr : d_shared.pointer,
                d_residual_a.pointer, d_mid_a.pointer, d_gate.pointer, d_up.pointer,
                d_out.pointer, d_routed.pointer, stream.stream);
    dev::moe_gate_up(xp, d_entries.pointer, c.ranks, c.hidden, c.intermediate, c.kind,
                     d_mid_b.pointer, stream.stream);
    dev::moe_down_combine(d_mid_b.pointer, d_entries.pointer,
                          c.dense ? nullptr : d_weights.pointer, c.ranks, c.intermediate,
                          c.hidden, c.kind, c.dense ? nullptr : d_shared.pointer,
                          d_residual_b.pointer, stream.stream);
    std::string error;
    REQUIRE(dev::check(error));
    std::vector<float> mid_a(mid_size), mid_b(mid_size), res_a(residual.size()),
        res_b(residual.size());
    d_mid_a.download(mid_a, stream.stream);
    d_mid_b.download(mid_b, stream.stream);
    d_residual_a.download(res_a, stream.stream);
    d_residual_b.download(res_b, stream.stream);
    REQUIRE(same_bits(mid_a, mid_b));
    REQUIRE(same_bits(res_a, res_b));
    REQUIRE(!same_bits(res_a, residual));  // the experts did contribute
    for (float v : res_b) REQUIRE(std::isfinite(v));
}

}  // namespace

TEST_CASE("Flint device route_experts equals select_routes over ties, protection and tiers") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(101);
    constexpr int kTop = static_cast<int>(flint::kFlintTopK);
    DeviceBuffer<float> d_logits(256);
    DeviceBuffer<int> d_cand_ids(256);
    DeviceBuffer<float> d_cand_scores(256);
    DeviceBuffer<std::uint8_t> d_tiers(256);
    DeviceBuffer<dev::ExpertWeights> d_table(256), d_selected(kTop);
    DeviceBuffer<int> d_ids(kTop);
    DeviceBuffer<float> d_weights(kTop);
    DeviceBuffer<unsigned> d_substitutions(1), d_usage(256);
    REQUIRE(dev::memset_async(d_substitutions.pointer, 0, sizeof(unsigned), stream.stream));
    REQUIRE(dev::memset_async(d_usage.pointer, 0, 256 * sizeof(unsigned), stream.stream));

    std::vector<dev::ExpertWeights> table(256);
    for (int e = 0; e < 256; ++e) {
        // Opaque addresses: route_experts only copies the entries.
        table[e].gate = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x10000 * (e + 1)));
        table[e].up = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x10000 * (e + 1) + 64));
        table[e].down = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x10000 * (e + 1) + 128));
        table[e].gate_scale = 0.5F + static_cast<float>(e);
        table[e].up_scale = 1.5F + static_cast<float>(e);
        table[e].down_scale = 2.5F + static_cast<float>(e);
    }
    d_table.upload(table, stream.stream);

    std::uint64_t expected_substitutions = 0;
    std::vector<unsigned> expected_usage(256, 0U);
    std::uint64_t substituting_trials = 0;
    const int candidate_options[] = {6, 7, 12, 32, 64};
    for (int trial = 0; trial < 600; ++trial) {
        const int experts = trial % 3 == 0 ? 48 : 256;
        std::vector<float> logits(256, 0.0F);
        if (trial % 2 == 0) {
            // Coarse logits: many exactly tied sigmoid scores.
            std::uniform_int_distribution<int> step(-6, 6);
            for (int e = 0; e < experts; ++e) logits[e] = 0.5F * static_cast<float>(step(rng));
        } else {
            const auto v = random_vector(static_cast<std::size_t>(experts), rng, 2.0F);
            std::copy(v.begin(), v.end(), logits.begin());
        }
        std::vector<std::uint8_t> tiers(256, 0);
        std::discrete_distribution<int> tier({2.0, 3.0, 5.0});
        for (int e = 0; e < experts; ++e) tiers[e] = static_cast<std::uint8_t>(tier(rng));
        const auto mode = static_cast<std::uint8_t>(trial % 3);
        const int protect = std::uniform_int_distribution<int>(0, kTop + 1)(rng);
        int candidates = candidate_options[trial % 5];
        if (candidates > experts) candidates = experts;

        d_logits.upload(logits, stream.stream);
        d_tiers.upload(tiers, stream.stream);
        dev::router_topk(d_logits.pointer, experts, candidates, d_cand_ids.pointer,
                         d_cand_scores.pointer, stream.stream);
        dev::RoutePlan plan;
        plan.experts = experts;
        plan.candidates = candidates;
        plan.top_k = kTop;
        plan.substitution = mode;
        plan.protect_ranks = protect;
        plan.tiers = d_tiers.pointer;
        plan.table = d_table.pointer;
        plan.ids = d_ids.pointer;
        plan.weights = d_weights.pointer;
        plan.selected = d_selected.pointer;
        plan.substitutions = d_substitutions.pointer;
        plan.usage = d_usage.pointer;
        dev::route_experts(d_logits.pointer, plan, stream.stream);
        std::string error;
        REQUIRE(dev::check(error));

        std::vector<int> cand_ids(static_cast<std::size_t>(candidates));
        std::vector<float> cand_scores(static_cast<std::size_t>(candidates));
        d_cand_ids.download(cand_ids, stream.stream);
        d_cand_scores.download(cand_scores, stream.stream);
        std::vector<flint::RoutingCandidate> host_candidates;
        for (int i = 0; i < candidates; ++i)
            host_candidates.push_back({static_cast<std::uint32_t>(cand_ids[i]), cand_scores[i]});
        const auto residency = [&](std::uint32_t expert) {
            return static_cast<flint::ResidencyTier>(tiers[expert]);
        };
        const auto expected = flint::select_routes(
            host_candidates, static_cast<flint::SubstitutionMode>(mode),
            static_cast<std::uint32_t>(protect), true, residency);
        if (mode == dev::kSubstituteOff) {
            const auto exact = flint::select_exact_routes(host_candidates);
            REQUIRE(std::memcmp(exact.ids, expected.ids, sizeof(exact.ids)) == 0);
        }

        std::vector<int> ids(kTop);
        std::vector<float> weights(kTop);
        std::vector<dev::ExpertWeights> selected(kTop);
        d_ids.download(ids, stream.stream);
        d_weights.download(weights, stream.stream);
        d_selected.download(selected, stream.stream);
        for (int r = 0; r < kTop; ++r) {
            REQUIRE(ids[r] == static_cast<int>(expected.ids[r]));
            std::uint32_t got = 0, want = 0;
            std::memcpy(&got, &weights[r], 4);
            std::memcpy(&want, &expected.weights[r], 4);
            REQUIRE(got == want);
            const auto& t = table[static_cast<std::size_t>(ids[r])];
            REQUIRE(selected[r].gate == t.gate && selected[r].up == t.up &&
                    selected[r].down == t.down);
            REQUIRE(selected[r].gate_scale == t.gate_scale &&
                    selected[r].up_scale == t.up_scale &&
                    selected[r].down_scale == t.down_scale);
            ++expected_usage[static_cast<std::size_t>(ids[r])];
        }
        expected_substitutions += expected.substitutions;
        if (expected.substitutions != 0) ++substituting_trials;
    }
    REQUIRE(substituting_trials > 50);  // the substitution branch was exercised
    std::vector<unsigned> substitutions(1), usage(256);
    d_substitutions.download(substitutions, stream.stream);
    d_usage.download(usage, stream.stream);
    REQUIRE(substitutions[0] == expected_substitutions);
    REQUIRE(usage == expected_usage);

    // Without a table nothing is gathered; with substitution and no tiers the
    // call is rejected without a launch.
    dev::RoutePlan bare;
    bare.experts = 256;
    bare.candidates = 6;
    bare.top_k = kTop;
    bare.ids = d_ids.pointer;
    bare.weights = d_weights.pointer;
    dev::route_experts(d_logits.pointer, bare, stream.stream);
    std::string error;
    REQUIRE(dev::check(error));
    bare.substitution = dev::kSubstituteVram;
    bare.candidates = 32;
    dev::route_experts(d_logits.pointer, bare, stream.stream);
    REQUIRE(!dev::check(error));
    REQUIRE(error.find("route_experts") != std::string::npos);
    bare.substitution = dev::kSubstituteOff;
    bare.candidates = 5;  // below top_k
    dev::route_experts(d_logits.pointer, bare, stream.stream);
    REQUIRE(!dev::check(error));
}

TEST_CASE("Flint device fused expert FFN is bit-identical to the unfused decode sequence") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    std::mt19937 rng(131);
    // The real NVFP4 shape (hidden 2048, moe_intermediate 512, top-6), from
    // VRAM and zero-copy from pinned RAM.
    check_fused_case({dev::WeightKind::Nvfp4, 2048, 512, 6, false, false, false, false}, rng);
    check_fused_case({dev::WeightKind::Nvfp4, 2048, 512, 6, true, false, false, false}, rng);
    // A misaligned activation takes linear()'s scalar x path.
    check_fused_case({dev::WeightKind::Nvfp4, 256, 128, 3, false, true, false, false}, rng);
    // Shared/dense MLP use: one rank, no weights, no shared vector.
    check_fused_case({dev::WeightKind::Nvfp4, 512, 1024, 1, false, false, false, true}, rng);
    // BF16 with the vectorized path, a misaligned record (scalar path for one
    // rank only) and a misaligned activation.
    check_fused_case({dev::WeightKind::Bf16, 512, 256, 6, false, false, false, false}, rng);
    check_fused_case({dev::WeightKind::Bf16, 512, 256, 6, false, false, true, false}, rng);
    check_fused_case({dev::WeightKind::Bf16, 264, 96, 4, true, true, false, false}, rng);
    check_fused_case({dev::WeightKind::Bf16, 512, 384, 1, false, false, false, true}, rng);
    // Shapes that select 4 and 2 rows per warp in the fused NVFP4 kernels.
    check_fused_case({dev::WeightKind::Nvfp4, 256, 1024, 8, false, false, false, false}, rng);
    check_fused_case({dev::WeightKind::Nvfp4, 1024, 256, 4, false, true, false, false}, rng);

    DeviceStream stream;
    DeviceBuffer<float> buffer(256);
    std::string error;
    dev::moe_gate_up(buffer.pointer, nullptr, 2, 64, 64, dev::WeightKind::Nvfp4, buffer.pointer,
                     stream.stream);
    REQUIRE(!dev::check(error));
    DeviceBuffer<dev::ExpertWeights> entries(1);
    dev::moe_down_combine(buffer.pointer, entries.pointer, nullptr, 1, 96, 64,
                          dev::WeightKind::Nvfp4, nullptr, buffer.pointer, stream.stream);
    REQUIRE(!dev::check(error));
    REQUIRE(error.find("multiple of 64") != std::string::npos);
    dev::moe_gate_up(buffer.pointer, entries.pointer, 9, 64, 64, dev::WeightKind::Bf16,
                     buffer.pointer, stream.stream);
    REQUIRE(!dev::check(error));
}

// ------------------------------------------------ hybrid decode handshake ----
namespace {

// The slot is a cross-ABI mailbox between the decode thread and kernels.
static_assert(alignof(dev::HybridSlot) == 64);
static_assert(offsetof(dev::HybridSlot, ready) == 0);
static_assert(offsetof(dev::HybridSlot, done) == 64);
static_assert(sizeof(dev::HybridSlot) == 256);
static_assert(dev::kHybridTagStride == 64);

// One HybridSlot in pinned mapped memory, aligned to its 64-byte contract.
struct MappedSlot {
    void* base{};
    void* base_device{};
    dev::HybridSlot* host{};
    dev::HybridSlot* device{};

    MappedSlot() {
        base = dev::host_alloc_pinned(sizeof(dev::HybridSlot) + 63U);
        REQUIRE(base != nullptr);
        base_device = dev::host_device_pointer(base);
        REQUIRE(base_device != nullptr);
        const std::size_t pad = static_cast<std::size_t>(
            (64U - (reinterpret_cast<std::uintptr_t>(base) & 63U)) & 63U);
        host = reinterpret_cast<dev::HybridSlot*>(static_cast<std::uint8_t*>(base) + pad);
        device =
            reinterpret_cast<dev::HybridSlot*>(static_cast<std::uint8_t*>(base_device) + pad);
        std::memset(host, 0, sizeof(dev::HybridSlot));
    }
    ~MappedSlot() { dev::host_free_pinned(base); }
    MappedSlot(const MappedSlot&) = delete;
    MappedSlot& operator=(const MappedSlot&) = delete;
};

// Pinned mapped memory a kernel reaches through host_device_pointer().
struct MappedBuffer {
    void* host{};
    void* device{};

    explicit MappedBuffer(std::size_t bytes) {
        host = dev::host_alloc_pinned(bytes);
        REQUIRE(host != nullptr);
        std::memset(host, 0, bytes);
        device = dev::host_device_pointer(host);
        REQUIRE(device != nullptr);
    }
    ~MappedBuffer() { dev::host_free_pinned(host); }
    MappedBuffer(const MappedBuffer&) = delete;
    MappedBuffer& operator=(const MappedBuffer&) = delete;

    float* floats() { return static_cast<float*>(host); }
    float* device_floats() { return static_cast<float*>(device); }
};

// The host responder's side of the protocol: acquire-load ready, read the
// slot fields, release-store done.
std::uint32_t load_acquire(const std::uint32_t& flag) {
    const std::uint32_t value = *reinterpret_cast<const volatile std::uint32_t*>(&flag);
    std::atomic_thread_fence(std::memory_order_acquire);
    return value;
}

void store_release(std::uint32_t& flag, std::uint32_t value) {
    std::atomic_thread_fence(std::memory_order_release);
    *reinterpret_cast<volatile std::uint32_t*>(&flag) = value;
}

// The CPU's answer for one layer in these tests: out[j] = 2 * x[j] + the sum of
// the on-host ranks' route weights. It reads the published fields through the
// slot, so a missing or stale publish changes the answer.
void respond_layer(const dev::HybridSlot* slot, int top_k, const float* x, float* out,
                   int hidden) {
    float beta = 0.0f;
    for (int r = 0; r < top_k; ++r) {
        if (slot->on_host[r] != 0) beta += slot->weights[r];
    }
    for (int j = 0; j < hidden; ++j) out[j] = x[j] * 2.0f + beta;
}

// Joins a responder thread on the way out, including when a REQUIRE throws.
struct ResponderJoiner {
    std::thread& thread;
    std::atomic<bool>& stop;
    ~ResponderJoiner() {
        stop.store(true, std::memory_order_release);
        if (thread.joinable()) thread.join();
    }
};

bool same_entry(const dev::ExpertWeights& a, const dev::ExpertWeights& b) {
    return a.gate == b.gate && a.up == b.up && a.down == b.down && a.gate_scale == b.gate_scale &&
           a.up_scale == b.up_scale && a.down_scale == b.down_scale;
}

}  // namespace

TEST_CASE("Flint device hybrid handshake publishes RAM ranks and adds the host response") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(157);
    const int hidden = 256, experts = 32, top_k = 6, tags = 4;

    // Router order per layer (tag): a mix of RAM-, VRAM- and unloaded experts.
    std::vector<std::uint8_t> tiers(static_cast<std::size_t>(experts), dev::kTierNone);
    for (std::size_t e = 0; e < tiers.size(); ++e)
        tiers[e] = (e % 3 == 0) ? dev::kTierRam : dev::kTierVram;
    std::vector<int> ids(static_cast<std::size_t>(tags) * top_k);
    std::vector<float> weights(ids.size());
    std::vector<bool> on_host(ids.size());
    std::vector<int> host_ranks(static_cast<std::size_t>(tags), 0);
    for (int t = 0; t < tags; ++t) {
        for (int r = 0; r < top_k; ++r) {
            const std::size_t i = static_cast<std::size_t>(t) * top_k + static_cast<std::size_t>(r);
            ids[i] = (t * 2 + r * 5 + 2) % experts;
            weights[i] = 0.1F * static_cast<float>(r + 1) + 0.01F * static_cast<float>(t);
            on_host[i] = tiers[static_cast<std::size_t>(ids[i])] == dev::kTierRam;
            host_ranks[static_cast<std::size_t>(t)] += on_host[i] ? 1 : 0;
        }
        REQUIRE(host_ranks[static_cast<std::size_t>(t)] > 0);
        REQUIRE(host_ranks[static_cast<std::size_t>(t)] < top_k);
    }

    std::vector<dev::ExpertWeights> selected(static_cast<std::size_t>(top_k));
    for (int r = 0; r < top_k; ++r) {
        const auto base = static_cast<std::uintptr_t>(0x10000) * static_cast<std::uintptr_t>(r + 1);
        auto& entry = selected[static_cast<std::size_t>(r)];
        entry.gate = reinterpret_cast<const void*>(base);
        entry.up = reinterpret_cast<const void*>(base + 0x40);
        entry.down = reinterpret_cast<const void*>(base + 0x80);
        entry.gate_scale = 0.5F + static_cast<float>(r);
        entry.up_scale = 1.5F + static_cast<float>(r);
        entry.down_scale = 2.5F + static_cast<float>(r);
    }
    const std::size_t total = static_cast<std::size_t>(tags) * hidden;

    DeviceBuffer<float> d_x(total), d_residual(total);
    DeviceBuffer<int> d_ids(ids.size());
    DeviceBuffer<float> d_weights(weights.size());
    DeviceBuffer<std::uint8_t> d_tiers(experts);
    DeviceBuffer<dev::ExpertWeights> d_selected(top_k), d_gpu(top_k);
    d_ids.upload(ids, stream.stream);
    d_weights.upload(weights, stream.stream);
    d_tiers.upload(tiers, stream.stream);
    d_selected.upload(selected, stream.stream);

    std::vector<std::unique_ptr<MappedSlot>> slots;
    for (int t = 0; t < tags; ++t) slots.push_back(std::make_unique<MappedSlot>());
    MappedBuffer epoch_buffer(sizeof(unsigned)), timeout_buffer(sizeof(unsigned));
    MappedBuffer x_out(total * sizeof(float)), response(total * sizeof(float));
    auto* epoch_host = static_cast<unsigned*>(epoch_buffer.host);
    const auto* epoch_device = static_cast<const unsigned*>(epoch_buffer.device);
    auto* timeout_host = static_cast<unsigned*>(timeout_buffer.host);
    auto* timeout_device = static_cast<unsigned*>(timeout_buffer.device);

    // Structural rejections happen without a launch, like route_experts().
    std::string error;
    dev::hybrid_publish(nullptr, hidden, d_ids.pointer, d_weights.pointer, d_selected.pointer,
                        d_tiers.pointer, top_k, d_gpu.pointer, slots[0]->device, x_out.device_floats(),
                        epoch_device, 0, stream.stream);
    REQUIRE(!dev::check(error));
    REQUIRE(error.find("hybrid_publish") != std::string::npos);
    REQUIRE(slots[0]->host->ready == 0U);
    dev::hybrid_publish(d_x.pointer, hidden, d_ids.pointer, d_weights.pointer, d_selected.pointer,
                        d_tiers.pointer, top_k, d_gpu.pointer, slots[0]->device, x_out.device_floats(),
                        epoch_device, dev::kHybridTagStride, stream.stream);
    REQUIRE(!dev::check(error));
    REQUIRE(error.find("tag") != std::string::npos);
    dev::hybrid_await_add(nullptr, response.device_floats(), epoch_device, 0, d_residual.pointer,
                          hidden, timeout_device, stream.stream);
    REQUIRE(!dev::check(error));
    REQUIRE(error.find("hybrid_await_add") != std::string::npos);
    dev::hybrid_await_add(slots[0]->device, response.device_floats(), epoch_device,
                          dev::kHybridTagStride, d_residual.pointer, hidden, timeout_device,
                          stream.stream);
    REQUIRE(!dev::check(error));
    REQUIRE(error.find("tag") != std::string::npos);
    REQUIRE(dev::stream_synchronize(stream.stream));

    std::vector<float> residual = random_vector(total, rng, 1.5F);
    std::vector<float> expected_residual = residual;
    d_residual.upload(residual, stream.stream);

    std::atomic<unsigned> expected{0};
    std::atomic<unsigned> served{0};
    std::atomic<bool> stop{false};
    std::thread responder([&] {
        unsigned last = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            const unsigned e = expected.load(std::memory_order_acquire);
            if (e == 0 || e == last) {
                std::this_thread::yield();
                continue;
            }
            for (int t = 0; t < tags; ++t) {
                const std::size_t offset = static_cast<std::size_t>(t) * hidden;
                const unsigned seq = e * dev::kHybridTagStride + static_cast<unsigned>(t);
                while (load_acquire(slots[static_cast<std::size_t>(t)]->host->ready) != seq) {
                    if (stop.load(std::memory_order_relaxed)) return;
                }
                respond_layer(slots[static_cast<std::size_t>(t)]->host, top_k,
                              x_out.floats() + offset, response.floats() + offset, hidden);
                store_release(slots[static_cast<std::size_t>(t)]->host->done, seq);
            }
            last = e;
            served.store(e, std::memory_order_release);
        }
    });
    ResponderJoiner joiner{responder, stop};

    for (unsigned e = 1; e <= 3; ++e) {
        const std::vector<float> xv = random_vector(total, rng, 1.0F);
        d_x.upload(xv, stream.stream);
        *epoch_host = e;
        *timeout_host = 0U;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        expected.store(e, std::memory_order_release);
        for (int t = 0; t < tags; ++t) {
            const std::size_t rank0 = static_cast<std::size_t>(t) * top_k;
            const std::size_t offset = static_cast<std::size_t>(t) * hidden;
            const unsigned tag = static_cast<unsigned>(t);
            dev::hybrid_publish(d_x.pointer + offset, hidden, d_ids.pointer + rank0,
                                d_weights.pointer + rank0, d_selected.pointer, d_tiers.pointer,
                                top_k, d_gpu.pointer, slots[static_cast<std::size_t>(t)]->device,
                                x_out.device_floats() + offset, epoch_device, tag, stream.stream);
            dev::hybrid_await_add(slots[static_cast<std::size_t>(t)]->device,
                                  response.device_floats() + offset, epoch_device, tag,
                                  d_residual.pointer + offset, hidden, timeout_device,
                                  stream.stream);
            REQUIRE(dev::stream_synchronize(stream.stream));
            const unsigned seq = e * dev::kHybridTagStride + tag;
            const dev::HybridSlot* slot = slots[static_cast<std::size_t>(t)]->host;
            REQUIRE(slot->ready == seq);
            REQUIRE(slot->done == seq);
            REQUIRE(slot->count == host_ranks[static_cast<std::size_t>(t)]);
            float beta = 0.0f;
            for (int r = 0; r < top_k; ++r) {
                const std::size_t i = rank0 + static_cast<std::size_t>(r);
                REQUIRE(slot->ids[r] == ids[i]);
                REQUIRE(slot->weights[r] == weights[i]);
                REQUIRE(slot->on_host[r] == (on_host[i] ? 1 : 0));
                if (on_host[i]) beta += weights[i];
            }
            // The publish copied this epoch's x, and the answer used it.
            for (int j = 0; j < hidden; ++j) {
                const std::size_t k = offset + static_cast<std::size_t>(j);
                REQUIRE(x_out.floats()[k] == xv[k]);
                REQUIRE(response.floats()[k] == xv[k] * 2.0f + beta);
                expected_residual[k] += response.floats()[k];
            }
            // gpu_selected follows the tier bytes: null for a CPU rank, a copy otherwise.
            std::vector<dev::ExpertWeights> gpu(top_k);
            d_gpu.download(gpu, stream.stream);
            for (int r = 0; r < top_k; ++r) {
                const std::size_t i = rank0 + static_cast<std::size_t>(r);
                const dev::ExpertWeights want =
                    on_host[i] ? dev::ExpertWeights{} : selected[static_cast<std::size_t>(r)];
                REQUIRE(same_entry(gpu[static_cast<std::size_t>(r)], want));
            }
            std::vector<float> got(total);
            d_residual.download(got, stream.stream);
            REQUIRE(same_bits(got, expected_residual));
            REQUIRE(*timeout_host == 0U);
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (served.load(std::memory_order_acquire) != e &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        REQUIRE(served.load(std::memory_order_acquire) == e);
    }
    stop.store(true, std::memory_order_release);
    responder.join();
    REQUIRE(dev::check(error));
}

TEST_CASE("Flint device hybrid handshake graph re-reads the epoch and reports per-layer latency") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(163);
    // The real decode geometry, one slot per MoE layer, the whole layer chain
    // in one graph: every epoch replays the same kernels over new x.
    const int hidden = 2048, experts = 256, top_k = 6, layers = 47, epochs = 4;

    std::vector<int> ids(static_cast<std::size_t>(layers) * top_k);
    std::vector<float> weights(ids.size());
    std::vector<std::uint8_t> tiers(static_cast<std::size_t>(experts));
    for (int e = 0; e < experts; ++e)
        tiers[static_cast<std::size_t>(e)] = (e % 3 == 0) ? dev::kTierRam : dev::kTierVram;
    std::vector<int> on_host(ids.size());
    int host_ranks = 0;
    for (int l = 0; l < layers; ++l) {
        for (int r = 0; r < top_k; ++r) {
            const std::size_t i = static_cast<std::size_t>(l) * top_k + static_cast<std::size_t>(r);
            ids[i] = (l * 7 + r * 13 + 1) % experts;
            weights[i] = 0.05F * static_cast<float>(r + 1) + 0.01F * static_cast<float>(l);
            on_host[i] = tiers[static_cast<std::size_t>(ids[i])] == dev::kTierRam ? 1 : 0;
            host_ranks += on_host[i];
        }
    }
    REQUIRE(host_ranks > 0);
    REQUIRE(host_ranks < layers * top_k);

    const std::size_t total = static_cast<std::size_t>(layers) * hidden;
    std::vector<std::vector<float>> xs;
    for (int e = 0; e < epochs; ++e) xs.push_back(random_vector(total, rng, 1.0F));
    const std::vector<float> residual = random_vector(total, rng, 2.0F);

    DeviceBuffer<float> d_x(total), d_residual(total);
    DeviceBuffer<int> d_ids(ids.size());
    DeviceBuffer<float> d_weights(weights.size());
    DeviceBuffer<std::uint8_t> d_tiers(tiers.size());
    DeviceBuffer<dev::ExpertWeights> d_selected(top_k), d_gpu(top_k);
    d_ids.upload(ids, stream.stream);
    d_weights.upload(weights, stream.stream);
    d_tiers.upload(tiers, stream.stream);
    {
        std::vector<dev::ExpertWeights> dummy(static_cast<std::size_t>(top_k));
        for (int r = 0; r < top_k; ++r) {
            const auto base =
                static_cast<std::uintptr_t>(0x2000) * static_cast<std::uintptr_t>(r + 1);
            dummy[static_cast<std::size_t>(r)].gate = reinterpret_cast<const void*>(base);
            dummy[static_cast<std::size_t>(r)].up = reinterpret_cast<const void*>(base + 0x20);
            dummy[static_cast<std::size_t>(r)].down = reinterpret_cast<const void*>(base + 0x40);
        }
        d_selected.upload(dummy, stream.stream);
    }
    d_residual.upload(residual, stream.stream);

    std::vector<std::unique_ptr<MappedSlot>> slots;
    for (int l = 0; l < layers; ++l) slots.push_back(std::make_unique<MappedSlot>());
    MappedBuffer epoch_buffer(sizeof(unsigned)), timeout_buffer(sizeof(unsigned));
    MappedBuffer x_out(total * sizeof(float)), response(total * sizeof(float));
    auto* epoch_host = static_cast<unsigned*>(epoch_buffer.host);
    const auto* epoch_device = static_cast<const unsigned*>(epoch_buffer.device);
    auto* timeout_host = static_cast<unsigned*>(timeout_buffer.host);
    auto* timeout_device = static_cast<unsigned*>(timeout_buffer.device);

    dev::Graph graph = dev::graph_capture_begin(stream.stream);
    REQUIRE(graph != nullptr);
    for (int l = 0; l < layers; ++l) {
        const unsigned tag = static_cast<unsigned>(l);
        const std::size_t offset = static_cast<std::size_t>(l) * hidden;
        dev::hybrid_publish(d_x.pointer + offset, hidden,
                            d_ids.pointer + static_cast<std::size_t>(l) * top_k,
                            d_weights.pointer + static_cast<std::size_t>(l) * top_k,
                            d_selected.pointer, d_tiers.pointer, top_k, d_gpu.pointer,
                            slots[static_cast<std::size_t>(l)]->device,
                            x_out.device_floats() + offset, epoch_device, tag, stream.stream);
        dev::hybrid_await_add(slots[static_cast<std::size_t>(l)]->device,
                              response.device_floats() + offset, epoch_device, tag,
                              d_residual.pointer + offset, hidden, timeout_device, stream.stream);
    }
    REQUIRE(dev::graph_capture_end(graph));

    std::atomic<unsigned> expected{0};
    std::atomic<unsigned> served{0};
    std::atomic<bool> stop{false};
    std::thread responder([&] {
        unsigned last = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            const unsigned e = expected.load(std::memory_order_acquire);
            if (e == 0 || e == last) {
                std::this_thread::yield();
                continue;
            }
            for (int l = 0; l < layers; ++l) {
                const std::size_t offset = static_cast<std::size_t>(l) * hidden;
                const unsigned seq = e * dev::kHybridTagStride + static_cast<unsigned>(l);
                while (load_acquire(slots[static_cast<std::size_t>(l)]->host->ready) != seq) {
                    if (stop.load(std::memory_order_relaxed)) return;
                }
                respond_layer(slots[static_cast<std::size_t>(l)]->host, top_k,
                              x_out.floats() + offset, response.floats() + offset, hidden);
                store_release(slots[static_cast<std::size_t>(l)]->host->done, seq);
            }
            last = e;
            served.store(e, std::memory_order_release);
        }
    });
    ResponderJoiner joiner{responder, stop};

    dev::Event t0 = dev::event_create(true), t1 = dev::event_create(true);
    REQUIRE(t0 != nullptr);
    REQUIRE(t1 != nullptr);
    std::vector<float> expected_residual = residual;
    double total_ms = 0.0;
    for (unsigned e = 1; e <= epochs; ++e) {
        const std::vector<float>& xv = xs[static_cast<std::size_t>(e - 1)];
        d_x.upload(xv, stream.stream);
        *epoch_host = e;
        *timeout_host = 0U;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        expected.store(e, std::memory_order_release);
        REQUIRE(dev::event_record(t0, stream.stream));
        REQUIRE(dev::graph_launch(graph, stream.stream));
        REQUIRE(dev::event_record(t1, stream.stream));
        REQUIRE(dev::stream_synchronize(stream.stream));
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (served.load(std::memory_order_acquire) != e &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        REQUIRE(served.load(std::memory_order_acquire) == e);
        REQUIRE(*timeout_host == 0U);  // every layer answered within the 2 s cap
        const float ms = dev::event_elapsed_ms(t0, t1);
        REQUIRE(ms > 0.0F);
        total_ms += static_cast<double>(ms);

        // The replayed graph read this epoch's x: the mapped copies follow it.
        for (std::size_t j = 0; j < total; ++j) REQUIRE(x_out.floats()[j] == xv[j]);
        // ... and the residual accumulated exactly the responder's answer.
        for (int l = 0; l < layers; ++l) {
            float beta = 0.0f;
            for (int r = 0; r < top_k; ++r) {
                const std::size_t i =
                    static_cast<std::size_t>(l) * top_k + static_cast<std::size_t>(r);
                if (on_host[i] != 0) beta += weights[i];
            }
            const std::size_t offset = static_cast<std::size_t>(l) * hidden;
            for (int j = 0; j < hidden; ++j)
                expected_residual[offset + static_cast<std::size_t>(j)] +=
                    xv[offset + static_cast<std::size_t>(j)] * 2.0f + beta;
        }
        std::vector<float> got(total);
        d_residual.download(got, stream.stream);
        REQUIRE(same_bits(got, expected_residual));
    }
    stop.store(true, std::memory_order_release);
    responder.join();
    dev::event_destroy(t0);
    dev::event_destroy(t1);
    dev::graph_destroy(graph);
    std::string error;
    REQUIRE(dev::check(error));

    const double per_token_ms = total_ms / static_cast<double>(epochs);
    std::cout << "[hybrid] " << layers << " layers, " << epochs << " graph replays: "
              << per_token_ms << " ms/token, " << per_token_ms * 1000.0 / layers
              << " us per layer round trip\n";
}

TEST_CASE("Flint device hybrid await times out without a response") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(167);
    const int hidden = 64;
    const std::vector<float> residual = random_vector(hidden, rng, 3.0F);
    const std::vector<float> response = random_vector(hidden, rng, 2.0F);
    DeviceBuffer<float> d_residual(hidden);
    d_residual.upload(residual, stream.stream);

    MappedSlot slot;
    MappedBuffer epoch_buffer(sizeof(unsigned)), timeout_buffer(sizeof(unsigned));
    MappedBuffer response_buffer(static_cast<std::size_t>(hidden) * sizeof(float));
    std::memcpy(response_buffer.host, response.data(), static_cast<std::size_t>(hidden) * sizeof(float));
    auto* epoch_host = static_cast<unsigned*>(epoch_buffer.host);
    const auto* epoch_device = static_cast<const unsigned*>(epoch_buffer.device);
    auto* timeout_host = static_cast<unsigned*>(timeout_buffer.host);
    auto* timeout_device = static_cast<unsigned*>(timeout_buffer.device);

    const unsigned tag = 3;
    *epoch_host = 5;
    const unsigned seq = 5 * dev::kHybridTagStride + tag;
    slot.host->done = seq + 1;  // a stale answer for a different sequence
    *timeout_host = 0;

    const auto start = std::chrono::steady_clock::now();
    dev::hybrid_await_add(slot.device, response_buffer.device_floats(), epoch_device, tag,
                          d_residual.pointer, hidden, timeout_device, stream.stream);
    REQUIRE(dev::stream_synchronize(stream.stream));
    const auto waited = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start);
    REQUIRE(*timeout_host == 1U);
    REQUIRE(waited.count() >= 1000);  // ~2 s of %globaltimer, not an early return
    REQUIRE(waited.count() < 60000);
    std::vector<float> got(hidden);
    d_residual.download(got, stream.stream);
    REQUIRE(same_bits(got, residual));  // nothing was added

    // The sequence still applies once the host answers it exactly.
    slot.host->done = seq;
    *timeout_host = 0;
    dev::hybrid_await_add(slot.device, response_buffer.device_floats(), epoch_device, tag,
                          d_residual.pointer, hidden, timeout_device, stream.stream);
    REQUIRE(dev::stream_synchronize(stream.stream));
    REQUIRE(*timeout_host == 0U);
    std::vector<float> expected = residual;
    for (int j = 0; j < hidden; ++j) expected[static_cast<std::size_t>(j)] += response[j];
    d_residual.download(got, stream.stream);
    REQUIRE(same_bits(got, expected));

    std::string error;
    REQUIRE(dev::check(error));
}

TEST_CASE("Flint device fused expert FFN skips null ranks without changing live results") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(173);
    const int hidden = 128, intermediate = 128, ranks = 4;
    const std::vector<int> live_ranks{0, 2};

    const ExpertLayout layout = expert_layout(dev::WeightKind::Nvfp4, hidden, intermediate);
    std::vector<std::uint8_t> arena(layout.record_bytes * live_ranks.size());
    for (std::size_t k = 0; k < live_ranks.size(); ++k) {
        const auto record = random_record(layout, rng);
        std::memcpy(arena.data() + k * layout.record_bytes, record.data(), record.size());
    }
    DeviceBuffer<std::uint8_t> d_arena(arena.size());
    d_arena.upload(arena, stream.stream);

    std::vector<dev::ExpertWeights> full(static_cast<std::size_t>(ranks)), live;
    for (auto& entry : full) entry = dev::ExpertWeights{};  // all-null: the CPU owns them
    for (std::size_t k = 0; k < live_ranks.size(); ++k) {
        std::mt19937 scale_rng(static_cast<unsigned>(500 + k));
        const dev::ExpertWeights entry =
            expert_entry(layout, d_arena.pointer + k * layout.record_bytes, scale_rng);
        full[static_cast<std::size_t>(live_ranks[k])] = entry;
        live.push_back(entry);
    }
    DeviceBuffer<dev::ExpertWeights> d_full(full.size()), d_live(live.size());
    d_full.upload(full, stream.stream);
    d_live.upload(live, stream.stream);
    // Weights of a skipped rank are never read (7 and -55 would show up).
    const std::vector<float> full_weights{0.9F, 7.0F, 0.4F, -55.0F};
    const std::vector<float> live_weights{full_weights[0], full_weights[2]};
    DeviceBuffer<float> d_full_weights(full_weights.size()), d_live_weights(live_weights.size());
    d_full_weights.upload(full_weights, stream.stream);
    d_live_weights.upload(live_weights, stream.stream);

    const std::vector<float> xv = random_vector(hidden, rng, 1.0F);
    const std::vector<float> shared = random_vector(hidden, rng, 1.0F);
    const std::vector<float> residual = random_vector(hidden, rng, 2.0F);
    DeviceBuffer<float> d_x(hidden), d_shared(hidden);
    d_x.upload(xv, stream.stream);
    d_shared.upload(shared, stream.stream);

    const float sentinel = 777.0F;
    std::vector<float> sentinel_mid(static_cast<std::size_t>(ranks) * intermediate, sentinel);
    DeviceBuffer<float> d_mid_full(sentinel_mid.size()), d_mid_live(live.size() * intermediate),
        d_mid_probe(sentinel_mid.size());
    d_mid_probe.upload(sentinel_mid, stream.stream);
    DeviceBuffer<float> d_residual_full(hidden), d_residual_live(hidden);
    d_residual_full.upload(residual, stream.stream);
    d_residual_live.upload(residual, stream.stream);

    dev::moe_gate_up(d_x.pointer, d_full.pointer, ranks, hidden, intermediate,
                     dev::WeightKind::Nvfp4, d_mid_full.pointer, stream.stream);
    dev::moe_down_combine(d_mid_full.pointer, d_full.pointer, d_full_weights.pointer, ranks,
                          intermediate, hidden, dev::WeightKind::Nvfp4, d_shared.pointer,
                          d_residual_full.pointer, stream.stream);
    dev::moe_gate_up(d_x.pointer, d_live.pointer, static_cast<int>(live.size()), hidden,
                     intermediate, dev::WeightKind::Nvfp4, d_mid_live.pointer, stream.stream);
    dev::moe_down_combine(d_mid_live.pointer, d_live.pointer, d_live_weights.pointer,
                          static_cast<int>(live.size()), intermediate, hidden,
                          dev::WeightKind::Nvfp4, d_shared.pointer, d_residual_live.pointer,
                          stream.stream);
    // A gate_up() over the full set with only the live ranks' rows pre-filled:
    // the skipped ranks must stay untouched.
    dev::moe_gate_up(d_x.pointer, d_full.pointer, ranks, hidden, intermediate,
                     dev::WeightKind::Nvfp4, d_mid_probe.pointer, stream.stream);
    std::string error;
    REQUIRE(dev::check(error));

    std::vector<float> mid_full(sentinel_mid.size()), mid_live(live.size() * intermediate),
        mid_probe(sentinel_mid.size());
    d_mid_full.download(mid_full, stream.stream);
    d_mid_live.download(mid_live, stream.stream);
    d_mid_probe.download(mid_probe, stream.stream);
    for (std::size_t k = 0; k < live_ranks.size(); ++k) {
        const std::size_t rank = static_cast<std::size_t>(live_ranks[k]);
        for (int i = 0; i < intermediate; ++i) {
            const float from_live = mid_live[k * intermediate + static_cast<std::size_t>(i)];
            REQUIRE(mid_full[rank * intermediate + static_cast<std::size_t>(i)] == from_live);
            REQUIRE(mid_probe[rank * intermediate + static_cast<std::size_t>(i)] == from_live);
        }
    }
    for (int r = 0; r < ranks; ++r) {
        if (r == live_ranks[0] || r == live_ranks[1]) continue;
        for (int i = 0; i < intermediate; ++i)
            REQUIRE(mid_probe[static_cast<std::size_t>(r) * intermediate +
                              static_cast<std::size_t>(i)] == sentinel);
    }
    std::vector<float> res_full(hidden), res_live(hidden);
    d_residual_full.download(res_full, stream.stream);
    d_residual_live.download(res_live, stream.stream);
    REQUIRE(same_bits(res_full, res_live));
    REQUIRE(!same_bits(res_full, residual));  // the live ranks did contribute

    // Zero live ranks: shared plus residual, and no mid row is read at all.
    std::vector<dev::ExpertWeights> none(static_cast<std::size_t>(ranks));
    DeviceBuffer<dev::ExpertWeights> d_none(none.size());
    d_none.upload(none, stream.stream);
    DeviceBuffer<float> d_mid_zero(sentinel_mid.size()), d_residual_zero(hidden);
    d_mid_zero.upload(sentinel_mid, stream.stream);
    d_residual_zero.upload(residual, stream.stream);
    dev::moe_gate_up(d_x.pointer, d_none.pointer, ranks, hidden, intermediate,
                     dev::WeightKind::Nvfp4, d_mid_zero.pointer, stream.stream);
    dev::moe_down_combine(d_mid_zero.pointer, d_none.pointer, d_full_weights.pointer, ranks,
                          intermediate, hidden, dev::WeightKind::Nvfp4, d_shared.pointer,
                          d_residual_zero.pointer, stream.stream);
    REQUIRE(dev::check(error));
    std::vector<float> mid_zero(sentinel_mid.size()), res_zero(hidden);
    d_mid_zero.download(mid_zero, stream.stream);
    d_residual_zero.download(res_zero, stream.stream);
    REQUIRE(same_bits(mid_zero, sentinel_mid));
    for (int j = 0; j < hidden; ++j)
        REQUIRE(res_zero[static_cast<std::size_t>(j)] ==
                residual[static_cast<std::size_t>(j)] + shared[static_cast<std::size_t>(j)]);
    REQUIRE(!same_bits(res_zero, residual));
}

TEST_CASE("Flint device linear_add accumulates the residual exactly like linear + add_scaled") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(43);

    struct Shape {
        int rows;
        int columns;
    };
    // The decode o projection (2048x4096 selects the 2-row warp), a shape with a
    // non-zero row tail in the 4-row warp path, k/v-shaped 512-row matrices and
    // the smallest legal width. The residual is a full random vector each time,
    // so a fused add that skipped or double-counted a row would show.
    for (const Shape shape : {Shape{2048, 4096}, Shape{4097, 64}, Shape{512, 2048},
                              Shape{3, 128}}) {
        const std::vector<std::uint8_t> blocks = random_nvfp4_blocks(shape.rows, shape.columns, rng);
        DeviceBuffer<std::uint8_t> device_blocks(blocks.size());
        device_blocks.upload(blocks, stream.stream);
        // x at +1 float takes the scalar staging path; the aligned case takes
        // the float4 one.
        for (const bool misaligned : {false, true}) {
            const auto xv = random_vector(static_cast<std::size_t>(shape.columns) + 4U, rng);
            DeviceBuffer<float> device_x(xv.size());
            device_x.upload(xv, stream.stream);
            const float* x = device_x.pointer + (misaligned ? 1 : 0);
            const auto residual = random_vector(static_cast<std::size_t>(shape.rows), rng);
            DeviceBuffer<float> pair_residual(residual.size()), fused_residual(residual.size());
            pair_residual.upload(residual, stream.stream);
            fused_residual.upload(residual, stream.stream);
            DeviceBuffer<float> projection(static_cast<std::size_t>(shape.rows));

            const dev::Linear w = nvfp4_linear(shape.rows, shape.columns, device_blocks.pointer,
                                               0.75F);
            dev::linear(w, x, projection.pointer, stream.stream);
            dev::add_scaled(projection.pointer, pair_residual.pointer, 1.0F, shape.rows,
                            stream.stream);
            dev::linear_add(w, x, fused_residual.pointer, stream.stream);
            std::string error;
            REQUIRE(dev::check(error));
            std::vector<float> a(residual.size()), b(residual.size());
            pair_residual.download(a, stream.stream);
            fused_residual.download(b, stream.stream);
            REQUIRE(same_bits(a, b));
        }
    }
    // The same contract on the BF16 load path, aligned and misaligned.
    {
        const int rows = 130, columns = 256;
        const auto weights = random_bf16(static_cast<std::size_t>(rows) * columns, rng, 0.1F);
        const auto xv = random_vector(static_cast<std::size_t>(columns) + 4U, rng);
        const auto residual = random_vector(static_cast<std::size_t>(rows), rng);
        DeviceBuffer<std::uint16_t> device_w(weights.size());
        DeviceBuffer<float> device_x(xv.size()), pair(static_cast<std::size_t>(rows)),
            fused(static_cast<std::size_t>(rows)), projection(static_cast<std::size_t>(rows));
        device_w.upload(weights, stream.stream);
        device_x.upload(xv, stream.stream);
        pair.upload(residual, stream.stream);
        fused.upload(residual, stream.stream);
        const dev::Linear w{rows, columns, dev::WeightKind::Bf16, device_w.pointer, 1.0F};
        for (const bool misaligned : {false, true}) {
            const float* x = device_x.pointer + (misaligned ? 1 : 0);
            dev::linear(w, x, projection.pointer, stream.stream);
            dev::add_scaled(projection.pointer, pair.pointer, 1.0F, rows, stream.stream);
            dev::linear_add(w, x, fused.pointer, stream.stream);
            std::string error;
            REQUIRE(dev::check(error));
            std::vector<float> a(static_cast<std::size_t>(rows)), b(a.size());
            pair.download(a, stream.stream);
            fused.download(b, stream.stream);
            REQUIRE(same_bits(a, b));
        }
    }
}

TEST_CASE("Flint device linear_group is bit-identical to separate linear() calls") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(137);
    const int columns = 256;
    const auto w0 = random_bf16(96U * columns, rng, 0.1F);
    const auto w1 = random_nvfp4_blocks(64, columns, rng);
    const auto w2 = random_bf16(40U * columns + 1U, rng, 0.1F);  // used at +1: scalar path
    const auto w3 = random_nvfp4_blocks(33, columns, rng);
    DeviceBuffer<std::uint16_t> d0(w0.size()), d2(w2.size());
    DeviceBuffer<std::uint8_t> d1(w1.size()), d3(w3.size());
    d0.upload(w0, stream.stream);
    d1.upload(w1, stream.stream);
    d2.upload(w2, stream.stream);
    d3.upload(w3, stream.stream);
    dev::Linear group[4];
    group[0] = {96, columns, dev::WeightKind::Bf16, d0.pointer, 1.0F};
    group[1] = nvfp4_linear(64, columns, d1.pointer, 0.75F);
    group[2] = {40, columns, dev::WeightKind::Bf16, d2.pointer + 1, 1.0F};
    group[3] = nvfp4_linear(33, columns, d3.pointer, 1.25F);
    const int rows[4] = {96, 64, 40, 33};
    for (const bool misaligned : {false, true}) {
        const auto xv = random_vector(columns + 4U, rng);
        DeviceBuffer<float> d_x(xv.size());
        d_x.upload(xv, stream.stream);
        const float* x = d_x.pointer + (misaligned ? 1 : 0);
        DeviceBuffer<float> a0(96), a1(64), a2(40), a3(33), b0(96), b1(64), b2(40), b3(33);
        float* a[4] = {a0.pointer, a1.pointer, a2.pointer, a3.pointer};
        float* b[4] = {b0.pointer, b1.pointer, b2.pointer, b3.pointer};
        for (int i = 0; i < 4; ++i) dev::linear(group[i], x, a[i], stream.stream);
        dev::linear_group(group, b, 4, x, stream.stream);
        std::string error;
        REQUIRE(dev::check(error));
        for (int i = 0; i < 4; ++i) {
            std::vector<float> ya(static_cast<std::size_t>(rows[i])), yb(ya.size());
            REQUIRE(dev::copy_d2h(ya.data(), a[i], ya.size() * 4U, stream.stream));
            REQUIRE(dev::copy_d2h(yb.data(), b[i], yb.size() * 4U, stream.stream));
            REQUIRE(dev::stream_synchronize(stream.stream));
            REQUIRE(same_bits(ya, yb));
        }
    }
    // Tall NVFP4 matrices take linear()'s multi-row warps (2 and 4 rows, with a
    // partial last warp); every row must still equal the one-row-per-warp path.
    for (const int tall : {1030, 2050, 4097}) {
        const auto w = random_nvfp4_blocks(tall, columns, rng);
        DeviceBuffer<std::uint8_t> d_w(w.size());
        d_w.upload(w, stream.stream);
        const auto xv = random_vector(columns, rng);
        DeviceBuffer<float> d_x(xv.size()), ya(static_cast<std::size_t>(tall)),
            yb(static_cast<std::size_t>(tall));
        d_x.upload(xv, stream.stream);
        const dev::Linear tall_linear = nvfp4_linear(tall, columns, d_w.pointer, 0.5F);
        float* single[1] = {yb.pointer};
        dev::linear(tall_linear, d_x.pointer, ya.pointer, stream.stream);
        dev::linear_group(&tall_linear, single, 1, d_x.pointer, stream.stream);
        std::vector<float> a(static_cast<std::size_t>(tall)), b(a.size());
        ya.download(a, stream.stream);
        yb.download(b, stream.stream);
        REQUIRE(same_bits(a, b));
    }
    DeviceBuffer<float> out(96);
    float* outputs[1] = {out.pointer};
    dev::Linear bad = nvfp4_linear(4, 96, d1.pointer, 1.0F);
    dev::linear_group(&bad, outputs, 1, out.pointer, stream.stream);
    std::string error;
    REQUIRE(!dev::check(error));
    REQUIRE(error.find("linear_group") != std::string::npos);
}

TEST_CASE("Flint device position-from-memory kernels equal the host-scalar kernels") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(139);
    std::string error;

    // embedding_token, including the NaN fill for an id outside the table.
    const int vocabulary = 50, hidden = 72;
    const auto table = random_bf16(static_cast<std::size_t>(vocabulary) * hidden, rng, 1.0F);
    DeviceBuffer<std::uint16_t> d_table(table.size());
    d_table.upload(table, stream.stream);
    DeviceBuffer<int> d_scalar(1);
    DeviceBuffer<float> e_a(hidden), e_b(hidden);
    for (const int token : {0, 17, vocabulary - 1}) {
        d_scalar.upload(std::vector<int>{token}, stream.stream);
        dev::embedding(d_table.pointer, vocabulary, token, hidden, e_a.pointer, stream.stream);
        dev::embedding_token(d_table.pointer, vocabulary, d_scalar.pointer, hidden, e_b.pointer,
                             stream.stream);
        std::vector<float> a(hidden), b(hidden);
        e_a.download(a, stream.stream);
        e_b.download(b, stream.stream);
        REQUIRE(same_bits(a, b));
    }
    d_scalar.upload(std::vector<int>{vocabulary}, stream.stream);
    dev::embedding_token(d_table.pointer, vocabulary, d_scalar.pointer, hidden, e_b.pointer,
                         stream.stream);
    std::vector<float> nan_row(hidden);
    e_b.download(nan_row, stream.stream);
    for (float v : nan_row) REQUIRE(std::isnan(v));
    REQUIRE(dev::check(error));

    // rope_position at short and long positions; a negative one is a no-op.
    const int q_heads = 8, kv_heads = 2, head_dim = 128;
    const auto q = random_vector(static_cast<std::size_t>(q_heads) * head_dim, rng);
    const auto k = random_vector(static_cast<std::size_t>(kv_heads) * head_dim, rng);
    DeviceBuffer<float> qa(q.size()), ka(k.size()), qb(q.size()), kb(k.size());
    for (const int position : {0, 1, 513, 32767, 262143, -1}) {
        qa.upload(q, stream.stream);
        ka.upload(k, stream.stream);
        qb.upload(q, stream.stream);
        kb.upload(k, stream.stream);
        d_scalar.upload(std::vector<int>{position}, stream.stream);
        if (position >= 0)
            dev::rope(qa.pointer, ka.pointer, q_heads, kv_heads, head_dim, position, 10000.0F,
                      stream.stream);
        dev::rope_position(qb.pointer, kb.pointer, q_heads, kv_heads, head_dim, d_scalar.pointer,
                           10000.0F, stream.stream);
        std::vector<float> a(q.size()), b(q.size()), c(k.size()), d(k.size());
        qa.download(a, stream.stream);
        qb.download(b, stream.stream);
        ka.download(c, stream.stream);
        kb.download(d, stream.stream);
        REQUIRE(same_bits(a, b));
        REQUIRE(same_bits(c, d));
        if (position < 0) REQUIRE(same_bits(b, q));
    }
    REQUIRE(dev::check(error));

    // attention_position over a wrapping sliding ring and a full-attention
    // cache, token by token, against attention() on a second cache pair.
    struct Ring {
        int capacity;
        int window;
    };
    for (const Ring ring : {Ring{8, 5}, Ring{40, 0}}) {
        const std::size_t cache = static_cast<std::size_t>(kv_heads) * ring.capacity * head_dim;
        DeviceBuffer<std::uint16_t> kc_a(cache), vc_a(cache), kc_b(cache), vc_b(cache);
        REQUIRE(dev::memset_async(kc_a.pointer, 0, cache * 2U, stream.stream));
        REQUIRE(dev::memset_async(vc_a.pointer, 0, cache * 2U, stream.stream));
        REQUIRE(dev::memset_async(kc_b.pointer, 0, cache * 2U, stream.stream));
        REQUIRE(dev::memset_async(vc_b.pointer, 0, cache * 2U, stream.stream));
        const auto sinks = random_bf16(q_heads, rng, 1.0F);
        DeviceBuffer<std::uint16_t> d_sinks(sinks.size());
        d_sinks.upload(sinks, stream.stream);
        DeviceBuffer<float> dq(q.size()), dk(k.size()), dv(k.size()), out_a(q.size()),
            out_b(q.size());
        AttentionScratch scratch(q_heads, kv_heads, stream.stream);
        for (int position = 0; position < 30; ++position) {
            dq.upload(random_vector(q.size(), rng), stream.stream);
            dk.upload(random_vector(k.size(), rng), stream.stream);
            dv.upload(random_vector(k.size(), rng), stream.stream);
            d_scalar.upload(std::vector<int>{position}, stream.stream);
            dev::attention(dq.pointer, dk.pointer, dv.pointer, d_sinks.pointer, kc_a.pointer,
                           vc_a.pointer, q_heads, kv_heads, head_dim, position, ring.capacity,
                           ring.window, out_a.pointer, scratch.pointer(), stream.stream);
            dev::attention_position(dq.pointer, dk.pointer, dv.pointer, d_sinks.pointer,
                                    kc_b.pointer, vc_b.pointer, q_heads, kv_heads, head_dim,
                                    d_scalar.pointer, ring.capacity, ring.window, out_b.pointer,
                                    scratch.pointer(), stream.stream);
            std::vector<float> a(q.size()), b(q.size());
            out_a.download(a, stream.stream);
            out_b.download(b, stream.stream);
            REQUIRE(same_bits(a, b));
        }
        std::vector<std::uint16_t> ca(cache), cb(cache);
        kc_a.download(ca, stream.stream);
        kc_b.download(cb, stream.stream);
        REQUIRE(ca == cb);
        vc_a.download(ca, stream.stream);
        vc_b.download(cb, stream.stream);
        REQUIRE(ca == cb);
    }
    REQUIRE(dev::check(error));
    DeviceBuffer<float> tiny(16);
    DeviceBuffer<float> workspace(dev::attention_scratch_floats(1, 1));
    dev::attention_position(tiny.pointer, tiny.pointer, tiny.pointer, nullptr, nullptr, nullptr,
                            1, 1, 2, d_scalar.pointer, 4, 0, tiny.pointer, workspace.pointer,
                            stream.stream);
    REQUIRE(!dev::check(error));
}

TEST_CASE("Flint device fused attention prep equals q/k norm + rope + append + attention") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(141);
    const int q_heads = 32, kv_heads = 4, head_dim = 128, capacity = 12, window = 9;
    const float eps = 1e-6F, theta = 10000.0F;
    const std::size_t qn = static_cast<std::size_t>(q_heads) * head_dim;
    const std::size_t kn = static_cast<std::size_t>(kv_heads) * head_dim;
    const std::size_t cache = kn * capacity;
    const auto q_norm = random_bf16(head_dim, rng, 1.0F);
    const auto k_norm = random_bf16(head_dim, rng, 1.0F);
    const auto sinks = random_bf16(q_heads, rng, 1.0F);
    DeviceBuffer<std::uint16_t> d_qn(q_norm.size()), d_kn(k_norm.size()), d_sinks(sinks.size());
    d_qn.upload(q_norm, stream.stream);
    d_kn.upload(k_norm, stream.stream);
    d_sinks.upload(sinks, stream.stream);
    DeviceBuffer<std::uint16_t> kc_a(cache), vc_a(cache), kc_b(cache), vc_b(cache);
    for (auto* c : {&kc_a, &vc_a, &kc_b, &vc_b})
        REQUIRE(dev::memset_async(c->pointer, 0, cache * 2U, stream.stream));
    DeviceBuffer<float> qa(qn), ka(kn), qb(qn), kb(kn), dv(kn), out_a(qn), out_b(qn);
    DeviceBuffer<int> d_position(1);
    AttentionScratch scratch(q_heads, kv_heads, stream.stream);
    for (int position = 0; position < 26; ++position) {
        const bool rope = (position % 3) != 0;  // alternate RoPE and no-RoPE layers
        const auto q = random_vector(qn, rng, 3.0F);
        const auto k = random_vector(kn, rng, 3.0F);
        qa.upload(q, stream.stream);
        qb.upload(q, stream.stream);
        ka.upload(k, stream.stream);
        kb.upload(k, stream.stream);
        dv.upload(random_vector(kn, rng), stream.stream);
        d_position.upload(std::vector<int>{position}, stream.stream);
        dev::rms_norm(qa.pointer, qa.pointer, d_qn.pointer, q_heads, head_dim, eps, stream.stream);
        dev::rms_norm(ka.pointer, ka.pointer, d_kn.pointer, kv_heads, head_dim, eps, stream.stream);
        if (rope)
            dev::rope_position(qa.pointer, ka.pointer, q_heads, kv_heads, head_dim,
                               d_position.pointer, theta, stream.stream);
        dev::attention_position(qa.pointer, ka.pointer, dv.pointer, d_sinks.pointer, kc_a.pointer,
                                vc_a.pointer, q_heads, kv_heads, head_dim, d_position.pointer,
                                capacity, window, out_a.pointer, scratch.pointer(), stream.stream);
        dev::attention_prep_position(qb.pointer, kb.pointer, dv.pointer, d_qn.pointer,
                                     d_kn.pointer, eps, rope ? theta : 0.0F, kc_b.pointer,
                                     vc_b.pointer, q_heads, kv_heads, head_dim,
                                     d_position.pointer, capacity, stream.stream);
        dev::attention_cached_position(qb.pointer, d_sinks.pointer, kc_b.pointer, vc_b.pointer,
                                       q_heads, kv_heads, head_dim, d_position.pointer, capacity,
                                       window, out_b.pointer, scratch.pointer(), stream.stream);
        std::string error;
        REQUIRE(dev::check(error));
        std::vector<float> a(qn), b(qn), c(kn), d(kn);
        qa.download(a, stream.stream);
        qb.download(b, stream.stream);
        REQUIRE(same_bits(a, b));
        ka.download(c, stream.stream);
        kb.download(d, stream.stream);
        REQUIRE(same_bits(c, d));
        out_a.download(a, stream.stream);
        out_b.download(b, stream.stream);
        REQUIRE(same_bits(a, b));
    }
    std::vector<std::uint16_t> ca(cache), cb(cache);
    kc_a.download(ca, stream.stream);
    kc_b.download(cb, stream.stream);
    REQUIRE(ca == cb);
    vc_a.download(ca, stream.stream);
    vc_b.download(cb, stream.stream);
    REQUIRE(ca == cb);
    std::string error;
    dev::attention_prep_position(qb.pointer, kb.pointer, dv.pointer, nullptr, nullptr, eps, 0.0F,
                                 nullptr, vc_b.pointer, q_heads, kv_heads, head_dim,
                                 d_position.pointer, capacity, stream.stream);
    REQUIRE(!dev::check(error));
}

namespace {

// One miniature decode step built only from graph-safe calls: token and
// position come from mapped host memory, attention appends to a ring, and a
// routed MoE layer with fused experts updates the residual. A fork/join through
// a second stream copies the residual out.
struct MiniDecoder {
    static constexpr int kVocab = 40, kHidden = 256, kHeads = 4, kKv = 2, kHeadDim = 64;
    static constexpr int kExperts = 16, kInter = 128, kCapacity = 6, kWindow = 4;
    static constexpr int kQ = kHeads * kHeadDim, kK = kKv * kHeadDim;

    DeviceBuffer<std::uint16_t>& table;
    DeviceBuffer<std::uint16_t>& wq;
    DeviceBuffer<std::uint16_t>& wk;
    DeviceBuffer<std::uint16_t>& wv;
    DeviceBuffer<std::uint16_t>& wo;
    DeviceBuffer<std::uint8_t>& router;
    DeviceBuffer<dev::ExpertWeights>& expert_table;
    const int* token;
    const int* position;

    DeviceBuffer<float> x{kHidden}, q{kQ}, k{kK}, v{kK}, attn{kQ}, proj{kHidden};
    DeviceBuffer<float> logits{kExperts}, weights{6}, mid{6 * kInter}, snapshot{kHidden};
    DeviceBuffer<int> ids{6};
    DeviceBuffer<dev::ExpertWeights> selected{6};
    DeviceBuffer<std::uint16_t> kc{static_cast<std::size_t>(kKv) * kCapacity * kHeadDim};
    DeviceBuffer<std::uint16_t> vc{static_cast<std::size_t>(kKv) * kCapacity * kHeadDim};
    DeviceBuffer<float> scratch{dev::attention_scratch_floats(kHeads, kKv)};

    void reset(dev::Stream s) {
        REQUIRE(dev::memset_async(kc.pointer, 0, kKv * kCapacity * kHeadDim * 2U, s));
        REQUIRE(dev::memset_async(vc.pointer, 0, kKv * kCapacity * kHeadDim * 2U, s));
        REQUIRE(dev::memset_async(scratch.pointer, 0,
                                  dev::attention_scratch_floats(kHeads, kKv) * sizeof(float), s));
    }

    void step(dev::Stream s, dev::Stream side, dev::Event fork, dev::Event join) {
        dev::embedding_token(table.pointer, kVocab, token, kHidden, x.pointer, s);
        const dev::Linear group[3] = {{kQ, kHidden, dev::WeightKind::Bf16, wq.pointer, 1.0F},
                                      {kK, kHidden, dev::WeightKind::Bf16, wk.pointer, 1.0F},
                                      {kK, kHidden, dev::WeightKind::Bf16, wv.pointer, 1.0F}};
        float* outputs[3] = {q.pointer, k.pointer, v.pointer};
        dev::linear_group(group, outputs, 3, x.pointer, s);
        dev::rope_position(q.pointer, k.pointer, kHeads, kKv, kHeadDim, position, 10000.0F, s);
        dev::attention_position(q.pointer, k.pointer, v.pointer, nullptr, kc.pointer, vc.pointer,
                                kHeads, kKv, kHeadDim, position, kCapacity, kWindow,
                                attn.pointer, scratch.pointer, s);
        dev::linear({kHidden, kQ, dev::WeightKind::Bf16, wo.pointer, 1.0F}, attn.pointer,
                     proj.pointer, s);
        dev::add_scaled(proj.pointer, x.pointer, 1.0F, kHidden, s);
        dev::linear(nvfp4_linear(kExperts, kHidden, router.pointer, 1.0F), x.pointer,
                    logits.pointer, s);
        dev::RoutePlan plan;
        plan.experts = kExperts;
        plan.candidates = 6;
        plan.top_k = 6;
        plan.table = expert_table.pointer;
        plan.ids = ids.pointer;
        plan.weights = weights.pointer;
        plan.selected = selected.pointer;
        dev::route_experts(logits.pointer, plan, s);
        dev::moe_gate_up(x.pointer, selected.pointer, 6, kHidden, kInter, dev::WeightKind::Nvfp4,
                         mid.pointer, s);
        dev::moe_down_combine(mid.pointer, selected.pointer, weights.pointer, 6, kInter, kHidden,
                              dev::WeightKind::Nvfp4, nullptr, x.pointer, s);
        REQUIRE(dev::event_record(fork, s));
        REQUIRE(dev::stream_wait_event(side, fork));
        REQUIRE(dev::copy_d2d(snapshot.pointer, x.pointer, kHidden * sizeof(float), side));
        REQUIRE(dev::event_record(join, side));
        REQUIRE(dev::stream_wait_event(s, join));
    }
};

}  // namespace

TEST_CASE("Flint device CUDA graph replay equals direct launches; events order streams") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    using M = MiniDecoder;
    DeviceStream stream, side;
    std::mt19937 rng(149);
    DeviceBuffer<std::uint16_t> table(static_cast<std::size_t>(M::kVocab) * M::kHidden);
    DeviceBuffer<std::uint16_t> wq(static_cast<std::size_t>(M::kQ) * M::kHidden);
    DeviceBuffer<std::uint16_t> wk(static_cast<std::size_t>(M::kK) * M::kHidden);
    DeviceBuffer<std::uint16_t> wv(static_cast<std::size_t>(M::kK) * M::kHidden);
    DeviceBuffer<std::uint16_t> wo(static_cast<std::size_t>(M::kHidden) * M::kQ);
    table.upload(random_bf16(table_size(M::kVocab, M::kHidden), rng, 1.0F), stream.stream);
    wq.upload(random_bf16(table_size(M::kQ, M::kHidden), rng, 0.06F), stream.stream);
    wk.upload(random_bf16(table_size(M::kK, M::kHidden), rng, 0.06F), stream.stream);
    wv.upload(random_bf16(table_size(M::kK, M::kHidden), rng, 0.06F), stream.stream);
    wo.upload(random_bf16(table_size(M::kHidden, M::kQ), rng, 0.06F), stream.stream);
    const auto router_blocks = nvfp4_blocks_fixed_scale(M::kExperts, M::kHidden, rng, 0x30);
    DeviceBuffer<std::uint8_t> router(router_blocks.size());
    router.upload(router_blocks, stream.stream);
    const ExpertLayout layout = expert_layout(dev::WeightKind::Nvfp4, M::kHidden, M::kInter);
    DeviceBuffer<std::uint8_t> arena(layout.record_bytes * M::kExperts);
    std::vector<dev::ExpertWeights> entries;
    for (int e = 0; e < M::kExperts; ++e) {
        const auto record = random_record(layout, rng);
        REQUIRE(dev::copy_h2d(arena.pointer + layout.record_bytes * e, record.data(),
                              record.size(), stream.stream));
        REQUIRE(dev::stream_synchronize(stream.stream));
        entries.push_back(expert_entry(layout, arena.pointer + layout.record_bytes * e, rng));
    }
    DeviceBuffer<dev::ExpertWeights> expert_table(entries.size());
    expert_table.upload(entries, stream.stream);

    // Per-token scalars: mapped pinned memory for the graph, device memory for
    // the direct reference.
    PinnedBuffer scalars(2 * sizeof(int));
    auto* host_scalars = static_cast<int*>(scalars.host);
    const int* mapped = static_cast<const int*>(scalars.device);
    DeviceBuffer<int> direct_scalars(2);

    M graphed{table, wq, wk, wv, wo, router, expert_table, mapped, mapped + 1};
    M direct{table, wq, wk, wv, wo, router, expert_table, direct_scalars.pointer,
             direct_scalars.pointer + 1};
    graphed.reset(stream.stream);
    direct.reset(stream.stream);
    dev::Event fork = dev::event_create();
    dev::Event join = dev::event_create();
    dev::Event t0 = dev::event_create(true);
    dev::Event t1 = dev::event_create(true);
    REQUIRE(fork && join && t0 && t1);
    REQUIRE(dev::stream_synchronize(stream.stream));

    dev::Graph graph = dev::graph_capture_begin(stream.stream);
    REQUIRE(graph != nullptr);
    graphed.step(stream.stream, side.stream, fork, join);
    REQUIRE(dev::graph_capture_end(graph));

    std::uniform_int_distribution<int> token(0, M::kVocab - 1);
    for (int position = 0; position < 14; ++position) {
        const int id = token(rng);
        host_scalars[0] = id;
        host_scalars[1] = position;
        REQUIRE(dev::event_record(t0, stream.stream));
        REQUIRE(dev::graph_launch(graph, stream.stream));
        REQUIRE(dev::event_record(t1, stream.stream));
        direct_scalars.upload(std::vector<int>{id, position}, stream.stream);
        direct.step(stream.stream, side.stream, fork, join);
        // The host rewrites the mapped scalars next iteration, so the graph's
        // reads must have finished.
        REQUIRE(dev::stream_synchronize(stream.stream));
        REQUIRE(dev::event_query(t1));
        REQUIRE(dev::event_elapsed_ms(t0, t1) >= 0.0F);
        std::vector<float> a(M::kHidden), b(M::kHidden), sa(M::kHidden), sb(M::kHidden);
        graphed.x.download(a, stream.stream);
        direct.x.download(b, stream.stream);
        graphed.snapshot.download(sa, stream.stream);
        direct.snapshot.download(sb, stream.stream);
        REQUIRE(same_bits(a, b));
        REQUIRE(same_bits(sa, a));  // the side stream ran after the MoE layer
        REQUIRE(same_bits(sb, b));
        for (float value : a) REQUIRE(std::isfinite(value));
    }
    std::string error;
    REQUIRE(dev::check(error));
    dev::graph_destroy(graph);

    // A call rejected while capturing fails the capture; the rejection stays
    // pending for check() and the stream is usable afterwards.
    graph = dev::graph_capture_begin(stream.stream);
    REQUIRE(graph != nullptr);
    dev::linear({4, 64, dev::WeightKind::Bf16, nullptr, 1.0F}, graphed.x.pointer,
                graphed.proj.pointer, stream.stream);
    REQUIRE(!dev::graph_capture_end(graph));
    REQUIRE(!dev::graph_launch(graph, stream.stream));
    dev::graph_destroy(graph);
    REQUIRE(!dev::check(error));
    REQUIRE(error.find("linear") != std::string::npos);
    REQUIRE(dev::memset_async(graphed.proj.pointer, 0, 16, stream.stream));
    REQUIRE(dev::stream_synchronize(stream.stream));
    REQUIRE(dev::check(error));

    // Destroying an unfinished capture ends it cleanly.
    graph = dev::graph_capture_begin(stream.stream);
    REQUIRE(graph != nullptr);
    dev::add_scaled(graphed.proj.pointer, graphed.x.pointer, 1.0F, 4, stream.stream);
    dev::graph_destroy(graph);
    REQUIRE(dev::stream_synchronize(stream.stream));
    REQUIRE(dev::check(error));

    dev::event_destroy(fork);
    dev::event_destroy(join);
    dev::event_destroy(t0);
    dev::event_destroy(t1);
}

// Opt-in measurement (STRATA_FLINT_DEVICE_BENCH=1): one real NVFP4 expert
// record (hidden 2048, moe_intermediate 512, 1.69 MiB) as a GEMV chain read
// from VRAM, after an H2D copy, and zero-copy from mapped pinned RAM; plus a
// top-6 layer fused vs unfused. Records rotate through 96 MiB+ so neither L2
// nor a warm copy flatters a path. Results are bit-checked, timings printed.
TEST_CASE("Flint device embedding reads a pinned host table zero-copy") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(211);

    // The runtime keeps the token embedding in pinned host memory, so every
    // embedding kernel reads it across PCIe through host_device_pointer(): the
    // addresses are the only difference from a VRAM table, and the outputs must
    // be bit-identical to one.
    const int vocabulary = 23, hidden = 320, m = 4;
    const std::vector<int> tokens = {7, 0, 22, 7};
    const std::vector<std::uint16_t> table =
        random_bf16(static_cast<std::size_t>(vocabulary) * hidden, rng, 1.5F);
    DeviceBuffer<std::uint16_t> device_table(table.size());
    PinnedBuffer pinned(table.size() * sizeof(std::uint16_t));
    std::memcpy(pinned.host, table.data(), table.size() * sizeof(std::uint16_t));
    device_table.upload(table, stream.stream);
    const auto* mapped = static_cast<const std::uint16_t*>(pinned.device);

    DeviceBuffer<int> device_tokens(tokens.size());
    device_tokens.upload(tokens, stream.stream);
    DeviceBuffer<float> vram_rows(static_cast<std::size_t>(m) * hidden);
    DeviceBuffer<float> pinned_rows(static_cast<std::size_t>(m) * hidden);
    DeviceBuffer<float> pinned_batched(static_cast<std::size_t>(m) * hidden);
    dev::embedding_batched(device_table.pointer, vocabulary, device_tokens.pointer, m, hidden,
                           vram_rows.pointer, stream.stream);
    for (int r = 0; r < m; ++r) {
        dev::embedding(mapped, vocabulary, tokens[static_cast<std::size_t>(r)], hidden,
                       pinned_rows.pointer + static_cast<std::size_t>(r) * hidden, stream.stream);
    }
    dev::embedding_batched(mapped, vocabulary, device_tokens.pointer, m, hidden,
                           pinned_batched.pointer, stream.stream);

    // The captured-graph variant reads the token id from mapped memory too.
    PinnedBuffer token_scalar(sizeof(int));
    *static_cast<int*>(token_scalar.host) = tokens[2];
    DeviceBuffer<float> pinned_token(hidden);
    dev::embedding_token(mapped, vocabulary, static_cast<const int*>(token_scalar.device), hidden,
                         pinned_token.pointer, stream.stream);

    std::vector<float> y_vram(static_cast<std::size_t>(m) * hidden, 0.0F);
    std::vector<float> y_pinned(y_vram.size(), 0.0F);
    std::vector<float> y_batched(y_vram.size(), 0.0F);
    std::vector<float> y_token(hidden, 0.0F);
    vram_rows.download(y_vram, stream.stream);
    pinned_rows.download(y_pinned, stream.stream);
    pinned_batched.download(y_batched, stream.stream);
    pinned_token.download(y_token, stream.stream);
    REQUIRE(same_bits(y_vram, y_pinned));
    REQUIRE(same_bits(y_vram, y_batched));
    for (int d = 0; d < hidden; ++d) {
        REQUIRE(y_token[static_cast<std::size_t>(d)] ==
                bf16_value(table[static_cast<std::size_t>(tokens[2]) * hidden + d]));
        REQUIRE(y_vram[static_cast<std::size_t>(2) * hidden + d] ==
                bf16_value(table[static_cast<std::size_t>(tokens[2]) * hidden + d]));
    }
}

TEST_CASE("Flint device benchmark: zero-copy NVFP4 expert GEMV vs H2D copy + GEMV") {
    const char* enabled = std::getenv("STRATA_FLINT_DEVICE_BENCH");
    if (enabled == nullptr || std::string(enabled) != "1")
        SKIP("set STRATA_FLINT_DEVICE_BENCH=1 to run the zero-copy benchmark");
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(151);
    const int hidden = 2048, intermediate = 512, records = 56, iterations = 240;
    const ExpertLayout layout = expert_layout(dev::WeightKind::Nvfp4, hidden, intermediate);
    const std::size_t bytes = layout.record_bytes;
    PinnedBuffer host(bytes * records);
    DeviceBuffer<std::uint8_t> vram(bytes * records);
    DeviceBuffer<std::uint8_t> slots(bytes * 6U);
    {
        const auto record = random_record(layout, rng);
        for (int r = 0; r < records; ++r) {
            std::memcpy(static_cast<std::uint8_t*>(host.host) + bytes * r, record.data(), bytes);
            // Distinct records: perturb one byte per record.
            static_cast<std::uint8_t*>(host.host)[bytes * r + 40] = static_cast<std::uint8_t>(r);
        }
        REQUIRE(dev::copy_h2d(vram.pointer, host.host, bytes * records, stream.stream));
    }
    auto entries_at = [&](const std::uint8_t* base, int count) {
        std::vector<dev::ExpertWeights> e;
        std::mt19937 scale_rng(7);
        for (int r = 0; r < count; ++r) e.push_back(expert_entry(layout, base + bytes * r, scale_rng));
        return e;
    };
    const auto vram_entries = entries_at(vram.pointer, records);
    const auto host_entries =
        entries_at(static_cast<const std::uint8_t*>(host.device), records);
    const auto slot_entries = entries_at(slots.pointer, 6);
    DeviceBuffer<dev::ExpertWeights> d_vram(records), d_host(records), d_slots(6);
    d_vram.upload(vram_entries, stream.stream);
    d_host.upload(host_entries, stream.stream);
    d_slots.upload(slot_entries, stream.stream);
    const auto xv = random_vector(hidden, rng);
    DeviceBuffer<float> x(hidden), residual(hidden), mid(6U * intermediate), gate(intermediate),
        up(intermediate), out(hidden), routed(hidden), weights(6);
    x.upload(xv, stream.stream);
    weights.upload(std::vector<float>(6, 1.0F / 6.0F), stream.stream);
    REQUIRE(dev::memset_async(residual.pointer, 0, hidden * sizeof(float), stream.stream));
    dev::Event t0 = dev::event_create(true), t1 = dev::event_create(true);

    auto time_us = [&](int count, const auto& body) {
        for (int i = 0; i < 8; ++i) body(i);  // warm-up
        REQUIRE(dev::event_record(t0, stream.stream));
        for (int i = 0; i < count; ++i) body(i);
        REQUIRE(dev::event_record(t1, stream.stream));
        REQUIRE(dev::event_synchronize(t1));
        std::string error;
        REQUIRE(dev::check(error));
        return 1000.0 * dev::event_elapsed_ms(t0, t1) / count;
    };
    auto expert = [&](const dev::ExpertWeights* entry, int ranks) {
        dev::moe_gate_up(x.pointer, entry, ranks, hidden, intermediate, dev::WeightKind::Nvfp4,
                         mid.pointer, stream.stream);
        dev::moe_down_combine(mid.pointer, entry, weights.pointer, ranks, intermediate, hidden,
                              dev::WeightKind::Nvfp4, nullptr, residual.pointer, stream.stream);
    };
    const double mib = static_cast<double>(bytes) / (1024.0 * 1024.0);
    const double copy_us = time_us(iterations, [&](int i) {
        REQUIRE(dev::copy_h2d(slots.pointer, static_cast<std::uint8_t*>(host.host) + bytes * (i % records),
                              bytes, stream.stream));
    });
    const double vram_us = time_us(iterations, [&](int i) { expert(d_vram.pointer + i % records, 1); });
    const double copy_compute_us = time_us(iterations, [&](int i) {
        REQUIRE(dev::copy_h2d(slots.pointer, static_cast<std::uint8_t*>(host.host) + bytes * (i % records),
                              bytes, stream.stream));
        expert(d_slots.pointer, 1);
    });
    const double zero_copy_us =
        time_us(iterations, [&](int i) { expert(d_host.pointer + i % records, 1); });
    const int layer_starts = records - 6;
    const double layer_vram_us =
        time_us(iterations, [&](int i) { expert(d_vram.pointer + (i * 6) % layer_starts, 6); });
    const double layer_zero_copy_us =
        time_us(iterations, [&](int i) { expert(d_host.pointer + (i * 6) % layer_starts, 6); });
    const double layer_copy_us = time_us(iterations, [&](int i) {
        const int start = (i * 6) % layer_starts;
        REQUIRE(dev::copy_h2d(slots.pointer, static_cast<std::uint8_t*>(host.host) + bytes * start,
                              bytes * 6U, stream.stream));
        expert(d_slots.pointer, 6);
    });
    const double layer_unfused_us = time_us(iterations, [&](int i) {
        const int start = (i * 6) % layer_starts;
        const std::vector<dev::ExpertWeights> six(vram_entries.begin() + start,
                                                  vram_entries.begin() + start + 6);
        unfused_moe(layout, six, std::vector<float>(6, 1.0F / 6.0F), x.pointer, nullptr,
                    residual.pointer, mid.pointer, gate.pointer, up.pointer, out.pointer,
                    routed.pointer, stream.stream);
    });
    const double gate_up_us = time_us(iterations, [&](int i) {
        dev::moe_gate_up(x.pointer, d_vram.pointer + (i * 6) % layer_starts, 6, hidden,
                         intermediate, dev::WeightKind::Nvfp4, mid.pointer, stream.stream);
    });
    const double down_us = time_us(iterations, [&](int i) {
        dev::moe_down_combine(mid.pointer, d_vram.pointer + (i * 6) % layer_starts,
                              weights.pointer, 6, intermediate, hidden, dev::WeightKind::Nvfp4,
                              nullptr, residual.pointer, stream.stream);
    });
    // linear() over decode shapes, weights rotated through the 99 MiB arena.
    struct Shape {
        const char* name;
        int rows;
        int columns;
    };
    const Shape shapes[] = {{"q 4096x2048", 4096, 2048},   {"k/v 512x2048", 512, 2048},
                            {"o 2048x4096", 2048, 4096},   {"router 256x2048", 256, 2048},
                            {"shared down 2048x1024", 2048, 1024},
                            {"lm_head-like 32768x2048", 32768, 2048}};
    DeviceBuffer<float> big_x(4096), big_y(32768);
    big_x.upload(random_vector(4096, rng), stream.stream);
    std::vector<std::pair<const Shape*, double>> linear_us;
    const std::size_t arena = bytes * records;
    for (const Shape& shape : shapes) {
        const std::size_t matrix =
            static_cast<std::size_t>(shape.rows) * (shape.columns / 64) * kNvfp4BlockBytes;
        const std::size_t positions = arena / matrix;
        const double us = time_us(iterations, [&](int i) {
            const std::size_t offset = (static_cast<std::size_t>(i) % positions) * matrix;
            dev::linear(nvfp4_linear(shape.rows, shape.columns, vram.pointer + offset, 1.0F),
                        big_x.pointer, big_y.pointer, stream.stream);
        });
        linear_us.emplace_back(&shape, us);
    }
    // Decode Q/K/V: three linear() launches vs one linear_group().
    DeviceBuffer<float> big_q(4096), big_k(512), big_v(512);
    const std::size_t q_bytes = 4096U * (2048 / 64) * kNvfp4BlockBytes;
    const std::size_t kv_bytes = 512U * (2048 / 64) * kNvfp4BlockBytes;
    const std::size_t qkv_positions = arena / (q_bytes + 2U * kv_bytes);
    auto qkv = [&](int i) {
        const std::uint8_t* base =
            vram.pointer + (static_cast<std::size_t>(i) % qkv_positions) * (q_bytes + 2U * kv_bytes);
        const dev::Linear group[3] = {nvfp4_linear(4096, 2048, base, 1.0F),
                                      nvfp4_linear(512, 2048, base + q_bytes, 1.0F),
                                      nvfp4_linear(512, 2048, base + q_bytes + kv_bytes, 1.0F)};
        return std::vector<dev::Linear>(group, group + 3);
    };
    const double qkv_separate_us = time_us(iterations, [&](int i) {
        const auto group = qkv(i);
        dev::linear(group[0], big_x.pointer, big_q.pointer, stream.stream);
        dev::linear(group[1], big_x.pointer, big_k.pointer, stream.stream);
        dev::linear(group[2], big_x.pointer, big_v.pointer, stream.stream);
    });
    const double qkv_group_us = time_us(iterations, [&](int i) {
        const auto group = qkv(i);
        float* outputs[3] = {big_q.pointer, big_k.pointer, big_v.pointer};
        dev::linear_group(group.data(), outputs, 3, big_x.pointer, stream.stream);
    });

    // Zero-copy reads produce the same bits as VRAM reads.
    std::vector<float> a(hidden), b(hidden);
    REQUIRE(dev::memset_async(residual.pointer, 0, hidden * sizeof(float), stream.stream));
    expert(d_vram.pointer + 3, 6);
    residual.download(a, stream.stream);
    REQUIRE(dev::memset_async(residual.pointer, 0, hidden * sizeof(float), stream.stream));
    expert(d_host.pointer + 3, 6);
    residual.download(b, stream.stream);
    REQUIRE(same_bits(a, b));

    auto gbps = [&](double us, double count) {
        return count * static_cast<double>(bytes) / (us * 1e3);
    };
    std::cout << "[flint bench] expert record " << bytes << " B (" << mib << " MiB)\n"
              << "[flint bench] H2D copy only           " << copy_us << " us  (" << gbps(copy_us, 1)
              << " GB/s)\n"
              << "[flint bench] VRAM GEMV chain         " << vram_us << " us  (" << gbps(vram_us, 1)
              << " GB/s)\n"
              << "[flint bench] H2D copy + GEMV chain   " << copy_compute_us << " us\n"
              << "[flint bench] zero-copy GEMV chain    " << zero_copy_us << " us  ("
              << gbps(zero_copy_us, 1) << " GB/s)\n"
              << "[flint bench] top-6 layer, VRAM fused         " << layer_vram_us << " us\n"
              << "[flint bench] top-6 layer, VRAM unfused       " << layer_unfused_us << " us\n"
              << "[flint bench] top-6 layer, 6x H2D + fused     " << layer_copy_us << " us\n"
              << "[flint bench] top-6 layer, zero-copy fused    " << layer_zero_copy_us << " us  ("
              << gbps(layer_zero_copy_us, 6) << " GB/s)\n"
              << "[flint bench] top-6 moe_gate_up only (VRAM)   " << gate_up_us << " us  ("
              << gbps(gate_up_us, 4) << " GB/s)\n"
              << "[flint bench] top-6 moe_down_combine (VRAM)   " << down_us << " us  ("
              << gbps(down_us, 2) << " GB/s)\n"
              << "[flint bench] q/k/v: 3x linear " << qkv_separate_us << " us, linear_group "
              << qkv_group_us << " us\n";
    for (const auto& [shape, us] : linear_us) {
        const double matrix_bytes =
            static_cast<double>(shape->rows) * (shape->columns / 64) * kNvfp4BlockBytes;
        std::cout << "[flint bench] linear NVFP4 " << shape->name << "  " << us << " us  ("
                  << matrix_bytes / (us * 1e3) << " GB/s)\n";
    }
    dev::event_destroy(t0);
    dev::event_destroy(t1);
}

// Opt-in measurement of the decode GEMV itself (STRATA_FLINT_GEMV_BENCH=1):
// every projection shape one Flint layer reads per decode token, each with
// enough rotated copies of its NVFP4 matrix that the card's 4 MiB L2 cannot
// serve an iteration. Timings are printed as microseconds and GB/s of weight
// bytes, so a change to the NVFP4 decode kernel can be compared directly. A
// BF16 matrix of the same value count is measured alongside: it streams its
// weights with coalesced 16-byte loads and no nibble decode, so its GB/s is
// this card's GEMV read ceiling for the same shape.
TEST_CASE("Flint device decode GEMV benchmark (STRATA_FLINT_GEMV_BENCH)") {
    if (std::getenv("STRATA_FLINT_GEMV_BENCH") == nullptr)
        SKIP("set STRATA_FLINT_GEMV_BENCH=1 to run the decode GEMV micro-benchmark");
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    dev::Event t0 = dev::event_create(true), t1 = dev::event_create(true);

    // Timing data only: byte-wide xorshift so a 173 MiB matrix is filled
    // without spending more time in the RNG than in the benchmark.
    const auto fill = [](std::vector<std::uint8_t>& bytes) {
        std::uint32_t s = 0x9e3779b9U;
        for (auto& b : bytes) {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            b = static_cast<std::uint8_t>(s >> 24U);
        }
    };
    auto time_us = [&](int count, const auto& body) {
        for (int i = 0; i < 8; ++i) body(i);  // warm-up
        REQUIRE(dev::event_record(t0, stream.stream));
        for (int i = 0; i < count; ++i) body(i);
        REQUIRE(dev::event_record(t1, stream.stream));
        REQUIRE(dev::event_synchronize(t1));
        std::string error;
        REQUIRE(dev::check(error));
        return 1000.0 * dev::event_elapsed_ms(t0, t1) / count;
    };
    // Every shape rotates through at least 32 MiB of matrices, so no iteration
    // is served by the card's 4 MiB L2 (a whole token reads 520 MB of distinct
    // weights, so nothing is cached in the real decode either).
    auto copies_for = [](std::size_t bytes) {
        const std::size_t want = (32U << 20U) / (bytes != 0 ? bytes : 1);
        return static_cast<int>(std::clamp<std::size_t>(want, 1, 32));
    };

    struct Shape {
        const char* name;
        int rows;
        int columns;
        int iterations;
    };
    const Shape shapes[] = {
        {"q 4096x2048", 4096, 2048, 400},
        {"k 512x2048", 512, 2048, 400},
        {"v 512x2048", 512, 2048, 400},
        {"o 2048x4096", 2048, 4096, 400},
        {"shared gate 1024x2048", 1024, 2048, 400},
        {"shared up 1024x2048", 1024, 2048, 400},
        {"shared down 2048x1024", 2048, 1024, 400},
        {"lm_head 150144x2048", 150144, 2048, 20},
    };
    constexpr int kShapes = static_cast<int>(sizeof(shapes) / sizeof(shapes[0]));
    std::vector<std::unique_ptr<DeviceBuffer<std::uint8_t>>> weight(kShapes);
    std::vector<std::size_t> bytes(kShapes, 0);
    std::vector<int> copies(kShapes, 1);
    std::vector<std::unique_ptr<DeviceBuffer<float>>> output(kShapes);
    const int max_columns = 4096;
    DeviceBuffer<float> x(max_columns);
    {
        std::mt19937 rng(163);
        x.upload(random_vector(max_columns, rng), stream.stream);
    }
    for (int i = 0; i < kShapes; ++i) {
        const Shape& s = shapes[i];
        bytes[i] = static_cast<std::size_t>(s.rows) * (s.columns / 64) * kNvfp4BlockBytes;
        copies[i] = copies_for(bytes[i]);
        std::vector<std::uint8_t> host(bytes[i] * static_cast<std::size_t>(copies[i]));
        fill(host);
        weight[i] = std::make_unique<DeviceBuffer<std::uint8_t>>(host.size());
        weight[i]->upload(host, stream.stream);
        output[i] = std::make_unique<DeviceBuffer<float>>(static_cast<std::size_t>(s.rows));
    }
    std::cout << "[gemv bench] one decode token's projections (NVFP4, weight bytes only)\n";
    std::vector<double> gemv_us(kShapes, 0.0);
    for (int i = 0; i < kShapes; ++i) {
        const Shape& s = shapes[i];
        const double us = time_us(s.iterations, [&](int it) {
            const std::uint8_t* base =
                weight[i]->pointer + static_cast<std::size_t>(it % copies[i]) * bytes[i];
            dev::linear(nvfp4_linear(s.rows, s.columns, base, 1.0F), x.pointer,
                        output[i]->pointer, stream.stream);
        });
        gemv_us[i] = us;
        std::cout << "[gemv bench] linear " << s.name << "  " << us << " us  ("
                  << static_cast<double>(bytes[i]) / (us * 1e3) << " GB/s, " << copies[i]
                  << " copies)\n";
    }
    // The launch shape the fast path uses for q, k and v: one linear_group()
    // against three linear() calls on the same matrices.
    {
        const int q = 0, k = 1, v = 2;
        auto group = [&] {
            const dev::Linear entries[3] = {
                nvfp4_linear(shapes[q].rows, shapes[q].columns, weight[q]->pointer, 1.0F),
                nvfp4_linear(shapes[k].rows, shapes[k].columns, weight[k]->pointer, 1.0F),
                nvfp4_linear(shapes[v].rows, shapes[v].columns, weight[v]->pointer, 1.0F)};
            return std::vector<dev::Linear>(entries, entries + 3);
        };
        const auto entries = group();
        const double qkv_bytes =
            static_cast<double>(bytes[q] + bytes[k] + bytes[v]);
        const double separate_us = time_us(400, [&](int) {
            dev::linear(entries[0], x.pointer, output[q]->pointer, stream.stream);
            dev::linear(entries[1], x.pointer, output[k]->pointer, stream.stream);
            dev::linear(entries[2], x.pointer, output[v]->pointer, stream.stream);
        });
        const double group_us = time_us(400, [&](int) {
            float* outputs[3] = {output[q]->pointer, output[k]->pointer, output[v]->pointer};
            dev::linear_group(entries.data(), outputs, 3, x.pointer, stream.stream);
        });
        std::cout << "[gemv bench] qkv 3x linear " << separate_us << " us  ("
                  << qkv_bytes / (separate_us * 1e3) << " GB/s)\n"
                  << "[gemv bench] qkv linear_group " << group_us << " us  ("
                  << qkv_bytes / (group_us * 1e3) << " GB/s)\n";
        const dev::Linear shared[2] = {
            nvfp4_linear(shapes[4].rows, shapes[4].columns, weight[4]->pointer, 1.0F),
            nvfp4_linear(shapes[5].rows, shapes[5].columns, weight[5]->pointer, 1.0F)};
        float* shared_outputs[2] = {output[4]->pointer, output[5]->pointer};
        const double shared_us = time_us(400, [&](int) {
            dev::linear_group(shared, shared_outputs, 2, x.pointer, stream.stream);
        });
        std::cout << "[gemv bench] shared gate+up linear_group " << shared_us << " us  ("
                  << static_cast<double>(bytes[4] + bytes[5]) / (shared_us * 1e3)
                  << " GB/s)\n";
    }
    // Coalesced-read reference: the same 4096x2048 shape in BF16 (16 MiB), whose
    // kernel reads one 16-byte vector per lane out of each row.
    {
        const int rows = 4096, columns = 2048;
        const std::size_t count = static_cast<std::size_t>(rows) * columns;
        DeviceBuffer<std::uint16_t> w(count);
        std::vector<std::uint16_t> host(count);
        std::mt19937 rng(167);
        for (auto& h : host) h = to_bf16(std::normal_distribution<float>(0.0F, 0.05F)(rng));
        w.upload(host, stream.stream);
        DeviceBuffer<float> y(rows);
        const dev::Linear lin{rows, columns, dev::WeightKind::Bf16, w.pointer, 1.0F};
        const double us = time_us(200, [&](int) {
            dev::linear(lin, x.pointer, y.pointer, stream.stream);
        });
        std::cout << "[gemv bench] bf16 reference 4096x2048  " << us << " us  ("
                  << static_cast<double>(count * sizeof(std::uint16_t)) / (us * 1e3)
                  << " GB/s)\n";
    }
    // The o projection with the residual folded in: the fast path replaces
    // linear(o) + add_scaled(1.0) with one linear_add(), which must cost about
    // one launch less and produce the same bits.
    {
        const int rows = 2048;
        DeviceBuffer<float> residual(rows);
        std::mt19937 seed_rng(169);
        const auto seed = random_vector(static_cast<std::size_t>(rows), seed_rng);
        residual.upload(seed, stream.stream);
        const dev::Linear o = nvfp4_linear(rows, 4096, weight[3]->pointer, 1.0F);
        const double pair_us = time_us(400, [&](int) {
            dev::linear(o, x.pointer, output[3]->pointer, stream.stream);
            dev::add_scaled(output[3]->pointer, residual.pointer, 1.0F, rows, stream.stream);
        });
        const double fused_us = time_us(400, [&](int) {
            dev::linear_add(o, x.pointer, residual.pointer, stream.stream);
        });
        std::cout << "[gemv bench] o 2048x4096 + residual: linear+add_scaled " << pair_us
                  << " us, linear_add " << fused_us << " us\n";
    }
    // Launch floor: an 8-float kernel launch, which is what one more call in
    // the fast path costs before any work at all.
    {
        const double us = time_us(400, [&](int) {
            dev::add_scaled(x.pointer, x.pointer, 1.0F, 8, stream.stream);
        });
        std::cout << "[gemv bench] empty-launch floor " << us << " us\n";
    }
    // Per-layer total: q, k, v, o for all 49 layers, from the measured shapes.
    {
        const double per_layer = gemv_us[0] + gemv_us[1] + gemv_us[2] + gemv_us[3];
        std::cout << "[gemv bench] attention projections per layer " << per_layer
                  << " us, 49 layers " << per_layer * 49.0 << " us\n";
    }
    dev::event_destroy(t0);
    dev::event_destroy(t1);
}

// Opt-in prefill expert measurement (STRATA_FLINT_PREFILL_BENCH=1): the
// six-launch per-distinct-expert chain prefill runs, at the model's average
// expert occupancy (24 rows), with rotating records so no weight stays hot.
// Prints the whole chain and the three projections separately, which separates
// launch overhead from GEMM time.
TEST_CASE("Flint device benchmark: prefill expert chain at 24 rows (STRATA_FLINT_PREFILL_BENCH)") {
    const char* enabled = std::getenv("STRATA_FLINT_PREFILL_BENCH");
    if (enabled == nullptr || std::string(enabled) != "1")
        SKIP("set STRATA_FLINT_PREFILL_BENCH=1 to run the prefill expert benchmark");
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(97);
    const int hidden = 2048, intermediate = 512, rows = 24, records = 64, iterations = 120;
    const ExpertLayout layout = expert_layout(dev::WeightKind::Nvfp4, hidden, intermediate);
    const std::size_t record_bytes = layout.record_bytes;
    std::vector<std::uint8_t> record_data(record_bytes * static_cast<std::size_t>(records));
    for (int r = 0; r < records; ++r) {
        const auto record = random_record(layout, rng);
        std::memcpy(record_data.data() + record_bytes * static_cast<std::size_t>(r),
                    record.data(), record_bytes);
    }
    DeviceBuffer<std::uint8_t> vram(record_data.size());
    vram.upload(record_data, stream.stream);
    std::vector<float> scales(records * 3);
    std::uniform_real_distribution<float> scale(0.5F, 1.5F);
    for (auto& value : scales) value = scale(rng);
    std::vector<dev::Linear> gates(records), ups(records), downs(records);
    for (int r = 0; r < records; ++r) {
        const auto* base = vram.pointer + record_bytes * static_cast<std::size_t>(r);
        gates[static_cast<std::size_t>(r)] = dev::Linear{
            intermediate, hidden, dev::WeightKind::Nvfp4, base,
            scales[static_cast<std::size_t>(r) * 3]};
        ups[static_cast<std::size_t>(r)] = dev::Linear{
            intermediate, hidden, dev::WeightKind::Nvfp4, base + layout.gate_bytes,
            scales[static_cast<std::size_t>(r) * 3 + 1]};
        downs[static_cast<std::size_t>(r)] = dev::Linear{
            hidden, intermediate, dev::WeightKind::Nvfp4, base + 2 * layout.gate_bytes,
            scales[static_cast<std::size_t>(r) * 3 + 2]};
    }
    std::vector<int> row_ids(rows);
    for (int row = 0; row < rows; ++row) row_ids[static_cast<std::size_t>(row)] = row;
    std::vector<float> row_weights(rows, 1.0F / static_cast<float>(rows));
    DeviceBuffer<int> d_rows(rows);
    DeviceBuffer<float> d_row_weights(rows);
    d_rows.upload(row_ids, stream.stream);
    d_row_weights.upload(row_weights, stream.stream);
    const std::size_t hidden_rows = static_cast<std::size_t>(rows) * hidden;
    const std::size_t mid_rows = static_cast<std::size_t>(rows) * intermediate;
    DeviceBuffer<float> x(hidden_rows), expert_x(hidden_rows), gate_buf(mid_rows),
        up_buf(mid_rows), mid_buf(mid_rows), routed(hidden_rows);
    x.upload(random_vector(hidden_rows, rng, 1.0F), stream.stream);
    REQUIRE(dev::memset_async(routed.pointer, 0, hidden_rows * sizeof(float), stream.stream));

    dev::Event t0 = dev::event_create(true), t1 = dev::event_create(true);
    REQUIRE(t0 != nullptr && t1 != nullptr);
    auto time_us = [&](int count, const auto& body) {
        for (int i = 0; i < 8; ++i) body(i);
        REQUIRE(dev::event_record(t0, stream.stream));
        for (int i = 0; i < count; ++i) body(i);
        REQUIRE(dev::event_record(t1, stream.stream));
        REQUIRE(dev::event_synchronize(t1));
        std::string error;
        REQUIRE(dev::check(error));
        return 1000.0 * dev::event_elapsed_ms(t0, t1) / count;
    };
    const double gate_us = time_us(iterations, [&](int i) {
        dev::linear_batched(gates[static_cast<std::size_t>(i % records)], x.pointer,
                            gate_buf.pointer, rows, stream.stream);
    });
    const double down_us = time_us(iterations, [&](int i) {
        dev::linear_batched(downs[static_cast<std::size_t>(i % records)], mid_buf.pointer,
                            gate_buf.pointer, rows, stream.stream);
    });
    const double gather_us = time_us(iterations, [&](int) {
        dev::gather_rows(x.pointer, d_rows.pointer, rows, hidden, expert_x.pointer, stream.stream);
    });
    const double chain_us = time_us(iterations, [&](int i) {
        const auto e = static_cast<std::size_t>(i % records);
        dev::gather_rows(x.pointer, d_rows.pointer, rows, hidden, expert_x.pointer, stream.stream);
        dev::linear_batched(gates[e], expert_x.pointer, gate_buf.pointer, rows, stream.stream);
        dev::linear_batched(ups[e], expert_x.pointer, up_buf.pointer, rows, stream.stream);
        dev::silu_mul(gate_buf.pointer, up_buf.pointer, mid_buf.pointer, rows * intermediate,
                      stream.stream);
        dev::linear_batched(downs[e], mid_buf.pointer, gate_buf.pointer, rows, stream.stream);
        dev::scatter_add_rows(gate_buf.pointer, d_rows.pointer, d_row_weights.pointer, rows, hidden,
                              routed.pointer, stream.stream);
    });
    std::cout << "[prefill expert bench] rows " << rows << ": chain " << chain_us << " us, gate "
              << gate_us << " us, down " << down_us << " us, gather " << gather_us
              << " us; chain/" << 6 << " launches = " << chain_us / 6.0 << " us\n";
    // Chunk-sized projections: the GEMM shape prefill actually runs.
    for (const int m : {256, 1024, 2048}) {
        const std::size_t xrows = static_cast<std::size_t>(m) * hidden;
        const std::size_t yrows = static_cast<std::size_t>(m) * intermediate;
        DeviceBuffer<float> big_x(xrows), big_y(yrows);
        big_x.upload(random_vector(xrows, rng, 1.0F), stream.stream);
        const double proj_us = time_us(30, [&](int) {
            dev::linear_batched(gates[0], big_x.pointer, big_y.pointer, m, stream.stream);
        });
        const double flops = 2.0 * m * hidden * intermediate;
        std::cout << "[prefill bench] linear 512x2048 m=" << m << ": " << proj_us << " us, "
                  << flops / (proj_us * 1.0e6) << " TFLOP/s" << std::endl;
    }
    std::cout << std::endl;
    dev::event_destroy(t0);
    dev::event_destroy(t1);
}

// The tiled prefill kernel against the host reference (FP64 accumulation over
// the BF16 ring), across a raw chunk at position 0, a chunk deep in a long
// ring, a sliding-window chunk straddling the ring wrap, and a GQA group
// narrower than the block's eight warps. The device cache is filled through
// attention_batched's own append, the host cache by the same BF16 rounding.
TEST_CASE("Flint device tiled prefill attention matches the host reference") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(211);

    struct Case {
        int q_heads;
        int kv_heads;
        int capacity;
        int window;
        int position0;
        int m;
        bool sinks;
    };
    for (const Case c : {Case{32, 4, 32768, 0, 0, 24, true},
                         Case{32, 4, 4096, 0, 0, 36, true},
                         Case{32, 4, 4096, 0, 0, 36, false},
                         Case{32, 4, 1536, 513, 0, 36, true},
                         Case{32, 4, 32768, 0, 4000, 16, false},
                         Case{32, 4, 1536, 513, 1000, 12, true},
                         Case{8, 2, 64, 0, 40, 8, true}}) {
        const int head_dim = 128;
        const std::size_t cache_count =
            static_cast<std::size_t>(c.kv_heads) * c.capacity * head_dim;
        std::vector<std::uint16_t> zero_cache(cache_count, 0);
        DeviceBuffer<std::uint16_t> device_k(cache_count), device_v(cache_count);
        device_k.upload(zero_cache, stream.stream);
        device_v.upload(zero_cache, stream.stream);
        std::vector<std::uint16_t> host_k(cache_count, 0), host_v(cache_count, 0);

        std::vector<std::uint16_t> sinks(static_cast<std::size_t>(c.q_heads), 0);
        if (c.sinks) {
            const auto raw = random_vector(sinks.size(), rng, 1.5F);
            for (std::size_t i = 0; i < sinks.size(); ++i) sinks[i] = to_bf16(raw[i]);
        }
        DeviceBuffer<std::uint16_t> device_sinks(sinks.size());
        device_sinks.upload(sinks, stream.stream);

        // History before the chunk: the same BF16 rows on both rings.
        const std::size_t kv_count = static_cast<std::size_t>(c.kv_heads) * head_dim;
        const std::vector<float> history =
            random_vector(static_cast<std::size_t>(c.position0) * kv_count, rng, 0.5F);
        for (int position = 0; position < c.position0; ++position) {
            const int row = position % c.capacity;
            for (int hh = 0; hh < c.kv_heads; ++hh) {
                for (int d = 0; d < head_dim; ++d) {
                    const std::size_t cache_at =
                        (static_cast<std::size_t>(hh) * c.capacity + row) * head_dim + d;
                    const std::size_t src =
                        (static_cast<std::size_t>(position) * kv_count) +
                        static_cast<std::size_t>(hh) * head_dim + d;
                    host_k[cache_at] = to_bf16(history[src]);
                    host_v[cache_at] = to_bf16(history[src]);
                }
            }
        }
        device_k.upload(host_k, stream.stream);
        device_v.upload(host_v, stream.stream);
        const std::size_t q_count = static_cast<std::size_t>(c.q_heads) * head_dim;
        const std::vector<float> q_chunk =
            random_vector(static_cast<std::size_t>(c.m) * q_count, rng, 0.5F);
        const std::vector<float> k_chunk =
            random_vector(static_cast<std::size_t>(c.m) * kv_count, rng, 0.5F);
        const std::vector<float> v_chunk =
            random_vector(static_cast<std::size_t>(c.m) * kv_count, rng, 0.5F);
        DeviceBuffer<float> device_q(q_chunk.size()), device_kc(k_chunk.size()),
            device_vc(v_chunk.size());
        DeviceBuffer<float> device_out(q_chunk.size());
        device_q.upload(q_chunk, stream.stream);
        device_kc.upload(k_chunk, stream.stream);
        device_vc.upload(v_chunk, stream.stream);
        dev::attention_batched(device_q.pointer, device_kc.pointer, device_vc.pointer,
                               c.sinks ? device_sinks.pointer : nullptr, device_k.pointer,
                               device_v.pointer, c.q_heads, c.kv_heads, head_dim, c.position0,
                               c.m, c.capacity, c.window, device_out.pointer, stream.stream);
        std::vector<float> actual(q_chunk.size(), 0.0F);
        device_out.download(actual, stream.stream);
        std::string error;
        REQUIRE(dev::check(error));

        for (int r = 0; r < c.m; ++r) {
            const std::vector<float> qr(q_chunk.begin() + static_cast<std::ptrdiff_t>(r) * q_count,
                                        q_chunk.begin() +
                                            static_cast<std::ptrdiff_t>(r + 1) * q_count);
            const std::vector<float> kr(k_chunk.begin() + static_cast<std::ptrdiff_t>(r) * kv_count,
                                        k_chunk.begin() +
                                            static_cast<std::ptrdiff_t>(r + 1) * kv_count);
            const std::vector<float> vr(v_chunk.begin() + static_cast<std::ptrdiff_t>(r) * kv_count,
                                        v_chunk.begin() +
                                            static_cast<std::ptrdiff_t>(r + 1) * kv_count);
            // The host reference only gets a sink list when the device did.
            const std::vector<std::uint16_t> no_sinks;
            const std::vector<float> expected =
                cpu_attention(qr, kr, vr, c.sinks ? sinks : no_sinks, c.q_heads, c.kv_heads,
                              head_dim, c.position0 + r, c.capacity, c.window, host_k, host_v);
            for (std::size_t i = 0; i < expected.size(); ++i) {
                REQUIRE_NEAR(actual[static_cast<std::size_t>(r) * q_count + i], expected[i],
                             5e-5F);
            }
        }
    }
}

// Opt-in measurement (STRATA_FLINT_ATTENTION_BENCH=1 together with
// STRATA_FLINT_PREFILL_BENCH=1 is not needed; this test uses the attention
// variable): chunk 1024, model shape, tiled kernel against the per-head kernel.
TEST_CASE("Flint device prefill attention benchmark (STRATA_FLINT_ATTENTION_BENCH)") {
    if (std::getenv("STRATA_FLINT_ATTENTION_BENCH") == nullptr)
        SKIP("set STRATA_FLINT_ATTENTION_BENCH=1 to run the attention micro-benchmark");
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    Tape tape;
    const int q_heads = 32, kv_heads = 4, head_dim = 128, m = 1024, capacity = 32768;
    const std::size_t cache = static_cast<std::size_t>(kv_heads) * capacity * head_dim;
    DeviceBuffer<std::uint16_t> k_cache(cache), v_cache(cache);
    k_cache.upload(tape.bf16(cache), stream.stream);
    v_cache.upload(tape.bf16(cache), stream.stream);
    std::vector<std::uint16_t> sinks(static_cast<std::size_t>(q_heads), to_bf16(0.5F));
    DeviceBuffer<std::uint16_t> device_sinks(sinks.size());
    device_sinks.upload(sinks, stream.stream);
    const std::size_t q_count = static_cast<std::size_t>(m) * q_heads * head_dim;
    const std::size_t kv_count = static_cast<std::size_t>(m) * kv_heads * head_dim;
    DeviceBuffer<float> device_q(q_count), device_k(kv_count), device_v(kv_count);
    DeviceBuffer<float> device_out(m * q_heads * head_dim);
    device_q.upload(tape.floats(q_count), stream.stream);
    device_k.upload(tape.floats(kv_count), stream.stream);
    device_v.upload(tape.floats(kv_count), stream.stream);
    for (const int position0 : {0, 4096, 16000, 31000}) {
        const int iterations = position0 < 5000 ? 4 : (position0 < 20000 ? 2 : 1);
        const auto time = [&](bool legacy) {
            const auto body = [&] {
                if (legacy) {
                    dev::attention_batched_legacy(device_q.pointer, device_k.pointer,
                                                  device_v.pointer, device_sinks.pointer,
                                                  k_cache.pointer, v_cache.pointer, q_heads,
                                                  kv_heads, head_dim, position0, m, capacity, 0,
                                                  device_out.pointer, stream.stream);
                } else {
                    dev::attention_batched(device_q.pointer, device_k.pointer, device_v.pointer,
                                           device_sinks.pointer, k_cache.pointer,
                                           v_cache.pointer, q_heads, kv_heads, head_dim,
                                           position0, m, capacity, 0, device_out.pointer,
                                           stream.stream);
                }
            };
            body();
            dev::Event begin = dev::event_create(true);
            dev::Event end = dev::event_create(true);
            REQUIRE(begin != nullptr && end != nullptr);
            REQUIRE(dev::event_record(begin, stream.stream));
            for (int i = 0; i < iterations; ++i) body();
            REQUIRE(dev::event_record(end, stream.stream));
            REQUIRE(dev::event_synchronize(end));
            const float ms = dev::event_elapsed_ms(begin, end) / static_cast<float>(iterations);
            dev::event_destroy(begin);
            dev::event_destroy(end);
            return ms;
        };
        const float old_ms = time(true);
        const float new_ms = time(false);
        std::string error;
        REQUIRE(dev::check(error));
        std::cout << "  [prefill bench] pos " << position0 << " chunk " << m << ": legacy "
                  << old_ms << " ms, tiled " << new_ms << " ms, " << (old_ms / new_ms) << "x"
                  << std::endl;
        REQUIRE(new_ms > 0.0F);
    }
}

// Grouped prefill expert FFN against the per-expert path it replaces: the same
// two experts, the same routed rows, one grouped gate/up/down launch set against
// gather_rows + linear_batched + silu_mul + linear_batched per expert. The down
// projection's fused silu(x) * x2 activation must match a materialised silu
// pass. A second sub-check pins scatter_add_grouped to a host sum.
TEST_CASE("Flint device grouped expert FFN equals the per-expert path") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Flint kernels");
    DeviceStream stream;
    std::mt19937 rng(313);
    const int hidden = 2048, intermediate = 512, experts = 2;
    const ExpertLayout layout = expert_layout(dev::WeightKind::Nvfp4, hidden, intermediate);
    const std::vector<int> counts = {17, 9};
    const int route_rows = counts[0] + counts[1];
    const int source_rows = 31;
    std::vector<std::uint8_t> record_data(layout.record_bytes * experts);
    for (int e = 0; e < experts; ++e) {
        const auto record = random_record(layout, rng);
        std::memcpy(record_data.data() + layout.record_bytes * static_cast<std::size_t>(e),
                    record.data(), layout.record_bytes);
    }
    DeviceBuffer<std::uint8_t> vram(record_data.size());
    vram.upload(record_data, stream.stream);
    std::vector<dev::GroupedExpertWeights> entries(experts);
    std::vector<dev::Linear> gates(experts), ups(experts), downs(experts);
    int offset = 0;
    for (int e = 0; e < experts; ++e) {
        const auto* base = vram.pointer + layout.record_bytes * static_cast<std::size_t>(e);
        const auto weight = expert_entry(layout, base, rng);
        gates[static_cast<std::size_t>(e)] =
            entry_linear(layout, weight.gate, weight.gate_scale, false);
        ups[static_cast<std::size_t>(e)] = entry_linear(layout, weight.up, weight.up_scale, false);
        downs[static_cast<std::size_t>(e)] =
            entry_linear(layout, weight.down, weight.down_scale, true);
        auto& entry = entries[static_cast<std::size_t>(e)];
        entry.gate = weight.gate;
        entry.up = weight.up;
        entry.down = weight.down;
        entry.gate_scale = weight.gate_scale;
        entry.up_scale = weight.up_scale;
        entry.down_scale = weight.down_scale;
        entry.row_offset = offset;
        entry.rows = counts[static_cast<std::size_t>(e)];
        offset += entry.rows;
    }
    DeviceBuffer<dev::GroupedExpertWeights> device_entries(experts);
    device_entries.upload(entries, stream.stream);
    std::vector<int> row_map(route_rows);
    for (int r = 0; r < route_rows; ++r)
        row_map[static_cast<std::size_t>(r)] = (r * 7 + 3) % source_rows;
    DeviceBuffer<int> d_row_map(route_rows);
    d_row_map.upload(row_map, stream.stream);

    const std::size_t source_count = static_cast<std::size_t>(source_rows) * hidden;
    const std::size_t mid_count = static_cast<std::size_t>(route_rows) * intermediate;
    const std::size_t out_count = static_cast<std::size_t>(route_rows) * hidden;
    DeviceBuffer<float> x(source_count), group_gate(mid_count), group_up(mid_count),
        group_down(out_count);
    const std::vector<float> x_host = random_vector(source_count, rng, 1.0F);
    x.upload(x_host, stream.stream);

    dev::linear_batched_grouped(device_entries.pointer, experts, 0, x.pointer, nullptr,
                                d_row_map.pointer, hidden, intermediate, counts[0],
                                group_gate.pointer, stream.stream);
    dev::linear_batched_grouped(device_entries.pointer, experts, 1, x.pointer, nullptr,
                                d_row_map.pointer, hidden, intermediate, counts[0],
                                group_up.pointer, stream.stream);
    dev::linear_batched_grouped(device_entries.pointer, experts, 2, group_gate.pointer,
                                group_up.pointer, nullptr, intermediate, hidden, counts[0],
                                group_down.pointer, stream.stream);
    std::vector<float> actual_gate(mid_count), actual_down(out_count);
    group_gate.download(actual_gate, stream.stream);
    group_down.download(actual_down, stream.stream);
    std::string error;
    REQUIRE(dev::check(error));

    DeviceBuffer<float> ref_gate(mid_count), ref_up(mid_count), ref_mid(mid_count),
        ref_down(out_count);
    int base_row = 0;
    for (int e = 0; e < experts; ++e) {
        const int rows = counts[static_cast<std::size_t>(e)];
        DeviceBuffer<float> gathered(static_cast<std::size_t>(rows) * hidden);
        dev::gather_rows(x.pointer, d_row_map.pointer + base_row, rows, hidden, gathered.pointer,
                         stream.stream);
        dev::linear_batched(gates[static_cast<std::size_t>(e)], gathered.pointer,
                            ref_gate.pointer + base_row * intermediate, rows, stream.stream);
        dev::linear_batched(ups[static_cast<std::size_t>(e)], gathered.pointer,
                            ref_up.pointer + base_row * intermediate, rows, stream.stream);
        dev::silu_mul(ref_gate.pointer + base_row * intermediate,
                      ref_up.pointer + base_row * intermediate,
                      ref_mid.pointer + base_row * intermediate, rows * intermediate,
                      stream.stream);
        dev::linear_batched(downs[static_cast<std::size_t>(e)],
                            ref_mid.pointer + base_row * intermediate,
                            ref_down.pointer + base_row * hidden, rows, stream.stream);
        base_row += rows;
    }
    std::vector<float> expected_gate(mid_count), expected_down(out_count);
    ref_gate.download(expected_gate, stream.stream);
    ref_down.download(expected_down, stream.stream);
    REQUIRE(dev::check(error));
    for (std::size_t i = 0; i < expected_gate.size(); ++i)
        REQUIRE_NEAR(actual_gate[i], expected_gate[i], 1e-4F);
    for (std::size_t i = 0; i < expected_down.size(); ++i)
        REQUIRE_NEAR(actual_down[i], expected_down[i], 1e-3F);

    // STRATA_FLINT_PREFILL_MATH=fp32: the grouped launch has its own FP32
    // variant, which must agree with the per-expert FP32 path (the reference
    // runs under the same environment, so this checks the grouping and the
    // folded silu, not the precision mode).
    {
        const ScopedEnv fp32_math("STRATA_FLINT_PREFILL_MATH", "fp32");
        DeviceBuffer<float> fp32_gate(mid_count), fp32_up(mid_count), fp32_down(out_count);
        dev::linear_batched_grouped(device_entries.pointer, experts, 0, x.pointer, nullptr,
                                    d_row_map.pointer, hidden, intermediate, counts[0],
                                    fp32_gate.pointer, stream.stream);
        dev::linear_batched_grouped(device_entries.pointer, experts, 1, x.pointer, nullptr,
                                    d_row_map.pointer, hidden, intermediate, counts[0],
                                    fp32_up.pointer, stream.stream);
        dev::linear_batched_grouped(device_entries.pointer, experts, 2, fp32_gate.pointer,
                                    fp32_up.pointer, nullptr, intermediate, hidden, counts[0],
                                    fp32_down.pointer, stream.stream);
        DeviceBuffer<float> ref_gate32(mid_count), ref_up32(mid_count), ref_mid32(mid_count),
            ref_down32(out_count);
        base_row = 0;
        for (int e = 0; e < experts; ++e) {
            const int rows = counts[static_cast<std::size_t>(e)];
            DeviceBuffer<float> gathered(static_cast<std::size_t>(rows) * hidden);
            dev::gather_rows(x.pointer, d_row_map.pointer + base_row, rows, hidden,
                             gathered.pointer, stream.stream);
            dev::linear_batched(gates[static_cast<std::size_t>(e)], gathered.pointer,
                                ref_gate32.pointer + base_row * intermediate, rows, stream.stream);
            dev::linear_batched(ups[static_cast<std::size_t>(e)], gathered.pointer,
                                ref_up32.pointer + base_row * intermediate, rows, stream.stream);
            dev::silu_mul(ref_gate32.pointer + base_row * intermediate,
                          ref_up32.pointer + base_row * intermediate,
                          ref_mid32.pointer + base_row * intermediate, rows * intermediate,
                          stream.stream);
            dev::linear_batched(downs[static_cast<std::size_t>(e)],
                                ref_mid32.pointer + base_row * intermediate,
                                ref_down32.pointer + base_row * hidden, rows, stream.stream);
            base_row += rows;
        }
        std::vector<float> actual_gate32(mid_count), actual_down32(out_count);
        std::vector<float> expected_gate32(mid_count), expected_down32(out_count);
        fp32_gate.download(actual_gate32, stream.stream);
        fp32_down.download(actual_down32, stream.stream);
        ref_gate32.download(expected_gate32, stream.stream);
        ref_down32.download(expected_down32, stream.stream);
        REQUIRE(dev::check(error));
        for (std::size_t i = 0; i < expected_gate32.size(); ++i)
            REQUIRE_NEAR(actual_gate32[i], expected_gate32[i], 1e-4F);
        for (std::size_t i = 0; i < expected_down32.size(); ++i)
            REQUIRE_NEAR(actual_down32[i], expected_down32[i], 1e-3F);
    }

    // Large-count scenario: several experts, counts spanning the 32-row tile
    // boundary and a second row tile, compared against the per-expert calls.
    {
        const std::vector<int> large_counts = {70, 33, 1, 32, 65, 17};
        const int large_experts = static_cast<int>(large_counts.size());
        int large_rows = 0;
        for (const int count : large_counts) large_rows += count;
        std::vector<std::uint8_t> large_data(layout.record_bytes * large_experts);
        for (int e = 0; e < large_experts; ++e) {
            const auto record = random_record(layout, rng);
            std::memcpy(large_data.data() + layout.record_bytes * static_cast<std::size_t>(e),
                        record.data(), layout.record_bytes);
        }
        DeviceBuffer<std::uint8_t> large_vram(large_data.size());
        large_vram.upload(large_data, stream.stream);
        std::vector<dev::GroupedExpertWeights> large_entries(large_experts);
        std::vector<dev::Linear> large_gates(large_experts), large_ups(large_experts),
            large_downs(large_experts);
        std::vector<int> large_offsets(large_experts + 1, 0);
        for (int e = 0; e < large_experts; ++e) {
            large_offsets[static_cast<std::size_t>(e) + 1] =
                large_offsets[static_cast<std::size_t>(e)] +
                large_counts[static_cast<std::size_t>(e)];
        }
        for (int e = 0; e < large_experts; ++e) {
            const auto* base =
                large_vram.pointer + layout.record_bytes * static_cast<std::size_t>(e);
            const auto weight = expert_entry(layout, base, rng);
            large_gates[static_cast<std::size_t>(e)] =
                entry_linear(layout, weight.gate, weight.gate_scale, false);
            large_ups[static_cast<std::size_t>(e)] =
                entry_linear(layout, weight.up, weight.up_scale, false);
            large_downs[static_cast<std::size_t>(e)] =
                entry_linear(layout, weight.down, weight.down_scale, true);
            auto& entry = large_entries[static_cast<std::size_t>(e)];
            entry.gate = weight.gate;
            entry.up = weight.up;
            entry.down = weight.down;
            entry.gate_scale = weight.gate_scale;
            entry.up_scale = weight.up_scale;
            entry.down_scale = weight.down_scale;
            entry.row_offset = large_offsets[static_cast<std::size_t>(e)];
            entry.rows = large_counts[static_cast<std::size_t>(e)];
        }
        DeviceBuffer<dev::GroupedExpertWeights> large_device_entries(large_experts);
        large_device_entries.upload(large_entries, stream.stream);
        std::vector<int> large_rows_map(large_rows);
        for (int r = 0; r < large_rows; ++r)
            large_rows_map[static_cast<std::size_t>(r)] = (r * 11 + 5) % source_rows;
        DeviceBuffer<int> large_d_rows(large_rows);
        large_d_rows.upload(large_rows_map, stream.stream);
        const std::size_t large_mid = static_cast<std::size_t>(large_rows) * intermediate;
        const std::size_t large_out = static_cast<std::size_t>(large_rows) * hidden;
        DeviceBuffer<float> large_gate_out(large_mid), large_up_out(large_mid),
            large_down_out(large_out), large_ref_gate(large_mid), large_ref_up(large_mid),
            large_ref_mid(large_mid), large_ref_down(large_out);
        dev::linear_batched_grouped(large_device_entries.pointer, large_experts, 0, x.pointer,
                                    nullptr, large_d_rows.pointer, hidden, intermediate, 70,
                                    large_gate_out.pointer, stream.stream);
        dev::linear_batched_grouped(large_device_entries.pointer, large_experts, 1, x.pointer,
                                    nullptr, large_d_rows.pointer, hidden, intermediate, 70,
                                    large_up_out.pointer, stream.stream);
        dev::linear_batched_grouped(large_device_entries.pointer, large_experts, 2,
                                    large_gate_out.pointer, large_up_out.pointer, nullptr,
                                    intermediate, hidden, 70, large_down_out.pointer,
                                    stream.stream);
        for (int e = 0; e < large_experts; ++e) {
            const int rows = large_counts[static_cast<std::size_t>(e)];
            const int expert_offset = large_offsets[static_cast<std::size_t>(e)];
            DeviceBuffer<float> gathered(static_cast<std::size_t>(rows) * hidden);
            dev::gather_rows(x.pointer, large_d_rows.pointer + expert_offset, rows, hidden,
                             gathered.pointer, stream.stream);
            dev::linear_batched(large_gates[static_cast<std::size_t>(e)], gathered.pointer,
                                large_ref_gate.pointer + expert_offset * intermediate, rows,
                                stream.stream);
            dev::linear_batched(large_ups[static_cast<std::size_t>(e)], gathered.pointer,
                                large_ref_up.pointer + expert_offset * intermediate, rows,
                                stream.stream);
            dev::silu_mul(large_ref_gate.pointer + expert_offset * intermediate,
                          large_ref_up.pointer + expert_offset * intermediate,
                          large_ref_mid.pointer + expert_offset * intermediate,
                          rows * intermediate, stream.stream);
            dev::linear_batched(large_downs[static_cast<std::size_t>(e)],
                                large_ref_mid.pointer + expert_offset * intermediate,
                                large_ref_down.pointer + expert_offset * hidden, rows,
                                stream.stream);
        }
        std::vector<float> large_actual_gate(large_mid), large_expected_gate(large_mid),
            large_actual_down(large_out), large_expected_down(large_out);
        large_gate_out.download(large_actual_gate, stream.stream);
        large_ref_gate.download(large_expected_gate, stream.stream);
        large_down_out.download(large_actual_down, stream.stream);
        large_ref_down.download(large_expected_down, stream.stream);
        REQUIRE(dev::check(error));
        // Experts with more than one row run the same FP16 tile machinery in
        // both paths, so they agree to accumulation rounding. The single-row
        // expert compares against the FP32 GEMV path instead (linear_batched
        // dispatches m == 1 to linear()), whose difference is bounded by the
        // FP16 activation rounding exactly as in the linear_batched tests.
        for (int e = 0; e < large_experts; ++e) {
            const int expert_offset = large_offsets[static_cast<std::size_t>(e)];
            const int count = large_counts[static_cast<std::size_t>(e)];
            if (count > 1) {
                for (std::size_t i = 0;
                     i < static_cast<std::size_t>(count) * static_cast<std::size_t>(intermediate);
                     ++i) {
                    const std::size_t at =
                        static_cast<std::size_t>(expert_offset) *
                            static_cast<std::size_t>(intermediate) +
                        i;
                    REQUIRE_NEAR(large_actual_gate[at], large_expected_gate[at], 1e-5F);
                }
                for (std::size_t i = 0;
                     i < static_cast<std::size_t>(count) * static_cast<std::size_t>(hidden); ++i) {
                    const std::size_t at =
                        static_cast<std::size_t>(expert_offset) *
                            static_cast<std::size_t>(hidden) +
                        i;
                    REQUIRE_NEAR(large_actual_down[at], large_expected_down[at], 1e-5F);
                }
            } else {
                for (int row = 0; row < count; ++row) {
                    double row_norm = 0.0;
                    for (int k = 0; k < hidden; ++k) {
                        const int source =
                            large_rows_map[static_cast<std::size_t>(expert_offset + row)];
                        row_norm += std::fabs(static_cast<double>(
                            x_host[static_cast<std::size_t>(source) * hidden + k]));
                    }
                    const double bound = 4.0e-3 * 5.625 * row_norm;
                    for (int i = 0; i < intermediate; ++i) {
                        const std::size_t at = static_cast<std::size_t>(expert_offset + row) *
                                                   static_cast<std::size_t>(intermediate) +
                                               static_cast<std::size_t>(i);
                        REQUIRE_NEAR(large_actual_gate[at], large_expected_gate[at],
                                     static_cast<float>(bound));
                    }
                }
            }
        }
    }

    // scatter_add_grouped: four rows, two ranks each, slots into an 8-row
    // grouped buffer.
    const int scatter_rows = 4, ranks = 2;
    const std::vector<int> slots = {5, 1, 0, 7, 3, 2, 6, 4};
    // Indexed by grouped slot, matching the runtime's grouped weight array.
    const std::vector<float> weights = {0.5F, 0.75F, 0.0F, 1.0F, 0.7F, 0.25F, 0.3F, 0.5F};
    const std::size_t expert_out_count = 8 * static_cast<std::size_t>(hidden);
    DeviceBuffer<float> expert_out(expert_out_count), scatter_out(
        static_cast<std::size_t>(scatter_rows) * hidden);
    DeviceBuffer<int> d_slots(slots.size());
    DeviceBuffer<float> d_weights(weights.size());
    const std::vector<float> expert_values = random_vector(expert_out_count, rng, 1.0F);
    expert_out.upload(expert_values, stream.stream);
    d_slots.upload(slots, stream.stream);
    d_weights.upload(weights, stream.stream);
    dev::scatter_add_grouped(expert_out.pointer, d_slots.pointer, d_weights.pointer,
                             scatter_rows, ranks, hidden, scatter_out.pointer, stream.stream);
    std::vector<float> actual_scatter(static_cast<std::size_t>(scatter_rows) * hidden);
    scatter_out.download(actual_scatter, stream.stream);
    REQUIRE(dev::check(error));
    for (int row = 0; row < scatter_rows; ++row) {
        for (int d = 0; d < hidden; ++d) {
            float expected = 0.0F;
            for (int r = 0; r < ranks; ++r) {
                const std::size_t slot = static_cast<std::size_t>(
                    slots[static_cast<std::size_t>(row * ranks + r)]);
                expected += weights[slot] *
                            expert_values[slot * static_cast<std::size_t>(hidden) +
                                          static_cast<std::size_t>(d)];
            }
            REQUIRE_NEAR(actual_scatter[static_cast<std::size_t>(row) * hidden + d], expected,
                         1e-5F);
        }
    }
}
