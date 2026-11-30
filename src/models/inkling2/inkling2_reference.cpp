#include "strata/models/inkling2/inkling2_reference.hpp"

#include "strata/kernels/ggml_half.hpp"
#include "strata/kernels/ggml_q5_k.hpp"
#include "strata/kernels/ggml_q8_0.hpp"
#include "strata/models/inkling2/inkling2_checkpoint.hpp"
#include "strata/platform/numerics.hpp"
#include "strata/platform/result.hpp"
#include "strata/platform/worker_pool.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace strata::inkling2 {
namespace {

// ---------------------------------------------------------------------------
// Storage decode. Q8_0 and Q5_K use the shared GGML kernels; BF16 and NVFP4
// reproduce ggml's dequantize_row_* (ggml/src/ggml-quants.c) bit for bit.
// ---------------------------------------------------------------------------

constexpr std::uint32_t kTypeF32 = 0U;
constexpr std::uint32_t kTypeF16 = 1U;
constexpr std::uint32_t kTypeQ8_0 = 8U;
constexpr std::uint32_t kTypeQ5_K = 13U;
constexpr std::uint32_t kTypeBF16 = 30U;
constexpr std::uint32_t kTypeNVFP4 = 40U;

std::uint16_t load_u16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(p[0] | (p[1] << 8U));
}

float bf16_to_f32(std::uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16U);
}

float f16_round(float value) noexcept { return ggml_fp16_to_f32(ggml_f32_to_fp16(value)); }

// ggml_ue4m3_to_fp32: unsigned E4M3 (bias 7), returned x0.5 because ggml's
// FP4 table holds 2x the E2M1 values. 0x00 and 0x7F decode to zero, and the
// sign bit is ignored.
float ue4m3_half_to_f32(std::uint8_t x) noexcept {
    if (x == 0U || x == 0x7FU) return 0.0F;
    const int exponent = (x >> 3U) & 0xF;
    const int mantissa = x & 0x7;
    const float raw = exponent == 0
                          ? std::ldexp(static_cast<float>(mantissa), -9)
                          : std::ldexp(1.0F + static_cast<float>(mantissa) / 8.0F, exponent - 7);
    return raw * 0.5F;
}

constexpr std::array<std::int8_t, 16> kFp4Values{0, 1, 2,  3,  4,  6,  8,  12,
                                                 0, -1, -2, -3, -4, -6, -8, -12};

void decode_nvfp4(const std::uint8_t* row, std::size_t count, float* out) noexcept {
    // block_nvfp4 = 64 values in 36 bytes: UE4M3 d[4] (one per 16 values), then
    // qs[32]. Sub-block s uses qs[8s..8s+7]; byte j holds element j in its low
    // nibble and element j + 8 in its high nibble.
    for (std::size_t block = 0; block < count / 64U; ++block) {
        const std::uint8_t* b = row + block * 36U;
        for (std::size_t s = 0; s < 4U; ++s) {
            const float d = ue4m3_half_to_f32(b[s]);
            float* y = out + block * 64U + s * 16U;
            for (std::size_t j = 0; j < 8U; ++j) {
                const std::uint8_t q = b[4U + s * 8U + j];
                y[j] = static_cast<float>(kFp4Values[q & 0xFU]) * d;
                y[j + 8U] = static_cast<float>(kFp4Values[q >> 4U]) * d;
            }
        }
    }
}

bool supported_type(std::uint32_t type) noexcept {
    return type == kTypeF32 || type == kTypeF16 || type == kTypeQ8_0 || type == kTypeQ5_K ||
           type == kTypeBF16 || type == kTypeNVFP4;
}

std::uint64_t block_values(std::uint32_t type) noexcept {
    switch (type) {
        case kTypeQ8_0: return 32U;
        case kTypeQ5_K: return 256U;
        case kTypeNVFP4: return 64U;
        default: return 1U;
    }
}

// The caller has validated the type and that count is whole blocks.
void decode_row_unchecked(std::uint32_t type, const std::uint8_t* row, std::size_t count,
                          float* out) {
    switch (type) {
        case kTypeF32: std::memcpy(out, row, count * sizeof(float)); return;
        case kTypeF16:
            for (std::size_t i = 0; i < count; ++i) out[i] = ggml_fp16_to_f32(load_u16(row + 2U * i));
            return;
        case kTypeBF16:
            for (std::size_t i = 0; i < count; ++i) out[i] = bf16_to_f32(load_u16(row + 2U * i));
            return;
        case kTypeQ8_0:
            if (!ggml_q8_0_dequantize_rows(row, 1, static_cast<int>(count), out).ok()) {
                throw std::runtime_error("Q8_0 row decode failed");
            }
            return;
        case kTypeQ5_K:
            if (!ggml_q5_k_dequantize_rows(row, 1, static_cast<int>(count), out).ok()) {
                throw std::runtime_error("Q5_K row decode failed");
            }
            return;
        case kTypeNVFP4: decode_nvfp4(row, count, out); return;
        default: throw std::runtime_error("unsupported GGML type " + std::to_string(type));
    }
}

// ---------------------------------------------------------------------------
// llama.cpp CPU activation roundings (Inkling2Numerics::LlamaCppCpu).
// ---------------------------------------------------------------------------

// ggml-cpu x86 quantize_row_q8_0 (AVX2 path): d = amax/127 stored as f16,
// q = round-half-even(x * 127/amax).
void q8_0_round_trip(std::span<float> x) {
    for (std::size_t base = 0; base < x.size(); base += 32U) {
        float amax = 0.0F;
        for (std::size_t j = 0; j < 32U; ++j) amax = std::max(amax, std::fabs(x[base + j]));
        const float d = ggml_fp16_to_f32(ggml_f32_to_fp16(amax / 127.0F));
        const float id = amax != 0.0F ? 127.0F / amax : 0.0F;
        for (std::size_t j = 0; j < 32U; ++j) {
            x[base + j] = std::nearbyint(x[base + j] * id) * d;
        }
    }
}

// ggml quantize_row_q8_K_ref (also the x86 path): scale from the signed value
// of largest magnitude, q = nearest_int(-127/max * x) capped at 127, d = 1/iscale.
void q8_k_round_trip(std::span<float> x) {
    for (std::size_t base = 0; base < x.size(); base += 256U) {
        float max = 0.0F;
        float amax = 0.0F;
        for (std::size_t j = 0; j < 256U; ++j) {
            const float ax = std::fabs(x[base + j]);
            if (ax > amax) {
                amax = ax;
                max = x[base + j];
            }
        }
        if (amax == 0.0F) {
            std::fill_n(x.begin() + static_cast<std::ptrdiff_t>(base), 256U, 0.0F);
            continue;
        }
        const float iscale = -127.0F / max;
        const float d = 1.0F / iscale;
        for (std::size_t j = 0; j < 256U; ++j) {
            const float q = std::min(127.0F, std::nearbyint(iscale * x[base + j]));
            x[base + j] = d * q;
        }
    }
}

}  // namespace

std::uint64_t inkling2_row_bytes(std::uint32_t ggml_type, std::uint64_t count) {
    switch (ggml_type) {
        case kTypeF32: return count * 4U;
        case kTypeF16:
        case kTypeBF16: return count * 2U;
        case kTypeQ8_0: return count / 32U * 34U;
        case kTypeQ5_K: return count / 256U * 176U;
        case kTypeNVFP4: return count / 64U * 36U;
        default: return 0U;
    }
}

ValidationResult inkling2_decode_row(std::uint32_t ggml_type, const void* row, std::size_t count,
                                     float* out) {
    ValidationResult result;
    if (!supported_type(ggml_type)) {
        result.errors.push_back("unsupported GGML type " + std::to_string(ggml_type));
    } else if (count % block_values(ggml_type) != 0U) {
        result.errors.push_back("row length " + std::to_string(count) +
                                " is not a whole number of blocks");
    } else if (row == nullptr || out == nullptr) {
        result.errors.emplace_back("null row or output");
    } else {
        decode_row_unchecked(ggml_type, static_cast<const std::uint8_t*>(row), count, out);
    }
    return result;
}

std::vector<float> inkling2_llamacpp_activation(std::uint32_t weight_type,
                                                std::span<const float> activation) {
    std::vector<float> x(activation.begin(), activation.end());
    switch (weight_type) {
        case kTypeQ8_0:
        case kTypeNVFP4: q8_0_round_trip(x); break;
        case kTypeQ5_K: q8_k_round_trip(x); break;
        case kTypeBF16:
            for (float& value : x) value = bf16_round_f32(value);
            break;
        case kTypeF16:
            for (float& value : x) value = f16_round(value);
            break;
        default: break;
    }
    return x;
}

const std::vector<float>* Inkling2Capture::find(std::string_view name, std::size_t token) const {
    const auto found = nodes.find(name);
    if (found == nodes.end() || token >= found->second.size()) return nullptr;
    return &found->second[token];
}

namespace {

// Read-only whole-file mapping of the checkpoint.
class MappedFile {
public:
    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    ~MappedFile() {
        if (data_ != nullptr) munmap(data_, bytes_);
    }

    [[nodiscard]] ValidationResult open(const std::string& path) {
        ValidationResult result;
        const int descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (descriptor < 0) {
            result.errors.push_back("cannot open " + path + ": " + std::strerror(errno));
            return result;
        }
        struct stat status {};
        if (fstat(descriptor, &status) != 0 || status.st_size <= 0) {
            result.errors.push_back("cannot size " + path + ": " + std::strerror(errno));
            ::close(descriptor);
            return result;
        }
        bytes_ = static_cast<std::size_t>(status.st_size);
        void* address = mmap(nullptr, bytes_, PROT_READ, MAP_SHARED, descriptor, 0);
        ::close(descriptor);
        if (address == MAP_FAILED) {
            result.errors.push_back("cannot map " + path + ": " + std::strerror(errno));
            bytes_ = 0;
            return result;
        }
        data_ = address;
        return result;
    }

    [[nodiscard]] const std::uint8_t* data() const noexcept {
        return static_cast<const std::uint8_t*>(data_);
    }
    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }

private:
    void* data_ = nullptr;
    std::size_t bytes_ = 0;
};

// A tensor in ggml order: rows of `in` values, `out` rows per slice, `slices`
// slices (experts). `y = W x` reads row o of slice e.
struct Weight {
    const std::uint8_t* data = nullptr;
    std::uint32_t type = 0;
    std::uint64_t in = 0;
    std::uint64_t out = 1;
    std::uint64_t slices = 1;
    std::uint64_t row_bytes = 0;

    [[nodiscard]] explicit operator bool() const noexcept { return data != nullptr; }
};

double dot(const float* a, const float* b, std::size_t n) noexcept {
    // Four fixed partial sums in double: deterministic, and far below F32 rounding.
    double s0 = 0.0;
    double s1 = 0.0;
    double s2 = 0.0;
    double s3 = 0.0;
    std::size_t i = 0;
    for (; i + 4U <= n; i += 4U) {
        s0 += static_cast<double>(a[i]) * b[i];
        s1 += static_cast<double>(a[i + 1U]) * b[i + 1U];
        s2 += static_cast<double>(a[i + 2U]) * b[i + 2U];
        s3 += static_cast<double>(a[i + 3U]) * b[i + 3U];
    }
    for (; i < n; ++i) s0 += static_cast<double>(a[i]) * b[i];
    return (s0 + s1) + (s2 + s3);
}

// rms(x; eps) = x / sqrt(mean(x^2) + eps), no weight. The F32 formulation
// of ggml's rms_norm: squares summed in double, one F32 scale.
std::vector<float> rms(std::span<const float> x, double eps) {
    double sum = 0.0;
    for (const float v : x) sum += static_cast<double>(v * v);
    const auto mean = static_cast<float>(sum / static_cast<double>(x.size()));
    const float scale = 1.0F / std::sqrt(mean + static_cast<float>(eps));
    std::vector<float> y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) y[i] = x[i] * scale;
    return y;
}

void multiply(std::vector<float>& x, std::span<const float> w) {
    for (std::size_t i = 0; i < x.size(); ++i) x[i] *= w[i];
}

float sigmoid(float x) noexcept { return static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(x)))); }

std::span<const float> slice(const std::vector<float>& v, std::size_t offset, std::size_t count) {
    return std::span<const float>(v).subspan(offset, count);
}

// clip(): scale each row of `width` values by an optional per-channel weight,
// then shrink it to an L2 norm of at most `threshold` (norm + 1e-6 guard).
void clip_rows(std::vector<float>& x, std::size_t width, const float* scale, float threshold) {
    for (std::size_t base = 0; base < x.size(); base += width) {
        double sum = 0.0;
        for (std::size_t i = 0; i < width; ++i) {
            if (scale != nullptr) x[base + i] *= scale[base + i];
            sum += static_cast<double>(x[base + i]) * x[base + i];
        }
        const double norm = std::sqrt(sum) + 1e-6;
        const double factor = std::clamp(static_cast<double>(threshold) / norm, 0.0, 1.0);
        for (std::size_t i = 0; i < width; ++i) {
            x[base + i] = static_cast<float>(x[base + i] * factor);
        }
    }
}

// The last three inputs of one short convolution, oldest first; zero at the
// start of a sequence. These are the pre-conv inputs, not the outputs.
struct ConvHistory {
    std::array<std::vector<float>, 3> past;

    void reset(std::size_t channels) {
        for (auto& column : past) column.assign(channels, 0.0F);
    }
};

struct KvEntry {
    std::uint32_t position = 0;
    std::vector<float> k;  // [8 heads x 128]
    std::vector<float> v;
};

// Everything that persists between tokens for one logical visit.
struct VisitState {
    std::deque<KvEntry> kv;
    ConvHistory k_conv;     // state channels 0..1023
    ConvHistory v_conv;     // 1024..2047
    ConvHistory attn_conv;  // 2048..4351
    ConvHistory ffn_conv;   // 4352..6655
};

std::string visit_name(std::string_view name, std::uint32_t visit) {
    return std::string(name) + "-" + std::to_string(visit);
}

}  // namespace

struct Inkling2Reference::Impl {
    Inkling2Checkpoint checkpoint;
    Inkling2ReferenceOptions options;
    MappedFile file;
    std::unique_ptr<HostWorkerPool> pool;
    std::vector<VisitState> visits;
    std::uint32_t position = 0;
    // LoopCD: the depth bank and current stream the first core pass leaves, and
    // the reference logits and guidance weight they produce.
    std::vector<std::vector<float>> loop_blocks;
    std::vector<float> loop_cur;
    std::vector<float> first_loop_logits;
    double loopcd_weight = 0.0;

    // Model constants, from the validated config.
    std::size_t n_embd = 0;
    std::size_t n_head = 0;
    std::size_t n_head_kv = 0;
    std::size_t head_dim = 0;
    std::size_t n_rel = 0;
    std::size_t rel_extent = 0;
    std::size_t window = 0;
    std::size_t n_expert = 0;
    std::size_t n_used = 0;
    std::size_t expert_ff = 0;
    std::size_t n_vocab = 0;
    double eps = 1e-6;

    [[nodiscard]] bool llamacpp() const noexcept {
        return options.numerics == Inkling2Numerics::LlamaCppCpu;
    }

    // --- weights -----------------------------------------------------------

    [[nodiscard]] Weight find(const std::string& name) const {
        const Inkling2TensorView* view = checkpoint.find(name);
        if (view == nullptr) return {};
        Weight w;
        w.data = file.data() + view->absolute_offset;
        w.type = view->ggml_type;
        w.in = view->shape.at(0);
        w.out = view->shape.size() > 1 ? view->shape[1] : 1U;
        w.slices = view->shape.size() > 2 ? view->shape[2] : 1U;
        w.row_bytes = inkling2_row_bytes(w.type, w.in);
        return w;
    }

    [[nodiscard]] Weight need(const std::string& name) const {
        Weight w = find(name);
        if (!w) throw std::runtime_error("missing tensor " + name);
        return w;
    }

    [[nodiscard]] Weight block(std::uint32_t p, std::string_view suffix) const {
        return need("blk." + std::to_string(p) + "." + std::string(suffix));
    }

    [[nodiscard]] Weight block_optional(std::uint32_t p, std::string_view suffix) const {
        return find("blk." + std::to_string(p) + "." + std::string(suffix));
    }

    // Whole small tensor (norm weights, clips, queries, conv taps) as F32.
    [[nodiscard]] std::vector<float> values(const Weight& w) const {
        std::vector<float> out(w.in * w.out * w.slices);
        for (std::uint64_t row = 0; row < w.out * w.slices; ++row) {
            decode_row_unchecked(w.type, w.data + row * w.row_bytes, w.in, out.data() + row * w.in);
        }
        return out;
    }

    // y = W[:, :, slice] x, every product accumulated in double. In
    // LlamaCppCpu mode x first takes the round trip ggml's CPU backend applies.
    [[nodiscard]] std::vector<float> linear(const Weight& w, std::span<const float> x,
                                            std::uint64_t slice_index = 0,
                                            std::uint64_t rows = 0) const {
        if (x.size() != w.in) throw std::runtime_error("matvec input width mismatch");
        const std::vector<float> input =
            llamacpp() ? inkling2_llamacpp_activation(w.type, x) : std::vector<float>(x.begin(), x.end());
        const std::uint64_t n_rows = rows == 0 ? w.out : rows;
        std::vector<float> y(n_rows);
        const std::uint8_t* base = w.data + slice_index * w.out * w.row_bytes;
        constexpr std::uint64_t kRowsPerTask = 32U;
        const std::uint64_t tasks = (n_rows + kRowsPerTask - 1U) / kRowsPerTask;
        const auto status = pool->parallel_for(tasks, [&](std::size_t task) {
            std::vector<float> row(w.in);
            const std::uint64_t first = task * kRowsPerTask;
            const std::uint64_t last = std::min(n_rows, first + kRowsPerTask);
            for (std::uint64_t o = first; o < last; ++o) {
                decode_row_unchecked(w.type, base + o * w.row_bytes, w.in, row.data());
                y[o] = static_cast<float>(dot(row.data(), input.data(), w.in));
            }
        });
        if (!status.ok()) throw std::runtime_error("matvec worker failed: " + status.errors.front());
        return y;
    }

    // RMSNorm(x; w) = rms(x; 1e-6) * w. Records the pre-weight rms.
    [[nodiscard]] std::vector<float> norm(std::span<const float> x, const Weight& weight,
                                          Inkling2Capture* capture, const std::string& rms_name) const {
        std::vector<float> y = rms(x, eps);
        record(capture, rms_name, y);
        multiply(y, values(weight));
        return y;
    }

    static void record(Inkling2Capture* capture, const std::string& name, std::span<const float> v) {
        if (capture != nullptr) capture->nodes[name].emplace_back(v.begin(), v.end());
    }

    // Records a residual-stream node, then lets the capture's anchor replace it.
    static void record_anchor(Inkling2Capture* capture, const std::string& name, std::vector<float>& v) {
        if (capture == nullptr) return;
        auto& recorded = capture->nodes[name];
        recorded.push_back(v);
        if (capture->anchor) capture->anchor(name, recorded.size() - 1U, v);
    }

    // --- model pieces ------------------------------------------------------

    // Depth attention: softmax over the rms-normalised states (blocks + cur)
    // of S_i . query / sqrt(n_embd), mixing the NORMALISED states. `queries`
    // holds `n_query` contiguous columns of n_embd.
    [[nodiscard]] std::vector<std::vector<float>> mix(const std::vector<std::vector<float>>& blocks,
                                                      const std::vector<float>& cur,
                                                      const float* queries, std::size_t n_query) const {
        std::vector<std::vector<float>> states;
        states.reserve(blocks.size() + 1U);
        for (const auto& b : blocks) states.push_back(rms(b, 1e-6));
        states.push_back(rms(cur, 1e-6));
        const double scale = 1.0 / std::sqrt(static_cast<double>(n_embd));
        std::vector<std::vector<float>> out(n_query, std::vector<float>(n_embd));
        for (std::size_t q = 0; q < n_query; ++q) {
            std::vector<double> score(states.size());
            double max_score = -std::numeric_limits<double>::infinity();
            for (std::size_t i = 0; i < states.size(); ++i) {
                score[i] = static_cast<double>(static_cast<float>(
                               dot(states[i].data(), queries + q * n_embd, n_embd))) * scale;
                max_score = std::max(max_score, score[i]);
            }
            double sum = 0.0;
            for (double& s : score) {
                s = std::exp(s - max_score);
                sum += s;
            }
            for (std::size_t c = 0; c < n_embd; ++c) {
                double acc = 0.0;
                for (std::size_t i = 0; i < states.size(); ++i) acc += score[i] / sum * states[i][c];
                out[q][c] = static_cast<float>(acc);
            }
        }
        return out;
    }

    // Loop message controller j (0 attn/Q, 1 K, 2 V, 3 mlp/FFN):
    // h = down [rms(x); rms(m)], return (1 - tanh(forget h)) x + tanh(gain h) m.
    [[nodiscard]] std::vector<float> control(const std::vector<float>& x, const std::vector<float>& m,
                                             std::uint32_t p, int j) const {
        static constexpr std::array<std::string_view, 4> kModule{"attn", "k", "v", "mlp"};
        const std::string prefix = "loop_" + std::string(kModule[static_cast<std::size_t>(j)]);
        std::vector<float> both = rms(x, 1e-6);
        const std::vector<float> rm = rms(m, 1e-6);
        both.insert(both.end(), rm.begin(), rm.end());
        const std::vector<float> h = linear(block(p, prefix + "_down.weight"), both);
        const std::vector<float> gain = linear(block(p, prefix + "_gain.weight"), h);
        const std::vector<float> forget = linear(block(p, prefix + "_forget.weight"), h);
        std::vector<float> y(n_embd);
        for (std::size_t c = 0; c < n_embd; ++c) {
            const double g = std::tanh(static_cast<double>(gain[c]));
            const double f = std::tanh(static_cast<double>(forget[c]));
            y[c] = static_cast<float>((1.0 - f) * x[c] + g * m[c]);
        }
        return y;
    }

    // Causal short convolution with a residual. Static taps w[tap + 4c] with
    // tap 3 = current token; optional dynamic taps d[lag + 4*head] with lag 0 =
    // current, head = c / (C / heads). y = (x + static + dynamic) / sqrt(5 or 9).
    // Advances the history by this token's input.
    [[nodiscard]] std::vector<float> convolve(ConvHistory& history, const std::vector<float>& x,
                                              const Weight& taps, const std::vector<float>* dynamic) const {
        const std::size_t channels = x.size();
        const std::vector<float> w = values(taps);
        const std::size_t heads = dynamic != nullptr ? dynamic->size() / 4U : 1U;
        const std::size_t per_head = channels / heads;
        const double scale = 1.0 / std::sqrt(dynamic != nullptr ? 9.0 : 5.0);
        std::vector<float> y(channels);
        for (std::size_t c = 0; c < channels; ++c) {
            const std::array<double, 4> inputs{history.past[0][c], history.past[1][c],
                                               history.past[2][c], x[c]};  // oldest .. current
            double acc = x[c];
            for (std::size_t tap = 0; tap < 4U; ++tap) acc += w[c * 4U + tap] * inputs[tap];
            if (dynamic != nullptr) {
                const std::size_t head = c / per_head;
                for (std::size_t lag = 0; lag < 4U; ++lag) {
                    acc += (*dynamic)[lag + 4U * head] * inputs[3U - lag];
                }
            }
            y[c] = static_cast<float>(acc * scale);
        }
        history.past[0] = std::move(history.past[1]);
        history.past[1] = std::move(history.past[2]);
        history.past[2] = x;
        return y;
    }

    [[nodiscard]] std::vector<float> moe_impl(std::uint32_t p, std::span<const float> f,
                                              Inkling2Capture* capture, std::uint32_t visit) const;
    [[nodiscard]] std::vector<float> forward(std::uint32_t token, Inkling2Capture* capture);
    [[nodiscard]] std::vector<float> attention(std::uint32_t visit, std::uint32_t p,
                                               const std::array<std::vector<float>, 3>& inputs,
                                               Inkling2Capture* capture);
};

std::vector<float> Inkling2Reference::Impl::attention(std::uint32_t visit, std::uint32_t p,
                                                      const std::array<std::vector<float>, 3>& inputs,
                                                      Inkling2Capture* capture) {
    const Inkling2Config& config = checkpoint.config;
    const bool swa = config.sliding_window_pattern.at(visit);
    VisitState& state = visits.at(visit);
    const std::vector<float>& n_q = inputs[0];
    const std::vector<float>& n_k = inputs[1];
    const std::vector<float>& n_v = inputs[2];

    // Projections. FULL visits also project the dynamic conv taps.
    std::vector<float> q = linear(block(p, "attn_q.weight"), n_q);
    const std::vector<float> k0 = linear(block(p, "attn_k.weight"), n_k);
    const std::vector<float> v0 = linear(block(p, "attn_v.weight"), n_v);
    std::vector<float> r = linear(block(p, "attn_rel.weight"), n_q);
    const std::vector<float> sink = linear(block(p, "attn_sink_proj.weight"), n_q);
    const std::vector<float> gate = linear(block(p, "attn_gate.weight"), n_q);
    std::vector<float> dyn_k;
    std::vector<float> dyn_v;
    if (!swa) {
        dyn_k = linear(block(p, "attn_k_conv_proj.weight"), n_k);
        dyn_v = linear(block(p, "attn_v_conv_proj.weight"), n_v);
    }

    // K/V short convolutions over this visit's history.
    std::vector<float> k = convolve(state.k_conv, k0, block(p, "attn_k_conv.weight"), swa ? nullptr : &dyn_k);
    std::vector<float> v = convolve(state.v_conv, v0, block(p, "attn_v_conv.weight"), swa ? nullptr : &dyn_v);

    // Clips, v rms, log-scaled positions on FULL visits.
    const auto qk_clip = static_cast<float>(config.attention_qk_clip);
    clip_rows(q, head_dim, values(block(p, "attn_q_clip.weight")).data(), qk_clip);
    clip_rows(k, head_dim, nullptr, qk_clip);
    for (std::size_t h = 0; h < n_head_kv; ++h) {
        const std::vector<float> normed = rms(slice(v, h * head_dim, head_dim), eps);
        std::copy(normed.begin(), normed.end(), v.begin() + static_cast<std::ptrdiff_t>(h * head_dim));
    }
    clip_rows(r, n_rel, values(block(p, "attn_rel_clip.weight")).data(),
              static_cast<float>(config.attention_relative_clip));
    if (!swa) {
        // tau(pos) = 1 + alpha * ln(max(1, (pos + 1) / floor)); exactly 1 below pos 8191.
        const double ratio = (static_cast<double>(position) + 1.0) /
                             static_cast<double>(config.attention_log_scale_floor);
        const auto tau = static_cast<float>(1.0 + config.attention_log_scale_alpha *
                                                      std::log(std::max(1.0, ratio)));
        for (float& value : q) value *= tau;
        for (float& value : r) value *= tau;
    }
    record(capture, visit_name("Qcur", visit), q);
    record(capture, visit_name("Kcur", visit), k);
    record(capture, visit_name("Vcur", visit), v);
    record(capture, visit_name("Rcur", visit), r);

    // This visit's KV cache: post-conv/clip K, post-rms V.
    KvEntry entry{position, k, v};
    if (llamacpp() || options.round_kv_to_f16) {
        for (float& value : entry.k) value = f16_round(value);
        for (float& value : entry.v) value = f16_round(value);
    }
    state.kv.push_back(std::move(entry));
    if (swa) {
        // Keep keys with pos_i - pos_j < window: the token and the 1023 before it.
        while (state.kv.front().position + window <= position) state.kv.pop_front();
    }

    // Scores: q.k / sqrt(dh) + relative bias - sink logit, zero-sink softmax.
    const std::vector<float> rel_bias = values(block(p, "attn_rel_bias.weight"));  // [n_rel, extent]
    const std::size_t n_keys = state.kv.size();
    const std::size_t group = n_head / n_head_kv;
    const auto kq_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));
    std::vector<float> kq(n_head * n_keys);
    std::vector<float> kq_b(n_head * n_keys);
    std::vector<float> logits(n_head * n_keys);
    std::vector<float> probs(n_head * n_keys);
    std::vector<float> o(n_head * head_dim);
    for (std::size_t h = 0; h < n_head; ++h) {
        const std::size_t kv_head = h / group;
        const float* qh = q.data() + h * head_dim;
        const float* rh = r.data() + h * n_rel;
        double max_logit = 0.0;  // the zero sink takes part in the max
        for (std::size_t j = 0; j < n_keys; ++j) {
            const KvEntry& key = state.kv[j];
            const std::size_t at = h * n_keys + j;
            kq[at] = static_cast<float>(dot(qh, key.k.data() + kv_head * head_dim, head_dim));
            const std::size_t distance = position - key.position;
            double bias = 0.0;  // the padded column (distance >= extent) is zero
            if (distance < rel_extent) bias = dot(rel_bias.data() + distance * n_rel, rh, n_rel);
            kq_b[at] = static_cast<float>(static_cast<float>(bias) - sink[h]);
            logits[at] = kq[at] * kq_scale + kq_b[at];
            max_logit = std::max(max_logit, static_cast<double>(logits[at]));
        }
        double sum = std::exp(0.0 - max_logit);
        for (std::size_t j = 0; j < n_keys; ++j) sum += std::exp(logits[h * n_keys + j] - max_logit);
        for (std::size_t j = 0; j < n_keys; ++j) {
            const std::size_t at = h * n_keys + j;
            probs[at] = static_cast<float>(std::exp(logits[at] - max_logit) / sum);
        }
        for (std::size_t d = 0; d < head_dim; ++d) {
            double acc = 0.0;
            for (std::size_t j = 0; j < n_keys; ++j) {
                acc += static_cast<double>(probs[h * n_keys + j]) * state.kv[j].v[kv_head * head_dim + d];
            }
            o[h * head_dim + d] = static_cast<float>(acc);
        }
    }
    record(capture, visit_name("kq", visit), kq);
    record(capture, visit_name("kq_b", visit), kq_b);
    record(capture, visit_name("kq_mask_rel_pos", visit), kq_b);  // every recorded key is unmasked
    record(capture, visit_name("kq_soft_max", visit), probs);
    record(capture, visit_name("kqv", visit), o);
    record(capture, visit_name("kqv_out", visit), o);

    // Output gate, projection, post-conv.
    for (std::size_t c = 0; c < o.size(); ++c) o[c] *= sigmoid(gate[c]);
    const std::vector<float> projected = linear(block(p, "attn_output.weight"), o);
    std::vector<float> out = convolve(state.attn_conv, projected, block(p, "attn_post_conv.weight"), nullptr);
    record(capture, visit_name("attn_out", visit), out);
    return out;
}

std::vector<float> Inkling2Reference::Impl::moe_impl(std::uint32_t p, std::span<const float> f,
                                                     Inkling2Capture* capture, std::uint32_t visit) const {
    const Inkling2Config& config = checkpoint.config;
    const auto name = [visit](std::string_view n) { return visit_name(n, visit); };

    // Router: sigmoid scores; the bias only selects, the weights use the raw scores.
    const std::vector<float> logits = linear(block(p, "ffn_gate_inp.weight"), f);
    const std::vector<float> bias = values(block(p, "exp_probs_b.bias"));
    std::vector<float> probs(n_expert);
    std::vector<float> biased(n_expert);
    for (std::size_t e = 0; e < n_expert; ++e) {
        probs[e] = sigmoid(logits[e]);
        biased[e] = probs[e] + bias[e];
    }
    std::vector<std::uint32_t> order(n_expert);
    for (std::uint32_t e = 0; e < n_expert; ++e) order[e] = e;
    std::stable_sort(order.begin(), order.end(),
                     [&](std::uint32_t a, std::uint32_t b) { return biased[a] > biased[b]; });
    const std::vector<std::uint32_t> top(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(n_used));

    std::vector<float> weights(n_used);
    double sum = 0.0;
    for (std::size_t i = 0; i < n_used; ++i) {
        weights[i] = probs[top[i]];
        sum += weights[i];
    }
    const auto weights_sum = static_cast<float>(sum);
    const float weights_sum_clamped = weights_sum + 1e-20F;  // expert_weights_norm_eps
    std::vector<float> weights_norm(n_used);
    std::vector<float> weights_scaled(n_used);
    for (std::size_t i = 0; i < n_used; ++i) {
        weights_norm[i] = weights[i] / weights_sum_clamped;
        weights_scaled[i] = weights_norm[i] * static_cast<float>(config.expert_weights_scale);
    }
    if (capture != nullptr) {
        std::vector<float> order_f(order.begin(), order.end());
        std::vector<float> top_f(top.begin(), top.end());
        record(capture, name("ffn_moe_logits"), logits);
        record(capture, name("ffn_moe_probs"), probs);
        record(capture, name("ffn_moe_probs_biased"), biased);
        record(capture, name("ffn_moe_argsort"), order_f);
        record(capture, name("ffn_moe_topk"), top_f);
        record(capture, name("ffn_moe_weights"), weights);
        record(capture, name("ffn_moe_weights_sum"), std::span<const float>(&weights_sum, 1));
        record(capture, name("ffn_moe_weights_sum_clamped"), std::span<const float>(&weights_sum_clamped, 1));
        record(capture, name("ffn_moe_weights_norm"), weights_norm);
        record(capture, name("ffn_moe_weights_scaled"), weights_scaled);
    }

    // Experts: gate_up -> (x .scale) -> halves -> SiTU -> down -> (x .scale) -> x weight.
    const Weight gate_up = block(p, "ffn_gate_up_exps.weight");
    const Weight down = block(p, "ffn_down_exps.weight");
    const Weight gate_up_scale_w = block_optional(p, "ffn_gate_up_exps.scale");
    const Weight down_scale_w = block_optional(p, "ffn_down_exps.scale");
    const std::vector<float> gate_up_scale = gate_up_scale_w ? values(gate_up_scale_w) : std::vector<float>{};
    const std::vector<float> down_scale = down_scale_w ? values(down_scale_w) : std::vector<float>{};
    const auto beta = static_cast<float>(config.situ_beta);
    const auto linear_beta = static_cast<float>(config.situ_linear_beta);

    std::vector<float> all_gate_up;
    std::vector<float> all_gate;
    std::vector<float> all_up;
    std::vector<float> all_situ;
    std::vector<float> all_down;
    std::vector<float> all_weighted;
    std::vector<double> total(n_embd, 0.0);
    for (std::size_t i = 0; i < n_used; ++i) {
        const std::uint32_t e = top[i];
        std::vector<float> gu = linear(gate_up, f, e);
        if (!gate_up_scale.empty()) {
            for (float& value : gu) value *= gate_up_scale[e];
        }
        std::vector<float> situ(expert_ff);
        for (std::size_t c = 0; c < expert_ff; ++c) {
            const double g = gu[c];
            const double u = gu[expert_ff + c];
            const double act = beta * std::tanh(g / beta) * (1.0 / (1.0 + std::exp(-g)));
            situ[c] = static_cast<float>(act * (linear_beta * std::tanh(u / linear_beta)));
        }
        std::vector<float> d = linear(down, situ, e);
        if (!down_scale.empty()) {
            for (float& value : d) value *= down_scale[e];
        }
        std::vector<float> weighted(n_embd);
        for (std::size_t c = 0; c < n_embd; ++c) {
            weighted[c] = d[c] * weights_scaled[i];
            total[c] += weighted[c];
        }
        if (capture != nullptr) {
            all_gate_up.insert(all_gate_up.end(), gu.begin(), gu.end());
            all_gate.insert(all_gate.end(), gu.begin(), gu.begin() + static_cast<std::ptrdiff_t>(expert_ff));
            all_up.insert(all_up.end(), gu.begin() + static_cast<std::ptrdiff_t>(expert_ff), gu.end());
            all_situ.insert(all_situ.end(), situ.begin(), situ.end());
            all_down.insert(all_down.end(), d.begin(), d.end());
            all_weighted.insert(all_weighted.end(), weighted.begin(), weighted.end());
        }
    }
    std::vector<float> out(n_embd);
    for (std::size_t c = 0; c < n_embd; ++c) out[c] = static_cast<float>(total[c]);
    if (capture != nullptr) {
        record(capture, name("ffn_moe_gate_up"), all_gate_up);
        if (!gate_up_scale.empty()) record(capture, name("ffn_moe_gate_up_scaled"), all_gate_up);
        record(capture, name("ffn_moe_gate"), all_gate);
        record(capture, name("ffn_moe_up"), all_up);
        record(capture, name("ffn_moe_situ"), all_situ);
        record(capture, name(down_scale.empty() ? "ffn_moe_down" : "ffn_moe_down_scaled"), all_down);
        record(capture, name("ffn_moe_weighted"), all_weighted);
        record(capture, name("ffn_moe_out"), out);
    }
    return out;
}

std::vector<float> Inkling2Reference::Impl::forward(std::uint32_t token, Inkling2Capture* capture) {
    const Inkling2Config& config = checkpoint.config;

    // Embedding row, then token_embd_norm.
    const Weight embedding = need("token_embd.weight");
    std::vector<float> embd(n_embd);
    decode_row_unchecked(embedding.type, embedding.data + token * embedding.row_bytes, n_embd, embd.data());
    record(capture, "embd", embd);
    std::vector<float> cur = norm(embd, need("token_embd_norm.weight"), capture, "embd_rms");

    std::vector<std::vector<float>> blocks;
    const std::uint32_t core_start = config.loop_core_start;
    const std::uint32_t core_end = config.loop_core_end;
    const std::uint32_t n_core = config.num_loops > 1U ? core_end - core_start : 0U;
    std::vector<std::vector<float>> prelude_blocks;
    std::vector<float> prelude_cur;
    std::vector<std::vector<float>> bank;
    std::vector<float> bank_last;
    const std::vector<float> loop_res_query = n_core > 0U ? values(need("loop_res_query.weight")) : std::vector<float>{};
    const std::vector<float> loop_kv_res_query =
        n_core > 0U ? values(need("loop_kv_res_query.weight")) : std::vector<float>{};

    for (std::uint32_t visit = 0; visit < config.logical_block_count; ++visit) {
        const std::uint32_t p = config.physical_block(visit).value();
        const bool swa = config.sliding_window_pattern.at(visit);
        std::array<std::vector<float>, 4> messages;  // Q, K, V, FFN; empty outside passes >= 1
        bool has_messages = false;

        // Loop controller: pass 0 saves the prelude; later passes bank the
        // previous pass, restart from the prelude, and read messages.
        if (n_core > 0U && p >= core_start && p < core_end) {
            const std::uint32_t pass = (visit - core_start) / n_core;
            if (p == core_start) {
                if (pass == 0U) {
                    prelude_blocks = blocks;
                    prelude_cur = cur;
                } else {
                    bank.assign(blocks.begin() + static_cast<std::ptrdiff_t>(prelude_blocks.size() + 1U),
                                blocks.end());
                    bank_last = cur;
                    blocks = prelude_blocks;
                    cur = prelude_cur;
                }
            }
            if (pass > 0U) {
                const std::size_t column = 2U * (p - core_start);
                auto m_attn = mix(bank, bank_last, loop_res_query.data() + column * n_embd, 2U);
                auto m_kv = mix(bank, bank_last, loop_kv_res_query.data() + column * n_embd, 2U);
                messages[0] = std::move(m_attn[0]);
                messages[3] = std::move(m_attn[1]);
                messages[1] = std::move(m_kv[0]);
                messages[2] = std::move(m_kv[1]);
                has_messages = true;
            }
        }

        const std::vector<float> inp_sa = cur;

        // Attention inputs: one depth mix on SWA visits, one each for Q/K/V on FULL.
        std::array<std::vector<float>, 3> inputs{cur, cur, cur};
        if (const Weight query = block_optional(p, "attn_res_query.weight")) {
            const auto mixed = mix(blocks, cur, values(query).data(), query.out);
            for (std::size_t j = 0; j < 3U; ++j) inputs[j] = mixed[swa ? 0U : j];
        }
        if (has_messages) {
            for (int j = 0; j < 3; ++j) {
                inputs[static_cast<std::size_t>(j)] =
                    control(inputs[static_cast<std::size_t>(j)], messages[static_cast<std::size_t>(j)], p, j);
            }
            record(capture, visit_name("loop_q_inp", visit), inputs[0]);
            record(capture, visit_name("loop_k_inp", visit), inputs[1]);
            record(capture, visit_name("loop_v_inp", visit), inputs[2]);
        }
        static constexpr std::array<std::string_view, 3> kRmsName{"attn_rms_q", "attn_rms_k", "attn_rms_v"};
        if (swa && has_messages) {
            const Weight attn_norm = block(p, "attn_norm.weight");
            for (std::size_t j = 0; j < 3U; ++j) {
                inputs[j] = norm(inputs[j], attn_norm, capture, visit_name(kRmsName[j], visit));
            }
        } else if (swa) {
            inputs[0] = norm(inputs[0], block(p, "attn_norm.weight"), capture, visit_name(kRmsName[0], visit));
            inputs[1] = inputs[0];
            inputs[2] = inputs[0];
        } else {
            static constexpr std::array<std::string_view, 3> kFullNorm{
                "attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight"};
            for (std::size_t j = 0; j < 3U; ++j) {
                inputs[j] = norm(inputs[j], block(p, kFullNorm[j]), capture, visit_name(kRmsName[j], visit));
            }
        }

        const std::vector<float> attn_out = attention(visit, p, inputs, capture);

        // A block's first layer starts a new residual stream; the old one joins the blocks.
        if (p % config.attn_res_block_size == 0U) {
            blocks.push_back(inp_sa);
            cur = attn_out;
        } else {
            for (std::size_t c = 0; c < n_embd; ++c) cur[c] = inp_sa[c] + attn_out[c];
        }
        record_anchor(capture, visit_name("ffn_inp", visit), cur);
        const std::vector<float> ffn_inp = cur;

        // MoE input: depth mix, optional FFN message, ffn_norm.
        const Weight ffn_query = block(p, "ffn_res_query.weight");
        std::vector<float> f = std::move(mix(blocks, cur, values(ffn_query).data(), 1U)[0]);
        if (has_messages) {
            f = control(f, messages[3], p, 3);
            record(capture, visit_name("loop_ffn_inp", visit), f);
        }
        f = norm(f, block(p, "ffn_norm.weight"), capture, visit_name("ffn_rms", visit));

        const std::vector<float> moe_out = moe_impl(p, f, capture, visit);
        const std::vector<float> ffn_out =
            convolve(visits.at(visit).ffn_conv, moe_out, block(p, "ffn_post_conv.weight"), nullptr);
        record(capture, visit_name("ffn_out", visit), ffn_out);
        for (std::size_t c = 0; c < n_embd; ++c) cur[c] = ffn_inp[c] + ffn_out[c];
        record_anchor(capture, visit_name("l_out", visit), cur);
        // LoopCD: the state the output interface would consume if the first core
        // pass were the last one, taken where the next pass restarts from.
        if (options.loopcd.enabled() && n_core > 0U && config.num_loops > 1U &&
            visit + 1U == core_start + n_core) {
            loop_blocks = blocks;
            loop_cur = cur;
        }
    }

    // Output: depth mix over every block, output_norm, lm_head, softcap. LoopCD
    // runs the same interface on the state the first core pass leaves; that
    // second run records nothing, because a capture holds this token's single
    // output node.
    const auto output = [&](const std::vector<std::vector<float>>& streams, const std::vector<float>& current,
                            Inkling2Capture* where) {
        const std::vector<float> z =
            std::move(mix(streams, current, values(need("output_res_query.weight")).data(), 1U)[0]);
        const std::vector<float> result_norm = norm(z, need("output_norm.weight"), where, "output_rms");
        record(where, "result_norm", result_norm);
        std::vector<float> result = linear(need("output.weight"), result_norm, 0, n_vocab);
        const double cap = config.final_logit_softcapping;
        if (cap != 0.0) {
            for (float& value : result) value = static_cast<float>(cap * std::tanh(value / cap));
        }
        record(where, "result_output", result);
        return result;
    };
    std::vector<float> logits = output(blocks, cur, capture);
    first_loop_logits.clear();
    loopcd_weight = 0.0;
    if (options.loopcd.enabled() && !loop_cur.empty()) {
        first_loop_logits = output(loop_blocks, loop_cur, nullptr);
        loopcd_weight = inkling2::loopcd_weight(options.loopcd, first_loop_logits);
        loopcd_combine(logits, first_loop_logits, loopcd_weight);
    }
    loop_blocks.clear();
    loop_cur.clear();
    ++position;
    return logits;
}

Inkling2Reference::Inkling2Reference(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Inkling2Reference::~Inkling2Reference() = default;

ParseResult<std::unique_ptr<Inkling2Reference>> Inkling2Reference::open(const std::string& gguf_path,
                                                                        Inkling2ReferenceOptions options) {
    ParseResult<std::unique_ptr<Inkling2Reference>> result;
    auto impl = std::make_unique<Impl>();
    auto checkpoint = open_inkling2_checkpoint(gguf_path);
    if (!checkpoint.ok()) {
        result.errors = std::move(checkpoint.errors);
        return result;
    }
    impl->checkpoint = std::move(checkpoint.value);
    impl->options = options;
    const auto mapped = impl->file.open(gguf_path);
    if (!mapped.ok()) {
        result.errors = mapped.errors;
        return result;
    }
    for (const auto& tensor : impl->checkpoint.tensors) {
        if (!supported_type(tensor.ggml_type)) {
            result.errors.push_back("unsupported tensor type for " + tensor.name);
        } else if (tensor.absolute_offset + tensor.bytes > impl->file.size()) {
            result.errors.push_back("tensor exceeds the mapped file: " + tensor.name);
        }
    }
    if (!result.errors.empty()) return result;

    const Inkling2Config& config = impl->checkpoint.config;
    impl->n_embd = config.embedding_length;
    impl->n_head = config.head_count.at(0);
    impl->n_head_kv = config.head_count_kv.at(0);
    impl->head_dim = config.key_length;
    impl->n_rel = config.attention_relative_length;
    impl->rel_extent = config.attention_relative_extent;
    impl->window = config.sliding_window;
    impl->n_expert = config.expert_count;
    impl->n_used = config.expert_used_count;
    impl->expert_ff = config.expert_feed_forward_length;
    impl->n_vocab = config.vocab_size_unpadded;
    impl->eps = config.rms_norm_eps;
    for (std::uint32_t visit = 0; visit < config.logical_block_count; ++visit) {
        if (config.head_count.at(visit) != impl->n_head || config.head_count_kv.at(visit) != impl->n_head_kv) {
            result.errors.emplace_back("the reference assumes one head layout for every visit");
            return result;
        }
    }
    std::size_t threads = options.threads;
    if (threads == 0U) threads = std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1U, 8U);
    impl->pool = std::make_unique<HostWorkerPool>(threads);
    result.value.reset(new Inkling2Reference(std::move(impl)));
    result.value->reset();
    return result;
}

const Inkling2Config& Inkling2Reference::config() const noexcept { return impl_->checkpoint.config; }

std::uint32_t Inkling2Reference::position() const noexcept { return impl_->position; }

std::span<const float> Inkling2Reference::first_loop_logits() const noexcept {
    return impl_->first_loop_logits;
}

double Inkling2Reference::loopcd_weight() const noexcept { return impl_->loopcd_weight; }

void Inkling2Reference::reset() {
    Impl& impl = *impl_;
    const std::size_t kv = impl.n_head_kv * impl.head_dim;
    impl.visits.assign(impl.checkpoint.config.logical_block_count, VisitState{});
    for (VisitState& state : impl.visits) {
        state.k_conv.reset(kv);
        state.v_conv.reset(kv);
        state.attn_conv.reset(impl.n_embd);
        state.ffn_conv.reset(impl.n_embd);
    }
    impl.position = 0;
    impl.loop_blocks.clear();
    impl.loop_cur.clear();
    impl.first_loop_logits.clear();
    impl.loopcd_weight = 0.0;
}

ParseResult<std::vector<float>> Inkling2Reference::decode(std::uint32_t token, Inkling2Capture* capture) {
    ParseResult<std::vector<float>> result;
    if (token >= impl_->n_vocab) {
        result.errors.push_back("token id " + std::to_string(token) + " is outside the vocabulary");
        return result;
    }
    try {
        result.value = impl_->forward(token, capture);
    } catch (const std::exception& error) {
        result.errors.emplace_back(error.what());
    }
    return result;
}

ParseResult<std::vector<float>> Inkling2Reference::prefill(std::span<const std::uint32_t> tokens,
                                                           Inkling2Capture* capture) {
    ParseResult<std::vector<float>> result;
    if (tokens.empty()) {
        result.errors.emplace_back("prefill needs at least one token");
        return result;
    }
    for (const std::uint32_t token : tokens) {
        result = decode(token, capture);
        if (!result.ok()) return result;
    }
    return result;
}

ParseResult<std::vector<float>> Inkling2Reference::moe(std::uint32_t block, std::span<const float> input,
                                                       Inkling2Capture* capture, std::uint32_t visit) {
    ParseResult<std::vector<float>> result;
    if (block >= impl_->checkpoint.config.block_count || input.size() != impl_->n_embd) {
        result.errors.emplace_back("moe: block index or input width out of range");
        return result;
    }
    try {
        result.value = impl_->moe_impl(block, input, capture, visit);
    } catch (const std::exception& error) {
        result.errors.emplace_back(error.what());
    }
    return result;
}

}  // namespace strata::inkling2
