#include "test.hpp"

#include "strata/models/inkling2/inkling2_attention.hpp"
#include "strata/models/inkling2/inkling2_kv4.hpp"
#include "strata/models/inkling2/inkling2_sparse.hpp"

#if defined(STRATA_HAS_INKLING2_ATTENTION_CUDA)
#include "strata/kernels/ggml_half.hpp"
#include "strata/kernels/ggml_q8_0.hpp"
#include "strata/models/inkling2/inkling2_checkpoint.hpp"
#include "strata/platform/json_value.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {

using namespace strata::inkling2;
using strata::JsonValue;
constexpr int emb = kAttentionEmbedding;
constexpr int heads = kAttentionHeads;
constexpr int dim = kAttentionHeadSize;
constexpr int q_width = heads * dim;
constexpr int kv_width = kAttentionKvHeads * dim;
constexpr int rel = kAttentionRelative;
constexpr int extent = kAttentionExtent;
constexpr int table_width = extent + 1;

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

struct MappedCheckpoint {
    Inkling2Checkpoint checkpoint;
    const std::byte* data{};
    explicit MappedCheckpoint(const std::filesystem::path& path) {
        auto loaded = open_inkling2_checkpoint(path.string());
        if (!loaded.ok()) throw std::runtime_error(loaded.errors.front());
        checkpoint = std::move(loaded.value);
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        REQUIRE(fd >= 0);
        void* map = mmap(nullptr, checkpoint.file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        REQUIRE(map != MAP_FAILED);
        data = static_cast<const std::byte*>(map);
    }
    ~MappedCheckpoint() { munmap(const_cast<std::byte*>(data), checkpoint.file_size); }
    MappedCheckpoint(const MappedCheckpoint&) = delete;
    MappedCheckpoint& operator=(const MappedCheckpoint&) = delete;
};

std::filesystem::path fixture_path(const char* env, std::string_view suffix) {
    if (const char* p = std::getenv(env); p && *p) {
        // A sanitized suite points this at /nonexistent; that is "no fixture".
        if (!std::filesystem::exists(p)) SKIP(std::string(env) + " does not exist: " + p);
        return p;
    }
    if (const char* home = std::getenv("HOME")) {
        auto path = std::filesystem::path(home) / suffix;
        if (std::filesystem::exists(path)) return path;
    }
    SKIP(std::string("set ") + env + " to run the Inkling 2 attention golden check");
}

const JsonValue& property(const JsonValue& value, std::string_view key) {
    const auto* p = value.find(key);
    REQUIRE(p != nullptr);
    return *p;
}

struct Fixture {
    std::filesystem::path root;
    JsonValue manifest;
    int tokens{};

    explicit Fixture(std::filesystem::path path) : root(std::move(path)) {
        std::ifstream file(root / "manifest.json");
        REQUIRE(file.good());
        const std::string json((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        std::string error;
        if (!strata::parse_json(json, manifest, error)) throw std::runtime_error(error);
        tokens = static_cast<int>(property(manifest, "prompt_ids").items.size());
        REQUIRE(tokens > 0);
    }

    const JsonValue& named(std::string_view name, std::string_view op) const {
        for (const auto& n : property(manifest, "nodes").items) {
            if (property(n, "name").text == name && property(n, "op").text == op) return n;
        }
        throw std::runtime_error("missing golden node " + std::string(name) + " (" + std::string(op) + ")");
    }

    std::vector<float> values(const JsonValue& node) const {
        std::size_t shape = 1;
        for (const auto& x : property(node, "ggml_ne").items) shape *= std::stoul(x.text);
        // These fixtures use NPY v1.0, little-endian f32, C-order. Shape and
        // logical axis order are supplied by the manifest.
        std::ifstream file(root / property(node, "file").text, std::ios::binary);
        std::array<unsigned char, 10> prefix{};
        REQUIRE(static_cast<bool>(file.read(reinterpret_cast<char*>(prefix.data()), prefix.size())));
        REQUIRE(prefix[0] == 0x93 && std::string_view(reinterpret_cast<char*>(prefix.data() + 1), 5) == "NUMPY");
        REQUIRE(prefix[6] == 1 && prefix[7] == 0);
        std::string header(static_cast<std::size_t>(prefix[8]) + 256 * prefix[9], '\0');
        REQUIRE(static_cast<bool>(file.read(header.data(), static_cast<std::streamsize>(header.size()))));
        REQUIRE(header.find("'<f4'") != std::string::npos && header.find("'fortran_order': False") != std::string::npos);
        std::vector<float> result(shape);
        REQUIRE(static_cast<bool>(file.read(reinterpret_cast<char*>(result.data()), static_cast<std::streamsize>(shape * sizeof(float)))));
        return result;
    }

    std::array<std::vector<float>, 3> pre_norm(int visit) const {
        const auto& nodes = property(manifest, "nodes").items;
        std::vector<std::size_t> norms;
        for (std::size_t j = 1; j < nodes.size(); ++j) {
            if (property(nodes[j], "name").text == "norm-" + std::to_string(visit)) {
                REQUIRE(property(nodes[j], "op").text == "RMS_NORM");
                norms.push_back(j - 1);
            }
        }
        // Attention RMSNorm inputs are emitted immediately before the norm
        // in the pinned source's callback order. The final norm is FFN.
        if (norms.size() == 2) return {values(nodes[norms.front()]), {}, {}};
        REQUIRE(norms.size() == 4);
        return {values(nodes[norms[2]]), values(nodes[norms[0]]), values(nodes[norms[1]])}; // graph order K,V,Q
    }
};

AttentionWeights upload_block(const MappedCheckpoint& file, int phys, bool full,
                              DeviceBytes& storage, std::size_t bytes) {
    std::size_t used = 0;
    const auto tensor = [&](std::string_view suffix) -> const void* {
        const auto* view = file.checkpoint.find("blk." + std::to_string(phys) + "." + std::string(suffix) + ".weight");
        REQUIRE(view != nullptr);
        auto* dst = static_cast<std::byte*>(storage.pointer) + used;
        REQUIRE(view->bytes <= bytes - used);
        gpu(cudaMemcpy(dst, file.data + view->absolute_offset, view->bytes, cudaMemcpyHostToDevice));
        used += static_cast<std::size_t>((view->bytes + 255) & ~std::uint64_t{255});
        return dst;
    };
    const auto fp = [&](std::string_view n) { return static_cast<const float*>(tensor(n)); };
    const auto bf = [&](std::string_view n) { return static_cast<const std::uint16_t*>(tensor(n)); };
    AttentionWeights w;
    w.q_norm = fp(full ? "attn_q_inp_norm" : "attn_norm");
    w.k_norm = full ? fp("attn_k_inp_norm") : w.q_norm;
    w.v_norm = full ? fp("attn_v_inp_norm") : w.q_norm;
    w.q = tensor("attn_q");
    w.k = tensor("attn_k");
    w.v = tensor("attn_v");
    w.rel = tensor("attn_rel");
    w.gate = tensor("attn_gate");
    w.output = tensor("attn_output");
    w.sink = bf("attn_sink_proj");
    w.k_dynamic = full ? bf("attn_k_conv_proj") : nullptr;
    w.v_dynamic = full ? bf("attn_v_conv_proj") : nullptr;
    w.k_conv = fp("attn_k_conv");
    w.v_conv = fp("attn_v_conv");
    w.post_conv = fp("attn_post_conv");
    w.q_clip = fp("attn_q_clip");
    w.rel_clip = fp("attn_rel_clip");
    w.rel_bias = fp("attn_rel_bias");
    return w;
}

std::vector<float> download(const float* device, int count, cudaStream_t stream) {
    std::vector<float> result(static_cast<std::size_t>(count));
    gpu(cudaMemcpyAsync(result.data(), device, result.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    gpu(cudaStreamSynchronize(stream));
    return result;
}

void require_ok(bool ok, const std::string& error) {
    if (!ok) throw std::runtime_error(error);
}

struct NodeError {
    double nrms{};
    double max_abs{};
};

NodeError measure(const std::vector<float>& actual, const std::vector<float>& ref) {
    REQUIRE(actual.size() == ref.size());
    double signal = 0, noise = 0, max_abs = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        REQUIRE(std::isfinite(actual[i]) && std::isfinite(ref[i]));
        const double delta = static_cast<double>(actual[i]) - ref[i];
        noise += delta * delta;
        signal += static_cast<double>(ref[i]) * ref[i];
        max_abs = std::max(max_abs, std::abs(delta));
    }
    return {std::sqrt(noise / std::max(signal, 1e-20)), max_abs};
}

void compare_golden(const Fixture& fixture, const MappedCheckpoint& file, const Stream& stream,
                    bool serial, std::array<NodeError, 7>& maxima) {
    Inkling2Attention attn;
    const int tokens = fixture.tokens;
    std::string error;
    require_ok(attn.initialize(tokens, tokens, stream.handle, error), error);
    constexpr std::size_t block_bytes = 32U << 20;
    DeviceBytes weights(block_bytes);
    DeviceBytes input(3U * emb * static_cast<std::size_t>(tokens) * sizeof(float));
    DeviceBytes output(emb * static_cast<std::size_t>(tokens) * sizeof(float));
    constexpr std::array<int, 7> widths{q_width, kv_width, kv_width, heads * rel, heads * table_width, q_width, emb};
    constexpr std::array<std::string_view, 7> names{"Qcur", "Kcur", "Vcur", "Rcur", "kq_b", "kqv_out", "attn_out"};
    constexpr std::array<std::string_view, 7> ops{"MUL", "MUL", "RMS_NORM", "MUL", "CONT", "CONT", "SCALE"};
    for (int visit = 0; visit < kAttentionVisits; ++visit) {
        const auto& config = file.checkpoint.config;
        const bool full = !config.sliding_window_pattern.at(static_cast<std::size_t>(visit));
        const auto phys = config.physical_block(static_cast<std::uint32_t>(visit));
        REQUIRE(phys.has_value());
        const auto w = upload_block(file, static_cast<int>(*phys), full, weights, block_bytes);
        const auto pre = fixture.pre_norm(visit);
        std::array<const float*, 3> device{};
        for (std::size_t j = 0; j < pre.size(); ++j) {
            if (pre[j].empty()) {
                device[j] = device[0];
            } else {
                REQUIRE(pre[j].size() == static_cast<std::size_t>(emb * tokens));
                auto* dst = input.floats() + j * emb * static_cast<std::size_t>(tokens);
                gpu(cudaMemcpyAsync(dst, pre[j].data(), pre[j].size() * sizeof(float), cudaMemcpyHostToDevice, stream.handle));
                device[j] = dst;
            }
        }
        std::array<std::vector<float>, widths.size()> actual;
        for (int t = 0; t < tokens;) {
            const int chunk = serial ? 1 : tokens;
            AttentionTrace trace;
            require_ok(attn.forward(visit, t, chunk, w,
                                   {device[0] + t * emb, device[1] + t * emb, device[2] + t * emb},
                                   output.floats(), error, &trace), error);
            const std::array taps{trace.q, trace.k, trace.v, trace.rel, trace.bias, trace.value_mix,
                                  static_cast<const float*>(output.floats())};
            for (std::size_t j = 0; j < taps.size(); ++j) {
                auto part = download(taps[j], chunk * widths[j], stream.handle);
                actual[j].insert(actual[j].end(), part.begin(), part.end());
            }
            t += chunk;
        }
        const auto suffix = "-" + std::to_string(visit);
        for (std::size_t i = 0; i < widths.size(); ++i) {
            const auto node_name = i == 6 && *phys % 6 == 0 ? "ffn_inp" : names[i];
            const auto& node = fixture.named(std::string(node_name) + suffix, ops[i]);
            const auto oracle = fixture.values(node);
            std::vector<float> gathered;
            if (i == 4) {
                const auto kv_cells = std::stoul(property(node, "ggml_ne").items.front().text);
                // The reference's first `tokens` cache cells contain the
                // prompt. Empty/future cells select the terminal bias entry.
                for (int h = 0; h < heads; ++h) {
                    for (int t = 0; t < tokens; ++t) {
                        const auto* table = actual[i].data() + (t * heads + h) * table_width;
                        for (std::size_t key = 0; key < kv_cells; ++key) {
                            gathered.push_back(table[key <= static_cast<std::size_t>(t) ? t - key : extent]);
                        }
                    }
                }
            }
            const auto diff = measure(i == 4 ? gathered : actual[i], oracle);
            maxima[i].nrms = std::max(maxima[i].nrms, diff.nrms);
            maxima[i].max_abs = std::max(maxima[i].max_abs, diff.max_abs);
            // The CPU oracle rounds activations for Q8_0 dot products;
            // this path keeps FP32 activations. An independent F32 recompute
            // reproduces the larger Vcur-47 error (up to 8.18%): the final
            // block's V projection error is amplified by conv/head RMSNorm.
            constexpr std::array<double, 7> limit{0.02, 0.02, 0.025, 0.02, 0.003, 0.025, 0.025};
            const double tolerance = i == 2 && visit == 47 ? 0.09 : limit[i];
            if (diff.nrms > tolerance) {
                throw std::runtime_error(fixture.root.filename().string() + "/" + std::string(node_name) + suffix +
                    ": normalized RMS error " + std::to_string(diff.nrms) + ", max abs " + std::to_string(diff.max_abs));
            }
        }
    }
}

struct SyntheticWeights {
    DeviceBytes in_q8{static_cast<std::size_t>(q_width * emb / 32) * sizeof(strata::GgmlBlockQ8_0)};
    DeviceBytes out_q8{static_cast<std::size_t>(emb * q_width / 32) * sizeof(strata::GgmlBlockQ8_0)};
    DeviceBytes bf16{static_cast<std::size_t>(32 * emb) * sizeof(std::uint16_t)};
    DeviceBytes slope{static_cast<std::size_t>(q_width) * sizeof(float)};
    DeviceBytes taps{static_cast<std::size_t>(4 * emb) * sizeof(float)};
    DeviceBytes table{static_cast<std::size_t>(extent * rel) * sizeof(float)};

    SyntheticWeights() {
        for (const auto* mem : {&in_q8, &out_q8}) {
            const bool is_input = mem == &in_q8;
            const int n = is_input ? q_width : emb;
            const int k = is_input ? emb : q_width;
            std::vector<strata::GgmlBlockQ8_0> weights(static_cast<std::size_t>(n * k / 32));
            for (int r = 0; r < n; ++r) {
                const int d = (r * 1783 + 11) % k;
                auto& block = weights[static_cast<std::size_t>(r * k / 32 + d / 32)];
                block.d = strata::ggml_f32_to_fp16(0.0625F);
                block.qs[d % 32] = static_cast<std::int8_t>((r & 1) ? 13 : -9);
            }
            gpu(cudaMemcpy(mem->pointer, weights.data(), weights.size() * sizeof(weights[0]), cudaMemcpyHostToDevice));
        }
        std::vector<std::uint16_t> bf(32 * emb);
        for (int row = 0; row < 32; ++row) bf[static_cast<std::size_t>(row * emb + row * 19)] = 0x3e80; // 0.25
        gpu(cudaMemcpy(bf16.pointer, bf.data(), bf.size() * sizeof(bf[0]), cudaMemcpyHostToDevice));
        std::vector<float> ones(q_width, 1.0F), w(4 * emb), b(extent * rel);
        for (std::size_t i = 0; i < w.size(); ++i) w[i] = 0.0625F * static_cast<float>(i % 4 + 1);
        for (std::size_t i = 0; i < b.size(); ++i) b[i] = std::sin(static_cast<float>(i) * 0.13F) * 0.2F;
        gpu(cudaMemcpy(slope.pointer, ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice));
        gpu(cudaMemcpy(taps.pointer, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice));
        gpu(cudaMemcpy(table.pointer, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    AttentionWeights weights(bool full) const {
        AttentionWeights w;
        w.q_norm = w.k_norm = w.v_norm = slope.floats();
        w.q = w.k = w.v = w.rel = w.gate = in_q8.pointer;
        w.output = out_q8.pointer;
        w.sink = static_cast<const std::uint16_t*>(bf16.pointer);
        w.k_dynamic = w.v_dynamic = full ? w.sink : nullptr;
        w.k_conv = w.v_conv = w.post_conv = taps.floats();
        w.q_clip = w.rel_clip = slope.floats();
        w.rel_bias = table.floats();
        return w;
    }
};

float round_to_kv(float x) { return strata::ggml_fp16_to_f32(strata::ggml_f32_to_fp16(x)); }

// Independent scalar reference for attention, starting at the tapped Q/K/V
// and unbiased-by-mask relative table. Test on both sides of the wrap and
// include the sink even when the key with largest logit isn't the sink.
std::vector<float> score_cpu(const float* q, const float* bias, const std::vector<float>& k,
                             const std::vector<float>& v, bool full, int query) {
    const int first = full ? 0 : std::max(0, query - extent + 1);
    std::vector<float> mix(q_width);
    for (int h = 0; h < heads; ++h) {
        std::vector<double> logits(static_cast<std::size_t>(query - first + 1));
        double largest = 0.0;
        for (int p = first; p <= query; ++p) {
            const auto offset = static_cast<std::size_t>(p * kv_width + h / 3 * dim);
            double dot = 0;
            for (int d = 0; d < dim; ++d) dot += static_cast<double>(q[h * dim + d]) * round_to_kv(k[offset + d]);
            auto& l = logits[static_cast<std::size_t>(p - first)];
            l = dot / std::sqrt(dim) + bias[h * table_width + std::min(query - p, extent)];
            largest = std::max(largest, l);
        }
        double denom = std::exp(-largest);
        std::array<double, dim> mean{};
        for (int p = first; p <= query; ++p) {
            const auto offset = static_cast<std::size_t>(p * kv_width + h / 3 * dim);
            const double weight = std::exp(logits[static_cast<std::size_t>(p - first)] - largest);
            denom += weight;
            for (int d = 0; d < dim; ++d) mean[static_cast<std::size_t>(d)] += weight * round_to_kv(v[offset + d]);
        }
        for (int d = 0; d < dim; ++d) mix[static_cast<std::size_t>(h * dim + d)] = static_cast<float>(mean[d] / denom);
    }
    return mix;
}

void check_wrap_and_split() {
    // An 8-token append straddles position 1024; the earliest rows still
    // need entries that a 1024-slot ring would prematurely overwrite.
    // Another append wraps the actual padded, 1151-slot ring before decode.
    constexpr int total = 1159;
    constexpr int batch = 128;
    const Stream stream;
    const SyntheticWeights weights;
    DeviceBytes input(static_cast<std::size_t>(batch * emb) * sizeof(float));
    DeviceBytes output(static_cast<std::size_t>(batch * emb) * sizeof(float));
    Inkling2Attention attn;
    std::string error;
    require_ok(attn.initialize(total, batch, stream.handle, error), error);
    REQUIRE(!attn.forward(0, 1, 1, weights.weights(false), {}, output.floats(), error));
    for (int visit : {0, 5, 18}) {
        const bool full = visit == 5;
        const auto w = weights.weights(full);
        std::vector<float> keys, values;
        for (int pos = 0; pos < total;) {
            const int n = pos < 1021 ? std::min(batch, 1021 - pos) : pos == 1021 ? 8 :
                          pos < 1149 ? std::min(batch, 1149 - pos) : pos == 1149 ? 9 : 1;
            std::vector<float> x(static_cast<std::size_t>(emb * n));
            for (int j = 0; j < n; ++j) {
                for (int c = 0; c < emb; ++c) {
                    const float t = static_cast<float>(pos + j);
                    const float d = static_cast<float>(c);
                    x[static_cast<std::size_t>(j * emb + c)] = std::sin(0.021F * t + 0.093F * d) +
                        0.4F * std::cos(0.063F * t + 0.005F * d) + 0.01F * static_cast<float>(visit);
                }
            }
            gpu(cudaMemcpyAsync(input.floats(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, stream.handle));
            AttentionTrace trace;
            require_ok(attn.forward(visit, pos, n, w, {input.floats(), input.floats(), input.floats()},
                                   output.floats(), error, &trace), error);
            auto part_k = download(trace.k, n * kv_width, stream.handle);
            auto part_v = download(trace.v, n * kv_width, stream.handle);
            keys.insert(keys.end(), part_k.begin(), part_k.end());
            values.insert(values.end(), part_v.begin(), part_v.end());
            if (pos == 0 || pos == 1021 || pos >= 1149) {
                for (int t : {0, n - 1}) {
                    const auto q = download(trace.q + t * q_width, q_width, stream.handle);
                    const auto b = download(trace.bias + t * heads * table_width, heads * table_width, stream.handle);
                    const auto got = download(trace.value_mix + t * q_width, q_width, stream.handle);
                    const auto reference = score_cpu(q.data(), b.data(), keys, values, full, pos + t);
                    const auto diff = measure(got, reference);
                    if (!(diff.nrms < 2.0e-5 && diff.max_abs < 4.0e-6)) {
                        throw std::runtime_error("visit " + std::to_string(visit) + " position " + std::to_string(pos + t) +
                                                 ": nrms " + std::to_string(diff.nrms) + " max abs " + std::to_string(diff.max_abs));
                    }
                }
            }
            pos += n;
        }
    }
    require_ok(attn.reset(error), error);
    REQUIRE(!attn.forward(0, total - 1, 1, weights.weights(false), {}, output.floats(), error));
    require_ok(attn.forward(0, 0, 1, weights.weights(false), {input.floats(), input.floats(), input.floats()},
                            output.floats(), error), error);
    gpu(cudaStreamSynchronize(stream.handle));
}


// Random native-format weights for the decode equivalence test. Each
// projection gets its own matrix so a swapped operand cannot go unnoticed.
struct RandomWeights {
    std::vector<std::unique_ptr<DeviceBytes>> storage;
    std::uint64_t seed;
    bool misalign; // place Q8_0 matrices at a 2-byte (not 16-byte) offset
    RandomWeights(std::uint64_t s, bool m) : seed(s), misalign(m) {}

    std::uint32_t next() {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(seed >> 33);
    }
    float uniform(float lo, float hi) { return lo + (hi - lo) * static_cast<float>(next() % 1000003) / 1000003.0F; }

    template <typename T>
    const T* upload(const std::vector<T>& host, std::size_t offset = 0) {
        storage.push_back(std::make_unique<DeviceBytes>(host.size() * sizeof(T) + offset));
        auto* dst = static_cast<std::byte*>(storage.back()->pointer) + offset;
        gpu(cudaMemcpy(dst, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
        return reinterpret_cast<const T*>(dst);
    }
    const void* q8(int rows, int columns) {
        std::vector<strata::GgmlBlockQ8_0> w(static_cast<std::size_t>(rows) * columns / 32);
        for (auto& b : w) {
            b.d = strata::ggml_f32_to_fp16(uniform(0.0005F, 0.004F));
            for (auto& q : b.qs) q = static_cast<std::int8_t>(static_cast<int>(next() % 255) - 127);
        }
        return upload(w, misalign ? 2 : 0);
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
        w.q_norm = floats(emb, 0.5F, 1.5F);
        w.k_norm = full ? floats(emb, 0.5F, 1.5F) : w.q_norm;
        w.v_norm = full ? floats(emb, 0.5F, 1.5F) : w.q_norm;
        w.q = q8(q_width, emb);
        w.k = q8(kv_width, emb);
        w.v = q8(kv_width, emb);
        w.rel = q8(heads * rel, emb);
        w.gate = q8(q_width, emb);
        w.output = q8(emb, q_width);
        w.sink = bf16(static_cast<std::size_t>(heads) * emb, 0.05F);
        w.k_dynamic = full ? bf16(32U * emb, 0.05F) : nullptr;
        w.v_dynamic = full ? bf16(32U * emb, 0.05F) : nullptr;
        w.k_conv = floats(4U * kv_width, -0.6F, 0.6F);
        w.v_conv = floats(4U * kv_width, -0.6F, 0.6F);
        w.post_conv = floats(4U * emb, -0.6F, 0.6F);
        w.q_clip = floats(static_cast<std::size_t>(q_width), 0.5F, 2.0F);
        w.rel_clip = floats(static_cast<std::size_t>(heads) * rel, 0.5F, 2.0F);
        w.rel_bias = floats(static_cast<std::size_t>(extent) * rel, -0.5F, 0.5F);
        return w;
    }
};

template <typename T>
std::vector<T> download_raw(const T* device, std::size_t count, cudaStream_t stream) {
    std::vector<T> result(count);
    gpu(cudaMemcpyAsync(result.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
    gpu(cudaStreamSynchronize(stream));
    return result;
}

template <typename T>
void require_same(const T* a, const T* b, std::size_t count, cudaStream_t stream, const std::string& what) {
    const auto x = download_raw(a, count, stream);
    const auto y = download_raw(b, count, stream);
    if (std::memcmp(x.data(), y.data(), count * sizeof(T)) != 0) {
        std::size_t i = 0;
        while (std::memcmp(&x[i], &y[i], sizeof(T)) == 0) ++i;
        throw std::runtime_error("decode mismatch in " + what + " at element " + std::to_string(i));
    }
}

// Runs the optimized one-token path against the retained reference path
// (the original launch sequence) and compares every traced output, the
// attention output, the visible KV ring, and conv history bit for bit.
void check_decode_bit_exact(int context, int max_chunk, int prefill, const std::vector<int>& visits,
                            const std::vector<std::pair<int, int>>& decode_ranges, bool misalign = false) {
    const Stream stream;
    RandomWeights random(0x1234abcdULL + static_cast<std::uint64_t>(context), misalign);
    Inkling2Attention fast;
    Inkling2Attention slow(AttentionDecodePath::Reference);
    std::string error;
    require_ok(fast.initialize(context, max_chunk, stream.handle, error), error);
    require_ok(slow.initialize(context, max_chunk, stream.handle, error), error);
    DeviceBytes input(3U * emb * static_cast<std::size_t>(max_chunk) * sizeof(float));
    DeviceBytes out_fast(static_cast<std::size_t>(emb) * max_chunk * sizeof(float));
    DeviceBytes out_slow(static_cast<std::size_t>(emb) * max_chunk * sizeof(float));
    for (const int visit : visits) {
        const bool full = (visit + 1) % 6 == 0;
        const auto w = random.block(full);
        int pos = 0;
        const auto step = [&](int n, bool compare) {
            std::vector<float> x(3U * emb * n);
            for (auto& v : x) v = random.uniform(-2.0F, 2.0F);
            gpu(cudaMemcpyAsync(input.floats(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, stream.handle));
            const float* xq = input.floats();
            const float* xk = full ? xq + static_cast<std::size_t>(emb) * n : xq;
            const float* xv = full ? xk + static_cast<std::size_t>(emb) * n : xq;
            AttentionTrace a, b;
            require_ok(fast.forward(visit, pos, n, w, {xq, xk, xv}, out_fast.floats(), error, &a), error);
            require_ok(slow.forward(visit, pos, n, w, {xq, xk, xv}, out_slow.floats(), error, &b), error);
            if (compare) {
                const auto at = "visit " + std::to_string(visit) + " position " + std::to_string(pos) + ": ";
                require_same(a.q, b.q, q_width * static_cast<std::size_t>(n), stream.handle, at + "q");
                require_same(a.k, b.k, kv_width * static_cast<std::size_t>(n), stream.handle, at + "k");
                require_same(a.v, b.v, kv_width * static_cast<std::size_t>(n), stream.handle, at + "v");
                require_same(a.rel, b.rel, heads * rel * static_cast<std::size_t>(n), stream.handle, at + "rel");
                require_same(a.bias, b.bias, heads * table_width * static_cast<std::size_t>(n), stream.handle, at + "bias");
                require_same(a.value_mix, b.value_mix, q_width * static_cast<std::size_t>(n), stream.handle, at + "mix");
                require_same(static_cast<const float*>(out_fast.floats()), static_cast<const float*>(out_slow.floats()),
                             emb * static_cast<std::size_t>(n), stream.handle, at + "output");
                require_same(a.history, b.history, 4U * (2 * kv_width + emb), stream.handle, at + "history");
                REQUIRE(a.cache_slots == b.cache_slots);
                // Compare the slots written so far (the rest are undefined).
                const auto written = static_cast<std::size_t>(std::min(pos + n, a.cache_slots)) * kv_width;
                require_same(a.keys, b.keys, written, stream.handle, at + "keys");
                require_same(a.values, b.values, written, stream.handle, at + "values");
            }
            pos += n;
        };
        if (prefill > 0) step(std::min(prefill, max_chunk), true);
        for (const auto& [begin, end] : decode_ranges) {
            while (pos < begin) step(std::min(max_chunk, begin - pos), false);
            while (pos < end) step(1, true);
        }
    }
}

// Chunked prefill (tensor-core Q8_0 projections and attention) against the
// one-token path (CUDA-core Q8_0 matvec and split attention), on the same
// inputs, for a sliding and a full visit, including a chunk that is not a
// multiple of the 32/64-row tiles and positions past the sliding window.
void check_chunk_matches_serial() {
    constexpr int context = 1300;
    constexpr int chunk = 100;
    const Stream stream;
    RandomWeights random(0x5eedULL, false);
    for (const int visit : {3, 5}) {
        const bool full = visit == 5;
        const auto w = random.block(full);
        Inkling2Attention chunked, serial;
        std::string error;
        require_ok(chunked.initialize(context, chunk, stream.handle, error), error);
        require_ok(serial.initialize(context, chunk, stream.handle, error), error);
        DeviceBytes input(3U * emb * static_cast<std::size_t>(chunk) * sizeof(float));
        DeviceBytes out_chunk(static_cast<std::size_t>(emb) * chunk * sizeof(float));
        DeviceBytes out_serial(static_cast<std::size_t>(emb) * sizeof(float));
        double worst = 0.0;
        for (int pos = 0; pos < context; pos += chunk) {
            const int n = std::min(chunk, context - pos);
            std::vector<float> x(3U * emb * n);
            for (auto& v : x) v = random.uniform(-2.0F, 2.0F);
            gpu(cudaMemcpyAsync(input.floats(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, stream.handle));
            const float* xq = input.floats();
            const float* xk = full ? xq + static_cast<std::size_t>(emb) * n : xq;
            const float* xv = full ? xk + static_cast<std::size_t>(emb) * n : xq;
            require_ok(chunked.forward(visit, pos, n, w, {xq, xk, xv}, out_chunk.floats(), error), error);
            const auto got = download(out_chunk.floats(), n * emb, stream.handle);
            for (int t = 0; t < n; ++t) {
                const auto off = static_cast<std::size_t>(t) * emb;
                require_ok(serial.forward(visit, pos + t, 1, w, {xq + off, xk + off, xv + off},
                                          out_serial.floats(), error), error);
                const auto want = download(out_serial.floats(), emb, stream.handle);
                const auto diff = measure(std::vector<float>(got.begin() + static_cast<std::ptrdiff_t>(off),
                                                             got.begin() + static_cast<std::ptrdiff_t>(off + emb)), want);
                worst = std::max(worst, diff.nrms);
            }
        }
        std::cout << "visit " << visit << " chunked vs one-token max normalized RMS " << worst << '\n';
        // Chunked and serial FP32 paths differ in summation order, amplified by
        // the clip/RMS norms; the all-FP32 kernels measured 1.5e-4 here.
        REQUIRE(worst < 5.0e-4);
    }
}


// One step of the sequence-axis test: sequence `sequence` appends `chunk`
// tokens at a time up to `target` at visit `visit`.
struct SequenceStep {
    int sequence{};
    int visit{};
    int weights{};
    int target{};
    int chunk{};
    int position{};
};

// Deterministic inputs for one step. The values depend on the sequence, the
// visit and the absolute position, so a cross-sequence alias cannot go
// unnoticed, and they are reproduced exactly for the single-sequence object.
std::vector<float> sequence_rows(int sequence, int visit, int position, int tokens) {
    std::vector<float> x(static_cast<std::size_t>(3 * emb) * tokens);
    const float own = 0.37F * static_cast<float>(sequence);
    const float turn = 0.13F * static_cast<float>(visit);
    for (int part = 0; part < 3; ++part) {
        for (int j = 0; j < tokens; ++j) {
            const float t = static_cast<float>(position + j) + 0.7F * static_cast<float>(part);
            for (int c = 0; c < emb; ++c) {
                const float d = static_cast<float>(c);
                x[static_cast<std::size_t>((part * tokens + j) * emb + c)] =
                    std::sin(0.019F * t + 0.071F * d + own) + 0.3F * std::cos(0.043F * t + 0.011F * d + turn);
            }
        }
    }
    return x;
}

void require_same_trace(const AttentionTrace& a, const AttentionTrace& b, int tokens, int written,
                        cudaStream_t stream, const std::string& at) {
    const auto n = static_cast<std::size_t>(tokens);
    require_same(a.q, b.q, static_cast<std::size_t>(q_width) * n, stream, at + "q");
    require_same(a.k, b.k, static_cast<std::size_t>(kv_width) * n, stream, at + "k");
    require_same(a.v, b.v, static_cast<std::size_t>(kv_width) * n, stream, at + "v");
    require_same(a.rel, b.rel, static_cast<std::size_t>(heads * rel) * n, stream, at + "rel");
    require_same(a.bias, b.bias, static_cast<std::size_t>(heads * table_width) * n, stream, at + "bias");
    require_same(a.value_mix, b.value_mix, static_cast<std::size_t>(q_width) * n, stream, at + "mix");
    require_same(a.history, b.history, static_cast<std::size_t>(4 * (2 * kv_width + emb)), stream, at + "history");
    REQUIRE(a.cache_slots == b.cache_slots);
    // Sparse paging: the same keys must be selected, not merely the same
    // arithmetic over whatever was selected.
    REQUIRE(a.page_count == b.page_count);
    REQUIRE((a.pages != nullptr) == (b.pages != nullptr));
    if (a.pages != nullptr && a.page_count > 0) {
        require_same(a.pages, b.pages, static_cast<std::size_t>(kAttentionKvHeads) * kSparseMaxTopPages, stream,
                     at + "pages");
    }
    REQUIRE((a.keys4 != nullptr) == (b.keys4 != nullptr));
    if (written > 0) {
        const auto slots = static_cast<std::size_t>(std::min(written, a.cache_slots));
        if (a.keys4 != nullptr) {
            // A compressed visit keeps four-bit rows instead of FP16.
            const auto bytes = slots * static_cast<std::size_t>(kAttentionKvHeads) * kKv4VectorBytes;
            require_same(a.keys4, b.keys4, bytes, stream, at + "keys4");
            require_same(a.values4, b.values4, bytes, stream, at + "values4");
        } else {
            const auto elements = slots * kv_width;
            require_same(a.keys, b.keys, elements, stream, at + "keys");
            require_same(a.values, b.values, elements, stream, at + "values");
        }
    }
}

// Runs one step through the shared multi-sequence object and through the
// sequence's own one-sequence object, then requires bit-identical outputs,
// traces, KV and history.
void require_sequence_step(Inkling2Attention& shared, Inkling2Attention& alone, const AttentionWeights& w,
                           const SequenceStep& step, int tokens, bool full, bool deep,
                           DeviceBytes& input, DeviceBytes& out_shared, DeviceBytes& out_alone,
                           cudaStream_t stream, int alone_sequence = 0) {
    const auto rows = sequence_rows(step.sequence, step.visit, step.position, tokens);
    gpu(cudaMemcpyAsync(input.floats(), rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    const auto rows_offset = static_cast<std::size_t>(emb) * static_cast<std::size_t>(tokens);
    const float* xq = input.floats();
    const float* xk = full ? xq + rows_offset : xq;
    const float* xv = full ? xk + rows_offset : xq;
    const auto at = "sequence " + std::to_string(step.sequence) + " visit " + std::to_string(step.visit) +
                    " position " + std::to_string(step.position) + ": ";
    AttentionTrace a, b;
    std::string error;
    const bool shared_ok =
        shared.forward(step.visit, step.position, tokens, w, {xq, xk, xv}, out_shared.floats(), error, &a,
                       step.sequence);
    if (!shared_ok) throw std::runtime_error(at + "shared: " + error);
    const bool alone_ok = alone.forward(step.visit, step.position, tokens, w, {xq, xk, xv}, out_alone.floats(),
                                        error, &b, alone_sequence);
    if (!alone_ok) throw std::runtime_error(at + "alone: " + error);
    require_same_trace(a, b, tokens, deep ? step.position + tokens : 0, stream, at);
    require_same(static_cast<const float*>(out_shared.floats()), static_cast<const float*>(out_alone.floats()),
                 static_cast<std::size_t>(emb * tokens), stream, at + "output");
}

// Two (here three) independent sequences share one object: each keeps its own
// per-visit position, KV ring and short-conv history, and calls for different
// sequences (and different visits) interleave in any order. Every step must be
// bit-identical to the same sequence driven alone through its own object,
// which is also the batch=1 bit-identity claim for the sequence axis.
void check_sequence_axis(bool kv4) {
    constexpr int count = 3;
    constexpr int context = 1216;
    constexpr int max_chunk = 64;
    // Sequence 0 crosses the sliding ring of visit 0 (slots = 1024+64-1 = 1087).
    const std::array<int, count> target{1150, 320, 1010};
    const std::array<int, count> chunk{5, 1, 3};
    const std::vector<int> visits{0, 4, 5, 23};  // sliding, sliding, full, full
    const Stream stream;
    RandomWeights random(0x5eed5eedULL, false);
    std::vector<AttentionWeights> weights;
    for (const int visit : visits) weights.push_back(random.block((visit + 1) % 6 == 0));
    std::string error;

    Inkling2Attention shared;
    require_ok(shared.initialize(context, max_chunk, count, stream.handle, error, kv4), error);
    std::array<std::unique_ptr<Inkling2Attention>, count> alone;
    for (auto& one : alone) {
        one = std::make_unique<Inkling2Attention>();
        require_ok(one->initialize(context, max_chunk, stream.handle, error, kv4), error);
    }
    DeviceBytes input(3U * emb * static_cast<std::size_t>(max_chunk) * sizeof(float));
    DeviceBytes out_shared(static_cast<std::size_t>(emb) * max_chunk * sizeof(float));
    std::array<std::unique_ptr<DeviceBytes>, count> out_alone;
    for (auto& out : out_alone) {
        out = std::make_unique<DeviceBytes>(static_cast<std::size_t>(emb) * max_chunk * sizeof(float));
    }

    std::vector<SequenceStep> steps;
    for (int s = 0; s < count; ++s) {
        for (std::size_t v = 0; v < visits.size(); ++v) {
            steps.push_back({s, visits[v], static_cast<int>(v), target[static_cast<std::size_t>(s)],
                             chunk[static_cast<std::size_t>(s)], 0});
        }
    }
    // Round-robin with a rotating start: every sequence and every visit sits at
    // an unrelated position when the others advance.
    bool progressed = true;
    for (int round = 0; progressed; ++round) {
        progressed = false;
        for (std::size_t i = 0; i < steps.size(); ++i) {
            auto& step = steps[(i + static_cast<std::size_t>(round)) % steps.size()];
            if (step.position >= step.target) continue;
            const int n = std::min(step.chunk, step.target - step.position);
            const bool full = (step.visit + 1) % 6 == 0;
            const bool deep = step.position + n >= step.target;
            require_sequence_step(shared, *alone[static_cast<std::size_t>(step.sequence)],
                                  weights[static_cast<std::size_t>(step.weights)], step, n, full, deep, input,
                                  out_shared, *out_alone[static_cast<std::size_t>(step.sequence)], stream.handle);
            step.position += n;
            progressed = true;
        }
    }

    // Per-sequence reset clears one sequence only: the reset sequence must
    // behave like a fresh object, and its neighbours must not notice.
    require_ok(shared.reset(1, error), error);
    Inkling2Attention fresh;
    require_ok(fresh.initialize(context, max_chunk, stream.handle, error, kv4), error);
    for (std::size_t v = 0; v < 2; ++v) {
        SequenceStep restarted{1, visits[v], static_cast<int>(v), chunk[1], chunk[1], 0};
        require_sequence_step(shared, fresh, weights[v], restarted, chunk[1], (visits[v] + 1) % 6 == 0, true, input,
                              out_shared, *out_alone[1], stream.handle);
    }
    for (const int s : {0, 2}) {
        const auto index = static_cast<std::size_t>(s);
        // visits[0] ended at target[s]; continue there and require the
        // neighbour sequence's state to be intact.
        SequenceStep resumed{s, visits[0], 0, target[index] + chunk[index], chunk[index], target[index]};
        require_sequence_step(shared, *alone[index], weights[0], resumed, chunk[index], false, true, input, out_shared,
                              *out_alone[index], stream.handle);
    }

    // The sequence index is validated like the position.
    const auto w0 = weights[0];
    const float* x = input.floats();
    REQUIRE(!shared.forward(visits[0], target[2] + chunk[2], 1, w0, {x, x, x}, out_shared.floats(), error, nullptr,
                            count));
    REQUIRE(!shared.forward(visits[0], target[2] + chunk[2], 1, w0, {x, x, x}, out_shared.floats(), error, nullptr,
                            -1));
    // A sequence cannot skip ahead of its own counter.
    REQUIRE(!shared.forward(visits[0], target[2] + chunk[2] + 1, 1, w0, {x, x, x}, out_shared.floats(), error,
                            nullptr, 2));
    Inkling2Attention rejected;
    REQUIRE(!rejected.initialize(context, max_chunk, 0, stream.handle, error));
    REQUIRE(!rejected.initialize(context, max_chunk, kAttentionMaxSequences + 1, stream.handle, error));
    require_ok(shared.reset(error), error);
}

// A batched decode step advances one token of each of several sequences in one
// call per visit. Every row must be bit-identical to a separate one-token
// forward on that sequence, at its own position, in its own KV ring.
void check_batched_decode(bool kv4) {
    constexpr int count = 3;
    constexpr int context = 1200;
    constexpr int max_chunk = 64;
    const std::vector<int> visits{0, 5};  // sliding (1087 slots) and full (1200)
    const Stream stream;
    RandomWeights random(0xdec0de11ULL, false);
    std::vector<AttentionWeights> weights;
    for (const int visit : visits) weights.push_back(random.block((visit + 1) % 6 == 0));
    std::string error;

    Inkling2Attention batched;
    require_ok(batched.initialize(context, max_chunk, count, stream.handle, error, kv4), error);
    std::array<std::unique_ptr<Inkling2Attention>, count> alone;
    for (auto& one : alone) {
        one = std::make_unique<Inkling2Attention>();
        require_ok(one->initialize(context, max_chunk, stream.handle, error, kv4), error);
    }
    DeviceBytes input(3U * emb * static_cast<std::size_t>(max_chunk) * sizeof(float));
    DeviceBytes out_batched(static_cast<std::size_t>(emb) * max_chunk * sizeof(float));
    DeviceBytes out_reference(static_cast<std::size_t>(emb) * max_chunk * sizeof(float));
    std::array<std::unique_ptr<DeviceBytes>, count> out_alone;
    for (auto& out : out_alone) {
        out = std::make_unique<DeviceBytes>(static_cast<std::size_t>(emb) * max_chunk * sizeof(float));
    }

    // Different prefill lengths put the batched rows at unrelated positions.
    const std::array<int, count> prefill{40, 3, 17};
    std::array<int, count> visit0_position{};
    for (std::size_t v = 0; v < visits.size(); ++v) {
        const int visit = visits[v];
        const bool full = (visit + 1) % 6 == 0;
        for (int s = 0; s < count; ++s) {
            SequenceStep step{s, visit, static_cast<int>(v), prefill[static_cast<std::size_t>(s)],
                              prefill[static_cast<std::size_t>(s)], 0};
            require_sequence_step(batched, *alone[static_cast<std::size_t>(s)], weights[v], step,
                                  prefill[static_cast<std::size_t>(s)], full, true, input, out_batched,
                                  *out_alone[static_cast<std::size_t>(s)], stream.handle);
        }
        std::array<int, count> position = prefill;
        const int limit = full ? 320 : 1120;  // position 0 crosses the sliding ring only
        for (int index = 0; position[0] < limit; ++index) {
            // Rotate the row order and drop to two rows every third step, so
            // the rows never share a position or a visit phase.
            const int rows = index % 3 == 2 ? count - 1 : count;
            int sequences[kAttentionDecodeRows]{};
            int positions[kAttentionDecodeRows]{};
            for (int i = 0; i < rows; ++i) {
                const int s = (i + index) % count;
                sequences[i] = s;
                positions[i] = position[static_cast<std::size_t>(s)];
            }
            std::vector<float> x(static_cast<std::size_t>(3 * emb) * static_cast<std::size_t>(rows));
            for (int part = 0; part < (full ? 3 : 1); ++part) {
                for (int i = 0; i < rows; ++i) {
                    const auto one = sequence_rows(sequences[i], visit, positions[i], 1);
                    const auto from = one.begin() + static_cast<std::ptrdiff_t>(part) * emb;
                    std::copy(from, from + emb,
                              x.begin() + static_cast<std::ptrdiff_t>((part * rows + i) * emb));
                }
            }
            gpu(cudaMemcpyAsync(input.floats(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice,
                                stream.handle));
            const auto row_bytes = static_cast<std::size_t>(emb) * static_cast<std::size_t>(rows);
            const float* xq = input.floats();
            const float* xk = full ? xq + row_bytes : xq;
            const float* xv = full ? xk + row_bytes : xq;
            AttentionTrace traces[kAttentionDecodeRows];
            const bool batched_ok =
                batched.forward_decode(visit, rows, sequences, positions, weights[v], {xq, xk, xv},
                                       out_batched.floats(), error, traces);
            if (!batched_ok) {
                throw std::runtime_error("batched step " + std::to_string(index) + " rows " +
                                         std::to_string(rows) + ": " + error);
            }
            const bool deep = index % 32 == 0;
            for (int i = 0; i < rows; ++i) {
                const auto offset = static_cast<std::size_t>(i) * emb;
                const int s = sequences[i];
                const auto at = "batched visit " + std::to_string(visit) + " row " + std::to_string(i) +
                                " sequence " + std::to_string(s) + " position " + std::to_string(positions[i]) + ": ";
                AttentionTrace single;
                const bool single_ok = alone[static_cast<std::size_t>(s)]->forward(
                    visit, positions[i], 1, weights[v],
                    {xq + offset, full ? xk + offset : xq + offset, full ? xv + offset : xq + offset},
                    out_alone[static_cast<std::size_t>(s)]->floats(), error, &single);
                if (!single_ok) throw std::runtime_error(at + "one-token: " + error);
                require_same_trace(traces[i], single, 1, deep ? positions[i] + 1 : 0, stream.handle, at);
                require_same(static_cast<const float*>(out_batched.floats()) + offset,
                             static_cast<const float*>(out_alone[static_cast<std::size_t>(s)]->floats()),
                             static_cast<std::size_t>(emb), stream.handle, at + "output");
            }
            for (int i = 0; i < rows; ++i) ++position[static_cast<std::size_t>(sequences[i])];
        }
        if (v == 0) visit0_position = position;
    }

    // The reference launch sequence has no row form, so the batched entry falls
    // back to one call per row there; its rows must still match the fused rows.
    Inkling2Attention reference(AttentionDecodePath::Reference);
    Inkling2Attention mirror;
    require_ok(reference.initialize(context, max_chunk, count, stream.handle, error), error);
    require_ok(mirror.initialize(context, max_chunk, count, stream.handle, error), error);
    {
        const int visit = visits[0];
        int sequences[count] = {0, 1, 2};
        std::array<int, count> position{11, 4, 26};
        for (int s = 0; s < count; ++s) {
            SequenceStep step{s, visit, 0, position[static_cast<std::size_t>(s)],
                              position[static_cast<std::size_t>(s)], 0};
            require_sequence_step(reference, mirror, weights[0], step, position[static_cast<std::size_t>(s)],
                                  false, true, input, out_reference, out_batched, stream.handle, s);
        }
        for (int index = 0; index < 8; ++index) {
            std::vector<float> x(static_cast<std::size_t>(emb) * count);
            int positions[count]{};
            for (int i = 0; i < count; ++i) {
                positions[i] = position[static_cast<std::size_t>(sequences[i])];
                const auto one = sequence_rows(sequences[i], visit, positions[i], 1);
                std::copy(one.begin(), one.begin() + emb,
                          x.begin() + static_cast<std::ptrdiff_t>(i * emb));
            }
            gpu(cudaMemcpyAsync(input.floats(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice,
                                stream.handle));
            const float* xq = input.floats();
            AttentionTrace fast_traces[kAttentionDecodeRows];
            AttentionTrace slow_traces[kAttentionDecodeRows];
            require_ok(reference.forward_decode(visit, count, sequences, positions, weights[0], {xq, xq, xq},
                                                out_reference.floats(), error, slow_traces), error);
            require_ok(mirror.forward_decode(visit, count, sequences, positions, weights[0], {xq, xq, xq},
                                             out_batched.floats(), error, fast_traces), error);
            for (int i = 0; i < count; ++i) {
                // The reference path runs one row at a time through the shared
                // workspace, so it traces the per-sequence ring and history,
                // not the activation views.
                const auto at = "reference row " + std::to_string(i) + ": ";
                REQUIRE(slow_traces[i].q == nullptr && fast_traces[i].q != nullptr);
                REQUIRE(slow_traces[i].cache_slots == fast_traces[i].cache_slots);
                const auto slots = static_cast<std::size_t>(std::min(positions[i] + 1, fast_traces[i].cache_slots)) *
                                   kv_width;
                require_same(slow_traces[i].keys, fast_traces[i].keys, slots, stream.handle, at + "keys");
                require_same(slow_traces[i].values, fast_traces[i].values, slots, stream.handle, at + "values");
                require_same(slow_traces[i].history, fast_traces[i].history,
                             static_cast<std::size_t>(4 * (2 * kv_width + emb)), stream.handle, at + "history");
            }
            require_same(static_cast<const float*>(out_reference.floats()),
                         static_cast<const float*>(out_batched.floats()),
                         static_cast<std::size_t>(emb) * count, stream.handle, "reference output");
            for (int s = 0; s < count; ++s) ++position[static_cast<std::size_t>(s)];
        }
    }

    // Rows are validated like single calls: stale position, duplicate
    // sequence, unknown sequence and too many rows are all rejected.
    const int visit = visits[0];
    int ok_sequences[count] = {0, 1, 2};
    int ok_positions[count] = {visit0_position[0], visit0_position[1], visit0_position[2]};
    int stale_positions[count] = {visit0_position[0] + 1, visit0_position[1], visit0_position[2]};
    int duplicate[2] = {1, 1};
    int unknown[1] = {count};
    const float* x = input.floats();
    REQUIRE(!batched.forward_decode(visit, count, ok_sequences, stale_positions, weights[0], {x, x, x},
                                    out_batched.floats(), error));
    REQUIRE(!batched.forward_decode(visit, 2, duplicate, ok_positions, weights[0], {x, x, x},
                                    out_batched.floats(), error));
    REQUIRE(!batched.forward_decode(visit, 1, unknown, ok_positions, weights[0], {x, x, x},
                                    out_batched.floats(), error));
    REQUIRE(!batched.forward_decode(visit, kAttentionDecodeRows + 1, ok_sequences, ok_positions, weights[0],
                                    {x, x, x}, out_batched.floats(), error));
    require_ok(batched.forward_decode(visit, count, ok_sequences, ok_positions, weights[0], {x, x, x},
                                      out_batched.floats(), error), error);
    require_ok(batched.reset(error), error);
}
}  // namespace
#endif


// --- Sparse paging (docs/models/inkling2-sparse.md) --------------------------

// Scalar attention over an explicit page list: score_cpu restricted to the keys
// of `pages`, in page order. It answers "did the paged kernel attend exactly the
// keys it said it did".
std::vector<float> score_pages_cpu(const float* q, const float* bias, const std::vector<float>& k,
                                   const std::vector<float>& v, const std::vector<int>& pages, int query) {
    std::vector<int> visible;
    for (const int page : pages) {
        for (int i = 0; i < kSparsePageTokens; ++i) {
            const int p = page * kSparsePageTokens + i;
            if (p > query) break;
            visible.push_back(p);
        }
    }
    std::vector<float> mix(q_width);
    for (int h = 0; h < heads; ++h) {
        std::vector<double> logits(visible.size());
        double largest = 0.0;
        for (std::size_t i = 0; i < visible.size(); ++i) {
            const auto offset = static_cast<std::size_t>(visible[i] * kv_width + h / 3 * dim);
            double dot = 0;
            for (int d = 0; d < dim; ++d) dot += static_cast<double>(q[h * dim + d]) * round_to_kv(k[offset + d]);
            logits[i] = dot / std::sqrt(dim) + bias[h * table_width + std::min(query - visible[i], extent)];
            largest = std::max(largest, logits[i]);
        }
        double denom = std::exp(-largest);
        std::array<double, dim> mean{};
        for (std::size_t i = 0; i < visible.size(); ++i) {
            const auto offset = static_cast<std::size_t>(visible[i] * kv_width + h / 3 * dim);
            const double weight = std::exp(logits[i] - largest);
            denom += weight;
            for (int d = 0; d < dim; ++d) mean[static_cast<std::size_t>(d)] += weight * round_to_kv(v[offset + d]);
        }
        for (int d = 0; d < dim; ++d) mix[static_cast<std::size_t>(h * dim + d)] = static_cast<float>(mean[static_cast<std::size_t>(d)] / denom);
    }
    return mix;
}

// Paged attention against dense attention and against the scalar oracle.
//
//  * A context of fewer than kSparseTopPages pages selects every page, so the
//    paged path must be bit-identical to the dense one: both partition the keys
//    into one 64-key split per page, in page order.
//  * A longer context prunes pages, so the mix may only be checked against the
//    scalar oracle over the pages the kernel reports in its trace, and it must
//    differ from dense attention (otherwise nothing was pruned).
void check_sparse_paging(bool kv4) {
    constexpr int visit = 5;  // full visit: (visit + 1) % 6 == 0
    const Stream stream;
    RandomWeights random(0x5ba5e00ULL + (kv4 ? 1ULL : 0ULL), false);
    const auto w = random.block(true);
    std::string error;
    const std::string mode = kv4 ? " (kv4)" : "";

    {   // Every page selected: bit-identical to dense.
        constexpr int context = 4096;
        constexpr int tokens = 3847;  // 60 complete pages plus the query's own
        constexpr int chunk = 512;
        Inkling2Attention dense, paged;
        require_ok(dense.initialize(context, chunk, stream.handle, error, kv4), error);
        require_ok(paged.initialize(context, chunk, stream.handle, error, kv4, {true, 0}), error);
        DeviceBytes input(3U * emb * static_cast<std::size_t>(chunk) * sizeof(float));
        DeviceBytes out_dense(static_cast<std::size_t>(emb) * chunk * sizeof(float));
        DeviceBytes out_paged(static_cast<std::size_t>(emb) * chunk * sizeof(float));
        const auto step = [&](int pos, int n, bool traced) {
            const auto x = sequence_rows(0, visit, pos, n);
            gpu(cudaMemcpyAsync(input.floats(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice,
                                stream.handle));
            const float* xq = input.floats();
            const float* xk = xq + static_cast<std::size_t>(emb) * n;
            const float* xv = xk + static_cast<std::size_t>(emb) * n;
            AttentionTrace a, b;
            require_ok(dense.forward(visit, pos, n, w, {xq, xk, xv}, out_dense.floats(), error, &a), error);
            require_ok(paged.forward(visit, pos, n, w, {xq, xk, xv}, out_paged.floats(), error, &b), error);
            const auto at = "sparse all pages" + mode + " position " + std::to_string(pos) + ": ";
            require_same(static_cast<const float*>(out_dense.floats()), static_cast<const float*>(out_paged.floats()),
                         static_cast<std::size_t>(emb) * n, stream.handle, at + "output");
            // The whole ring, not the three taps a shift register used to keep: the
        // ring is position-indexed, so every slot is part of the state.
        require_same(a.history, b.history, static_cast<std::size_t>(kAttentionHistorySlots) * (2 * kv_width + emb),
                     stream.handle, at + "history");
            if (traced && n == 1) {
                require_same(a.value_mix, b.value_mix, static_cast<std::size_t>(q_width), stream.handle, at + "mix");
                REQUIRE(b.pages != nullptr);
                REQUIRE(b.page_count == pos / kSparsePageTokens + 1);
                const auto pages =
            download_raw(b.pages, static_cast<std::size_t>(kAttentionKvHeads) * kSparseMaxTopPages, stream.handle);
                for (int h = 0; h < kAttentionKvHeads; ++h) {
                    for (int i = 0; i < b.page_count; ++i) {
                        REQUIRE(pages[static_cast<std::size_t>(h * kSparseMaxTopPages + i)] == i);
                    }
                }
            } else {
                REQUIRE(b.pages == nullptr);  // prefill stays dense
            }
        };
        for (int pos = 0; pos < tokens; pos += chunk) step(pos, std::min(chunk, tokens - pos), false);
        step(tokens, 1, true);
    }

    {   // Past kSparseTopPages pages: pruning, checked against the scalar oracle.
        // A 128-token chunk keeps the 40 sliding rings of the two objects at
        // ~380 MiB together, which matters on an 8 GiB card.
        constexpr int context = 9216;
        constexpr int tokens = 9000;  // 140 complete pages plus the query's own
        constexpr int chunk = 128;
        Inkling2Attention dense, paged;
        require_ok(dense.initialize(context, chunk, stream.handle, error, kv4), error);
        require_ok(paged.initialize(context, chunk, stream.handle, error, kv4, {true, 0}), error);
        DeviceBytes input(3U * emb * static_cast<std::size_t>(chunk) * sizeof(float));
        DeviceBytes out_dense(static_cast<std::size_t>(emb) * chunk * sizeof(float));
        DeviceBytes out_paged(static_cast<std::size_t>(emb) * chunk * sizeof(float));
        std::vector<float> keys, values;
        for (int pos = 0; pos < tokens; pos += chunk) {
            const int n = std::min(chunk, tokens - pos);
            const auto x = sequence_rows(0, visit, pos, n);
            gpu(cudaMemcpyAsync(input.floats(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice,
                                stream.handle));
            const float* xq = input.floats();
            const float* xk = xq + static_cast<std::size_t>(emb) * n;
            const float* xv = xk + static_cast<std::size_t>(emb) * n;
            AttentionTrace a;
            require_ok(dense.forward(visit, pos, n, w, {xq, xk, xv}, out_dense.floats(), error, &a), error);
            require_ok(paged.forward(visit, pos, n, w, {xq, xk, xv}, out_paged.floats(), error), error);
            auto part_k = download(a.k, n * kv_width, stream.handle);
            auto part_v = download(a.v, n * kv_width, stream.handle);
            keys.insert(keys.end(), part_k.begin(), part_k.end());
            values.insert(values.end(), part_v.begin(), part_v.end());
        }
        const auto x = sequence_rows(0, visit, tokens, 1);
        gpu(cudaMemcpyAsync(input.floats(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, stream.handle));
        const float* xq = input.floats();
        const float* xk = xq + emb;
        const float* xv = xk + emb;
        AttentionTrace a, b;
        require_ok(dense.forward(visit, tokens, 1, w, {xq, xk, xv}, out_dense.floats(), error, &a), error);
        require_ok(paged.forward(visit, tokens, 1, w, {xq, xk, xv}, out_paged.floats(), error, &b), error);
        // The decode token attends its own key too, so the ring the oracle reads
        // has this row at position `tokens` (the prefill above stopped at
        // `tokens` - 1).
        {
            auto own_k = download(a.k, kv_width, stream.handle);
            auto own_v = download(a.v, kv_width, stream.handle);
            keys.insert(keys.end(), own_k.begin(), own_k.end());
            values.insert(values.end(), own_v.begin(), own_v.end());
        }
        REQUIRE(b.pages != nullptr);
        REQUIRE(b.page_count == kSparseTopPages);
        // The two objects must have written the same KV and the same bias: paging
        // changes what is read, not what is stored.
        require_same(a.k, b.k, static_cast<std::size_t>(kv_width), stream.handle, "sparse decode k");
        require_same(a.v, b.v, static_cast<std::size_t>(kv_width), stream.handle, "sparse decode v");
        require_same(a.bias, b.bias, static_cast<std::size_t>(heads * table_width), stream.handle, "sparse decode bias");
        require_same(a.q, b.q, static_cast<std::size_t>(q_width), stream.handle, "sparse decode q");
        const auto pages =
            download_raw(b.pages, static_cast<std::size_t>(kAttentionKvHeads) * kSparseMaxTopPages, stream.handle);
        const auto q = download(a.q, q_width, stream.handle);
        const auto bias = download(a.bias, heads * table_width, stream.handle);
        const auto got = download(b.value_mix, q_width, stream.handle);
        // With the four-bit cache the ring the device reads is quantized, so the
        // exact-FP16 oracle below cannot be its reference; that arm is checked
        // against dense attention with the format's own envelope instead.
        const bool exact_ring = !kv4;
        const int own = tokens / kSparsePageTokens;
        double worst_mix = 0.0, worst_dense = 0.0;
        int worst_head = -1;
        for (int h = 0; h < kAttentionKvHeads; ++h) {
            std::vector<int> selection;
            for (int i = 0; i < b.page_count; ++i) {
                const int page = pages[static_cast<std::size_t>(h * kSparseMaxTopPages + i)];
                REQUIRE(page >= 0 && page <= own);
                if (!selection.empty()) REQUIRE(page > selection.back());  // ascending, no duplicates
                selection.push_back(page);
            }
            REQUIRE(selection.front() == 0);   // the sink page is always attended
            REQUIRE(selection.back() == own);  // as is the query's own page
            for (int head = 0; head < heads; ++head) {
                if (!exact_ring || head / 3 != h) continue;
                const auto reference = score_pages_cpu(q.data(), bias.data(), keys, values, selection, tokens);
                const auto diff = measure(
                    std::vector<float>(got.begin() + static_cast<std::ptrdiff_t>(head * dim),
                                       got.begin() + static_cast<std::ptrdiff_t>((head + 1) * dim)),
                    std::vector<float>(reference.begin() + static_cast<std::ptrdiff_t>(head * dim),
                                       reference.begin() + static_cast<std::ptrdiff_t>((head + 1) * dim)));
                if (diff.nrms > worst_mix) {
                    worst_mix = diff.nrms;
                    worst_head = head;
                }
                if (!(diff.nrms < 2.0e-5 && diff.max_abs < 4.0e-6)) {
                    std::printf("  head %d: paged-vs-oracle nrms %.6g max abs %.6g (pages %zu)\n", head, diff.nrms,
                                diff.max_abs, selection.size());
                }
            }
        }
        const auto dense_mix = download(a.value_mix, q_width, stream.handle);
        const auto drift = measure(got, dense_mix);
        for (int head = 0; head < heads; ++head) {
            const auto head_mix = std::vector<float>(got.begin() + static_cast<std::ptrdiff_t>(head * dim),
                                                    got.begin() + static_cast<std::ptrdiff_t>((head + 1) * dim));
            const auto head_dense = std::vector<float>(dense_mix.begin() + static_cast<std::ptrdiff_t>(head * dim),
                                                       dense_mix.begin() + static_cast<std::ptrdiff_t>((head + 1) * dim));
            worst_dense = std::max(worst_dense, measure(head_mix, head_dense).nrms);
        }
        if (exact_ring && !(worst_mix < 2.0e-5)) {
            throw std::runtime_error("sparse paged mix" + mode + " worst head " + std::to_string(worst_head) +
                                     ": nrms " + std::to_string(worst_mix) + " (paged-vs-dense worst " +
                                     std::to_string(worst_dense) + ")");
        }
        if (!exact_ring && !(worst_dense < 0.5)) {
            throw std::runtime_error("sparse paged mix on the four-bit cache" + mode +
                                     " moved too far from dense attention: nrms " + std::to_string(worst_dense));
        }
        // The pruned pages must change the mix at all; how much is the thing
        // being measured, so it is reported rather than gated.
        if (!(drift.nrms > 1.0e-6)) {
            throw std::runtime_error("sparse paging" + mode + " did not change attention at " +
                                     std::to_string(tokens) + " tokens (nrms " + std::to_string(drift.nrms) + ")");
        }
        std::printf("sparse paging%s at %d tokens: %d of %d pages attended, mix drift vs dense nrms=%.4g "
                    "max abs=%.4g\n",
                    mode.c_str(), tokens, b.page_count, own + 1, drift.nrms, drift.max_abs);
    }
}

// Batched sparse rows: a batched decode step of a pruning context must be
// bit-identical per row to a one-token forward of that sequence alone.
void check_sparse_batched(bool kv4) {
    constexpr int count = 2;
    constexpr int context = 9216;
    constexpr int max_chunk = 128;
    constexpr int visit = 5;
    constexpr int target[count] = {9000, 8940};
    const Stream stream;
    RandomWeights random(0x5ba5ebaULL + (kv4 ? 1ULL : 0ULL), false);
    const auto w = random.block(true);
    std::string error;
    Inkling2Attention batched;
    require_ok(batched.initialize(context, max_chunk, count, stream.handle, error, kv4, {true, 0}), error);
    std::array<std::unique_ptr<Inkling2Attention>, count> alone;
    for (int s = 0; s < count; ++s) {
        alone[static_cast<std::size_t>(s)] = std::make_unique<Inkling2Attention>();
        require_ok(alone[static_cast<std::size_t>(s)]->initialize(context, max_chunk, stream.handle, error, kv4,
                                                                 {true, 0}),
                   error);
    }
    DeviceBytes input(3U * emb * static_cast<std::size_t>(max_chunk) * sizeof(float));
    DeviceBytes out_batched(static_cast<std::size_t>(emb) * max_chunk * sizeof(float));
    std::array<std::unique_ptr<DeviceBytes>, count> out_alone;
    for (int s = 0; s < count; ++s) {
        out_alone[static_cast<std::size_t>(s)] =
            std::make_unique<DeviceBytes>(static_cast<std::size_t>(emb) * max_chunk * sizeof(float));
        const int tokens = target[s];
        for (int pos = 0; pos < tokens; pos += max_chunk) {
            const int n = std::min(max_chunk, tokens - pos);
            SequenceStep step{s, visit, 0, tokens, n, pos};
            require_sequence_step(batched, *alone[static_cast<std::size_t>(s)], w, step, n, true,
                                  pos + n == tokens, input, out_batched, *out_alone[static_cast<std::size_t>(s)],
                                  stream.handle);
        }
    }
    // One batched step, one token per sequence, at two unrelated positions.
    int sequences[count] = {0, 1};
    std::array<int, count> position{target[0], target[1]};
    std::vector<float> x(static_cast<std::size_t>(3 * emb) * count);
    for (int part = 0; part < 3; ++part) {
        for (int i = 0; i < count; ++i) {
            const auto one = sequence_rows(sequences[i], visit, position[static_cast<std::size_t>(i)], 1);
            const auto from = one.begin() + static_cast<std::ptrdiff_t>(part) * emb;
            std::copy(from, from + emb, x.begin() + static_cast<std::ptrdiff_t>((part * count + i) * emb));
        }
    }
    gpu(cudaMemcpyAsync(input.floats(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, stream.handle));
    const auto row_bytes = static_cast<std::size_t>(emb) * count;
    const float* xq = input.floats();
    const float* xk = xq + row_bytes;
    const float* xv = xk + row_bytes;
    AttentionTrace traces[kAttentionDecodeRows];
    require_ok(batched.forward_decode(visit, count, sequences, position.data(), w, {xq, xk, xv},
                                      out_batched.floats(), error, traces),
               error);
    for (int i = 0; i < count; ++i) {
        const auto offset = static_cast<std::size_t>(i) * emb;
        const int s = sequences[i];
        AttentionTrace single;
        require_ok(alone[static_cast<std::size_t>(s)]->forward(
                       visit, position[static_cast<std::size_t>(i)], 1, w,
                       {xq + offset, xk + offset, xv + offset}, out_alone[static_cast<std::size_t>(s)]->floats(),
                       error, &single),
                   error);
        const auto at = "sparse batched row " + std::to_string(i) + ": ";
        require_same_trace(traces[i], single, 1, position[static_cast<std::size_t>(i)] + 1, stream.handle, at);
        require_same(static_cast<const float*>(out_batched.floats()) + offset,
                     static_cast<const float*>(out_alone[static_cast<std::size_t>(s)]->floats()),
                     static_cast<std::size_t>(emb), stream.handle, at + "output");
        REQUIRE(traces[i].pages != nullptr);
        REQUIRE(traces[i].page_count == kSparseTopPages);
    }
    std::printf("sparse batched rows%s: %d rows at %d and %d tokens\n", kv4 ? " (kv4)" : "", count, position[0],
                position[1]);
}


// The prompt-boundary snapshot with paging on. A snapshot carries no sketch
// bytes, so a restore rebuilds every complete page's sketch from the ring it
// just copied back; if that rebuild disagreed with the incremental sketches,
// the pruned run after the restore would pick different pages and its output
// would stop matching the uninterrupted run. kSparseTopPages is lowered to 8 so
// ten pages of context already prune (three always-on pages plus five of the
// seven candidates), which a 640-token prefix reaches cheaply.
void check_sparse_snapshot() {
    constexpr int context = 768;
    constexpr int batch = 64;
    constexpr int cut = 640;  // ten complete pages, so selection has candidates
    constexpr int after = 6;
    const Stream stream;
    RandomWeights random(0x5a05a9ULL, false);
    const auto w = random.block(true);  // a full visit: only those page
    DeviceBytes input(static_cast<std::size_t>(batch * emb) * sizeof(float));
    DeviceBytes output(static_cast<std::size_t>(batch * emb) * sizeof(float));
    std::string error;
    Inkling2Attention attn;
    require_ok(attn.initialize(context, batch, stream.handle, error, false, {true, 8}), error);

    const auto step = [&](int pos, int n, std::vector<float>* collected, int* pages) {
        std::vector<float> x(static_cast<std::size_t>(emb * n));
        for (int j = 0; j < n; ++j) {
            for (int c = 0; c < emb; ++c) {
                const float t = static_cast<float>(pos + j);
                const float d = static_cast<float>(c);
                x[static_cast<std::size_t>(j * emb + c)] = std::sin(0.017F * t + 0.071F * d) +
                    0.3F * std::cos(0.043F * t + 0.009F * d);
            }
        }
        gpu(cudaMemcpyAsync(input.floats(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice,
                            stream.handle));
        AttentionTrace trace;
        require_ok(attn.forward(5, pos, n, w, {input.floats(), input.floats(), input.floats()},
                                output.floats(), error, &trace),
                   error);
        if (pages != nullptr) *pages = trace.page_count;
        if (collected != nullptr && n == 1) {
            const auto part = download(output.floats(), emb, stream.handle);
            collected->insert(collected->end(), part.begin(), part.end());
        }
    };

    for (int pos = 0; pos < cut; pos += batch) step(pos, batch, nullptr, nullptr);
    std::vector<std::byte> snapshot(attn.state_bytes(0, cut));
    require_ok(attn.save_state(snapshot, 0, cut, error), error);
    // The snapshot is exactly the dense format: paging adds no bytes to it. Asked
    // of a second object with paging off at the same geometry, so the answer does
    // not depend on this test knowing how wide the conv ring or the KV rows are --
    // it only has to know that a sparse snapshot is a dense snapshot.
    Inkling2Attention dense;
    require_ok(dense.initialize(context, batch, stream.handle, error), error);
    REQUIRE(snapshot.size() == dense.state_bytes(0, cut));

    std::vector<float> uninterrupted;
    int pages_seen = 0;
    for (int i = 0; i < after; ++i) step(cut + i, 1, &uninterrupted, &pages_seen);
    REQUIRE(pages_seen == 8);  // pruning: ten pages exist, eight are attended
    require_ok(attn.restore_state(snapshot, 0, cut, error), error);
    std::vector<float> restored;
    for (int i = 0; i < after; ++i) step(cut + i, 1, &restored, nullptr);
    REQUIRE(restored.size() == uninterrupted.size());
    for (std::size_t i = 0; i < restored.size(); ++i) {
        if (restored[i] != uninterrupted[i]) {
            throw std::runtime_error("restored paged attention output differs at " + std::to_string(i));
        }
    }
}

TEST_CASE("Inkling 2 CUDA attention: chunked tensor-core prefill matches the one-token path") {
#if defined(STRATA_HAS_INKLING2_ATTENTION_CUDA)
    if (!Inkling2Attention::cuda_available()) SKIP("no SM75+ CUDA device");
    check_chunk_matches_serial();
#else
    SKIP("Inkling 2 CUDA device target was not built");
#endif
}

TEST_CASE("Inkling 2 CUDA attention: per-visit activations match the PR oracle") {
#if defined(STRATA_HAS_INKLING2_ATTENTION_CUDA)
    if (!Inkling2Attention::cuda_available()) SKIP("no SM75+ CUDA device");
    const auto model = fixture_path("STRATA_INKLING2_GGUF", "models/inkling2/Inkling-2-Mini-UD-Q4_K_M.gguf");
    const auto root = fixture_path("STRATA_INKLING2_ACTIVATIONS", "code/rlyeh-ref/activations");
    const MappedCheckpoint checkpoint(model);
    const Stream stream;
    std::array<NodeError, 7> maxima{};
    for (const char* key : {"one-token", "short-fact", "code-prefix"}) {
        const Fixture fixture(root / key);
        compare_golden(fixture, checkpoint, stream, false, maxima);
        if (fixture.tokens > 1) compare_golden(fixture, checkpoint, stream, true, maxima);
    }
    std::cout << "Inkling 2 attention golden maxima (relative RMS/max abs; Q K V R bias mix output):";
    for (const auto& m : maxima) std::cout << ' ' << m.nrms << '/' << m.max_abs;
    std::cout << '\n';
#else
    SKIP("Inkling 2 CUDA device target was not built");
#endif
}

TEST_CASE("Inkling 2 CUDA attention: cache wrap, visits, sink and split merge match scalar attention") {
#if defined(STRATA_HAS_INKLING2_ATTENTION_CUDA)
    if (!Inkling2Attention::cuda_available()) SKIP("no SM75+ CUDA device");
    check_wrap_and_split();
#else
    SKIP("Inkling 2 CUDA device target was not built");
#endif
}

TEST_CASE("Inkling 2 CUDA attention: one-token decode is bit-identical to the reference path") {
#if defined(STRATA_HAS_INKLING2_ATTENTION_CUDA)
    if (!Inkling2Attention::cuda_available()) SKIP("no SM75+ CUDA device");
    // Sliding ring: 1024 + 32 - 1 = 1055 slots. Decode every token across
    // the 1024-key window edge and the ring wrap; visits 5 and 11 are full.
    check_decode_bit_exact(1200, 32, 7, {0, 5, 7, 11}, {{7, 80}, {1000, 1070}, {1180, 1200}});
    // Full visits past 8192 positions (tau > 1) and long split counts.
    check_decode_bit_exact(8400, 512, 0, {23, 6}, {{0, 3}, {8185, 8200}});
    // Native Q8_0 tensors need only 2-byte alignment; exercise that path too.
    check_decode_bit_exact(1100, 64, 3, {4, 5}, {{3, 40}, {1020, 1030}, {1080, 1100}}, true);
#else
    SKIP("Inkling 2 CUDA device target was not built");
#endif
}

TEST_CASE("Inkling 2 CUDA attention: a host state snapshot restores an exact prefix") {
#if defined(STRATA_HAS_INKLING2_ATTENTION_CUDA)
    if (!Inkling2Attention::cuda_available()) SKIP("no CUDA device at SM75 or newer");
    // The prompt-boundary snapshot the executor keeps: save the whole state at
    // the end of a prefix, keep going, restore, and require the tokens after the
    // prefix to produce bit-identical outputs to the uninterrupted run.
    constexpr int total = 320;
    constexpr int batch = 64;
    const Stream stream;
    RandomWeights weights(0x5a17f00dULL, false);
    DeviceBytes input(static_cast<std::size_t>(batch * emb) * sizeof(float));
    DeviceBytes output(static_cast<std::size_t>(batch * emb) * sizeof(float));
    std::string error;
    Inkling2Attention attn;
    require_ok(attn.initialize(total, batch, stream.handle, error), error);
    auto blocks = std::vector<AttentionWeights>{};
    for (int visit = 0; visit < kAttentionVisits; ++visit) blocks.push_back(weights.block(visit % 6 == 5));

    // One forward of every visit at `pos`, n tokens. The activations depend on
    // (pos, channel) only, so a restored run sees exactly the same inputs.
    const auto step = [&](int pos, int n, std::vector<float>* collected) {
        std::vector<float> x(static_cast<std::size_t>(emb * n));
        for (int j = 0; j < n; ++j) {
            for (int c = 0; c < emb; ++c) {
                const float t = static_cast<float>(pos + j);
                const float d = static_cast<float>(c);
                x[static_cast<std::size_t>(j * emb + c)] = std::sin(0.017F * t + 0.071F * d) +
                    0.3F * std::cos(0.043F * t + 0.009F * d);
            }
        }
        gpu(cudaMemcpyAsync(input.floats(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice,
                            stream.handle));
        for (int visit = 0; visit < kAttentionVisits; ++visit) {
            require_ok(attn.forward(visit, pos, n, blocks[static_cast<std::size_t>(visit)],
                                    {input.floats(), input.floats(), input.floats()}, output.floats(),
                                    error), error);
            if (collected != nullptr && n == 1) {
                const auto part = download(output.floats(), emb, stream.handle);
                collected->insert(collected->end(), part.begin(), part.end());
            }
        }
    };

    for (int pos = 0; pos < 128; pos += batch) step(pos, batch, nullptr);
    // The live-range size: at 128 consumed positions the full-attention visits
    // contribute 128 rows each, and it grows with the position.
    const auto state_bytes = attn.state_bytes(0, 128);
    const auto state_bytes_at_256 = attn.state_bytes(0, 256);
    constexpr int full_visits = 8;
    REQUIRE(state_bytes != 0U);
    REQUIRE(state_bytes_at_256 - state_bytes ==
            static_cast<std::size_t>(full_visits) * 128 * kv_width * 2U * sizeof(std::uint16_t));
    REQUIRE(attn.state_bytes(0, 0) < state_bytes);
    std::vector<std::byte> snapshot(state_bytes);
    require_ok(attn.save_state(snapshot, 0, 128, error), error);
    // A buffer of the wrong size is refused rather than partly used.
    std::vector<std::byte> wrong(state_bytes + 4U);
    REQUIRE(!attn.save_state(wrong, 0, 128, error));
    REQUIRE(!attn.restore_state(wrong, 0, 128, error));
    // So is the right buffer for a different position.
    REQUIRE(!attn.save_state(snapshot, 0, 129, error));

    constexpr int after = 6;
    std::vector<float> uninterrupted;
    for (int i = 0; i < after; ++i) step(128 + i, 1, &uninterrupted);
    require_ok(attn.restore_state(snapshot, 0, 128, error), error);
    std::vector<float> restored;
    for (int i = 0; i < after; ++i) step(128 + i, 1, &restored);

    REQUIRE(restored.size() == uninterrupted.size());
    REQUIRE(restored.size() == static_cast<std::size_t>(after * kAttentionVisits * emb));
    for (std::size_t i = 0; i < restored.size(); ++i) {
        if (restored[i] != uninterrupted[i]) {
            throw std::runtime_error("restored attention output differs at " + std::to_string(i));
        }
    }
    // The state after the restored run must also be the state the restored
    // prefix leads to, not the state the uninterrupted run left behind.
    const auto state_bytes_after = attn.state_bytes(0, 128 + after);
    std::vector<std::byte> again(state_bytes_after);
    require_ok(attn.save_state(again, 0, 128 + after, error), error);
    require_ok(attn.restore_state(snapshot, 0, 128, error), error);
    std::vector<float> replay;
    for (int i = 0; i < after; ++i) step(128 + i, 1, &replay);
    std::vector<std::byte> replayed(state_bytes_after);
    require_ok(attn.save_state(replayed, 0, 128 + after, error), error);
    REQUIRE(replayed == again);
#else
    SKIP("Inkling 2 CUDA device target was not built");
#endif
}

TEST_CASE("Inkling 2 CUDA attention: sequences interleaved in one object are bit-identical to separate objects") {
#if defined(STRATA_HAS_INKLING2_ATTENTION_CUDA)
    if (!Inkling2Attention::cuda_available()) SKIP("no SM75+ CUDA device");
    check_sequence_axis(false);
#else
    SKIP("Inkling 2 CUDA device target was not built");
#endif
}

TEST_CASE("Inkling 2 CUDA attention: a batched decode step is bit-identical to per-sequence one-token steps") {
#if defined(STRATA_HAS_INKLING2_ATTENTION_CUDA)
    if (!Inkling2Attention::cuda_available()) SKIP("no SM75+ CUDA device");
    check_batched_decode(false);
#else
    SKIP("Inkling 2 CUDA device target was not built");
#endif
}

TEST_CASE("Inkling 2 CUDA attention: compressed sequences interleaved in one object match separate objects") {
#if defined(STRATA_HAS_INKLING2_ATTENTION_CUDA)
    if (!Inkling2Attention::cuda_available()) SKIP("no SM75+ CUDA device");
    check_sequence_axis(true);
#else
    SKIP("Inkling 2 CUDA device target was not built");
#endif
}

TEST_CASE("Inkling 2 CUDA attention: sparse paging equals dense with every page selected, and prunes past it") {
#if defined(STRATA_HAS_INKLING2_ATTENTION_CUDA)
    if (!Inkling2Attention::cuda_available()) SKIP("no SM75+ CUDA device");
    check_sparse_paging(false);
#else
    SKIP("Inkling 2 CUDA device target was not built");
#endif
}

TEST_CASE("Inkling 2 CUDA attention: sparse paging on the four-bit cache equals dense and prunes past it") {
#if defined(STRATA_HAS_INKLING2_ATTENTION_CUDA)
    if (!Inkling2Attention::cuda_available()) SKIP("no SM75+ CUDA device");
    check_sparse_paging(true);
#else
    SKIP("Inkling 2 CUDA device target was not built");
#endif
}

TEST_CASE("Inkling 2 CUDA attention: a sparse snapshot restores the same paged prefix") {
#if defined(STRATA_HAS_INKLING2_ATTENTION_CUDA)
    if (!Inkling2Attention::cuda_available()) SKIP("no SM75+ CUDA device");
    check_sparse_snapshot();
#else
    SKIP("Inkling 2 CUDA device target was not built");
#endif
}

TEST_CASE("Inkling 2 CUDA attention: sparse batched decode rows match one-token steps") {
#if defined(STRATA_HAS_INKLING2_ATTENTION_CUDA)
    if (!Inkling2Attention::cuda_available()) SKIP("no SM75+ CUDA device");
    check_sparse_batched(false);
    check_sparse_batched(true);
#else
    SKIP("Inkling 2 CUDA device target was not built");
#endif
}

TEST_CASE("Inkling 2 CUDA attention: a compressed batched decode step is bit-identical to one-token steps") {
#if defined(STRATA_HAS_INKLING2_ATTENTION_CUDA)
    if (!Inkling2Attention::cuda_available()) SKIP("no SM75+ CUDA device");
    check_batched_decode(true);
#else
    SKIP("Inkling 2 CUDA device target was not built");
#endif
}
