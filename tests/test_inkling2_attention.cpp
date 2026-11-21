#include "test.hpp"

#include "strata/models/inkling2/inkling2_attention.hpp"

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
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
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
        if (!std::filesystem::exists(p)) throw std::runtime_error(std::string(env) + " does not exist: " + p);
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
                          pos < 1149 ? std::min(batch, 1149 - pos) : pos == 1149 ? 8 : 1;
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
                    REQUIRE(diff.nrms < 2.0e-5 && diff.max_abs < 4.0e-6);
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

}  // namespace
#endif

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
