#include "test.hpp"

#include "strata/models/inkling2/inkling2_moe.hpp"

#if STRATA_HAS_INKLING2_CUDA
#include "strata/kernels/ggml_q5_k.hpp"
#include "strata/kernels/ggml_q8_0.hpp"
#include "strata/models/inkling2/inkling2_checkpoint.hpp"

#include <cuda_runtime_api.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#endif

namespace {
using namespace strata::inkling2;

#if STRATA_HAS_INKLING2_CUDA
void cuda_ok(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void ok(bool result, const std::string& error) {
    if (!result) throw std::runtime_error(error);
}

template <typename T>
class Buffer {
public:
    explicit Buffer(std::size_t n) : size_(n) { cuda_ok(cudaMalloc(&ptr_, n * sizeof(T))); }
    ~Buffer() { (void) cudaFree(ptr_); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T* get() const { return static_cast<T*>(ptr_); }
    std::size_t size() const { return size_; }
    void put(const T* src, std::size_t n) {
        REQUIRE(n <= size_);
        cuda_ok(cudaMemcpy(ptr_, src, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    void put(const std::vector<T>& src) { put(src.data(), src.size()); }
    std::vector<T> read(std::size_t n) const {
        REQUIRE(n <= size_);
        std::vector<T> data(n);
        cuda_ok(cudaMemcpy(data.data(), ptr_, n * sizeof(T), cudaMemcpyDeviceToHost));
        return data;
    }
    void zero() { cuda_ok(cudaMemset(ptr_, 0, size_ * sizeof(T))); }
private:
    std::size_t size_;
    void* ptr_{};
};

// This is CUDA-mapped pinned RAM, not a device copy of the weight record.
class MappedWeights {
public:
    explicit MappedWeights(std::size_t n) {
        cuda_ok(cudaHostAlloc(&host_, n, cudaHostAllocMapped));
        try {
            cuda_ok(cudaHostGetDevicePointer(&device_, host_, 0));
        } catch (...) {
            (void) cudaFreeHost(host_);
            throw;
        }
        std::fill_n(static_cast<unsigned char*>(host_), n, 0);
    }
    ~MappedWeights() { (void) cudaFreeHost(host_); }
    MappedWeights(const MappedWeights&) = delete;
    MappedWeights& operator=(const MappedWeights&) = delete;
    unsigned char* host() const { return static_cast<unsigned char*>(host_); }
    const void* device() const { return device_; }
private:
    void* host_{};
    void* device_{};
};

struct Scratch {
    explicit Scratch(std::size_t n)
        : x(n*kMoeHidden), out(n*kMoeHidden), logits(n*kMoeExperts), probs(n*kMoeExperts),
          biased(n*kMoeExperts), ids(n*kMoeTop), weights(n*kMoeTop), raw_weights(n*kMoeTop),
          normalized(n*kMoeTop), gate_up(n*kMoeTop*2*kMoeIntermediate), situ(n*kMoeTop*kMoeIntermediate),
          down(n*kMoeTop*kMoeHidden), weighted(n*kMoeTop*kMoeHidden), sum(n*kMoeHidden) {}
    MoeWorkspace workspace() const { return {logits.get(), ids.get(), weights.get(), situ.get(), down.get()}; }
    MoeTrace trace() const {
        return {probs.get(), biased.get(), raw_weights.get(), normalized.get(), gate_up.get(), weighted.get(), sum.get()};
    }
    Buffer<float> x, out, logits, probs, biased;
    Buffer<int> ids;
    Buffer<float> weights, raw_weights, normalized, gate_up, situ, down, weighted, sum;
    Buffer<float> history{kMoeHidden * kMoeConvHistory};
};

class Map {
public:
    Map(const std::filesystem::path& path, std::size_t size) : size_(size) {
        const int fd = open(path.c_str(), O_RDONLY);
        REQUIRE(fd >= 0);
        ptr_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        (void) close(fd);
        REQUIRE(ptr_ != MAP_FAILED);
    }
    ~Map() { (void) munmap(ptr_, size_); }
    Map(const Map&) = delete;
    Map& operator=(const Map&) = delete;
    const std::byte* at(const Inkling2TensorView& view) const {
        REQUIRE(view.absolute_offset <= size_ && view.bytes <= size_ - view.absolute_offset);
        return static_cast<const std::byte*>(ptr_) + view.absolute_offset;
    }
private:
    void* ptr_{};
    std::size_t size_;
};

struct GoldenNode {
    std::string name, op, file;
    std::size_t elements;
    int tokens;
};

// Use the dumper's TSV to keep the name, actual operation, and exact extents;
// graph scheduling is not source order, and some node names repeat.
struct Golden {
    explicit Golden(std::filesystem::path dir) : root(std::move(dir)) {
        std::ifstream in(root / "nodes.tsv");
        REQUIRE(in.good());
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream row(line);
            std::array<std::string, 9> cols;
            for (auto& col : cols) REQUIRE(static_cast<bool>(std::getline(row, col, '\t')));
            std::size_t n = 1;
            for (int dim = 5; dim < 9; ++dim) n *= std::stoul(cols[dim]);
            nodes.push_back({cols[1], cols[2], cols[4], n, std::stoi(cols[6])});
        }
    }
    std::size_t index(std::string_view prefix, int visit) const {
        const std::string full = std::string(prefix) + "-" + std::to_string(visit);
        const auto pos = std::find_if(nodes.begin(), nodes.end(),
                                      [&](const auto& node) { return node.name == full; });
        if (pos == nodes.end()) throw std::runtime_error("missing golden node: " + full);
        return static_cast<std::size_t>(pos - nodes.begin());
    }
    std::vector<float> read(std::size_t index) const {
        const auto& node = nodes.at(index);
        std::ifstream in(root / node.file, std::ios::binary);
        std::array<unsigned char, 10> head{};
        REQUIRE(static_cast<bool>(in.read(reinterpret_cast<char*>(head.data()), head.size())));
        REQUIRE(head[0] == 0x93 && std::string_view(reinterpret_cast<char*>(head.data())+1, 5) == "NUMPY");
        REQUIRE(head[6] == 1 && head[7] == 0);
        std::string header(static_cast<std::size_t>(head[8] + (head[9] << 8)), '\0');
        REQUIRE(static_cast<bool>(in.read(header.data(), static_cast<std::streamsize>(header.size()))));
        REQUIRE(header.find("'<f4'") != std::string::npos && header.find("'fortran_order': False") != std::string::npos);
        std::vector<float> result(node.elements);
        REQUIRE(static_cast<bool>(in.read(reinterpret_cast<char*>(result.data()),
                                         static_cast<std::streamsize>(result.size()*sizeof(float)))));
        REQUIRE(in.peek() == std::char_traits<char>::eof());
        return result;
    }
    std::filesystem::path root;
    std::vector<GoldenNode> nodes;
};

void compare(const std::vector<float>& got, const std::vector<float>& expected, const std::string& label,
             float abs_tol, double nnrm_tol, double peak_tol, bool report) {
    REQUIRE(got.size() == expected.size());
    double rss = 0, se = 0, peak = 0, max_abs = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        REQUIRE(std::isfinite(got[i]) && std::isfinite(expected[i]));
        const double diff = static_cast<double>(got[i]) - expected[i];
        const double ref = expected[i];
        rss += ref*ref;
        se += diff*diff;
        peak = std::max(peak, std::abs(ref));
        max_abs = std::max(max_abs, std::abs(diff));
    }
    const double nrmse = std::sqrt(se / std::max(rss, 1e-30));
    const double norm_peak = max_abs / std::max(peak, 1e-30);
    if (report) std::cout << label << ' ' << max_abs << ' ' << nrmse << ' ' << norm_peak << '\n';
    if (max_abs > abs_tol && (nrmse > nnrm_tol || norm_peak > peak_tol)) {
        std::ostringstream error;
        error << label << ": max-abs " << max_abs << ", nrmse " << nrmse << ", relative peak " << norm_peak;
        throw std::runtime_error(error.str());
    }
}
#endif
}  // namespace

TEST_CASE("Inkling2 CUDA MoE keeps selection bias out of route weights and tracks visit-local conv state") {
#if STRATA_HAS_INKLING2_CUDA
    if (!moe_cuda_available()) SKIP("no CUDA device at SM75 or newer");
    constexpr int tokens = 3;
    Scratch s(tokens);
    s.x.zero();
    Buffer<float> gate(kMoeExperts*kMoeHidden), bias(kMoeExperts), conv(kMoeHidden*kMoeConvTaps);
    gate.zero();
    std::vector<float> selection_bias(kMoeExperts, 0.0F);
    selection_bias[11] = 1.0F;
    bias.put(selection_bias);
    const MoeRouterWeights router{gate.get(), bias.get(), 8.0F};
    std::string error;
    const auto workspace = s.workspace();
    ok(moe_route(router, s.x.get(), tokens, workspace, s.trace(), nullptr, error), error);
    const auto ids = s.ids.read(tokens*kMoeTop);
    const auto route_weights = s.weights.read(tokens*kMoeTop);
    for (int t = 0; t < tokens; ++t) {
        for (int r = 0; r < kMoeTop; ++r) {
            REQUIRE(ids[t*kMoeTop+r] == (r == 0 ? 11 : r-1));
            REQUIRE(route_weights[t*kMoeTop+r] == 1.0F);
        }
    }

    // A single channel with nonzero inputs and four distinct taps exposes tap
    // order, scale, the pre-conv residual, and whether the cache stores inputs.
    std::vector<float> filter(conv.size());
    filter[0] = 1; filter[1] = 2; filter[2] = 4; filter[3] = 8;
    conv.put(filter);
    std::vector<float> down(s.down.size());
    for (int t = 0; t < tokens; ++t) down[t*kMoeTop*kMoeHidden] = static_cast<float>(t+1);
    s.down.put(down);
    s.history.zero();
    ok(moe_combine(conv.get(), s.history.get(), s.out.get(), tokens, 0, workspace, s.trace(), nullptr, error),
       error);
    const auto out = s.out.read(tokens*kMoeHidden);
    REQUIRE_NEAR(out[0], 9.0F/std::sqrt(5.0F), 2e-6F);
    REQUIRE_NEAR(out[kMoeHidden], 22.0F/std::sqrt(5.0F), 2e-6F);
    REQUIRE_NEAR(out[2*kMoeHidden], 37.0F/std::sqrt(5.0F), 2e-6F);
    // Positions 0, 1 and 2 land in ring slots 0, 1 and 2; the ring is
    // kMoeConvHistory slots wide and every other slot is untouched.
    const auto state = s.history.read(kMoeConvHistory);
    REQUIRE(state.size() == static_cast<std::size_t>(kMoeConvHistory));
    REQUIRE((std::vector<float>(state.begin(), state.begin() + 4) == std::vector<float>{1, 2, 3, 0}));
    for (std::size_t i = 4; i < state.size(); ++i) REQUIRE(state[i] == 0.0F);
    REQUIRE(!moe_combine(conv.get(), s.history.get(), s.out.get(), 0, 0, workspace, {}, nullptr, error));
    down[0] = 4.0F;
    s.down.put(down);
    ok(moe_combine(conv.get(), s.history.get(), s.out.get(), 1, 3, workspace, {}, nullptr, error), error);
    // One token at position 3: its oldest, previous and newest samples are the
    // three taps the first forward wrote (slots 0, 1 and 2, i.e. positions 0, 1 and
    // 2), so 53/sqrt5 only comes out if the ring is read back in position order.
    // The ring is kMoeConvHistory slots wide and position 3 writes slot 3 alone.
    REQUIRE_NEAR(s.out.read(1)[0], 53.0F/std::sqrt(5.0F), 3e-6F);
    const auto after = s.history.read(kMoeConvHistory);
    REQUIRE((std::vector<float>(after.begin(), after.begin() + 4) == std::vector<float>{1, 2, 3, 4}));
    for (std::size_t i = 4; i < after.size(); ++i) REQUIRE(after[i] == 0.0F);
#else
    REQUIRE(!moe_cuda_available());
    std::string error;
    REQUIRE(!moe_route({}, nullptr, 0, {}, {}, nullptr, error));
    REQUIRE(!error.empty());
#endif
}

TEST_CASE("Inkling2 CUDA MoE projects caller-placed NVFP4 and Q5_K/Q8_0 experts from pinned RAM") {
#if STRATA_HAS_INKLING2_CUDA
    if (!moe_cuda_available()) SKIP("no CUDA device at SM75 or newer");
    constexpr int tokens = 2;
    const float x0[tokens] = {1.5F, -2.0F};
    Scratch s(tokens);
    std::vector<float> x(s.x.size());
    for (int t = 0; t < tokens; ++t) x[t * kMoeHidden] = x0[t];
    s.x.put(x);
    Buffer<MoeExpert> selected(tokens * kMoeTop);
    for (const auto format : {MoeExpertFormat::Nvfp4, MoeExpertFormat::Q5K_Q8_0}) {
        const bool nv = format == MoeExpertFormat::Nvfp4;
        const int gu_stride = nv ? kMoeHidden/64*36 : kMoeHidden/256*176;
        const int down_stride = nv ? kMoeIntermediate/64*36 : kMoeIntermediate/32*34;
        MappedWeights gu(std::size_t(gu_stride) * 2 * kMoeIntermediate);
        MappedWeights down(std::size_t(down_stride) * kMoeHidden);
        // Only input channel 0 contributes: gate[0] = 2*x0 and up[0] = x0.
        // The down row 0 then takes only 3*SiTU[0]. All other rows are zero.
        auto* gate_row = gu.host();
        auto* up_row = gu.host() + kMoeIntermediate * gu_stride;
        if (nv) {
            gate_row[0] = up_row[0] = down.host()[0] = 0x38; // raw UE4M3 scale = 1
            gate_row[4] = 4; // E2M1 = 2
            up_row[4] = 2;   // E2M1 = 1
            down.host()[4] = 5; // E2M1 = 3
        } else {
            for (auto* row : {gate_row, up_row}) {
                auto* blk = reinterpret_cast<strata::GgmlBlockQ5_K*>(row);
                blk->d = 0x3c00; // binary16 1.0
                blk->scales[0] = 1;
                blk->qs[0] = row == gate_row ? 2 : 1;
            }
            auto* blk = reinterpret_cast<strata::GgmlBlockQ8_0*>(down.host());
            blk->d = 0x3c00;
            blk->qs[0] = 3;
        }
        std::vector<MoeExpert> placements(tokens * kMoeTop);
        for (std::size_t r = 0; r < placements.size(); ++r) {
            placements[r] = {gu.device(), down.device(), 0.125F * static_cast<float>(r + 1),
                             0.25F * static_cast<float>(r + 1)};
        }
        const MoeExpertAccess access{format, nullptr, nullptr, nullptr, nullptr, selected.get()};
        std::string error;
        for (std::size_t wave = 0; wave < 2; ++wave) {
            auto wave_placements = placements;
            for (std::size_t r = 0; r < placements.size(); ++r) {
                if (r % 2 != wave) wave_placements[r] = {};
            }
            selected.put(wave_placements);
            ok(moe_project(access, s.x.get(), tokens, 4, 25, s.workspace(), s.trace(), nullptr, error), error);
        }
        const auto gate_up = s.gate_up.read(s.gate_up.size());
        const auto mid = s.situ.read(s.situ.size());
        const auto result = s.down.read(s.down.size());
        for (std::size_t r = 0; r < placements.size(); ++r) {
            const float scale = nv ? placements[r].gate_up_scale : 1.0F;
            const float up = scale * x0[r / kMoeTop];
            const float gate = 2.0F * up;
            const float expected = (4.0F*std::tanh(gate/4.0F)/(1.0F+std::exp(-gate))) *
                                   (25.0F*std::tanh(up/25.0F));
            REQUIRE(gate_up[r*2*kMoeIntermediate] == gate);
            REQUIRE(gate_up[r*2*kMoeIntermediate + kMoeIntermediate] == up);
            REQUIRE_NEAR(mid[r*kMoeIntermediate], expected, 4e-6F);
            const float expected_down = expected * 3.0F * (nv ? placements[r].down_scale : 1.0F);
            REQUIRE_NEAR(result[r*kMoeHidden], expected_down, 3e-5F);
            REQUIRE(result[r*kMoeHidden + 1] == 0.0F);
        }
    }
#else
    SKIP("Inkling 2 CUDA kernels were not built");
#endif
}

TEST_CASE("Inkling2 CUDA MoE matches isolated llama.cpp nodes at all 48 visits in decode and prefill") {
#if STRATA_HAS_INKLING2_CUDA
    if (!moe_cuda_available()) SKIP("no CUDA device at SM75 or newer");
    const char* dir = std::getenv("STRATA_INKLING2_GOLDENS");
    if (!dir) SKIP("set STRATA_INKLING2_GOLDENS to the reference activations directory");
    std::filesystem::path model;
    if (const char* p = std::getenv("STRATA_INKLING2_GGUF")) model = p;
    else if (const char* home = std::getenv("HOME")) {
        model = std::filesystem::path(home) / "models/inkling2/Inkling-2-Mini-UD-Q4_K_M.gguf";
    }
    if (!std::filesystem::is_regular_file(model)) SKIP("set STRATA_INKLING2_GGUF to the Mini checkpoint");
    const bool report = std::getenv("STRATA_INKLING2_MOE_REPORT") != nullptr;
    const auto check = open_inkling2_checkpoint(model.string());
    if (!check.ok()) throw std::runtime_error(check.errors.front());
    const auto& ck = check.value;
    const Map map(model, ck.file_size);
    const std::array<Golden, 3> goldens{Golden(std::filesystem::path(dir) / "one-token"),
                                       Golden(std::filesystem::path(dir) / "short-fact"),
                                       Golden(std::filesystem::path(dir) / "code-prefix")};
    Buffer<float> router_gate(kMoeExperts*kMoeHidden), bias(kMoeExperts), conv(kMoeHidden*kMoeConvTaps);
    Buffer<float> gu_scales(kMoeExperts), down_scales(kMoeExperts);
    // Reuse a single layer's arena. Never need all layers resident at once.
    Buffer<std::byte> gu_bytes(std::size_t{kMoeExperts}*2*kMoeIntermediate*(kMoeHidden/256)*176);
    Buffer<std::byte> down_bytes(std::size_t{kMoeExperts}*kMoeHidden*(kMoeIntermediate/32)*34);
    for (std::uint32_t phys = 0; phys < ck.config.block_count; ++phys) {
        const auto tensor = [&](const std::string& name) {
            const auto* view = ck.find("blk." + std::to_string(phys) + "." + name);
            REQUIRE(view != nullptr);
            return view;
        };
        const auto put_f32 = [&](Buffer<float>& dst, const std::string& name) {
            const auto* view = tensor(name);
            REQUIRE(view->bytes == dst.size()*sizeof(float));
            dst.put(reinterpret_cast<const float*>(map.at(*view)), dst.size());
        };
        put_f32(router_gate, "ffn_gate_inp.weight");
        put_f32(bias, "exp_probs_b.bias");
        put_f32(conv, "ffn_post_conv.weight");
        const auto* gu = tensor("ffn_gate_up_exps.weight");
        const auto* down = tensor("ffn_down_exps.weight");
        gu_bytes.put(map.at(*gu), gu->bytes);
        down_bytes.put(map.at(*down), down->bytes);
        const bool nv = ck.config.expert_quant.at(phys) == Inkling2ExpertQuant::Nvfp4;
        if (nv) {
            put_f32(gu_scales, "ffn_gate_up_exps.scale");
            put_f32(down_scales, "ffn_down_exps.scale");
        }
        const MoeRouterWeights router{router_gate.get(), bias.get(), static_cast<float>(ck.config.expert_weights_scale)};
        const MoeExpertAccess a{nv ? MoeExpertFormat::Nvfp4 : MoeExpertFormat::Q5K_Q8_0, gu_bytes.get(),
                                down_bytes.get(), nv ? gu_scales.get() : nullptr, nv ? down_scales.get() : nullptr};
        for (int visit = 0; visit < static_cast<int>(ck.config.logical_block_count); ++visit) {
            if (ck.config.physical_block(static_cast<std::uint32_t>(visit)) != phys) continue;
            for (const auto& g : goldens) {
                const std::size_t logit_node = g.index("ffn_moe_logits", visit);
                const int tokens = g.nodes[logit_node].tokens;
                const auto input = g.read(logit_node-1);
                REQUIRE(g.nodes[logit_node-1].op == "MUL" && input.size() == std::size_t(tokens)*kMoeHidden);
                Scratch s(static_cast<std::size_t>(tokens));
                s.x.put(input);
                s.history.zero();
                std::string error;
                ok(moe_forward(router, a, s.x.get(), conv.get(), s.history.get(), s.out.get(), tokens, 0,
                               static_cast<float>(ck.config.situ_beta), static_cast<float>(ck.config.situ_linear_beta),
                               s.workspace(), s.trace(), nullptr, error), error);
                cuda_ok(cudaDeviceSynchronize());
                const auto prefix = g.root.filename().string() + ":";
                const auto topk = g.read(g.index("ffn_moe_topk", visit));
                const auto ids = s.ids.read(topk.size());
                for (std::size_t i = 0; i < topk.size(); ++i) {
                    if (topk[i] != static_cast<float>(ids[i])) {
                        throw std::runtime_error(prefix + "top-k mismatch at visit " + std::to_string(visit) +
                                                 " token " + std::to_string(i/kMoeTop) + " rank " + std::to_string(i%kMoeTop));
                    }
                }
                const auto node = [&](const Buffer<float>& actual, std::string_view name, bool projection = false) {
                    const auto idx = g.index(name, visit);
                    const auto ref = g.read(idx);
                    // llama.cpp CPU quantizes matvec activations to Q8_0 or
                    // Q8_K. The GPU doesn't: bound the resulting relative error
                    // on expert nodes separately from the FP32 router.
                    compare(actual.read(ref.size()), ref, prefix + g.nodes[idx].name,
                            projection ? 1e-5F : 4e-6F, projection ? 0.026 : 0.0,
                            projection ? 0.030 : 0.0, report);
                };
                node(s.logits, "ffn_moe_logits");
                node(s.probs, "ffn_moe_probs");
                node(s.biased, "ffn_moe_probs_biased");
                node(s.raw_weights, "ffn_moe_weights");
                node(s.normalized, "ffn_moe_weights_norm");
                node(s.weights, "ffn_moe_weights_scaled");
                node(s.gate_up, nv ? "ffn_moe_gate_up_scaled" : "ffn_moe_gate_up", true);
                node(s.situ, "ffn_moe_situ", true);
                node(s.down, nv ? "ffn_moe_down_scaled" : "ffn_moe_down", true);
                node(s.weighted, "ffn_moe_weighted", true);
                node(s.sum, "ffn_moe_out", true);
                node(s.out, "ffn_out", true);
            }
        }
    }
#else
    SKIP("Inkling 2 CUDA kernels were not built");
#endif
}

TEST_CASE("Inkling2 CUDA MoE batched combine matches one call per sequence bit for bit") {
#if STRATA_HAS_INKLING2_CUDA
    if (!moe_cuda_available()) SKIP("no CUDA device at SM75 or newer");
    constexpr int sequences = 3;
    std::string error;
    // A distinct tap filter and distinct route weights per row: cross-wiring a
    // row to another sequence's taps or weights changes the value.
    std::vector<float> filter(kMoeHidden * kMoeConvTaps, 0.0F);
    for (int s = 0; s < sequences; ++s) {
        const int channel = s * 7;
        const std::array<float, 4> taps{1.0F, 2.0F, 4.0F, 8.0F};
        for (int tap = 0; tap < kMoeConvTaps; ++tap) {
            filter[static_cast<std::size_t>(channel) * kMoeConvTaps + tap] =
                taps[static_cast<std::size_t>(tap)] * static_cast<float>(s + 1);
        }
    }
    Buffer<float> conv(kMoeHidden * kMoeConvTaps);
    conv.put(filter);

    const std::vector<int> row_sequence{2, 0, 1};   // one decode step, three requests
    Buffer<int> rows(static_cast<std::size_t>(sequences));
    rows.put(row_sequence);

    // Every sequence decodes at position 5, so its three taps sit in ring slots
    // 2, 3 and 0 (oldest first) and the write goes to slot 1.
    const int start = 5;
    Buffer<int> position_rows(static_cast<std::size_t>(sequences));
    position_rows.put(std::vector<int>(static_cast<std::size_t>(sequences), start));
    const std::size_t stride = static_cast<std::size_t>(kMoeHidden) * kMoeConvHistory;
    std::vector<float> initial(stride * sequences, 0.0F);
    for (int s = 0; s < sequences; ++s) {
        for (int channel = 0; channel < 3; ++channel) {
            for (int tap = 0; tap < kMoeConvHistory - 1; ++tap) {
                initial[s * stride + static_cast<std::size_t>(channel) * kMoeConvHistory +
                        static_cast<std::size_t>((start - 3 + tap) & (kMoeConvHistory - 1))] =
                    static_cast<float>(0.5 + s) + static_cast<float>(tap) * 0.25F;
            }
        }
    }

    Scratch shared(sequences);
    std::vector<float> weights(sequences * kMoeTop, 0.0F);
    std::vector<float> down(sequences * kMoeTop * kMoeHidden, 0.0F);
    for (int t = 0; t < sequences; ++t) {
        for (int r = 0; r < kMoeTop; ++r) {
            weights[static_cast<std::size_t>(t) * kMoeTop + r] =
                0.125F * static_cast<float>(t + 1) * static_cast<float>(r + 1);
            for (int channel = 0; channel < 4; ++channel) {
                down[(static_cast<std::size_t>(t) * kMoeTop + r) * kMoeHidden + channel] =
                    static_cast<float>(t) + static_cast<float>(r) * 0.5F +
                    static_cast<float>(channel) * 0.25F;
            }
        }
    }
    shared.weights.put(weights);
    shared.down.put(down);
    const auto workspace = shared.workspace();

    // Reference: one moe_combine call per row, each with its own sequence's
    // taps and its own workspace slice.
    Buffer<float> reference(stride * sequences);
    reference.put(initial);
    std::vector<float> expected(static_cast<std::size_t>(sequences) * kMoeHidden, 0.0F);
    for (int t = 0; t < sequences; ++t) {
        const auto sequence = static_cast<std::size_t>(row_sequence[static_cast<std::size_t>(t)]);
        const MoeWorkspace single{shared.logits.get(), shared.ids.get(),
                                  shared.weights.get() + t * kMoeTop,
                                  shared.situ.get(),
                                  shared.down.get() + static_cast<std::ptrdiff_t>(t) * kMoeTop * kMoeHidden};
        ok(moe_combine(conv.get(), reference.get() + static_cast<std::ptrdiff_t>(sequence * stride),
                       shared.out.get() + t * kMoeHidden, 1, start, single, {}, nullptr, error), error);
    }
    const auto reference_state = reference.read(stride * sequences);
    expected = shared.out.read(static_cast<std::size_t>(sequences) * kMoeHidden);

    // Batched: one call for the whole step.
    Buffer<float> batched(stride * sequences);
    batched.put(initial);
    ok(moe_combine_rows(conv.get(), batched.get(), rows.get(), position_rows.get(), 1, shared.out.get(),
                        sequences, workspace, nullptr, error), error);
    const auto got = shared.out.read(expected.size());
    for (std::size_t i = 0; i < got.size(); ++i) REQUIRE(got[i] == expected[i]);
    const auto got_state = batched.read(stride * sequences);
    for (std::size_t i = 0; i < got_state.size(); ++i) REQUIRE(got_state[i] == reference_state[i]);

    // A batch of one must reproduce moe_combine exactly, which is what keeps
    // decode bit-identical when only one request is active.
    std::vector<float> one_taps(stride, 0.0F);
    for (int channel = 0; channel < 3; ++channel) {
        for (int tap = 0; tap < kMoeConvHistory - 1; ++tap) {
            one_taps[static_cast<std::size_t>(channel) * kMoeConvHistory +
                     static_cast<std::size_t>((start - 3 + tap) & (kMoeConvHistory - 1))] =
                1.0F + static_cast<float>(tap);
        }
    }
    Buffer<int> one_row(1);
    one_row.put(std::vector<int>{0});
    Buffer<float> batched_one(stride);
    batched_one.put(one_taps);
    Buffer<float> plain_one(stride);
    plain_one.put(one_taps);
    Scratch single(1);
    single.weights.put(std::vector<float>(weights.begin(), weights.begin() + kMoeTop));
    single.down.put(std::vector<float>(down.begin(), down.begin() + kMoeTop * kMoeHidden));
    ok(moe_combine_rows(conv.get(), batched_one.get(), one_row.get(), position_rows.get(), 1,
                        single.out.get(), 1, single.workspace(), nullptr, error), error);
    const auto batched_one_out = single.out.read(kMoeHidden);
    Scratch plain(1);
    plain.weights.put(std::vector<float>(weights.begin(), weights.begin() + kMoeTop));
    plain.down.put(std::vector<float>(down.begin(), down.begin() + kMoeTop * kMoeHidden));
    ok(moe_combine(conv.get(), plain_one.get(), plain.out.get(), 1, start, plain.workspace(), {},
                   nullptr, error), error);
    const auto plain_out = plain.out.read(kMoeHidden);
    for (std::size_t i = 0; i < batched_one_out.size(); ++i) {
        REQUIRE(batched_one_out[i] == plain_out[i]);
    }
    const auto batched_one_state = batched_one.read(stride);
    const auto plain_one_state = plain_one.read(stride);
    for (std::size_t i = 0; i < stride; ++i) REQUIRE(batched_one_state[i] == plain_one_state[i]);

    REQUIRE(!moe_combine_rows(conv.get(), batched.get(), rows.get(), position_rows.get(), 1,
                              shared.out.get(), 0, workspace, nullptr, error));
#else
    std::string error;
    REQUIRE(!moe_combine_rows(nullptr, nullptr, nullptr, nullptr, 1, nullptr, 1, {}, nullptr, error));
    REQUIRE(!error.empty());
#endif
}
