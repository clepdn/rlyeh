#include "test.hpp"

#include "strata/models/inkling2/inkling2_moe.hpp"

#if STRATA_HAS_INKLING2_CUDA
#include "strata/kernels/ggml_q5_k.hpp"
#include "strata/kernels/ggml_q8_0.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#endif

namespace {
using namespace strata::inkling2;

#if STRATA_HAS_INKLING2_CUDA
void cuda_ok(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

class Stream {
public:
    Stream() { cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
    ~Stream() { (void) cudaStreamDestroy(s); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t s{};
};

// Only weight buffers use host mapping. All metadata, inputs and outputs are
// in VRAM, including the descriptor arrays that point to host weight records.
template <class T>
class Buffer {
public:
    explicit Buffer(std::size_t count, bool mapped = false) : bytes_(count * sizeof(T)) {
        if (!mapped) {
            cuda_ok(cudaMalloc(&device_, bytes_));
        } else {
            cuda_ok(cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped));
            try {
                cuda_ok(cudaHostGetDevicePointer(&device_, host_, 0));
            } catch (...) {
                (void) cudaFreeHost(host_);
                throw;
            }
        }
    }
    ~Buffer() {
        if (host_) (void) cudaFreeHost(host_);
        else (void) cudaFree(device_);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T* device() const { return static_cast<T*>(device_); }
    void put(const T* src, std::size_t count, std::size_t offset = 0) {
        REQUIRE((offset + count) * sizeof(T) <= bytes_);
        if (host_) std::memcpy(static_cast<T*>(host_) + offset, src, count * sizeof(T));
        else cuda_ok(cudaMemcpy(device() + offset, src, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    void put(const std::vector<T>& src) { put(src.data(), src.size()); }
    void mark(cudaStream_t s) { cuda_ok(cudaMemsetAsync(device_, 0x41, bytes_, s)); }
private:
    std::size_t bytes_;
    void* host_{};
    void* device_{};
};

struct Layout {
    explicit Layout(MoeExpertFormat format) : nv(format == MoeExpertFormat::Nvfp4),
        gate(std::size_t(kMoeHidden) * kMoeHidden / (nv ? 64 : strata::kQK_K) *
             (nv ? 36 : strata::kGgmlQ5_KBlockBytes)),
        down(std::size_t(kMoeHidden) * kMoeIntermediate / (nv ? 64 : strata::kGgmlQ8_0BlockValues) *
             (nv ? 36 : strata::kGgmlQ8_0BlockBytes)) {}
    bool nv;
    std::size_t gate, down;
};

void fill_weights(std::vector<unsigned char>& bytes, bool nv, bool gate, std::mt19937& rng) {
    for (std::size_t i = 0; i + 4 <= bytes.size(); i += 4) {
        const auto bits = static_cast<std::uint32_t>(rng());
        std::memcpy(bytes.data() + i, &bits, 4);
    }
    if (nv) {
        // Exercise zeros/subnormals as well as normals, avoiding the UE4M3 NaN.
        for (std::size_t i = 0; i < bytes.size(); i += 36) {
            for (int j = 0; j < 4; ++j) bytes[i + j] %= 65;
        }
    } else {
        const auto half = [&](std::size_t i, std::uint16_t bias) {
            const std::uint16_t d = bias + ((unsigned(bytes[i + 1]) << 8 | bytes[i]) & 0x03ffu);
            std::memcpy(bytes.data() + i, &d, 2);
        };
        const int stride = gate ? strata::kGgmlQ5_KBlockBytes : strata::kGgmlQ8_0BlockBytes;
        for (std::size_t i = 0; i < bytes.size(); i += stride) {
            half(i, gate ? 0x1400u : 0x1800u);
            if (gate) half(i + 2, 0x1c00u);
        }
    }
}

struct ExpertBank {
    ExpertBank(MoeExpertFormat format, int experts, bool mapped, bool misalign, std::mt19937& rng)
        : layout(format), gu((layout.gate + (misalign ? 16 : 0)) * experts, mapped),
          down((layout.down + (misalign ? 16 : 0)) * experts, mapped), records(experts) {
        std::vector<unsigned char> gg(layout.gate), dd(layout.down);
        for (int i = 0; i < experts; ++i) {
            const auto g = i * (layout.gate + (misalign ? 16 : 0)) + (misalign ? i % 4 * 4 : 0);
            const auto d = i * (layout.down + (misalign ? 16 : 0)) + (misalign ? i % 4 * (layout.nv ? 4 : 2) : 0);
            fill_weights(gg, layout.nv, true, rng);
            fill_weights(dd, layout.nv, false, rng);
            gu.put(gg.data(), gg.size(), g);
            down.put(dd.data(), dd.size(), d);
            records[i] = {gu.device() + g, down.device() + d,
                          static_cast<float>(37 + rng() % 63) * 0.002731F,
                          static_cast<float>(17 + rng() % 13) * 0.00187F};
        }
    }
    Layout layout;
    Buffer<unsigned char> gu, down;
    std::vector<MoeExpert> records;
};

struct Schedule {
    Schedule(const std::vector<MoeExpert>& bank, const std::vector<int>& ids, std::mt19937& rng,
             bool empty_group = false)
        : selected(ids.size()) {
        std::vector<std::vector<int>> buckets(bank.size());
        for (std::size_t r = 0; r < ids.size(); ++r) {
            if (ids[r] < 0) continue;  // leave this route untouched
            buckets[ids[r]].push_back(static_cast<int>(r));
            selected[r] = bank[ids[r]];
        }
        for (std::size_t e = 0; e < bank.size(); ++e) {
            auto& routes = buckets[e];
            if (routes.empty()) continue;
            std::shuffle(routes.begin(), routes.end(), rng);
            const auto count = static_cast<int>(routes.size());
            groups.push_back({bank[e], static_cast<int>(route_list.size()), count});
            route_list.insert(route_list.end(), routes.begin(), routes.end());
            max_count = std::max(max_count, count);
        }
        // The runtime always hands over one group per expert, empty ones
        // included; a skewed fixture keeps one so the kernels' empty-group exit
        // stays covered.
        if (empty_group && !groups.empty()) groups.push_back({bank.back(), static_cast<int>(route_list.size()), 0});
        std::shuffle(groups.begin(), groups.end(), rng);
    }
    std::vector<MoeExpert> selected;
    std::vector<MoeGroup> groups;
    std::vector<int> route_list;
    int max_count{};
};

struct Outputs {
    explicit Outputs(int routes) : situ(std::size_t(routes) * kMoeIntermediate), down(std::size_t(routes) * kMoeHidden) {}
    MoeWorkspace workspace() const { return {nullptr, nullptr, nullptr, situ.device(), down.device()}; }
    void mark(cudaStream_t s) { situ.mark(s); down.mark(s); }
    Buffer<float> situ, down;
};

void fill_input(std::vector<float>& x, std::mt19937& rng) {
    for (auto& v : x) v = static_cast<float>(static_cast<int>(rng() % 65536) - 32768) * (1.7F / 32768);
}

// Envelope comparison for the tensor-core path: same routes, same combine
// order, FP16 operands instead of the exact per-value products. Prints the two
// numbers it checks so a tightened cap is a measurement, not a guess.
void compare_near(const float* reference, const float* got, std::size_t n, const std::string& label,
                  double rel_l2_cap) {
    (void)reference;
    std::vector<float> a(n), b(n);
    cuda_ok(cudaMemcpy(a.data(), reference, n * sizeof(float), cudaMemcpyDeviceToHost));
    cuda_ok(cudaMemcpy(b.data(), got, n * sizeof(float), cudaMemcpyDeviceToHost));
    double sq = 0.0, ref_sq = 0.0, max_abs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            throw std::runtime_error(label + " produced a non-finite value at " + std::to_string(i) +
                                     " (reference finite=" + (std::isfinite(a[i]) ? "yes" : "no") +
                                     ", tensor-core finite=" + (std::isfinite(b[i]) ? "yes" : "no") + ")");
        }
        const double d = static_cast<double>(b[i]) - a[i];
        max_abs = std::max(max_abs, std::fabs(d));
        sq += d * d;
        ref_sq += static_cast<double>(a[i]) * a[i];
    }
    const double rel = std::sqrt(sq / std::max(ref_sq, 1.0e-30));
    std::cout << label << " tensor-core rel-L2=" << rel << " max|delta|=" << max_abs << '\n';
    REQUIRE(rel <= rel_l2_cap);
}

void compare(const float* reference, const float* grouped, std::size_t n, const std::string& label) {
    constexpr std::size_t chunk = 262144;
    std::vector<std::uint32_t> a(std::min(n, chunk)), b(a.size());
    for (std::size_t first = 0; first < n; first += chunk) {
        const auto count = std::min(n - first, chunk);
        const auto bytes = count * sizeof(float);
        cuda_ok(cudaMemcpy(a.data(), reference + first, bytes, cudaMemcpyDeviceToHost));
        cuda_ok(cudaMemcpy(b.data(), grouped + first, bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(a.data(), b.data(), bytes) != 0) {
            auto diff = std::mismatch(a.begin(), a.begin() + count, b.begin());
            const auto i = first + (diff.first - a.begin());
            throw std::runtime_error(label + " mismatch at " + std::to_string(i) + ": " +
                                     std::to_string(*diff.first) + " vs " + std::to_string(*diff.second));
        }
    }
}

void verify(MoeExpertFormat format, bool mapped, const ExpertBank& bank, int tokens,
            bool skewed, std::mt19937& rng, bool tensor_cores = false) {
    const int experts = static_cast<int>(bank.records.size()), routes = tokens * kMoeTop;
    auto records = bank.records;
    // Null/unused entries fill the full router table outside the fixture bank.
    records.resize(kMoeExperts);
    // Check both forms of inactive work: a null group and omitted routes.
    if (skewed) records[experts - 1].down = nullptr;
    std::vector<int> ids(routes);
    if (skewed) {
        for (auto& id : ids) id = rng() % 8 ? 0 : -1;
        for (int i = 0; i < std::min(experts, routes); ++i) ids[i] = i;
        std::shuffle(ids.begin(), ids.end(), rng);
    } else {
        // An actual router cannot select the same expert twice in a token.
        std::vector<int> choices(experts);
        std::iota(choices.begin(), choices.end(), 0);
        for (int t = 0; t < tokens; ++t) {
            std::shuffle(choices.begin(), choices.end(), rng);
            std::copy_n(choices.begin(), kMoeTop, ids.begin() + t * kMoeTop);
        }
    }
    const Schedule schedule(records, ids, rng, skewed);
    Buffer<MoeGroup> groups(skewed ? schedule.groups.size() : kMoeExperts);
    Buffer<int> listed(schedule.route_list.size());
    Buffer<MoeExpert> table(kMoeExperts);
    Buffer<int> device_ids(routes);
    Buffer<MoeExpert> selected(schedule.selected.size());
    if (skewed) {
        groups.put(schedule.groups);
        listed.put(schedule.route_list);
    } else {
        table.put(records);
        device_ids.put(ids);
    }
    selected.put(schedule.selected);
    std::vector<float> input(std::size_t(tokens) * kMoeHidden);
    fill_input(input, rng);
    Buffer<float> x(input.size());
    x.put(input);
    Outputs reference(routes), grouped(routes);
    Stream stream;
    reference.mark(stream.s);
    grouped.mark(stream.s);
    const MoeExpertAccess access{format, nullptr, nullptr, nullptr, nullptr, selected.device()};
    std::string error;
    if (!moe_project(access, x.device(), tokens, 4.0F, 25.0F, reference.workspace(), {}, stream.s, error)) {
        throw std::runtime_error(error);
    }
    if (!skewed && !moe_build_groups(table.device(), device_ids.device(), tokens, groups.device(),
                                    listed.device(), stream.s, error)) {
        throw std::runtime_error(error);
    }
    const int group_count = skewed ? static_cast<int>(schedule.groups.size()) : kMoeExperts;
    const int bound = skewed ? schedule.max_count : tokens;
    if (!moe_project_grouped(format, groups.device(), group_count, bound, listed.device(), x.device(), tokens,
                             4.0F, 25.0F, grouped.workspace(), stream.s, error, tensor_cores)) {
        throw std::runtime_error(error);
    }
    cuda_ok(cudaStreamSynchronize(stream.s));
    if (!skewed) {
        std::vector<MoeGroup> got_groups(kMoeExperts);
        std::vector<int> got_routes(routes);
        cuda_ok(cudaMemcpy(got_groups.data(), groups.device(), sizeof(MoeGroup) * kMoeExperts, cudaMemcpyDeviceToHost));
        cuda_ok(cudaMemcpy(got_routes.data(), listed.device(), sizeof(int) * routes, cudaMemcpyDeviceToHost));
        int i = 0;
        for (int e = 0; e < kMoeExperts; ++e) {
            const auto& group = got_groups[e];
            const auto& record = records[e];
            REQUIRE(group.expert.gate_up == record.gate_up);
            REQUIRE(group.expert.down == record.down);
            REQUIRE(group.expert.gate_up_scale == record.gate_up_scale);
            REQUIRE(group.expert.down_scale == record.down_scale);
            REQUIRE(group.begin == i);
            for (int r = 0; r < routes; ++r) {
                if (ids[r] == e) REQUIRE(got_routes[i++] == r);
            }
            REQUIRE(group.count == i - group.begin);
        }
        REQUIRE(i == routes);
    }
    const std::string label = std::to_string(tokens) + (bank.layout.nv ? " NVFP4" : " Q5_K/Q8_0") +
                              (mapped ? " mapped" : " VRAM") + (skewed ? " skewed " : " random ") +
                              (tensor_cores ? " tc " : " ");
    if (tensor_cores) {
        {
            // Diagnostic: name the group and the route behind the first
            // non-finite tensor-core value.
            std::vector<float> probe(std::size_t(routes) * kMoeIntermediate);
            cuda_ok(cudaMemcpy(probe.data(), grouped.situ.device(), probe.size() * sizeof(float),
                               cudaMemcpyDeviceToHost));
            for (std::size_t i = 0; i < probe.size(); ++i) {
                if (std::isfinite(probe[i])) continue;
                const auto route = static_cast<int>(i / kMoeIntermediate);
                const auto col = static_cast<int>(i % kMoeIntermediate);
                const int id = ids[static_cast<std::size_t>(route)];
                std::cout << "NONFINITE route=" << route << " col=" << col << " token=" << route / kMoeTop
                          << " rank=" << route % kMoeTop << " expert=" << id << " bound=" << bound
                          << " tokens=" << tokens;
                for (const auto& g : schedule.groups) {
                    if (g.expert.gate_up == records[static_cast<std::size_t>(id)].gate_up &&
                        g.begin <= route && route < g.begin + g.count) {
                        std::cout << " group begin=" << g.begin << " count=" << g.count;
                    }
                }
                std::cout << '\n';
                break;
            }
        }
        compare_near(reference.situ.device(), grouped.situ.device(), std::size_t(routes) * kMoeIntermediate,
                     label + "SiTU", 1.0e-2);
        compare_near(reference.down.device(), grouped.down.device(), std::size_t(routes) * kMoeHidden,
                     label + "down", 1.0e-2);
        return;
    }
    compare(reference.situ.device(), grouped.situ.device(), std::size_t(routes) * kMoeIntermediate, label + "SiTU");
    compare(reference.down.device(), grouped.down.device(), std::size_t(routes) * kMoeHidden, label + "down");
}
#endif
}  // namespace

TEST_CASE("Inkling2 grouped CUDA MoE projections preserve every selected route bit") {
#if STRATA_HAS_INKLING2_CUDA
    if (!moe_cuda_available()) SKIP("no CUDA device at SM75 or newer");
    std::string error;
    REQUIRE(moe_project_grouped(MoeExpertFormat::Nvfp4, nullptr, 0, 0, nullptr, nullptr, 1, 4.0F, 25.0F,
                                {}, nullptr, error));
    REQUIRE(!moe_project_grouped(MoeExpertFormat::Nvfp4, nullptr, 1, 1, nullptr, nullptr, 1, 4.0F, 25.0F,
                                 {}, nullptr, error));
    REQUIRE(!error.empty());
    for (const auto format : {MoeExpertFormat::Nvfp4, MoeExpertFormat::Q5K_Q8_0}) {
        for (bool mapped : {false, true}) {
            std::mt19937 rng(13987183);
            const ExpertBank bank(format, 48, mapped, true, rng);
            for (int tokens : {1, 7, 32, 256, 1024}) {
                verify(format, mapped, bank, tokens, false, rng);
                verify(format, mapped, bank, tokens, true, rng);
                // The tensor-core variant is taken for prefill-shaped chunks;
                // same routes and combine order, FP16 operands. Both schedules
                // are gates: the skewed one (a null expert down matrix,
                // negative ids and an empty group) is what the earlier
                // non-finite defect hid in.
                if (tokens > 32) {
                    verify(format, mapped, bank, tokens, false, rng, true);
                    verify(format, mapped, bank, tokens, true, rng, true);
                }
            }
        }
    }
#else
    SKIP("Inkling 2 CUDA kernels were not built");
#endif
}
