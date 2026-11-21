#include "test.hpp"

#include "../src/models/inkling2/inkling2_cpu_experts.hpp"
#include "strata/kernels/ggml_q5_k.hpp"
#include "strata/kernels/ggml_q8_0.hpp"
#include "strata/models/inkling2/inkling2_moe.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if STRATA_HAS_INKLING2_CUDA
#include <cuda_runtime_api.h>
#endif

namespace {
using namespace strata;
using namespace strata::inkling2;

constexpr MoeExpertFormat kFormats[] = {MoeExpertFormat::Nvfp4, MoeExpertFormat::Q5K_Q8_0};
constexpr int kTokens = 16;
constexpr float kBeta = 1.7F;
constexpr float kLinearBeta = 2.3F;
constexpr int kNvBlockBytes = 36;
constexpr float kSentinel = 714.0F;

struct Fixture {
    explicit Fixture(MoeExpertFormat format) {
        std::mt19937 rng(81927);
        const bool nv = format == MoeExpertFormat::Nvfp4;
        const int gate_stride = nv ? kMoeHidden / 64 * kNvBlockBytes
                                   : static_cast<int>(ggml_q5_k_row_bytes(kMoeHidden));
        const int down_stride = nv ? kMoeIntermediate / 64 * kNvBlockBytes
                                   : static_cast<int>(ggml_q8_0_row_bytes(kMoeIntermediate));
        gate_up.resize(2 * kMoeIntermediate * gate_stride);
        down.resize(kMoeHidden * down_stride);
        auto fill = [&](std::vector<std::uint8_t>& weights, int block_bytes, int scales) {
            for (std::size_t b = 0; b < weights.size(); b += block_bytes) {
                for (int i = 0; i < block_bytes; ++i) weights[b + i] = static_cast<std::uint8_t>(rng());
                for (int i = 0; i < scales; ++i) {
                    const auto r = rng();
                    if (nv) {
                        // Mostly normal, moderate UE4M3 scales, also exercise zero,
                        // subnormal, and the 0x7F sentinel (decoded as zero).
                        weights[b + i] = static_cast<std::uint8_t>(r % 8 ? 16 + r % 53 :
                                                                  (r & 8) ? 0x7F : (r >> 4) & 7);
                    } else {
                        const auto d = static_cast<std::uint16_t>(r % 8 ? 0x1400 + r % 0x0C00 : r % 1024);
                        weights[b + i * 2] = static_cast<std::uint8_t>(d);
                        weights[b + i * 2 + 1] = static_cast<std::uint8_t>(d >> 8);
                    }
                }
            }
        };
        fill(gate_up, nv ? kNvBlockBytes : kGgmlQ5_KBlockBytes, nv ? 4 : 2);
        fill(down, nv ? kNvBlockBytes : kGgmlQ8_0BlockBytes, nv ? 4 : 1);
        if (nv) {
            // E2M1 nibble 8 is +0 in the table: make every 5th sub-block all
            // nibble 8 (and gate row 5 / down row 7 entirely) so zero partials
            // of either sign reach the accumulators.
            auto zero_codes = [](std::vector<std::uint8_t>& w, std::size_t begin, std::size_t end, int every) {
                for (std::size_t b = begin; b < end; b += kNvBlockBytes) {
                    for (int s = 0; s < 4; ++s) {
                        if (((b / kNvBlockBytes) * 4 + s) % every == 0) std::memset(&w[b + 4 + s * 8], 0x88, 8);
                    }
                }
            };
            zero_codes(gate_up, 0, gate_up.size(), 5);
            zero_codes(down, 0, down.size(), 5);
            const std::size_t gs = kMoeHidden / 64 * kNvBlockBytes, ds = kMoeIntermediate / 64 * kNvBlockBytes;
            zero_codes(gate_up, 5 * gs, 6 * gs, 1);
            zero_codes(down, 7 * ds, 8 * ds, 1);
        }
        x.resize(kTokens * kMoeHidden);
        for (auto& a : x) a = static_cast<float>(static_cast<int>(rng() % 400001) - 200000) / 131072.0F;
        for (std::size_t i = 13; i < x.size(); i += 211) x[i] = -0.0F;
        // Nontrivial scales in both formats: the GGML pair must ignore them.
        expert = {format, gate_up.data(), down.data(), 0.07913F, 0.01731F};
    }

    std::vector<std::uint8_t> gate_up, down;
    std::vector<float> x;
    CpuExpertRecord expert;
};

void check_bits(const float* cpu, const float* expected, int n, std::string_view label) {
    if (std::memcmp(cpu, expected, n * sizeof(float)) == 0) return;
    for (int i = 0; i < n; ++i) {
        auto got = std::bit_cast<std::uint32_t>(cpu[i]);
        auto want = std::bit_cast<std::uint32_t>(expected[i]);
        if (got == want) continue;
        std::ostringstream msg;
        msg << label << " row " << i << ": got " << cpu[i] << " (0x" << std::hex << got
            << "), expected " << expected[i] << " (0x" << want << ')';
        throw std::runtime_error(msg.str());
    }
}

#if STRATA_HAS_INKLING2_CUDA
void cuda_ok(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t n) {
        void* address = nullptr;
        cuda_ok(cudaMalloc(&address, n * sizeof(T)));
        ptr_ = static_cast<T*>(address);
    }
    ~DeviceBuffer() { (void) cudaFree(ptr_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() const { return ptr_; }
    void upload(const std::vector<T>& source) {
        cuda_ok(cudaMemcpy(ptr_, source.data(), source.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download(std::size_t n) const {
        std::vector<T> host(n);
        cuda_ok(cudaMemcpy(host.data(), ptr_, n * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
private:
    T* ptr_{};
};
#endif

}  // namespace

TEST_CASE("Inkling2 CPU expert row ranges and token batching preserve scalar bits") {
    for (const auto format : kFormats) {
        const Fixture f(format);
        std::vector<float> ref_situ(kTokens * kMoeIntermediate), ref_down(kTokens * kMoeHidden, kSentinel);
        for (int t = 0; t < kTokens; ++t) {
            auto* situ = ref_situ.data() + t * kMoeIntermediate;
            auto* down = ref_down.data() + t * kMoeHidden;
            cpu_expert_gate_up(f.expert, f.x.data() + t * kMoeHidden, 1, kBeta, kLinearBeta,
                               situ, 0, kMoeIntermediate, CpuExpertBackend::Scalar);
            cpu_expert_down(f.expert, situ, 1, down, 147, 191, CpuExpertBackend::Scalar);
        }
        for (const auto backend : {CpuExpertBackend::Scalar, CpuExpertBackend::Avx512}) {
            if (backend == CpuExpertBackend::Avx512 && !cpu_expert_avx512_available()) continue;
            auto situ = ref_situ;
            std::vector<float> down(kTokens * kMoeHidden, kSentinel);
            for (int t = 0; t < kTokens; ++t) {
                for (int row = 109; row < 143; ++row) situ[t * kMoeIntermediate + row] = kSentinel;
            }
            for (int begin : {109, 126}) {
                cpu_expert_gate_up(f.expert, f.x.data(), kTokens, kBeta, kLinearBeta, situ.data(),
                                   begin, begin + 17, backend);
            }
            check_bits(situ.data(), ref_situ.data(), kTokens * kMoeIntermediate, "CPU SiTU row range");
            cpu_expert_down(f.expert, situ.data(), kTokens, down.data(), 147, 168, backend);
            cpu_expert_down(f.expert, situ.data(), kTokens, down.data(), 168, 191, backend);
            check_bits(down.data(), ref_down.data(), kTokens * kMoeHidden, "CPU down row range");
        }
    }
}

TEST_CASE("Inkling2 CPU experts match CUDA projections bit for bit") {
#if STRATA_HAS_INKLING2_CUDA
    if (!moe_cuda_available()) SKIP("no CUDA device at SM75 or newer");
    for (const auto format : kFormats) {
        const Fixture f(format);
        // Aligned device records take the vector staging paths; offsets of 4
        // (NVFP4 and Q5_K) and 2 bytes (Q8_0, which needs only 2) take the
        // word and halfword fallbacks.
        for (const bool misaligned : {false, true}) {
            const bool nv = format == MoeExpertFormat::Nvfp4;
            const std::size_t gate_off = misaligned ? 4 : 0;
            const std::size_t down_off = misaligned ? (nv ? 4 : 2) : 0;
            DeviceBuffer<std::uint8_t> gate_up(f.gate_up.size() + 16), down(f.down.size() + 16);
            cuda_ok(cudaMemcpy(gate_up.get() + gate_off, f.gate_up.data(), f.gate_up.size(), cudaMemcpyHostToDevice));
            cuda_ok(cudaMemcpy(down.get() + down_off, f.down.data(), f.down.size(), cudaMemcpyHostToDevice));
            DeviceBuffer<float> x(f.x.size()), situ_gpu(kTokens * kMoeTop * kMoeIntermediate),
                down_gpu(kTokens * kMoeTop * kMoeHidden);
            x.upload(f.x);
            DeviceBuffer<MoeExpert> selected(kTokens * kMoeTop);
            const MoeWorkspace w{nullptr, nullptr, nullptr, situ_gpu.get(), down_gpu.get()};
            MoeExpertAccess access;
            access.format = format;
            access.selected = selected.get();
            // One active route per token, varying its rank so comparisons also
            // verify the strided [token, route, row] workspace indexing.
            std::vector<MoeExpert> routes(kTokens * kMoeTop);
            for (int t = 0; t < kTokens; ++t) {
                routes[t * kMoeTop + (3 * t + 1) % kMoeTop] =
                    {gate_up.get() + gate_off, down.get() + down_off, f.expert.gate_up_scale, f.expert.down_scale};
            }
            selected.upload(routes);
            for (int m : {1, 3, 8, 16}) {
                std::string error;
                if (!moe_project(access, x.get(), m, kBeta, kLinearBeta, w, {}, nullptr, error)) {
                    throw std::runtime_error(error);
                }
                const auto expected_situ = situ_gpu.download(m * kMoeTop * kMoeIntermediate);
                const auto expected_down = down_gpu.download(m * kMoeTop * kMoeHidden);
                for (const auto backend : {CpuExpertBackend::Scalar, CpuExpertBackend::Avx512}) {
                    if (backend == CpuExpertBackend::Avx512 && !cpu_expert_avx512_available()) continue;
                    std::vector<float> situ(m * kMoeIntermediate), out(m * kMoeHidden);
                    cpu_expert_gate_up(f.expert, f.x.data(), m, kBeta, kLinearBeta, situ.data(),
                                       0, kMoeIntermediate, backend);
                    cpu_expert_down(f.expert, situ.data(), m, out.data(), 0, kMoeHidden, backend);
                    for (int t = 0; t < m; ++t) {
                        const int route = t * kMoeTop + (3 * t + 1) % kMoeTop;
                        const auto label = std::string(format == MoeExpertFormat::Nvfp4 ? "NVFP4" : "Q5_K/Q8_0") +
                            (backend == CpuExpertBackend::Scalar ? " scalar" : " AVX-512") +
                            (misaligned ? " misaligned" : "") +
                            " m=" + std::to_string(m) + " token " + std::to_string(t);
                        check_bits(situ.data() + t * kMoeIntermediate, expected_situ.data() + route * kMoeIntermediate,
                                   kMoeIntermediate, label + " SiTU");
                        check_bits(out.data() + t * kMoeHidden, expected_down.data() + route * kMoeHidden,
                                   kMoeHidden, label + " down");
                    }
                }
            }
        }
    }
#else
    SKIP("Inkling 2 CUDA kernels were not built");
#endif
}
