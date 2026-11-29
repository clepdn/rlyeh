#pragma once

// CPU expert workers for hybrid decode: a fixed pool that serves the GPU's
// CpuMailbox requests with the bit-exact CPU projections, so a route computed
// here produces the same bits as on the GPU.

#include "inkling2_runtime_device.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace strata::inkling2 {

struct CpuWorkerStats {
    std::uint64_t requests{};
    std::uint64_t routes{};
    double busy_ms{};   // leader's request-to-reply time
};

class CpuExpertWorkers {
public:
    CpuExpertWorkers() = default;
    ~CpuExpertWorkers();
    CpuExpertWorkers(const CpuExpertWorkers&) = delete;
    CpuExpertWorkers& operator=(const CpuExpertWorkers&) = delete;

    // `experts[layer * 128 + e]` holds host-visible record addresses (mapped
    // pinned memory is host addressable under UVA) and per-expert scales.
    [[nodiscard]] bool start(int threads, CpuMailbox* mailbox, std::span<const MoeExpert> experts,
                             std::span<const MoeExpertFormat> layer_formats, float beta, float linear_beta,
                             std::string& error);
    // Spin on the mailbox between resume() and pause(); sleep otherwise.
    void resume();
    void pause();
    [[nodiscard]] bool running() const noexcept { return !threads_.empty(); }
    [[nodiscard]] CpuWorkerStats stats() const noexcept;
    void clear_stats() noexcept;

private:
    void loop(int index);
    void serve(int index, std::uint32_t request);
    void barrier();

    CpuMailbox* box_{};
    std::vector<MoeExpert> experts_;
    std::vector<MoeExpertFormat> formats_;
    float beta_{};
    float linear_beta_{};
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::atomic<bool> active_{false};
    std::atomic<bool> stop_{false};
    alignas(64) std::atomic<std::uint32_t> done_{0};
    alignas(64) std::atomic<int> arrived_{0};
    alignas(64) std::atomic<std::uint32_t> generation_{0};
    // One SiTU staging row per route: a batched decode step hands the workers
    // rows * kMoeTop routes in one request.
    alignas(64) float situ_[kMoeMaxRoutes][kMoeIntermediate]{};
    std::atomic<std::uint64_t> requests_{0};
    std::atomic<std::uint64_t> routes_{0};
    std::atomic<std::uint64_t> busy_ns_{0};
};

}  // namespace strata::inkling2
