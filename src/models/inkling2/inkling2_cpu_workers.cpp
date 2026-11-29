#include "inkling2_cpu_workers.hpp"

#include "inkling2_cpu_experts.hpp"

#include <algorithm>
#include <chrono>
#include <pthread.h>
#include <sched.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define INKLING2_PAUSE() _mm_pause()
#else
#define INKLING2_PAUSE() ((void)0)
#endif

namespace strata::inkling2 {
namespace {

std::uint32_t load_acquire(const std::uint32_t& value) {
    return std::atomic_ref<const std::uint32_t>(value).load(std::memory_order_acquire);
}

// Contiguous share of `total` items for worker `index` of `count`.
void share(int total, int index, int count, int& begin, int& end) {
    begin = static_cast<int>(static_cast<long long>(total) * index / count);
    end = static_cast<int>(static_cast<long long>(total) * (index + 1) / count);
}

}  // namespace

CpuExpertWorkers::~CpuExpertWorkers() {
    {
        std::lock_guard lock(mutex_);
        stop_ = true;
        active_ = false;
    }
    wake_.notify_all();
    for (auto& t : threads_) t.join();
}

bool CpuExpertWorkers::start(int threads, CpuMailbox* mailbox, std::span<const MoeExpert> experts,
                             std::span<const MoeExpertFormat> layer_formats, float beta, float linear_beta,
                             std::string& error) {
    if (!threads_.empty() || threads < 1 || threads > 64 || !mailbox) {
        error = "Inkling 2: invalid CPU expert worker configuration";
        return false;
    }
    box_ = mailbox;
    experts_.assign(experts.begin(), experts.end());
    formats_.assign(layer_formats.begin(), layer_formats.end());
    beta_ = beta;
    linear_beta_ = linear_beta;
    done_ = load_acquire(box_->request);
    try {
        for (int i = 0; i < threads; ++i) threads_.emplace_back([this, i] { loop(i); });
    } catch (...) {
        error = "Inkling 2: could not start CPU expert workers";
        return false;
    }
    // One worker per physical core when the topology allows (Linux lists
    // SMT siblings after the cores on common x86 parts). Best effort.
    const unsigned hw = std::thread::hardware_concurrency();
    if (hw >= 2U * static_cast<unsigned>(threads)) {
        for (int i = 0; i < threads; ++i) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(static_cast<unsigned>(i), &set);
            (void)pthread_setaffinity_np(threads_[static_cast<std::size_t>(i)].native_handle(), sizeof set, &set);
        }
    }
    return true;
}

void CpuExpertWorkers::resume() {
    {
        std::lock_guard lock(mutex_);
        active_ = true;
    }
    wake_.notify_all();
}

void CpuExpertWorkers::pause() { active_.store(false, std::memory_order_relaxed); }

CpuWorkerStats CpuExpertWorkers::stats() const noexcept {
    return {requests_.load(), routes_.load(), static_cast<double>(busy_ns_.load()) * 1e-6};
}

void CpuExpertWorkers::clear_stats() noexcept {
    requests_ = 0;
    routes_ = 0;
    busy_ns_ = 0;
}

void CpuExpertWorkers::barrier() {
    const int count = static_cast<int>(threads_.size());
    const auto generation = generation_.load(std::memory_order_acquire);
    if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == count) {
        arrived_.store(0, std::memory_order_relaxed);
        generation_.store(generation + 1, std::memory_order_release);
        return;
    }
    while (generation_.load(std::memory_order_acquire) == generation) INKLING2_PAUSE();
}

void CpuExpertWorkers::loop(int index) {
    std::uint32_t mine = done_.load();
    while (true) {
        const auto request = load_acquire(box_->request);
        if (request != mine && request != done_.load(std::memory_order_acquire)) {
            // Finish a published request even if pause/stop was called after
            // a GPU timeout. Otherwise other workers could stick at a barrier.
            mine = request;
            serve(index, request);
        } else if (active_.load(std::memory_order_relaxed)) {
            INKLING2_PAUSE();
        } else {
            std::unique_lock lock(mutex_);
            wake_.wait(lock, [&] {
                const auto next = load_acquire(box_->request);
                return active_.load() || stop_.load() || (next != mine && next != done_.load());
            });
            if (stop_) {
                const auto next = load_acquire(box_->request);
                if (next == mine || next == done_.load()) return;
            }
        }
    }
}

void CpuExpertWorkers::serve(int index, std::uint32_t request) {
    const auto start = std::chrono::steady_clock::now();
    const int workers = static_cast<int>(threads_.size());
    const int count = static_cast<int>(box_->count);
    const int layer = static_cast<int>(box_->layer);
    CpuExpertRecord records[kMoeMaxRoutes];
    for (int i = 0; i < count; ++i) {
        const auto& e = experts_[static_cast<std::size_t>(layer * kMoeExperts + box_->expert[i])];
        records[i] = {formats_[static_cast<std::size_t>(layer)], e.gate_up, e.down, e.gate_up_scale, e.down_scale};
    }
    int begin{}, end{};
    share(count * kMoeIntermediate, index, workers, begin, end);
    for (int i = begin / kMoeIntermediate; i < count && i * kMoeIntermediate < end; ++i) {
        const int rb = std::max(begin - i * kMoeIntermediate, 0);
        const int re = std::min(end - i * kMoeIntermediate, kMoeIntermediate);
        // The route's input row: routes of one request can belong to different
        // sequences (a batched decode step).
        if (rb < re) {
            cpu_expert_gate_up(records[i], box_->x[box_->token[i]], 1, beta_, linear_beta_, situ_[i], rb, re);
        }
    }
    barrier();
    share(count * kMoeHidden, index, workers, begin, end);
    for (int i = begin / kMoeHidden; i < count && i * kMoeHidden < end; ++i) {
        const int rb = std::max(begin - i * kMoeHidden, 0);
        const int re = std::min(end - i * kMoeHidden, kMoeHidden);
        if (rb < re) cpu_expert_down(records[i], situ_[i], 1, box_->out[i], rb, re);
    }
    barrier();
    if (index == 0) {
        done_.store(request, std::memory_order_release);
        requests_.fetch_add(1, std::memory_order_relaxed);
        routes_.fetch_add(static_cast<std::uint64_t>(count), std::memory_order_relaxed);
        busy_ns_.fetch_add(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - start).count()), std::memory_order_relaxed);
        std::atomic_ref<std::uint32_t>(box_->reply).store(request, std::memory_order_release);
    }
}

}  // namespace strata::inkling2
