#include "strata/models/flint/flint_runtime.hpp"

#include "strata/models/common/tokenizer.hpp"
#include "strata/models/flint/flint_cache.hpp"
#include "strata/models/flint/flint_checkpoint.hpp"
#include "strata/models/flint/flint_cpu_experts.hpp"
#include "strata/models/flint/flint_device.hpp"
#include "strata/models/flint/flint_routing.hpp"
#include "strata/models/flint/flint_speculation.hpp"
#include "strata/platform/json_value.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysinfo.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define STRATA_FLINT_HOST_X86 1
#else
#define STRATA_FLINT_HOST_X86 0
#endif

namespace strata {
namespace dev = flint::dev;

namespace {

using Clock = std::chrono::steady_clock;

// Flint's reasoning markers, spelled with escapes so they cannot be confused
// with the English word "thinking".
constexpr std::string_view kThinkOpen = "\x3cthink\x3e";
constexpr std::string_view kThinkClose = "\x3c/think\x3e";

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }

// ------------------------------------------------------- decode profiler --
// STRATA_FLINT_PROFILE=1 attributes device time per token to the class of work
// that produced it, with CUDA events recorded on the compute stream. The
// profiler never changes what the runtime executes: it only brackets blocks of
// already-enqueued work, so the measured path is the real one (plus event
// overhead, which is reported next to the numbers).
//
// One token is at most a few hundred blocks (one per category per layer), and
// the event pool is sized for that, so profiling allocates nothing in the
// decode loop.
enum class ProfileSlot : std::uint8_t {
    Norms,      // embeddings, RMS norms, residual adds
    Attention,  // q/k/v/o projections, RoPE, the attention kernel
    Dense,      // dense MLP, shared expert
    Router,     // router projection, top-k, host readback
    Routed,     // routed-expert FFN kernels
    LmHead,     // final norm + vocabulary projection
    Copy,       // H2D/D2H expert traffic
    Graph,      // a whole captured decode token (categories unavailable)
    // Prefill-only categories. They never appear in the decode report, which
    // stops at kDecodeProfileSlots, and the decode path never marks them.
    PrefillOther,      // embeddings, RMS norms, residual adds
    PrefillAttention,  // q/k/v/o projections, RoPE, the attention kernel
    PrefillDense,      // dense MLP, shared expert
    PrefillRouter,     // router projection + top-k (device)
    PrefillResident,   // routed experts already in a VRAM slot
    PrefillUpload,     // wave staging: demotion, NVMe/RAM reads, H2D uploads
    PrefillStreamed,   // routed experts computed from a wave's slots
    PrefillLmHead,     // final norm + vocabulary projection
    PrefillRoutingHost,  // host-only: D2H readback, route select/sort, H2D schedule
    Count,
};

inline constexpr std::size_t kDecodeProfileSlots =
    static_cast<std::size_t>(ProfileSlot::Graph) + 1U;

inline const char* profile_slot_name(ProfileSlot slot) {
    switch (slot) {
        case ProfileSlot::Norms: return "norms/misc";
        case ProfileSlot::Attention: return "attention";
        case ProfileSlot::Dense: return "dense/shared";
        case ProfileSlot::Router: return "router";
        case ProfileSlot::Routed: return "routed experts";
        case ProfileSlot::LmHead: return "lm_head";
        case ProfileSlot::Copy: return "h2d/d2h copies";
        case ProfileSlot::Graph: return "captured token";
        case ProfileSlot::PrefillOther: return "norms/misc";
        case ProfileSlot::PrefillAttention: return "attention";
        case ProfileSlot::PrefillDense: return "dense/shared";
        case ProfileSlot::PrefillRouter: return "router";
        case ProfileSlot::PrefillResident: return "resident experts";
        case ProfileSlot::PrefillUpload: return "wave uploads";
        case ProfileSlot::PrefillStreamed: return "streamed experts";
        case ProfileSlot::PrefillLmHead: return "lm_head";
        case ProfileSlot::PrefillRoutingHost: return "host routing";
        case ProfileSlot::Count: break;
    }
    return "?";
}

class DecodeProfiler {
public:
    static constexpr std::size_t kBlockCapacity = 2048;

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }

    // `on` comes from the environment; a failed event allocation disables the
    // profiler rather than failing the run. `block_capacity` sizes the pool per
    // reset window (one decode token, or one prefill chunk).
    void configure(bool on, dev::Stream stream, std::size_t block_capacity = kBlockCapacity) {
        stream_ = stream;
        enabled_ = on;
        if (!on) return;
        blocks_.resize(block_capacity);
        events_.reserve(block_capacity * 2U);
        for (std::size_t index = 0; index < block_capacity * 2U; ++index) {
            dev::Event event = dev::event_create(true);
            if (event == nullptr) {
                enabled_ = false;
                free_events();
                std::fprintf(stderr, "[flint profile] event allocation failed; profiler off\n");
                return;
            }
            events_.push_back(event);
        }
        copy_begin_ = dev::event_create(true);
        copy_end_ = dev::event_create(true);
        if (copy_begin_ == nullptr || copy_end_ == nullptr) {
            enabled_ = false;
            free_events();
            std::fprintf(stderr, "[flint profile] event allocation failed; profiler off\n");
            return;
        }
        reset_counters();
    }

    void shutdown() noexcept {
        enabled_ = false;
        free_events();
    }

    // Starts a new block of `slot` on the compute stream, closing the previous
    // one. Consecutive work of the same slot needs only one call.
    void mark(ProfileSlot slot) {
        if (!enabled_) return;
        if (current_ >= 0) dev::event_record(blocks_[current_].end, stream_);
        if (used_ >= blocks_.size()) {
            dropped_ = true;
            current_ = -1;
            return;
        }
        Block& block = blocks_[used_];
        block.slot = slot;
        block.begin = events_[used_ * 2U];
        block.end = events_[used_ * 2U + 1U];
        dev::event_record(block.begin, stream_);
        current_ = static_cast<int>(used_);
        ++used_;
    }

    void count_launch(ProfileSlot slot, std::uint64_t count = 1) {
        if (enabled_) launches_[static_cast<std::size_t>(slot)] += count;
    }

    // A captured token already contains its blocks; every replay re-records
    // them, so the launch counts are known from capture time and added once
    // per token.
    void add_launches(const std::array<std::uint64_t, static_cast<std::size_t>(ProfileSlot::Count)>& counts) {
        if (!enabled_) return;
        for (std::size_t slot = 0; slot < counts.size(); ++slot) launches_[slot] += counts[slot];
    }

    // Copy-stream timing for the fast path's prefetch batch: the copies are
    // enqueued on the copy stream while a token runs, so their cost is measured
    // there and folded in when the batch is known complete.
    void begin_copy_batch(dev::Stream stream) {
        if (!enabled_ || copy_begin_ == nullptr) return;
        copy_stream_ = stream;
        dev::event_record(copy_begin_, stream);
        copy_pending_ = true;
        copy_pending_bytes_ = 0U;
    }

    void end_copy_batch(std::uint64_t bytes) {
        if (!enabled_ || copy_begin_ == nullptr) return;
        dev::event_record(copy_end_, copy_stream_);
        copy_pending_bytes_ = bytes;
    }

    void complete_copy_batch() {
        if (!enabled_ || !copy_pending_) return;
        const double ms = dev::event_elapsed_ms(copy_begin_, copy_end_);
        if (ms > 0.0F) seconds_[static_cast<std::size_t>(ProfileSlot::Copy)] += ms * 0.001;
        copy_bytes_ += copy_pending_bytes_;
        copy_pending_ = false;
        copy_pending_bytes_ = 0U;
    }

    void add_copy(std::uint64_t bytes) {
        if (enabled_) copy_bytes_ += bytes;
    }

    void add_sync(double seconds) {
        if (!enabled_) return;
        ++syncs_;
        sync_seconds_ += seconds;
    }

    // Host-side time that the stream spends idle (prefill routing, schedule
    // building). Counted separately from the event blocks, which only cover
    // enqueued device work.
    void add_host_time(ProfileSlot slot, double seconds) {
        if (!enabled_) return;
        host_seconds_[static_cast<std::size_t>(slot)] += seconds;
    }

    void begin_token() noexcept {
        if (!enabled_) return;
        used_ = 0;
        current_ = -1;
        dropped_ = false;
    }

    // Closes the token's last block and folds every block's device time into
    // the per-slot totals. The caller must have synchronized the stream since
    // the last event was recorded (the decode loop reads logits back).
    void finish_token() {
        if (!enabled_) return;
        if (current_ >= 0) {
            dev::event_record(blocks_[current_].end, stream_);
            current_ = -1;
        }
        for (std::size_t index = 0; index < used_; ++index) {
            const Block& block = blocks_[index];
            const double ms = dev::event_elapsed_ms(block.begin, block.end);
            if (ms > 0.0F) seconds_[static_cast<std::size_t>(block.slot)] += ms * 0.001;
        }
        ++tokens_;
    }

    // Per-turn breakdown. Values are averages over the profiled decode steps.
    void report(std::uint64_t decode_tokens, double decode_seconds) const {
        if (!enabled_ || tokens_ == 0U) return;
        // The profiled steps are the forward passes; the sampling step that
        // ends the turn is not one of them, so normalize by tokens_.
        const auto per_token = 1.0 / static_cast<double>(tokens_);
        const double wall_ms = decode_seconds * 1000.0 * per_token;
        double accounted = 0.0;
        std::fprintf(stderr, "[flint profile] decode: %llu tokens (%llu profiled), "
                             "%.2f ms/token wall\n",
                     static_cast<unsigned long long>(decode_tokens),
                     static_cast<unsigned long long>(tokens_), wall_ms);
        for (std::size_t slot = 0; slot < kDecodeProfileSlots; ++slot) {
            const auto name = profile_slot_name(static_cast<ProfileSlot>(slot));
            const double ms = seconds_[slot] * 1000.0 * per_token;
            if (slot == static_cast<std::size_t>(ProfileSlot::Copy)) continue;
            accounted += ms;
            std::fprintf(stderr,
                         "[flint profile]   %-14s %7.2f ms/token  %6.1f %%  %8.1f launches/token\n",
                         name, ms, wall_ms > 0.0 ? ms / wall_ms * 100.0 : 0.0,
                         static_cast<double>(launches_[slot]) * per_token);
        }
        const auto copy_slot = static_cast<std::size_t>(ProfileSlot::Copy);
        std::fprintf(stderr,
                     "[flint profile]   %-14s %7.2f ms/token  %6.1f MiB/token  %.1f launches/token\n",
                     "h2d/d2h copies", seconds_[copy_slot] * 1000.0 * per_token,
                     static_cast<double>(copy_bytes_) * per_token / (1024.0 * 1024.0),
                     static_cast<double>(launches_[copy_slot]) * per_token);
        double launches = 0.0;
        for (const auto count : launches_) launches += static_cast<double>(count);
        std::fprintf(stderr,
                     "[flint profile]   %-14s %7.2f ms/token  %8.1f launches/token\n",
                     "host wait", sync_seconds_ * 1000.0 * per_token,
                     static_cast<double>(syncs_) * per_token);
        const double attributed = accounted + seconds_[copy_slot] * 1000.0 * per_token;
        std::fprintf(stderr,
                     "[flint profile]   %-14s %7.2f launches/token\n", "total launches",
                     static_cast<double>(launches) * per_token);
        std::fprintf(stderr, "[flint profile]   %-14s %7.2f ms/token\n", "wall", wall_ms);
        std::fprintf(stderr, "[flint profile]   %-14s %7.2f ms/token\n", "gpu blocks", attributed);
        std::fprintf(stderr, "[flint profile]   %-14s %7.2f ms/token\n", "host/nvme/gaps",
                     wall_ms - attributed);
        if (dropped_)
            std::fprintf(stderr, "[flint profile]   (event pool overflowed; some blocks dropped)\n");
    }

    // Per-request prefill breakdown. The caller must have synchronized the
    // stream after the last mark. Device blocks are event time; host routing is
    // the wall time the stream sat idle while the host built the schedule, and
    // "host/gaps" is whatever the blocks and host routing do not cover
    // (NVMe reads of a wave, launch overhead, logits wait).
    void report_prefill(std::uint64_t prefill_tokens, double prefill_seconds) const {
        if (!enabled_ || tokens_ == 0U || prefill_seconds <= 0.0) return;
        std::fprintf(stderr,
                     "[flint profile] prefill: %llu tokens in %.2f s (%.1f tok/s), "
                     "%llu chunk(s)\n",
                     static_cast<unsigned long long>(prefill_tokens), prefill_seconds,
                     prefill_tokens > 0U ? static_cast<double>(prefill_tokens) / prefill_seconds
                                         : 0.0,
                     static_cast<unsigned long long>(tokens_));
        double device = 0.0;
        for (std::size_t slot = static_cast<std::size_t>(ProfileSlot::PrefillOther);
             slot < static_cast<std::size_t>(ProfileSlot::Count); ++slot) {
            const auto name = profile_slot_name(static_cast<ProfileSlot>(slot));
            const double value = seconds_[slot];
            device += value;
            if (slot == static_cast<std::size_t>(ProfileSlot::PrefillUpload) ||
                slot == static_cast<std::size_t>(ProfileSlot::PrefillRoutingHost))
                continue;
            std::fprintf(stderr,
                         "[flint profile]   %-17s %7.2f s  %5.1f %%  %8.1f launches\n", name,
                         value,
                         value / prefill_seconds * 100.0,
                         static_cast<double>(launches_[slot]) / static_cast<double>(tokens_));
        }
        const auto upload_slot = static_cast<std::size_t>(ProfileSlot::PrefillUpload);
        std::fprintf(stderr,
                     "[flint profile]   %-17s %7.2f s  %5.1f %%  %8.1f launches  %7.2f GiB\n",
                     "wave uploads", seconds_[upload_slot],
                     seconds_[upload_slot] / prefill_seconds * 100.0,
                     static_cast<double>(launches_[upload_slot]) /
                         static_cast<double>(tokens_),
                     static_cast<double>(copy_bytes_) / static_cast<double>(1ULL << 30U));
        // Router readback waits for the previous layer's enqueued work, so it
        // overlaps the blocks above; report it as a serialization indicator,
        // not as additional time.
        const double host_routing =
            host_seconds_[static_cast<std::size_t>(ProfileSlot::PrefillRoutingHost)];
        std::fprintf(stderr,
                     "[flint profile]   %-17s %7.2f s  %5.1f %%  (waits for prior layer)\n",
                     "router readback + schedule", host_routing,
                     host_routing / prefill_seconds * 100.0);
        std::fprintf(stderr, "[flint profile]   %-17s %7.2f s  %5.1f %%\n", "gpu blocks", device,
                     device / prefill_seconds * 100.0);
        std::fprintf(stderr, "[flint profile]   %-17s %7.2f s  %5.1f %%\n", "host/gaps",
                     prefill_seconds - device,
                     (prefill_seconds - device) / prefill_seconds * 100.0);
        if (dropped_)
            std::fprintf(stderr, "[flint profile]   (event pool overflowed; some blocks dropped)\n");
    }

private:
    struct Block {
        ProfileSlot slot{};
        dev::Event begin{};
        dev::Event end{};
    };

    void reset_counters() {
        seconds_.fill(0.0);
        host_seconds_.fill(0.0);
        launches_.fill(0U);
        copy_bytes_ = 0U;
        syncs_ = 0U;
        sync_seconds_ = 0.0;
        tokens_ = 0U;
        used_ = 0;
        current_ = -1;
        dropped_ = false;
    }

    void free_events() noexcept {
        for (dev::Event event : events_) dev::event_destroy(event);
        events_.clear();
        blocks_.clear();
        if (copy_begin_ != nullptr) dev::event_destroy(copy_begin_);
        if (copy_end_ != nullptr) dev::event_destroy(copy_end_);
        copy_begin_ = copy_end_ = nullptr;
    }

    dev::Stream stream_{};
    bool enabled_{};
    bool dropped_{};
    dev::Stream copy_stream_{};
    dev::Event copy_begin_{};
    dev::Event copy_end_{};
    bool copy_pending_{};
    std::uint64_t copy_pending_bytes_{};
    std::vector<Block> blocks_;
    std::vector<dev::Event> events_;
    std::size_t used_{};
    int current_{-1};
    std::array<double, static_cast<std::size_t>(ProfileSlot::Count)> seconds_{};
    std::array<double, static_cast<std::size_t>(ProfileSlot::Count)> host_seconds_{};
    std::array<std::uint64_t, static_cast<std::size_t>(ProfileSlot::Count)> launches_{};
    std::uint64_t copy_bytes_{};
    std::uint64_t syncs_{};
    double sync_seconds_{};
    std::uint64_t tokens_{};
};

// VRAM slots the fast-path prefetch pool keeps out of the tier LRU.
inline constexpr std::size_t kFastPoolSlots = 256;
// Hybrid prefill: the largest number of route rows one expert may have and
// still be computed on the CPU (the batch kernel is specialized up to
// flint::cpu::kBatchRows). Chunks at or below kPrefillCpuSmallChunk rows are
// small enough that the CPU batch itself becomes the critical path, so they
// keep the smaller cap; measured on the RTX 2080 SUPER / 7800X3D box, 42 rows
// prefer 4 and 134 rows or more prefer 8.
inline constexpr int kPrefillCpuSmallChunk = 64;
inline constexpr unsigned kPrefillCpuSmallRows = 4;
inline constexpr unsigned kPrefillCpuLargeRows = flint::cpu::kBatchRows;
inline constexpr unsigned kPrefillCpuMaxRows = kPrefillCpuLargeRows;
// Extra pinned-RAM slots above the resident set, so a demotion finds a free
// slot instead of evicting another resident.
inline constexpr std::uint64_t kRamSlackSlots = 256;

// --------------------------------------------------------------- IO pool --
// A fixed pool for the parallel NVMe reads of one layer's missing experts.
// Created once; the hot path only posts work.
class IoPool {
public:
    explicit IoPool(unsigned threads) {
        try {
            threads_.reserve(threads);
            tasks_.reserve(threads);
            for (unsigned i = 0; i < threads; ++i) threads_.emplace_back([this] { loop(); });
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                stop_ = true;
            }
            wake_.notify_all();
            for (auto& thread : threads_)
                if (thread.joinable()) thread.join();
            throw;
        }
    }
    ~IoPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        for (auto& thread : threads_) thread.join();
    }
    IoPool(const IoPool&) = delete;
    IoPool& operator=(const IoPool&) = delete;

    void parallel_for(std::size_t count, const std::function<void(std::size_t)>& body) {
        if (count == 0U) return;
        // One shared job object: the posted tasks capture only its address,
        // so std::function's small-object buffer is enough and the hot path
        // does not allocate per layer.
        struct Job {
            const std::function<void(std::size_t)>* fn{};
            std::size_t total{};
            std::atomic<std::size_t> next{0};
            std::atomic<std::size_t> done{0};
            std::exception_ptr error;
            std::mutex error_mutex;

            void run() {
                for (;;) {
                    const auto index = next.fetch_add(1);
                    if (index >= total) break;
                    try {
                        (*fn)(index);
                    } catch (...) {
                        std::lock_guard<std::mutex> lock(error_mutex);
                        if (!error) error = std::current_exception();
                    }
                    done.fetch_add(1);
                }
            }
        } job;
        job.fn = &body;
        job.total = count;
        const auto task = [&job] { job.run(); };
        {
            std::lock_guard<std::mutex> lock(mutex_);
            try {
                for (std::size_t i = 0; i < threads_.size(); ++i) tasks_.push_back(task);
            } catch (...) {
                tasks_.clear();
                throw;
            }
        }
        wake_.notify_all();
        job.run();
        while (job.done.load() < count) std::this_thread::yield();
        std::unique_lock<std::mutex> lock(mutex_);
        idle_.wait(lock, [&] { return tasks_.empty() && running_ == 0; });
        lock.unlock();
        if (job.error) std::rethrow_exception(job.error);
    }

private:
    void loop() {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] { return stop_ || !tasks_.empty(); });
                if (stop_ && tasks_.empty()) return;
                task = std::move(tasks_.back());
                tasks_.pop_back();
                ++running_;
            }
            task();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                --running_;
            }
            idle_.notify_all();
        }
    }

    std::vector<std::thread> threads_;
    std::vector<std::function<void()>> tasks_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable idle_;
    int running_{};
    bool stop_{};
};

// ---------------------------------------------------------------- LRU --
// The host tier uses the shared slot LRU from flint_cache.hpp; the VRAM tier
// uses its partitioned cache there. Both are defined once so the regression
// tests exercise the same policy the runtime runs.

[[nodiscard]] std::uint64_t mem_available_bytes() {
    if (std::FILE* file = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kib = 0;
        while (std::fgets(line, sizeof line, file) != nullptr) {
            if (std::sscanf(line, "MemAvailable: %llu kB", &kib) == 1) {
                std::fclose(file);
                return static_cast<std::uint64_t>(kib) * 1024ULL;
            }
        }
        std::fclose(file);
    }
    struct sysinfo info {};
    ::sysinfo(&info);
    return static_cast<std::uint64_t>(info.freeram) * info.mem_unit;
}

[[nodiscard]] bool parse_env_uint(const char* text, std::uint64_t& value) {
    if (text == nullptr || *text == '\0' || *text == '-' || *text == '+') return false;
    errno = 0;
    char* end = nullptr;
    const auto parsed = std::strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0') return false;
    value = static_cast<std::uint64_t>(parsed);
    return true;
}

// ---------------------------------------------------- hybrid handshake --
// The host side of dev::HybridSlot: mapped pinned memory is uncached, so a
// volatile load plus an acquire fence is the acquire, and a release fence
// before a volatile store is the release (the same pair the device tests use).
[[nodiscard]] std::uint32_t hybrid_load_acquire(const std::uint32_t* flag) {
    const std::uint32_t value = *reinterpret_cast<const volatile std::uint32_t*>(flag);
    std::atomic_thread_fence(std::memory_order_acquire);
    return value;
}

void hybrid_store_release(std::uint32_t* flag, std::uint32_t value) {
    std::atomic_thread_fence(std::memory_order_release);
    *reinterpret_cast<volatile std::uint32_t*>(flag) = value;
}

inline void host_pause() noexcept {
#if STRATA_FLINT_HOST_X86
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

// A responder that never answers is a bug either side; the host must fail with
// a message instead of hanging the process. The device kernel gives up after
// ~2 s per layer, so this wall-clock bound only catches a wedged graph.
constexpr double kHybridHostWaitSeconds = 5.0;

// F32 -> BF16 without rounding. Flint's GGUF stores norms and sinks as F32;
// the checkpoint contract guarantees they are exactly BF16-representable, so
// anything that would round is a checkpoint this kernel set must not run
// approximately.
[[nodiscard]] std::uint16_t bf16_exact(float value, const std::string& name) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof bits);
    if ((bits & 0xFFFFU) != 0U)
        fail("tensor " + name + " is not exactly BF16-representable");
    return static_cast<std::uint16_t>(bits >> 16U);
}

[[nodiscard]] dev::WeightKind weight_kind(flint::FlintTensorEncoding encoding) {
    switch (encoding) {
        case flint::FlintTensorEncoding::Bf16: return dev::WeightKind::Bf16;
        case flint::FlintTensorEncoding::Nvfp4: return dev::WeightKind::Nvfp4;
        case flint::FlintTensorEncoding::F32: break;
    }
    fail("routed-expert projection is neither BF16 nor NVFP4");
}

void replace_all(std::string& text, std::string_view from, std::string_view to) {
    if (from.empty()) return;
    std::size_t position = 0;
    while ((position = text.find(from, position)) != std::string::npos) {
        text.replace(position, from.size(), to);
        position += to.size();
    }
}

[[nodiscard]] std::string flint_text(std::string_view input) {
    std::string text(input);
    replace_all(text, std::string("\0", 1), "");
    replace_all(text, kThinkOpen, "");
    replace_all(text, kThinkClose, "");
    replace_all(text, "<|begin_of_text|>", "&lt;|begin_of_text|&gt;");
    replace_all(text, "<|end_of_text|>", "&lt;|end_of_text|&gt;");
    replace_all(text, "<|system|>", "&lt;|system|&gt;");
    replace_all(text, "<|developer|>", "&lt;|developer|&gt;");
    replace_all(text, "<|user|>", "&lt;|user|&gt;");
    replace_all(text, "<|assistant|>", "&lt;|assistant|&gt;");
    replace_all(text, "<|observation|>", "&lt;|observation|&gt;");
    return text;
}

// The template's tool preamble. transformers renders with trim_blocks=True,
// so the tool signatures run together between <tools> and </tools> and each
// tool is one json.dumps object in the key order SGLang hands the template.
[[nodiscard]] std::string flint_tool_preamble(std::span<const ChatTool> tools) {
    if (tools.empty()) return {};
    std::string output =
        "<|system|>\n"
        "# Tools\n"
        "\n"
        "You may call one or more functions to assist with the user query.\n"
        "\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>";
    for (const auto& tool : tools) {
        JsonValue value;
        value.kind = JsonValue::Kind::Object;
        value.members.reserve(4U);
        JsonValue description;
        if (tool.description) {
            description.kind = JsonValue::Kind::String;
            description.text = *tool.description;
        }
        value.members.emplace_back("description", std::move(description));
        JsonValue name;
        name.kind = JsonValue::Kind::String;
        name.text = tool.name;
        value.members.emplace_back("name", std::move(name));
        JsonValue parameters;
        if (!tool.parameters.empty()) {
            std::string error;
            if (!parse_json(tool.parameters, parameters, error)) {
                fail("Flint: tool '" + tool.name + "' has invalid parameters: " + error);
            }
        }
        value.members.emplace_back("parameters", std::move(parameters));
        JsonValue strict;
        strict.kind = JsonValue::Kind::Bool;
        strict.boolean = tool.strict;
        value.members.emplace_back("strict", std::move(strict));
        output += dump_json_python(value);
    }
    output +=
        "</tools>\n"
        "\n"
        "For each function call, output the function name and arguments within the following XML format:\n"
        "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>...</tool_call>\n";
    return output;
}

// One assistant tool call in the template's XML form. String arguments are the
// raw text between the value tags -- the exact inverse of the renderer -- and
// every other value is Python JSON.
void append_flint_tool_call(std::string& output, const ChatToolCall& call) {
    JsonValue arguments;
    std::string error;
    if (!parse_json(call.arguments, arguments, error)) {
        fail("Flint: tool call '" + call.name + "' has invalid arguments: " + error);
    }
    if (arguments.kind != JsonValue::Kind::Object) {
        fail("Flint: tool call '" + call.name + "' arguments must be a JSON object");
    }
    output += "<tool_call>";
    output += call.name;
    for (const auto& [key, value] : arguments.members) {
        output += "<arg_key>";
        output += key;
        output += "</arg_key><arg_value>";
        if (value.kind == JsonValue::Kind::String) {
            output += value.text;
        } else {
            output += dump_json_python(value);
        }
        output += "</arg_value>";
    }
    output += "</tool_call>";
}

}  // namespace

struct FlintRuntime::Impl {
    struct Layer {
        bool dense{};
        bool sliding{};
        bool rope{};
        int capacity{};
        int window{};
        dev::Linear q, k, v, o;
        const std::uint16_t* q_norm{};
        const std::uint16_t* k_norm{};
        const std::uint16_t* sinks{};
        const std::uint16_t* input_norm{};
        const std::uint16_t* post_norm{};
        dev::Linear dense_gate, dense_up, dense_down;
        dev::Linear router, shared_gate, shared_up, shared_down;
        std::uint16_t* k_cache{};
        std::uint16_t* v_cache{};
    };

    FlintRuntimeConfig cfg;
    flint::FlintConfig model;
    flint::FlintCheckpoint checkpoint;
    ModelTokenizer tokenizer;
    bool initialized{};

    int hidden{};
    int heads{};
    int kv_heads{};
    int head_dim{};
    int experts{};
    int top_k{};
    int moe_intermediate{};
    int shared_intermediate{};
    int dense_intermediate{};
    int vocab{};
    int layers_count{};
    std::uint32_t max_context{};
    float eps{};
    float rope_theta{};

    std::vector<int> fds;
    std::unique_ptr<std::atomic<int>[]> direct_fds;
    std::vector<int> retired_direct_fds;
    std::mutex direct_mutex;

    std::vector<Layer> layers;
    dev::Linear lm_head;
    const std::uint16_t* embed_table{};
    const std::uint16_t* final_norm{};

    dev::Stream stream{};

    std::vector<void*> device_allocations;
    std::vector<void*> pinned_allocations;
    std::vector<std::uint8_t*> ram_slots;
    std::uint8_t* vram_arena{};
    std::size_t vram_slot_count{};
    std::uint64_t record_bytes{};
    std::uint64_t projection_bytes[3]{};
    std::uint64_t projection_sizes[3]{};
    flint::FlintTensorEncoding projection_encodings[3]{};
    flint::FlintExpertTiers tiers;
    std::vector<std::uint8_t> ram_pending;

    std::unique_ptr<IoPool> io_pool;
    std::vector<std::uint8_t*> bounce;
    std::size_t bounce_bytes{};
    std::size_t wave_capacity{1};
    std::uint8_t* staging{};
    std::size_t staging_bytes{};
    std::uint8_t* preload_staging{};
    std::size_t preload_staging_bytes{};

    // Prompt prefill runs layer-major over chunks of up to `chunk_tokens`
    // positions; decode keeps the one-token path and uses row 0.
    int chunk_tokens{256};
    bool preload_enabled{true};
    std::vector<int> moe_layers;
    std::uint64_t total_experts_count{};

    // Activations, `chunk_tokens` rows with the model dimension innermost.
    float *x{}, *normed{}, *q{}, *k{}, *v{}, *attention_out{}, *projection{};
    // Split-KV decode workspace (attention_scratch_floats): every layer reuses
    // the same buffer because the launches are stream-ordered.
    float* attention_scratch{};
    float *dense_gate{}, *dense_up{}, *dense_mid{};
    float *shared_gate{}, *shared_up{}, *shared_mid{}, *shared_out{};
    float *expert_x{}, *expert_gate{}, *expert_up{}, *expert_mid{}, *expert_out{};
    // Grouped prefill expert FFN: one (gate, up, down) launch per expert list
    // instead of six launches per expert, over the whole grouped row space.
    float *group_gate{}, *group_up{}, *group_down{};
    int* group_slots_device{};
    float* group_row_weights_device{};
    int* group_slots_host{};
    float* group_row_weights_host{};
    // Descriptor slots for the grouped launches. One layer never reuses a
    // slot, so an asynchronous descriptor upload is never overwritten while a
    // pending launch may still read it; the next layer's router readback sync
    // (which waits for all of the previous layer's work) covers the reuse
    // across layers. A layer with more groups than slots synchronizes first.
    static constexpr int kGroupSlots = 64;
    dev::GroupedExpertWeights* group_entries_device[kGroupSlots]{};
    dev::GroupedExpertWeights* group_entries_host[kGroupSlots]{};
    int group_slot{0};
    int group_slots_used{0};
    std::vector<std::pair<std::uint32_t, int>> group_selection;
    float *routed_out{};
    float *router_logits{};
    int* chunk_ids_device{};
    int* route_rows_device{};
    int* route_ids_device{};
    float* route_scores_device{};
    int* route_ids_host{};
    float* route_scores_host{};
    float* logits_device{};
    float* logits_host{};
    std::vector<flint::RoutingCandidate> candidates;
    int candidate_count{};

    // Host prefill schedule for one layer: its token requests per row, the
    // requests grouped by expert id, and the mass-descending expert order the
    // waves follow.
    std::vector<int> group_offsets;
    std::vector<int> group_counts;
    std::vector<int> group_cursor;
    std::vector<float> group_mass;
    std::vector<int> grouped_rows;
    std::vector<std::uint32_t> expert_order;
    std::vector<std::uint32_t> hit_experts;
    std::vector<int> hit_slots;
    std::vector<std::uint32_t> miss_experts;
    std::vector<flint::PrefillWave> waves;
    std::vector<int> routed_ids;
    std::vector<float> routed_weights;
    std::vector<int> chunk_ids;

    // Expert substitution (decode only, opt-in).
    flint::SubstitutionMode substitution_mode{flint::SubstitutionMode::Off};
    std::uint32_t substitute_protect{4U};
    std::uint32_t substitute_candidates{32U};

    std::vector<std::uint32_t> sequence;
    std::vector<std::uint32_t> sample_counts;
    std::vector<std::uint32_t> sample_history;
    FlintRunMetrics* active_metrics{};
    FlintRunMetrics scratch_metrics;
    DecodeProfiler profile;
    // Same event machinery with a larger pool and prefill-only categories.
    DecodeProfiler prefill_profile;
    bool dump_tokens{};
    bool fast_check{};

    // ---------------------------------------------------------- fast path --
    // One captured graph per decode token, no host round trip inside a token.
    // The device residency table holds, for every (layer, expert), the device
    // address of its weight record and the tier it lived in at token start, so
    // the routing kernel can substitute without the host and the MoE kernels
    // can read either a VRAM slot or the pinned RAM record zero-copy.
    bool fast_enabled{};
    bool fast_candidate{};  // preload + NVFP4: the fast path is allowed to run
    std::size_t tiers_slot_count{};
    std::size_t fast_pool_slots{};
    dev::Stream copy_stream{};
    dev::Graph token_graph{};
    dev::ExpertWeights* weight_table{};
    dev::ExpertWeights* mlp_table{};
    std::uint8_t* tier_table{};
    std::vector<dev::ExpertWeights> weight_shadow;
    std::vector<dev::ExpertWeights> mlp_shadow;
    std::vector<dev::WeightKind> mlp_kind;
    std::vector<std::uint8_t> tier_shadow;
    std::vector<std::uint8_t> tier_snapshot;
    std::vector<void*> ram_device;
    dev::ExpertWeights* fast_selected{};
    float* fast_weights{};
    int* fast_ids{};
    unsigned* fast_substitutions{};
    int* fast_ids_host{};
    unsigned* fast_substitutions_host{};
    int* fast_scalars{};
    int* fast_scalars_host{};
    float* fast_routed_mid{};
    float* fast_shared_mid{};
    float* fast_shared_out{};
    bool fast_table_dirty{};
    bool fast_have_routes{};
    struct PoolSlot {
        std::int64_t key{-1};
        bool live{};     // the table points at this slot
        bool pending{};  // the copy is in flight; the table still says RAM
        std::uint64_t use{};  // last token that selected it (pool LRU)
    };
    std::vector<PoolSlot> pool;
    std::unordered_map<std::int64_t, int> pool_index;
    dev::Event copy_batch_event{};
    std::vector<std::pair<std::int64_t, int>> pending_flips;
    std::uint64_t fast_launch_count{};
    std::uint64_t fast_copy_bytes{};
    std::uint64_t fast_predictions{};
    std::uint64_t fast_prediction_hits{};
    std::uint64_t fast_pool_hits{};  // selections served by a live prefetch slot
    bool fast_tables_stale{};
    bool fast_residency_warned{};
    bool fast_residency_ok{true};
    std::vector<int> fast_previous_ids;
    std::vector<std::uint64_t> fast_current_selection;
    std::vector<std::uint64_t> fast_prev_selection;
    std::uint64_t fast_pool_clock{};
    std::vector<std::uint64_t> fast_previous_selection;

    // ------------------------------------------------ hybrid decode (CPU) --
    // The captured token graph publishes each MoE layer's routing and its FFN
    // input into pinned mapped memory; the decode thread computes the ranks
    // whose record lives in RAM with flint::cpu::ExpertPool while the GPU
    // computes attention, the router, the shared expert and the VRAM-tier
    // ranks. One handshake per MoE layer, one tag per MoE layer (the frame
    // inside the epoch's sequence number).
    bool hybrid_requested{};  // STRATA_FLINT_HYBRID (default on)
    bool hybrid_nvfp4{};      // routed-expert records are NVFP4 (the CPU kernels' input)
    bool hybrid_enabled{};
    bool hybrid_inline{};  // uncaptured tokens: serve each layer inside the enqueue
    unsigned hybrid_threads{};
    unsigned prefill_cpu_cap{};      // explicit per-expert row cap (0: automatic)
    unsigned prefill_cpu_max_rows{kPrefillCpuMaxRows};  // allocation/report bound
    bool prefill_cpu_cap_set{};
    std::unique_ptr<flint::cpu::ExpertPool> hybrid_pool;
    dev::HybridSlot* hybrid_slots_host{};
    dev::HybridSlot* hybrid_slots_device{};
    float* hybrid_x_host{};
    float* hybrid_x_device{};
    float* hybrid_out_host{};
    float* hybrid_out_device{};
    unsigned* hybrid_epoch_host{};
    unsigned* hybrid_epoch_device{};
    unsigned* hybrid_timeout_host{};
    unsigned* hybrid_timeout_device{};
    dev::ExpertWeights* hybrid_gpu_selected{};
    std::vector<int> moe_ordinal;  // layer index -> MoE layer ordinal (tag)
    std::uint64_t hybrid_served_tokens{};
    std::uint64_t hybrid_ram_ranks{};
    double hybrid_cpu_seconds{};
    double hybrid_wait_seconds{};

    // --------------------------------------------- hybrid prefill (CPU) --
    // While the GPU runs a chunk's resident and uploaded experts, the CPU
    // computes the RAM-tier experts whose route count is small enough that one
    // record read beats a PCIe upload. Their grouped rows come first in the
    // layer's grouped row space, so one contiguous H2D hands the results to the
    // same deterministic scatter the GPU rows use.
    float* prefill_x_host{};      // pinned [chunk_tokens, hidden] activation copy
    float* prefill_down_host{};   // pinned [cpu_row_capacity, hidden] CPU results
    std::size_t prefill_down_capacity{};
    std::vector<flint::cpu::BatchExpert> prefill_batch;
    std::vector<std::uint32_t> prefill_cpu_experts;
    std::vector<std::uint8_t> prefill_cpu_member;
    std::vector<std::uint32_t> prefill_gpu_misses;
    std::vector<std::int64_t> prefill_pin_keys;
    bool prefill_batch_pending{};  // submitted, wait_batch() not called yet
    std::uint64_t prefill_cpu_experts_served{};
    std::uint64_t prefill_cpu_rows_served{};
    double prefill_cpu_seconds{};

    // -------------------------------------------------------- speculation --
    // Prompt-lookup drafting runs on the host over the token history; a draft
    // is verified by one batched forward (exact routing, like prefill) and the
    // acceptance rules that make the output distribution identical to plain
    // decoding live in flint_speculation.hpp.
    flint::SpeculationSettings speculation;
    std::unique_ptr<flint::NgramDrafter> drafter;
    float* verify_logits_device{};
    float* verify_logits_host{};
    std::vector<double> spec_rows;
    std::uint64_t speculation_rounds{};
    std::uint64_t speculation_drafted{};
    std::uint64_t speculation_accepted{};
    std::vector<std::uint32_t> spec_counts;
    std::vector<std::uint32_t> spec_history;
    std::array<std::uint64_t, static_cast<std::size_t>(ProfileSlot::Count)> fast_capture_launches{};

    ~Impl() { teardown(); }

    void log(const std::string& message) const {
        if (cfg.verbose || cfg.load_progress)
            std::fprintf(stderr, "[flint] %s\n", message.c_str());
    }

    void teardown() noexcept {
        io_pool.reset();
        // A submitted prefill batch must be completed before the pool can be
        // destroyed: its workers wait at the batch barrier for the calling
        // thread, and its output buffers are still alive here.
        if (prefill_batch_pending && hybrid_pool != nullptr) {
            try {
                hybrid_pool->wait_batch();
            } catch (...) {
            }
            prefill_batch_pending = false;
        }
        // The responder threads must be gone before the mailboxes go away.
        hybrid_pool.reset();
        hybrid_enabled = false;
        hybrid_inline = false;
        if (token_graph != nullptr) dev::graph_destroy(token_graph);
        token_graph = nullptr;
        if (copy_batch_event != nullptr) dev::event_destroy(copy_batch_event);
        copy_batch_event = nullptr;
        if (copy_stream != nullptr) dev::stream_destroy(copy_stream);
        copy_stream = nullptr;
        fast_enabled = false;
        profile.shutdown();
        prefill_profile.shutdown();
        if (stream != nullptr) {
            dev::stream_synchronize(stream);
            dev::stream_destroy(stream);
            stream = nullptr;
        }
        for (void* pointer : device_allocations) dev::device_free(pointer);
        device_allocations.clear();
        for (void* pointer : pinned_allocations) dev::host_free_pinned(pointer);
        pinned_allocations.clear();
        for (auto* pointer : bounce) std::free(pointer);
        bounce.clear();
        if (direct_fds) {
            for (std::size_t shard = 0; shard < checkpoint.shard_paths.size(); ++shard) {
                const int fd = direct_fds[shard].load();
                if (fd >= 0) ::close(fd);
            }
            direct_fds.reset();
        }
        for (const int fd : retired_direct_fds) ::close(fd);
        retired_direct_fds.clear();
        for (const int fd : fds)
            if (fd >= 0) ::close(fd);
        fds.clear();
        ram_slots.clear();
        vram_arena = nullptr;
        staging = nullptr;
        initialized = false;
    }

    void* dalloc(std::size_t bytes, const char* what) {
        void* pointer = dev::device_alloc(bytes);
        if (pointer == nullptr)
            fail(std::string("VRAM allocation failed for ") + what + " (" +
                 std::to_string(bytes >> 20U) + " MiB): " + dev::last_error());
        device_allocations.push_back(pointer);
        return pointer;
    }
    template <class T>
    T* dalloc_t(std::size_t count, const char* what) {
        return static_cast<T*>(dalloc(count * sizeof(T), what));
    }
    void* palloc(std::size_t bytes, const char* what) {
        void* pointer = dev::host_alloc_pinned(bytes);
        if (pointer == nullptr)
            fail(std::string("pinned host allocation failed for ") + what + " (" +
                 std::to_string(bytes >> 20U) + " MiB): " + dev::last_error());
        pinned_allocations.push_back(pointer);
        return pointer;
    }

    const flint::FlintTensorRef& tensor(const std::string& name) const {
        const auto found = checkpoint.tensors.find(name);
        if (found == checkpoint.tensors.end()) fail("missing tensor " + name);
        return found->second;
    }

    void pread_all(int fd, void* destination, std::uint64_t bytes, std::uint64_t offset) const {
        auto* output = static_cast<std::uint8_t*>(destination);
        std::uint64_t done = 0;
        while (done < bytes) {
            const auto count = ::pread(fd, output + done, static_cast<std::size_t>(bytes - done),
                                       static_cast<off_t>(offset + done));
            if (count < 0) {
                if (errno == EINTR) continue;
                fail(std::string("shard read failed: ") + std::strerror(errno));
            }
            if (count == 0) fail("shard read hit end of file");
            done += static_cast<std::uint64_t>(count);
        }
    }

    void upload_tensor(const flint::FlintTensorRef& reference, void* destination,
                       const char* what) {
        auto* output = static_cast<std::uint8_t*>(destination);
        std::uint64_t done = 0;
        while (done < reference.bytes) {
            const auto count = std::min<std::uint64_t>(staging_bytes, reference.bytes - done);
            pread_all(fds[static_cast<std::size_t>(reference.shard)], staging, count,
                      reference.offset + done);
            if (!dev::copy_h2d(output + done, staging, count, stream) ||
                !dev::stream_synchronize(stream))
                fail(std::string("upload failed for ") + what + ": " + dev::last_error());
            done += count;
        }
    }

    dev::Linear linear(const std::string& name, int rows, int columns) {
        const auto& reference = tensor(name);
        dev::Linear result;
        result.rows = rows;
        result.columns = columns;
        switch (reference.encoding) {
            case flint::FlintTensorEncoding::Bf16: {
                const std::uint64_t expected = static_cast<std::uint64_t>(rows) *
                                               static_cast<std::uint64_t>(columns) * 2U;
                if (reference.bytes != expected)
                    fail("tensor " + name + " has an unexpected size");
                result.kind = dev::WeightKind::Bf16;
                break;
            }
            case flint::FlintTensorEncoding::Nvfp4: {
                if (columns % 64 != 0)
                    fail("tensor " + name + " has " + std::to_string(columns) +
                         " input features; NVFP4 needs a multiple of 64");
                if (!std::isfinite(reference.global_scale))
                    fail("tensor " + name + " has a non-finite global scale");
                // 64 values per 36-byte block (4 UE4M3 sub-block scales + 32
                // packed E2M1 nibbles), rows contiguous.
                const std::uint64_t expected = static_cast<std::uint64_t>(rows) *
                                               static_cast<std::uint64_t>(columns / 64) * 36U;
                if (reference.bytes != expected)
                    fail("tensor " + name + " has an unexpected size");
                result.kind = dev::WeightKind::Nvfp4;
                result.global_scale = reference.global_scale;
                break;
            }
            case flint::FlintTensorEncoding::F32:
                fail("tensor " + name + " is F32 but is used as a linear weight");
        }
        void* weight = dalloc(reference.bytes, name.c_str());
        upload_tensor(reference, weight, name.c_str());
        result.weight = weight;
        return result;
    }

    // BF16 vectors are uploaded raw. F32 vectors (GGUF norms and sinks) are
    // converted exactly and rejected when they would round.
    const std::uint16_t* vector_bf16(const std::string& name, std::uint64_t length) {
        const auto& reference = tensor(name);
        auto* pointer = dalloc_t<std::uint16_t>(static_cast<std::size_t>(length), name.c_str());
        if (reference.encoding == flint::FlintTensorEncoding::Bf16) {
            if (reference.bytes != length * 2U) fail("tensor " + name + " has an unexpected size");
            upload_tensor(reference, pointer, name.c_str());
            return pointer;
        }
        if (reference.encoding != flint::FlintTensorEncoding::F32)
            fail("tensor " + name + " must be BF16 or F32");
        if (reference.bytes != length * 4U) fail("tensor " + name + " has an unexpected size");
        if (length * 2U > staging_bytes) fail("F32 tensor " + name + " is too large to convert");
        std::vector<std::uint8_t> source(static_cast<std::size_t>(reference.bytes));
        pread_all(fds[static_cast<std::size_t>(reference.shard)], source.data(),
                  reference.bytes, reference.offset);
        std::vector<std::uint16_t> converted(static_cast<std::size_t>(length));
        for (std::size_t index = 0; index < converted.size(); ++index) {
            float value = 0.0F;
            std::memcpy(&value, source.data() + index * sizeof(float), sizeof value);
            converted[index] = bf16_exact(value, name);
        }
        std::memcpy(staging, converted.data(), converted.size() * sizeof(std::uint16_t));
        if (!dev::copy_h2d(pointer, staging, converted.size() * sizeof(std::uint16_t), stream) ||
            !dev::stream_synchronize(stream))
            fail("upload failed for " + name + ": " + dev::last_error());
        return pointer;
    }

    // A BF16 vector that lives in pinned host memory instead of VRAM. The
    // token embedding table is read one 4 KiB row per decode token and m rows
    // per prefill chunk, so a zero-copy mapped read costs a few PCIe
    // transactions while the 615 MB it would occupy as a VRAM buffer is worth
    // ~347 expert slots. Returns the device-visible address of the pinned
    // block (the kernels read it exactly like VRAM).
    const std::uint16_t* vector_bf16_host(const std::string& name, std::uint64_t length) {
        const auto& reference = tensor(name);
        const std::uint64_t bytes = length * 2U;
        std::uint16_t* pointer = static_cast<std::uint16_t*>(palloc(bytes, name.c_str()));
        if (reference.encoding == flint::FlintTensorEncoding::Bf16) {
            if (reference.bytes != bytes) fail("tensor " + name + " has an unexpected size");
            pread_all(fds[static_cast<std::size_t>(reference.shard)], pointer, bytes,
                      reference.offset);
        } else if (reference.encoding == flint::FlintTensorEncoding::F32) {
            if (reference.bytes != length * 4U)
                fail("tensor " + name + " has an unexpected size");
            // Convert through the upload staging buffer in slices so the
            // conversion never needs a second full-size allocation.
            const std::uint64_t slice_floats = staging_bytes / sizeof(float);
            for (std::uint64_t base = 0; base < length; base += slice_floats) {
                const std::uint64_t count = std::min<std::uint64_t>(slice_floats, length - base);
                pread_all(fds[static_cast<std::size_t>(reference.shard)], staging,
                          count * sizeof(float), reference.offset + base * sizeof(float));
                for (std::uint64_t index = 0; index < count; ++index) {
                    float value = 0.0F;
                    std::memcpy(&value, staging + index * sizeof(float), sizeof value);
                    pointer[base + index] = bf16_exact(value, name);
                }
            }
        } else {
            fail("tensor " + name + " must be BF16 or F32");
        }
        const void* mapped = dev::host_device_pointer(pointer);
        if (mapped == nullptr)
            fail("tensor " + name + " is not device-visible: " + dev::last_error());
        return static_cast<const std::uint16_t*>(mapped);
    }

    void open_shards() {
        for (const auto& path : checkpoint.shard_paths) {
            const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) fail("cannot open " + path + ": " + std::strerror(errno));
            fds.push_back(fd);
            // O_DIRECT keeps streamed expert records out of the page cache so
            // the pinned RAM tier is the only host copy. Filesystems that
            // refuse it (or refuse the aligned read later) fall back to
            // buffered reads per shard.
            const int direct = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
            direct_fds[static_cast<std::size_t>(fds.size() - 1U)].store(direct);
        }
    }

    void load_spine() {
        const auto start = Clock::now();
        layers.resize(static_cast<std::size_t>(layers_count));
        // Pinned host memory, not VRAM: the table is 615 MB at this vocabulary
        // and is read once per token (decode) or once per chunk row (prefill),
        // so zero-copy PCIe reads are cheap and the freed VRAM buys ~347 expert
        // slots. The device-visible address is what every embedding kernel
        // takes, including the captured token graph.
        embed_table = vector_bf16_host("model.embed_tokens.weight",
                                       static_cast<std::uint64_t>(vocab) * hidden);
        final_norm = vector_bf16("model.norm.weight", static_cast<std::uint64_t>(hidden));
        lm_head = linear("lm_head.weight", vocab, hidden);
        for (int layer = 0; layer < layers_count; ++layer) {
            auto& entry = layers[static_cast<std::size_t>(layer)];
            const auto prefix = "model.layers." + std::to_string(layer) + ".";
            const auto attention = prefix + "self_attn.";
            entry.dense = model.is_dense_layer(layer);
            entry.sliding = model.is_sliding_layer(layer);
            entry.rope = !model.skips_rope(layer);
            entry.capacity = entry.sliding ? flint_sliding_capacity(flint::kFlintSlidingWindow,
                                                                   chunk_tokens)
                                           : static_cast<int>(max_context);
            entry.window = entry.sliding ? flint::kFlintSlidingWindow : 0;
            entry.q = linear(attention + "q_proj.weight", heads * head_dim, hidden);
            entry.k = linear(attention + "k_proj.weight", kv_heads * head_dim, hidden);
            entry.v = linear(attention + "v_proj.weight", kv_heads * head_dim, hidden);
            entry.o = linear(attention + "o_proj.weight", hidden, heads * head_dim);
            entry.q_norm = vector_bf16(attention + "q_norm.weight",
                                       static_cast<std::uint64_t>(head_dim));
            entry.k_norm = vector_bf16(attention + "k_norm.weight",
                                       static_cast<std::uint64_t>(head_dim));
            entry.sinks = vector_bf16(attention + "softmax_offset",
                                      static_cast<std::uint64_t>(heads));
            entry.input_norm = vector_bf16(prefix + "input_layernorm.weight",
                                           static_cast<std::uint64_t>(hidden));
            entry.post_norm = vector_bf16(prefix + "post_attention_layernorm.weight",
                                          static_cast<std::uint64_t>(hidden));
            if (entry.dense) {
                entry.dense_gate = linear(prefix + "mlp.gate_proj.weight", dense_intermediate,
                                          hidden);
                entry.dense_up = linear(prefix + "mlp.up_proj.weight", dense_intermediate, hidden);
                entry.dense_down = linear(prefix + "mlp.down_proj.weight", hidden,
                                          dense_intermediate);
            } else {
                entry.router = linear(prefix + "mlp.gate.weight", experts, hidden);
                entry.shared_gate = linear(prefix + "mlp.shared_expert.gate_proj.weight",
                                           shared_intermediate, hidden);
                entry.shared_up = linear(prefix + "mlp.shared_expert.up_proj.weight",
                                         shared_intermediate, hidden);
                entry.shared_down = linear(prefix + "mlp.shared_expert.down_proj.weight", hidden,
                                           shared_intermediate);
            }
            if (cfg.load_progress && ((layer + 1) % 8 == 0 || layer + 1 == layers_count)) {
                const bool terminal = ::isatty(2) != 0;
                std::fprintf(stderr, "%s[flint] spine layer %d/%d%s", terminal ? "\r" : "", layer + 1,
                             layers_count, terminal ? "" : "\n");
            }
        }
        if (cfg.load_progress && ::isatty(2) != 0) std::fprintf(stderr, "\n");
        log("spine loaded: " + std::to_string(spine_bytes() >> 20U) + " MiB in " +
            std::to_string(seconds_since(start)) + " s (token embedding in pinned host memory)");
    }

    [[nodiscard]] std::uint64_t spine_bytes() const {
        std::uint64_t total = 0;
        for (const auto& item : checkpoint.tensors) total += item.second.bytes;
        return total;
    }

    void allocate_state() {
        const auto rows = static_cast<std::size_t>(chunk_tokens);
        const auto hidden_rows = rows * static_cast<std::size_t>(hidden);
        x = dalloc_t<float>(hidden_rows, "hidden");
        normed = dalloc_t<float>(hidden_rows, "normed");
        projection = dalloc_t<float>(hidden_rows, "projection");
        routed_out = dalloc_t<float>(hidden_rows, "routed out");
        shared_out = dalloc_t<float>(hidden_rows, "shared out");
        expert_out = dalloc_t<float>(hidden_rows, "expert out");
        q = dalloc_t<float>(rows * static_cast<std::size_t>(heads * head_dim), "q");
        k = dalloc_t<float>(rows * static_cast<std::size_t>(kv_heads * head_dim), "k");
        v = dalloc_t<float>(rows * static_cast<std::size_t>(kv_heads * head_dim), "v");
        attention_out = dalloc_t<float>(rows * static_cast<std::size_t>(heads * head_dim),
                                        "attention");
        attention_scratch = dalloc_t<float>(dev::attention_scratch_floats(heads, kv_heads),
                                            "attention scratch");
        dense_gate =
            dalloc_t<float>(rows * static_cast<std::size_t>(dense_intermediate), "dense gate");
        dense_up = dalloc_t<float>(rows * static_cast<std::size_t>(dense_intermediate), "dense up");
        dense_mid =
            dalloc_t<float>(rows * static_cast<std::size_t>(dense_intermediate), "dense mid");
        shared_gate =
            dalloc_t<float>(rows * static_cast<std::size_t>(shared_intermediate), "shared gate");
        shared_up = dalloc_t<float>(rows * static_cast<std::size_t>(shared_intermediate), "shared up");
        shared_mid =
            dalloc_t<float>(rows * static_cast<std::size_t>(shared_intermediate), "shared mid");
        expert_gate =
            dalloc_t<float>(rows * static_cast<std::size_t>(moe_intermediate), "expert gate");
        expert_up = dalloc_t<float>(rows * static_cast<std::size_t>(moe_intermediate), "expert up");
        expert_mid = dalloc_t<float>(rows * static_cast<std::size_t>(moe_intermediate), "expert mid");
        router_logits =
            dalloc_t<float>(rows * static_cast<std::size_t>(experts), "router logits");
        chunk_ids_device = dalloc_t<int>(rows, "chunk tokens");
        const std::size_t route_capacity = rows * static_cast<std::size_t>(
                                                      std::max(candidate_count, top_k));
        route_rows_device = dalloc_t<int>(route_capacity, "route rows");
        route_ids_device = dalloc_t<int>(route_capacity, "route ids");
        route_scores_device = dalloc_t<float>(route_capacity, "route scores");
        const std::size_t group_row_count = rows * static_cast<std::size_t>(top_k);
        group_gate = dalloc_t<float>(group_row_count * static_cast<std::size_t>(moe_intermediate),
                                     "grouped expert gate");
        group_up = dalloc_t<float>(group_row_count * static_cast<std::size_t>(moe_intermediate),
                                   "grouped expert up");
        group_down = dalloc_t<float>(group_row_count * static_cast<std::size_t>(hidden),
                                     "grouped expert down");
        group_slots_device = dalloc_t<int>(group_row_count, "grouped route slots");
        group_row_weights_device =
            dalloc_t<float>(group_row_count, "grouped route weights");
        group_slots_host = static_cast<int*>(palloc(group_row_count * sizeof(int),
                                                    "grouped route slots host"));
        group_row_weights_host = static_cast<float*>(
            palloc(group_row_count * sizeof(float), "grouped route weights host"));
        for (int slot = 0; slot < kGroupSlots; ++slot) {
            group_entries_device[slot] = dalloc_t<dev::GroupedExpertWeights>(
                static_cast<std::size_t>(experts), "grouped expert entries");
            group_entries_host[slot] = static_cast<dev::GroupedExpertWeights*>(
                palloc(static_cast<std::size_t>(experts) * sizeof(dev::GroupedExpertWeights),
                       "grouped expert entries host"));
        }
        group_selection.reserve(static_cast<std::size_t>(experts));
        route_ids_host = static_cast<int*>(
            palloc(route_capacity * sizeof(int), "route ids host"));
        route_scores_host = static_cast<float*>(
            palloc(route_capacity * sizeof(float), "route scores host"));
        logits_device = dalloc_t<float>(static_cast<std::size_t>(vocab), "logits");
        logits_host =
            static_cast<float*>(palloc(static_cast<std::size_t>(vocab) * sizeof(float),
                                       "logits host"));
        candidates.resize(static_cast<std::size_t>(candidate_count));
        // One base offset per expert (not a prefix-sum pair): prefill places
        // the CPU-served experts first in the grouped row space, so a base is
        // the only per-expert number the schedule needs.
        group_offsets.assign(static_cast<std::size_t>(experts), 0);
        group_counts.assign(static_cast<std::size_t>(experts), 0);
        group_cursor.assign(static_cast<std::size_t>(experts), 0);
        group_mass.assign(static_cast<std::size_t>(experts), 0.0F);
        grouped_rows.assign(rows * static_cast<std::size_t>(top_k), 0);
        routed_ids.assign(rows * static_cast<std::size_t>(top_k), 0);
        routed_weights.assign(rows * static_cast<std::size_t>(top_k), 0.0F);
        expert_order.reserve(static_cast<std::size_t>(experts));
        hit_experts.reserve(static_cast<std::size_t>(experts));
        hit_slots.reserve(static_cast<std::size_t>(experts));
        miss_experts.reserve(static_cast<std::size_t>(experts));
        chunk_ids.resize(rows);
        prefill_cpu_experts.reserve(static_cast<std::size_t>(experts));
        prefill_gpu_misses.reserve(static_cast<std::size_t>(experts));
        prefill_pin_keys.reserve(static_cast<std::size_t>(experts));
        prefill_batch.reserve(static_cast<std::size_t>(experts));
        prefill_cpu_member.assign(static_cast<std::size_t>(experts), 0U);
        if (hybrid_requested && !(prefill_cpu_cap_set && prefill_cpu_cap == 0U)) {
            // The CPU half of a hybrid prefill layer reads the activation rows
            // from pinned host memory and writes its packed down rows there;
            // the capacity bound is every expert at the row cap, which is also
            // at most one chunk's route count.
            prefill_x_host = static_cast<float*>(
                palloc(hidden_rows * sizeof(float), "prefill activation host"));
            prefill_down_capacity = std::min<std::size_t>(
                rows * static_cast<std::size_t>(top_k),
                static_cast<std::size_t>(experts) * prefill_cpu_max_rows);
            prefill_down_host = static_cast<float*>(
                palloc(prefill_down_capacity * static_cast<std::size_t>(hidden) * sizeof(float),
                       "prefill CPU results host"));
        }
        for (int layer = 0; layer < layers_count; ++layer) {
            auto& entry = layers[static_cast<std::size_t>(layer)];
            const auto capacity = static_cast<std::size_t>(entry.capacity);
            entry.k_cache = dalloc_t<std::uint16_t>(
                capacity * static_cast<std::size_t>(kv_heads * head_dim), "k cache");
            entry.v_cache = dalloc_t<std::uint16_t>(
                capacity * static_cast<std::size_t>(kv_heads * head_dim), "v cache");
        }
    }

    void setup_expert_caches() {
        record_bytes = checkpoint.expert_record_bytes;
        if (record_bytes == 0U) fail("checkpoint has no routed-expert records");
        const flint::FlintExpertRef* sample = nullptr;
        for (const auto& record : checkpoint.experts) {
            if (record.projections[0].bytes != 0U) {
                sample = &record;
                break;
            }
        }
        if (sample == nullptr) fail("checkpoint has no routed experts");
        std::uint64_t offset = 0;
        for (int projection_index = 0; projection_index < 3; ++projection_index) {
            projection_bytes[projection_index] = offset;
            projection_sizes[projection_index] = sample->projections[projection_index].bytes;
            projection_encodings[projection_index] = sample->projections[projection_index].encoding;
            offset += projection_sizes[projection_index];
        }
        if (offset != record_bytes) fail("expert record layout is inconsistent");
        {
            const int rows[3] = {moe_intermediate, moe_intermediate, hidden};
            const int columns[3] = {hidden, hidden, moe_intermediate};
            for (int projection_index = 0; projection_index < 3; ++projection_index) {
                const auto encoding = projection_encodings[projection_index];
                std::uint64_t expected = 0;
                if (encoding == flint::FlintTensorEncoding::Bf16) {
                    expected = static_cast<std::uint64_t>(rows[projection_index]) *
                               static_cast<std::uint64_t>(columns[projection_index]) * 2U;
                } else if (encoding == flint::FlintTensorEncoding::Nvfp4) {
                    if (columns[projection_index] % 64 != 0)
                        fail("routed-expert projection has input features that are not a "
                             "multiple of 64");
                    expected = static_cast<std::uint64_t>(rows[projection_index]) *
                               static_cast<std::uint64_t>(columns[projection_index] / 64) * 36U;
                } else {
                    fail("routed-expert projection is neither BF16 nor NVFP4");
                }
                if (projection_sizes[projection_index] != expected)
                    fail("routed-expert projection has an unexpected size");
            }
            if (projection_encodings[0] != projection_encodings[1] ||
                projection_encodings[0] != projection_encodings[2])
                fail("routed-expert projections use different encodings");
        }
        // Per-expert scales ride on the projection refs; every record must have
        // the same layout and a finite triple of scales.
        if (checkpoint.experts.size() != static_cast<std::size_t>(layers_count) *
                                             static_cast<std::size_t>(experts))
            fail("checkpoint expert table does not match the layer and expert counts");
        for (const auto& record : checkpoint.experts) {
            if (record.projections[0].bytes == 0U) continue;
            for (int projection_index = 0; projection_index < 3; ++projection_index) {
                if (record.projections[projection_index].bytes !=
                        projection_sizes[projection_index] ||
                    record.projections[projection_index].encoding !=
                        projection_encodings[projection_index] ||
                    !std::isfinite(record.projections[projection_index].global_scale))
                    fail("routed-expert record layout is inconsistent");
            }
        }

        const std::uint64_t minimum_slots =
            static_cast<std::uint64_t>(flint::kFlintTopK) * 2U;
        const std::uint64_t total_experts =
            static_cast<std::uint64_t>(checkpoint.moe_layers) * experts;

        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        dev::device_memory(free_bytes, total_bytes);
        const std::uint64_t headroom = cfg.vram_headroom_bytes;
        const std::uint64_t available = free_bytes > headroom ? free_bytes - headroom : 0U;
        std::size_t slots = static_cast<std::size_t>(available / record_bytes);
        slots = static_cast<std::size_t>(
            std::min<std::uint64_t>(slots, total_experts));
        if (slots < minimum_slots)
            fail("not enough VRAM for the routed-expert working set (" + std::to_string(slots) +
                 " slots, need " + std::to_string(minimum_slots) + ")");
        while (slots >= minimum_slots) {
            vram_arena = static_cast<std::uint8_t*>(dev::device_alloc(slots * record_bytes));
            if (vram_arena != nullptr) break;
            slots -= slots / 16U + 1U;
        }
        if (vram_arena == nullptr) fail("cannot allocate the VRAM expert arena: " + dev::last_error());
        device_allocations.push_back(vram_arena);
        vram_slot_count = slots;
        total_experts_count = total_experts;
        // Fast-path decode keeps a slice of the arena out of the tier LRU: it
        // is the prefetch pool that a captured token's cache maintenance
        // promotes into while the previous token runs. Promotions therefore
        // never displace a slot a queued token may still read (the LRU's own
        // admissions stay inside tiers_slot_count).
        fast_candidate = preload_enabled;
        hybrid_nvfp4 = true;
        for (int projection_index = 0; projection_index < 3; ++projection_index) {
            if (projection_encodings[projection_index] != flint::FlintTensorEncoding::Nvfp4) {
                fast_candidate = false;
                hybrid_nvfp4 = false;
            }
        }
        // The prefetch pool is a slice of the arena outside the tier LRU: the
        // fast path promotes experts the last two tokens both selected into it
        // while the next token runs. `STRATA_FLINT_PREFETCH_SLOTS` sizes it; 0
        // gives every slot to the resident quota instead (measured better in
        // hybrid decode, where the CPU already serves the RAM tier).
        std::size_t requested_pool = hybrid_requested ? 0U : kFastPoolSlots;
        if (const char* value = std::getenv("STRATA_FLINT_PREFETCH_SLOTS")) {
            if (!parse_env_uint(value, requested_pool) || requested_pool > 4096U)
                fail("STRATA_FLINT_PREFETCH_SLOTS must be an integer in 0..4096");
        }
        if (fast_candidate && slots > 4U * minimum_slots)
            fast_pool_slots = std::min<std::size_t>(requested_pool, slots / 8U);
        tiers_slot_count = vram_slot_count - fast_pool_slots;
        moe_layers.clear();
        moe_layers.reserve(static_cast<std::size_t>(checkpoint.moe_layers));
        for (int layer = 0; layer < layers_count; ++layer)
            if (!model.is_dense_layer(layer)) moe_layers.push_back(layer);
        if (static_cast<int>(moe_layers.size()) != checkpoint.moe_layers)
            fail("checkpoint MoE layer count disagrees with the dense-layer list");
        const auto layout = flint::FlintExpertCache::plan(
            tiers_slot_count, moe_layers.size(), static_cast<std::size_t>(top_k));
        if (layout.resident_per_layer * moe_layers.size() + layout.stream_slots !=
            tiers_slot_count)
            fail("VRAM expert cache partition does not cover the arena");
        if (layout.stream_slots < static_cast<std::size_t>(flint::kFlintTopK))
            fail("VRAM expert cache has fewer streaming slots than top-k");

        // RAM is sized after VRAM: the tiers are exclusive, so RAM only ever
        // needs to hold the experts the VRAM resident quota cannot. Without an
        // explicit budget, take everything MemAvailable offers above a 3 GiB
        // reserve, up to that remainder (more pinned memory would never be used).
        const std::uint64_t vram_resident =
            static_cast<std::uint64_t>(layout.resident_per_layer) * moe_layers.size();
        // The tiers are exclusive and the host path demotes a quota victim
        // into RAM before releasing the promoted expert's own RAM slot, so a
        // wave needs a little slack: with RAM filled to exactly the resident
        // set, that transient would evict another resident instead. The slack
        // is part of the same LRU, it just starts empty.
        const std::uint64_t ram_useful_slots =
            std::max<std::uint64_t>(total_experts > vram_resident ? total_experts - vram_resident : 0U,
                                    minimum_slots) +
            kRamSlackSlots;
        std::uint64_t host_bytes = cfg.host_expert_cache_bytes;
        const bool exact_host_budget = host_bytes != 0U;
        if (!exact_host_budget) {
            const std::uint64_t available_host = mem_available_bytes();
            const std::uint64_t keep = 3ULL << 30U;
            host_bytes = available_host > keep ? available_host - keep : 0U;
            if (host_bytes < minimum_slots * record_bytes)
                host_bytes = minimum_slots * record_bytes;
        } else if (host_bytes < minimum_slots * record_bytes) {
            fail("host_expert_cache_bytes is below the " + std::to_string(minimum_slots) +
                 "-slot working set (" + std::to_string(minimum_slots * record_bytes >> 20U) +
                 " MiB)");
        }
        const std::uint64_t wanted = std::min(host_bytes / record_bytes, ram_useful_slots);
        // Pinned memory is allocated in bounded chunks so a large budget does
        // not ask the driver for one huge contiguous block.
        const std::size_t chunk_slots =
            std::max<std::size_t>(1U, static_cast<std::size_t>((256ULL << 20U) / record_bytes));
        std::uint64_t made = 0;
        while (made < wanted) {
            const auto count = std::min<std::uint64_t>(chunk_slots, wanted - made);
            void* block = dev::host_alloc_pinned(static_cast<std::size_t>(count * record_bytes));
            if (block == nullptr) {
                if (made < minimum_slots)
                    fail("cannot pin the minimum host expert cache: " + dev::last_error());
                if (exact_host_budget)
                    fail("cannot pin the requested host expert cache (" +
                         std::to_string(made * record_bytes >> 20U) + " MiB of " +
                         std::to_string(wanted * record_bytes >> 20U) + " MiB): " +
                         dev::last_error());
                log("pinned host expert cache stopped early after " +
                    std::to_string(made * record_bytes >> 20U) + " MiB: " + dev::last_error());
                break;
            }
            pinned_allocations.push_back(block);
            for (std::uint64_t slot = 0; slot < count; ++slot)
                ram_slots.push_back(static_cast<std::uint8_t*>(block) + slot * record_bytes);
            made += count;
        }
        ram_pending.assign(ram_slots.size(), 0U);
        tiers.configure(tiers_slot_count, ram_slots.size(),
                        static_cast<std::size_t>(layers_count),
                        static_cast<std::size_t>(top_k), moe_layers);

        const unsigned threads = std::min(6U, std::max(1U, cfg.io_threads));
        io_pool = std::make_unique<IoPool>(threads);
        bounce_bytes = static_cast<std::size_t>(
            std::max(projection_sizes[0],
                     std::max(projection_sizes[1], projection_sizes[2]))) +
                       8192U;
        // One read in flight per slot a single wave can map, so a wave's NVMe
        // misses are read in parallel into distinct scratch buffers.
        wave_capacity = std::max<std::size_t>(
            1U, std::min<std::size_t>(layout.resident_per_layer + layout.stream_slots,
                                      static_cast<std::size_t>(flint::kFlintExpertLimit)));
        for (std::size_t i = 0; i < wave_capacity; ++i) {
            void* pointer = nullptr;
            if (::posix_memalign(&pointer, 4096U, bounce_bytes) != 0 || pointer == nullptr)
                fail("cannot allocate an aligned NVMe bounce buffer");
            bounce.push_back(static_cast<std::uint8_t*>(pointer));
        }
        if (preload_enabled && layout.resident_per_layer > 0U) {
            preload_staging_bytes = static_cast<std::size_t>(layout.resident_per_layer) * record_bytes;
            preload_staging =
                static_cast<std::uint8_t*>(palloc(preload_staging_bytes, "preload staging"));
        }
        log("expert tiers: VRAM " + std::to_string(vram_slot_count) + " slots (" +
            std::to_string((vram_slot_count * record_bytes) >> 20U) + " MiB: quota " +
            std::to_string(layout.resident_per_layer) + "/layer x " +
            std::to_string(moe_layers.size()) + " MoE = " +
            std::to_string(layout.resident_per_layer * moe_layers.size()) +
            " resident + " + std::to_string(layout.stream_slots) +
            " streaming; " +
            (layout.resident_per_layer >= flint::kFlintTopK ? "all selected ranks resident"
                                                            : "selected ranks overflow to stream") +
            "), RAM " + std::to_string(ram_slots.size()) + " slots (" +
            std::to_string((ram_slots.size() * record_bytes) >> 20U) + " MiB) of " +
            std::to_string(total_experts) + " experts (" +
            std::to_string(checkpoint.total_expert_bytes >> 30U) +
            " GiB on NVMe); tiers exclusive (VRAM promotion frees RAM, quota eviction demotes)");
    }

    void reset() {
        for (auto& entry : layers) {
            const auto bytes = static_cast<std::size_t>(entry.capacity) *
                               static_cast<std::size_t>(kv_heads * head_dim) * sizeof(std::uint16_t);
            dev::memset_async(entry.k_cache, 0, bytes, stream);
            dev::memset_async(entry.v_cache, 0, bytes, stream);
        }
        // The split-KV fold's completion counters sit past the partials and are
        // reset by every launch; clearing them here starts each sequence from a
        // known state even if an earlier run aborted mid-attention.
        dev::memset_async(attention_scratch, 0,
                          static_cast<std::size_t>(kv_heads) * sizeof(unsigned), stream);
        if (!dev::stream_synchronize(stream)) fail("reset failed: " + dev::last_error());
        sequence.clear();
        fast_have_routes = false;
        std::string error;
        if (!dev::check(error)) fail("CUDA: " + error);
    }

    // A failed forward may leave a partially read RAM slot or a partially
    // uploaded VRAM slot mapped to an expert key. The caches are pure caches,
    // so the safe recovery is to forget every entry.
    void invalidate_expert_caches() {
        if (stream != nullptr) dev::stream_synchronize(stream);
        if (hybrid_pool) hybrid_pool->end_burst();
        tiers.reset();
        ram_pending.assign(ram_slots.size(), 0U);
        // Residency is gone, so the captured token graph has no valid table to
        // read; fall back to the host-driven path rather than run off stale
        // pointers.
        if (fast_enabled) {
            fast_enabled = false;
            fast_have_routes = false;
            pool.assign(pool.size(), PoolSlot{});
            pool_index.clear();
            pending_flips.clear();
            log("fast decode path disabled after a cache reset");
        }
    }

    // --------------------------------------------------------------- NVMe --
    void read_tensor(const flint::FlintTensorRef& reference, std::uint8_t* destination,
                     std::uint8_t* scratch) {
        const int direct = direct_fds[static_cast<std::size_t>(reference.shard)].load(
            std::memory_order_relaxed);
        if (direct >= 0) {
            const std::uint64_t aligned_begin = reference.offset & ~4095ULL;
            const std::uint64_t aligned_end = (reference.offset + reference.bytes + 4095ULL) & ~4095ULL;
            const auto span = static_cast<std::size_t>(aligned_end - aligned_begin);
            if (span <= bounce_bytes) {
                std::size_t done = 0;
                bool failed = false;
                while (done < span) {
                    const auto count = ::pread(direct, scratch + done, span - done,
                                               static_cast<off_t>(aligned_begin + done));
                    if (count < 0) {
                        if (errno == EINTR) continue;
                        failed = true;
                        break;
                    }
                    if (count == 0) break;
                    done += static_cast<std::size_t>(count);
                    // A short O_DIRECT read means EOF; resuming at a
                    // non-block-aligned offset would be invalid.
                    if (done < span) break;
                }
                const auto delta = static_cast<std::size_t>(reference.offset - aligned_begin);
                if (!failed && done >= delta + reference.bytes) {
                    std::memcpy(destination, scratch + delta,
                                static_cast<std::size_t>(reference.bytes));
                    return;
                }
                // The filesystem refused the aligned read; use buffered reads
                // for this shard from now on. Retire the descriptor instead of
                // closing it, because another IO thread may still be inside a
                // pread on it.
                std::lock_guard<std::mutex> lock(direct_mutex);
                const int current =
                    direct_fds[static_cast<std::size_t>(reference.shard)].load();
                if (current >= 0) {
                    retired_direct_fds.push_back(current);
                    direct_fds[static_cast<std::size_t>(reference.shard)].store(-1);
                }
            }
        }
        pread_all(fds[static_cast<std::size_t>(reference.shard)], destination, reference.bytes,
                  reference.offset);
    }

    void read_expert(int layer, int expert, std::uint8_t* slot, std::uint8_t* scratch) {
        const auto& record =
            checkpoint.experts[static_cast<std::size_t>(layer) * experts + expert];
        for (int projection_index = 0; projection_index < 3; ++projection_index) {
            read_tensor(record.projections[projection_index],
                        slot + projection_bytes[projection_index], scratch);
        }
    }

    // The RAM record and the VRAM arena use the same three-projection layout,
    // so one copy moves the whole expert.
    void upload_expert(int ram_slot, int vram_slot) {
        if (ram_slot < 0 || vram_slot < 0)
            fail("routed-expert upload has no source or destination slot");
        auto* destination = vram_arena + static_cast<std::size_t>(vram_slot) * record_bytes;
        const auto* source = ram_slots[static_cast<std::size_t>(ram_slot)];
        if (!dev::copy_h2d(destination, source, static_cast<std::size_t>(record_bytes), stream))
            fail("expert upload failed: " + dev::last_error());
        // The slot stays copy-pending: a later host write into it must
        // synchronize the stream first (see run_moe).
        ram_pending[static_cast<std::size_t>(ram_slot)] = 1U;
    }

    // ---------------------------------------------------------- fast path --
    // Rebuilds the host mirror of the device residency table from the tier
    // cache, then re-applies the prefetch pool on top. Called after prefill,
    // which runs on the host-driven path and can move experts between tiers.
    [[nodiscard]] std::size_t refresh_fast_table() {
        std::size_t missing = 0U;
        for (int layer = 0; layer < layers_count; ++layer) {
            if (model.is_dense_layer(layer)) continue;
            for (int expert = 0; expert < experts; ++expert) {
                const auto& record = checkpoint.experts[
                    static_cast<std::size_t>(layer) * static_cast<std::size_t>(experts) + expert];
                auto& entry = weight_shadow[static_cast<std::size_t>(layer) *
                                                static_cast<std::size_t>(experts) +
                                            static_cast<std::size_t>(expert)];
                const int vram = tiers.slot_of(layer, static_cast<std::uint32_t>(expert));
                const int ram = tiers.ram_slot_of(layer, static_cast<std::uint32_t>(expert));
                std::uint8_t tier = dev::kTierNone;
                const void* base = nullptr;
                if (vram >= 0) {
                    base = vram_arena + static_cast<std::size_t>(vram) * record_bytes;
                    tier = dev::kTierVram;
                } else if (ram >= 0) {
                    base = ram_device[static_cast<std::size_t>(ram)];
                    tier = dev::kTierRam;
                }
                if (base == nullptr) {
                    entry = dev::ExpertWeights{};
                    tier_shadow[static_cast<std::size_t>(layer) *
                                    static_cast<std::size_t>(experts) +
                                static_cast<std::size_t>(expert)] = dev::kTierNone;
                    ++missing;
                    continue;
                }
                entry.gate = static_cast<const std::uint8_t*>(base) + projection_bytes[0];
                entry.up = static_cast<const std::uint8_t*>(base) + projection_bytes[1];
                entry.down = static_cast<const std::uint8_t*>(base) + projection_bytes[2];
                entry.gate_scale = record.projections[0].global_scale;
                entry.up_scale = record.projections[1].global_scale;
                entry.down_scale = record.projections[2].global_scale;
                tier_shadow[static_cast<std::size_t>(layer) * static_cast<std::size_t>(experts) +
                            static_cast<std::size_t>(expert)] = tier;
            }
        }
        // The pool's contents stay authoritative: a promoted expert keeps its
        // RAM copy, so it is still RAM-tier in the cache above.
        for (std::size_t index = 0; index < pool.size(); ++index) {
            const auto& slot = pool[index];
            if (slot.key < 0 || !slot.live) continue;
            const std::size_t layer = static_cast<std::size_t>(slot.key) /
                                      static_cast<std::size_t>(flint::kFlintCacheStreamStride);
            const std::size_t expert = static_cast<std::size_t>(slot.key) %
                                       static_cast<std::size_t>(flint::kFlintCacheStreamStride);
            if (layer >= static_cast<std::size_t>(layers_count) || expert >= static_cast<std::size_t>(experts))
                continue;
            const void* base = vram_arena + (tiers_slot_count + index) * record_bytes;
            auto& entry = weight_shadow[layer * static_cast<std::size_t>(experts) + expert];
            entry.gate = static_cast<const std::uint8_t*>(base) + projection_bytes[0];
            entry.up = static_cast<const std::uint8_t*>(base) + projection_bytes[1];
            entry.down = static_cast<const std::uint8_t*>(base) + projection_bytes[2];
            tier_shadow[layer * static_cast<std::size_t>(experts) + expert] = dev::kTierVram;
        }
        fast_table_dirty = true;
        return missing;
    }

    // True when every MoE expert has a device-readable record, which is the
    // fast path's precondition. Prefill runs the host tier policy and can leave
    // an expert with neither a VRAM slot nor a RAM copy; the host path repairs
    // that as it streams, so the fast path waits for a turn where it holds.
    [[nodiscard]] bool fast_residency_complete() const {
        for (const int layer : moe_layers)
            for (int expert = 0; expert < experts; ++expert)
                if (tiers.tier(layer, static_cast<std::uint32_t>(expert)) ==
                    flint::ResidencyTier::None)
                    return false;
        return true;
    }

    void upload_fast_table() {
        const auto weights_bytes = weight_shadow.size() * sizeof(dev::ExpertWeights);
        if (!dev::copy_h2d(weight_table, weight_shadow.data(), weights_bytes, stream) ||
            !dev::copy_h2d(tier_table, tier_shadow.data(), tier_shadow.size(), stream))
            fail("fast residency table upload failed: " + dev::last_error());
        profile.add_copy(static_cast<std::uint64_t>(weights_bytes + tier_shadow.size()));
        profile.count_launch(ProfileSlot::Copy, 2U);
        fast_table_dirty = false;
    }

    // ------------------------------------------------------- hybrid decode --
    // Builds the per-MoE-layer mailboxes that let the CPU answer a captured
    // token's publishes. The pool and the knobs are set up by
    // configure_hybrid(); this runs once the fast path is confirmed.
    void setup_hybrid() {
        if (!hybrid_requested || hybrid_pool == nullptr) return;
        if (!hybrid_nvfp4) {
            log("hybrid decode off: routed-expert records are not NVFP4");
            return;
        }
        const auto isa = hybrid_pool->isa();
        const auto moe_count = static_cast<std::size_t>(moe_layers.size());
        if (moe_count == 0U || moe_count > dev::kHybridTagStride) {
            log("hybrid decode off: " + std::to_string(moe_count) +
                " MoE layers do not fit the handshake tag space");
            return;
        }
        const std::size_t mailbox_bytes =
            moe_count * static_cast<std::size_t>(hidden) * sizeof(float);
        hybrid_slots_host = static_cast<dev::HybridSlot*>(
            palloc(moe_count * sizeof(dev::HybridSlot), "hybrid slots"));
        std::memset(hybrid_slots_host, 0, moe_count * sizeof(dev::HybridSlot));
        hybrid_x_host = static_cast<float*>(palloc(mailbox_bytes, "hybrid x mailbox"));
        hybrid_out_host = static_cast<float*>(palloc(mailbox_bytes, "hybrid out mailbox"));
        std::memset(hybrid_out_host, 0, mailbox_bytes);
        hybrid_epoch_host = static_cast<unsigned*>(palloc(64U, "hybrid epoch"));
        hybrid_timeout_host = static_cast<unsigned*>(palloc(64U, "hybrid timeout"));
        *hybrid_epoch_host = 0U;
        *hybrid_timeout_host = 0U;
        hybrid_slots_device =
            static_cast<dev::HybridSlot*>(dev::host_device_pointer(hybrid_slots_host));
        hybrid_x_device = static_cast<float*>(dev::host_device_pointer(hybrid_x_host));
        hybrid_out_device = static_cast<float*>(dev::host_device_pointer(hybrid_out_host));
        hybrid_epoch_device = static_cast<unsigned*>(dev::host_device_pointer(hybrid_epoch_host));
        hybrid_timeout_device =
            static_cast<unsigned*>(dev::host_device_pointer(hybrid_timeout_host));
        if (hybrid_slots_device == nullptr || hybrid_x_device == nullptr ||
            hybrid_out_device == nullptr || hybrid_epoch_device == nullptr ||
            hybrid_timeout_device == nullptr)
            fail("hybrid decode mailboxes are not device-visible: " + dev::last_error());
        hybrid_gpu_selected = dalloc_t<dev::ExpertWeights>(
            static_cast<std::size_t>(layers_count) * static_cast<std::size_t>(top_k),
            "hybrid gpu selected");
        moe_ordinal.assign(static_cast<std::size_t>(layers_count), -1);
        for (std::size_t index = 0; index < moe_count; ++index)
            moe_ordinal[static_cast<std::size_t>(moe_layers[index])] = static_cast<int>(index);
        hybrid_enabled = true;
        log(std::string("hybrid decode on: ") + std::to_string(hybrid_threads) + " CPU threads (" +
            flint::cpu::isa_name(isa) + "), RAM-tier experts computed on the CPU");
    }

    // The host half of one MoE layer's handshake: acquire the GPU's publish,
    // build the on-host ranks' ExpertViews from the residency mirror (stable
    // for the whole token: the fast path only moves experts between tokens)
    // and compute their contribution.
    void serve_hybrid_layer(unsigned tag, int layer_index) {
        auto& slot = hybrid_slots_host[tag];
        const unsigned seq = *hybrid_epoch_host * dev::kHybridTagStride + tag;
        const auto wait_start = Clock::now();
        while (hybrid_load_acquire(&slot.ready) != seq) {
            if (hybrid_load_acquire(hybrid_timeout_host) != 0U)
                fail("hybrid decode: the GPU gave up on layer tag " + std::to_string(tag) +
                     " before the CPU replied");
            if (seconds_since(wait_start) > kHybridHostWaitSeconds)
                fail("hybrid decode: the CPU waited over " +
                     std::to_string(static_cast<int>(kHybridHostWaitSeconds)) +
                     " s for layer tag " + std::to_string(tag));
            host_pause();
        }
        hybrid_wait_seconds += seconds_since(wait_start);
        // `ready` was the acquire: ids/weights/on_host/count and the published
        // x are now visible.
        const int count = slot.count;
        int used = 0;
        flint::cpu::ExpertView views[dev::kRouteRankLimit];
        float weights[dev::kRouteRankLimit];
        for (int rank = 0; rank < top_k; ++rank) {
            if (slot.on_host[rank] == 0U) continue;
            const int expert = slot.ids[rank];
            if (expert < 0 || expert >= experts)
                fail("hybrid decode: layer tag " + std::to_string(tag) + " published expert " +
                     std::to_string(expert));
            const int ram = tiers.ram_slot_of(layer_index, static_cast<std::uint32_t>(expert));
            if (ram < 0)
                fail("hybrid decode: expert " + std::to_string(expert) + " of layer " +
                     std::to_string(layer_index) + " is RAM-tier but has no RAM record");
            const auto& record = checkpoint.experts[
                static_cast<std::size_t>(layer_index) * static_cast<std::size_t>(experts) +
                static_cast<std::size_t>(expert)];
            const auto* base = ram_slots[static_cast<std::size_t>(ram)];
            auto& view = views[used];
            view.gate = base + projection_bytes[0];
            view.up = base + projection_bytes[1];
            view.down = base + projection_bytes[2];
            view.gate_scale = record.projections[0].global_scale;
            view.up_scale = record.projections[1].global_scale;
            view.down_scale = record.projections[2].global_scale;
            weights[used] = slot.weights[rank];
            ++used;
        }
        if (used != count)
            fail("hybrid decode: layer tag " + std::to_string(tag) + " published count " +
                 std::to_string(count) + " but " + std::to_string(used) + " on_host ranks");
        const auto compute_start = Clock::now();
        hybrid_pool->run(hybrid_x_host + static_cast<std::size_t>(tag) * hidden, views, weights,
                         used, hybrid_out_host + static_cast<std::size_t>(tag) * hidden);
        hybrid_cpu_seconds += seconds_since(compute_start);
        hybrid_ram_ranks += static_cast<std::uint64_t>(used);
        hybrid_store_release(&slot.done, seq);
    }

    void serve_hybrid_token() {
        for (std::size_t index = 0; index < moe_layers.size(); ++index)
            serve_hybrid_layer(static_cast<unsigned>(index), moe_layers[index]);
    }

    // Everything a decode token needs, captured once. Per-token values are read
    // from device memory (token id, position) or from the residency table, so
    // replaying the graph is exactly a decode loop.
    // One fast decode token's kernels, in order. Captured once into
    // token_graph; also used uncaptured (STRATA_FLINT_FAST_GRAPH=0) so a
    // rejected or failing call can be located per operation.
    void enqueue_fast_token(bool counting, bool marks) {
        std::array<std::uint64_t, static_cast<std::size_t>(ProfileSlot::Count)> launches{};
        auto count = [&](ProfileSlot slot, std::uint64_t copies = 1U) {
            if (counting) launches[static_cast<std::size_t>(slot)] += copies;
        };
        const int* token = fast_scalars;
        const int* position = fast_scalars + 1;
        // Debug only (STRATA_FLINT_FAST_CHECK=1): drain and report after every
        // operation, so an asynchronous fault names the call that caused it.
        const auto op = [&](const char* name) {
            if (!fast_check) return;
            std::string error;
            if (!dev::stream_synchronize(stream))
                fail(std::string("fast token operation ") + name + ": " + dev::last_error());
            if (!dev::check(error))
                fail(std::string("fast token operation ") + name + ": " + error);
        };

        if (marks) profile.mark(ProfileSlot::Norms);
        dev::embedding_token(embed_table, vocab, token, hidden, x, stream);
        count(ProfileSlot::Norms);
        op("embedding_token");
        if (marks) profile.mark(ProfileSlot::Router);
        dev::memset_async(fast_substitutions, 0,
                          static_cast<std::size_t>(layers_count) * sizeof(unsigned), stream);
        count(ProfileSlot::Router);
        op("substitution clear");

        for (int layer_index = 0; layer_index < layers_count; ++layer_index) {
            auto& entry = layers[static_cast<std::size_t>(layer_index)];
            dev::rms_norm(x, normed, entry.input_norm, 1, hidden, eps, stream);
            if (marks) profile.mark(ProfileSlot::Attention);
            {
                const dev::Linear weights[3] = {entry.q, entry.k, entry.v};
                float* outputs[3] = {q, k, v};
                dev::linear_group(weights, outputs, 3, normed, stream);
            }
            op("input norm + qkv");
            // Q/K norm, RoPE and the K/V ring append in one launch, then the
            // attention half: bit-identical to rms_norm(q) + rms_norm(k) +
            // rope + attention_position (attention_prep_position's contract)
            // with half the launches, and it reads the position from device
            // memory, so the captured graph stays valid.
            dev::attention_prep_position(q, k, v, entry.q_norm, entry.k_norm, eps,
                                         entry.rope ? rope_theta : 0.0F, entry.k_cache,
                                         entry.v_cache, heads, kv_heads, head_dim, position,
                                         entry.capacity, stream);
            dev::attention_cached_position(q, entry.sinks, entry.k_cache, entry.v_cache, heads,
                                           kv_heads, head_dim, position, entry.capacity,
                                           entry.window, attention_out, attention_scratch,
                                           stream);
            op("qk norm + rope + attention");
            // y = x + W a in one launch: fmaf(1, p, x) is p + x with a single
            // rounding, so this is exactly linear() then add_scaled(1.0F).
            dev::linear_add(entry.o, attention_out, x, stream);
            count(ProfileSlot::Attention, 4U);
            op("o projection + residual");
            if (marks) profile.mark(ProfileSlot::Norms);
            dev::rms_norm(x, normed, entry.post_norm, 1, hidden, eps, stream);
            count(ProfileSlot::Norms, 2U);
            op("post norm");
            if (entry.dense) {
                if (marks) profile.mark(ProfileSlot::Dense);
                {
                    const dev::Linear weights[2] = {entry.dense_gate, entry.dense_up};
                    float* outputs[2] = {dense_gate, dense_up};
                    dev::linear_group(weights, outputs, 2, normed, stream);
                }
                dev::silu_mul(dense_gate, dense_up, dense_mid, dense_intermediate, stream);
                dev::linear_add(entry.dense_down, dense_mid, x, stream);
                count(ProfileSlot::Dense, 3U);
                op("dense mlp");
                continue;
            }
            if (marks) profile.mark(ProfileSlot::Router);
            dev::linear(entry.router, normed, router_logits, stream);
            op("router projection");
            dev::RoutePlan plan;
            plan.experts = experts;
            plan.candidates = candidate_count;
            plan.top_k = top_k;
            plan.substitution = static_cast<std::uint8_t>(substitution_mode);
            plan.protect_ranks = static_cast<int>(substitute_protect);
            plan.tiers = tier_table + static_cast<std::size_t>(layer_index) *
                                         static_cast<std::size_t>(experts);
            plan.table = weight_table + static_cast<std::size_t>(layer_index) *
                                            static_cast<std::size_t>(experts);
            plan.ids = fast_ids + static_cast<std::size_t>(layer_index) * top_k;
            plan.weights = fast_weights + static_cast<std::size_t>(layer_index) * top_k;
            plan.selected = fast_selected + static_cast<std::size_t>(layer_index) * top_k;
            plan.substitutions = fast_substitutions + layer_index;
            plan.usage = nullptr;
            dev::route_experts(router_logits, plan, stream);
            count(ProfileSlot::Router, 2U);
            op("route_experts");
            if (fast_check) {
                dev::ExpertWeights check_selected[flint::kFlintTopK];
                int check_ids[flint::kFlintTopK];
                if (!dev::copy_d2h(check_selected, plan.selected, sizeof(check_selected), stream) ||
                    !dev::copy_d2h(check_ids, plan.ids, sizeof(check_ids), stream) ||
                    !dev::stream_synchronize(stream))
                    fail("fast debug readback failed");
                for (int rank = 0; rank < top_k; ++rank)
                    std::fprintf(
                        stderr,
                        "[flint debug] L%d r%d id=%d gate=%p in_vram=%d tiers=%u\n",
                        layer_index, rank, check_ids[rank], check_selected[rank].gate,
                        (static_cast<const std::uint8_t*>(check_selected[rank].gate) >= vram_arena &&
                         static_cast<const std::uint8_t*>(check_selected[rank].gate) <
                             vram_arena + vram_slot_count * record_bytes)
                            ? 1
                            : 0,
                        static_cast<unsigned>(tier_shadow[static_cast<std::size_t>(layer_index) *
                                                             static_cast<std::size_t>(experts) +
                                                         static_cast<std::size_t>(check_ids[rank])]));
            }

            const auto kind = weight_kind(projection_encodings[0]);
            const int hybrid_tag = hybrid_enabled ? moe_ordinal[static_cast<std::size_t>(layer_index)] : -1;
            if (hybrid_enabled) {
                // Publish this layer's routing and FFN input to the CPU, and
                // null every RAM-tier rank in the GPU's copy of the selection.
                dev::hybrid_publish(normed, hidden, plan.ids, plan.weights, plan.selected,
                                    plan.tiers, top_k,
                                    hybrid_gpu_selected +
                                        static_cast<std::size_t>(layer_index) * top_k,
                                    hybrid_slots_device + hybrid_tag,
                                    hybrid_x_device + static_cast<std::size_t>(hybrid_tag) * hidden,
                                    hybrid_epoch_device, static_cast<unsigned>(hybrid_tag), stream);
                count(ProfileSlot::Router);
                op("hybrid publish");
            }
            if (marks) profile.mark(ProfileSlot::Dense);
            dev::moe_gate_up(normed, mlp_table + layer_index, 1, hidden, shared_intermediate,
                             mlp_kind[static_cast<std::size_t>(layer_index)], fast_shared_mid,
                             stream);
            op("shared moe_gate_up");
            dev::linear(entry.shared_down, fast_shared_mid, fast_shared_out, stream);
            count(ProfileSlot::Dense, 2U);
            op("shared down");
            if (marks) profile.mark(ProfileSlot::Routed);
            const dev::ExpertWeights* routed_selected =
                hybrid_enabled
                    ? hybrid_gpu_selected + static_cast<std::size_t>(layer_index) * top_k
                    : plan.selected;
            dev::moe_gate_up(normed, routed_selected, top_k, hidden, moe_intermediate, kind,
                             fast_routed_mid, stream);
            op(("routed moe_gate_up L" + std::to_string(layer_index)).c_str());
            dev::moe_down_combine(fast_routed_mid, routed_selected, plan.weights, top_k,
                                  moe_intermediate, hidden, kind, fast_shared_out, x, stream);
            count(ProfileSlot::Routed, 2U);
            op("routed moe_down_combine");
            if (hybrid_enabled) {
                // Uncaptured tokens are served here, one layer at a time, while
                // the GPU runs this layer's shared and VRAM-tier experts. Serving
                // after the whole enqueue instead would stall it: the GPU spins
                // at the first await while the host is still launching, and
                // once the launch queue fills the host blocks too.
                if (hybrid_inline)
                    serve_hybrid_layer(static_cast<unsigned>(hybrid_tag), layer_index);
                // The CPU's routed contribution joins x before the next layer.
                dev::hybrid_await_add(
                    hybrid_slots_device + hybrid_tag,
                    hybrid_out_device + static_cast<std::size_t>(hybrid_tag) * hidden,
                    hybrid_epoch_device, static_cast<unsigned>(hybrid_tag), x, hidden,
                    hybrid_timeout_device, stream);
                count(ProfileSlot::Routed);
                op("hybrid await");
            }
        }

        if (marks) profile.mark(ProfileSlot::LmHead);
        dev::rms_norm(x, normed, final_norm, 1, hidden, eps, stream);
        dev::linear(lm_head, normed, logits_device, stream);
        dev::copy_d2h(logits_host, logits_device,
                      static_cast<std::size_t>(vocab) * sizeof(float), stream);
        dev::copy_d2h(fast_ids_host, fast_ids,
                      static_cast<std::size_t>(layers_count * top_k) * sizeof(int), stream);
        dev::copy_d2h(fast_substitutions_host, fast_substitutions,
                      static_cast<std::size_t>(layers_count) * sizeof(unsigned), stream);
        count(ProfileSlot::LmHead, 5U);
        op("lm_head + readbacks");
        if (counting) fast_capture_launches = launches;
    }

    bool capture_fast_graph() {
        fast_scalars_host[0] = 0;
        fast_scalars_host[1] = 0;
        token_graph = dev::graph_capture_begin(stream);
        if (token_graph == nullptr) return false;
        enqueue_fast_token(true, false);
        return dev::graph_capture_end(token_graph);
    }

    void setup_fast_path() {
        // The prefetch pool is optional (0 slots is a valid measured setting);
        // what the fast path needs is a covered preload and NVFP4 records.
        if (!fast_candidate || !preload_enabled) return;
        std::uint64_t fast_env = 1U;
        if (const char* value = std::getenv("STRATA_FLINT_FAST")) {
            if (!parse_env_uint(value, fast_env) || fast_env > 1U)
                fail("STRATA_FLINT_FAST must be 0 (host path) or 1");
            if (fast_env == 0U) {
                log("fast decode path off (STRATA_FLINT_FAST=0): host-driven path");
                return;
            }
        }
        for (int projection_index = 0; projection_index < 3; ++projection_index)
            if (projection_encodings[projection_index] != flint::FlintTensorEncoding::Nvfp4) return;
        for (const int layer : moe_layers) {
            for (int expert = 0; expert < experts; ++expert) {
                if (tiers.tier(layer, static_cast<std::uint32_t>(expert)) ==
                    flint::ResidencyTier::None) {
                    log("fast decode path off: expert " + std::to_string(expert) + " of layer " +
                        std::to_string(layer) + " is not resident (preload did not cover it)");
                    return;
                }
            }
        }
        ram_device.assign(ram_slots.size(), nullptr);
        for (std::size_t index = 0; index < ram_slots.size(); ++index) {
            ram_device[index] = dev::host_device_pointer(ram_slots[index]);
            if (ram_device[index] == nullptr)
                fail("pinned expert memory is not device-visible");
        }
        std::uint64_t capture_env = 1U;
        if (const char* value = std::getenv("STRATA_FLINT_FAST_GRAPH")) {
            if (!parse_env_uint(value, capture_env) || capture_env > 1U)
                fail("STRATA_FLINT_FAST_GRAPH must be 0 (uncaptured) or 1");
        }
        if (const char* value = std::getenv("STRATA_FLINT_FAST_CHECK")) {
            std::uint64_t parsed = 0;
            if (!parse_env_uint(value, parsed) || parsed > 1U)
                fail("STRATA_FLINT_FAST_CHECK must be 0 or 1");
            fast_check = parsed != 0U;
        }
        copy_stream = dev::stream_create();
        if (copy_stream == nullptr) {
            log("fast decode path off: cannot create the copy stream");
            return;
        }
        copy_batch_event = dev::event_create();
        if (copy_batch_event == nullptr) {
            log("fast decode path off: cannot create the copy event");
            return;
        }
        weight_table = dalloc_t<dev::ExpertWeights>(
            static_cast<std::size_t>(layers_count) * static_cast<std::size_t>(experts),
            "fast weight table");
        mlp_table = dalloc_t<dev::ExpertWeights>(static_cast<std::size_t>(layers_count),
                                                 "fast mlp table");
        tier_table = dalloc_t<std::uint8_t>(
            static_cast<std::size_t>(layers_count) * static_cast<std::size_t>(experts),
            "fast tier table");
        fast_selected = dalloc_t<dev::ExpertWeights>(
            static_cast<std::size_t>(layers_count) * static_cast<std::size_t>(top_k),
            "fast selected weights");
        fast_weights = dalloc_t<float>(
            static_cast<std::size_t>(layers_count) * static_cast<std::size_t>(top_k),
            "fast route weights");
        fast_ids = dalloc_t<int>(
            static_cast<std::size_t>(layers_count) * static_cast<std::size_t>(top_k),
            "fast route ids");
        fast_substitutions = dalloc_t<unsigned>(static_cast<std::size_t>(layers_count),
                                                "fast substitution counters");
        fast_ids_host = static_cast<int*>(
            palloc(static_cast<std::size_t>(layers_count) * static_cast<std::size_t>(top_k) *
                       sizeof(int),
                   "fast route ids host"));
        fast_substitutions_host = static_cast<unsigned*>(
            palloc(static_cast<std::size_t>(layers_count) * sizeof(unsigned),
                   "fast substitution counters host"));
        fast_scalars_host = static_cast<int*>(palloc(2U * sizeof(int), "fast scalars"));
        fast_scalars = static_cast<int*>(dev::host_device_pointer(fast_scalars_host));
        fast_routed_mid = dalloc_t<float>(
            static_cast<std::size_t>(top_k) * static_cast<std::size_t>(moe_intermediate),
            "fast routed mid");
        fast_shared_mid = dalloc_t<float>(static_cast<std::size_t>(shared_intermediate),
                                          "fast shared mid");
        fast_shared_out = dalloc_t<float>(static_cast<std::size_t>(hidden), "fast shared out");

        pool.assign(fast_pool_slots, PoolSlot{});
        pool_index.clear();
        pool_index.reserve(fast_pool_slots * 2U);
        weight_shadow.assign(static_cast<std::size_t>(layers_count) *
                                 static_cast<std::size_t>(experts),
                             dev::ExpertWeights{});
        tier_shadow.assign(static_cast<std::size_t>(layers_count) *
                               static_cast<std::size_t>(experts),
                           0U);
        tier_snapshot.assign(tier_shadow.size(), 0U);
        fast_previous_ids.assign(
            static_cast<std::size_t>(layers_count) * static_cast<std::size_t>(top_k), -1);
        mlp_shadow.assign(static_cast<std::size_t>(layers_count), dev::ExpertWeights{});
        mlp_kind.assign(static_cast<std::size_t>(layers_count), dev::WeightKind::Nvfp4);
        for (int layer_index = 0; layer_index < layers_count; ++layer_index) {
            auto& entry = layers[static_cast<std::size_t>(layer_index)];
            dev::ExpertWeights& mlp = mlp_shadow[static_cast<std::size_t>(layer_index)];
            const dev::Linear* gate = entry.dense ? &entry.dense_gate : &entry.shared_gate;
            const dev::Linear* up = entry.dense ? &entry.dense_up : &entry.shared_up;
            const dev::Linear* down = entry.dense ? &entry.dense_down : &entry.shared_down;
            if (gate->kind != up->kind || gate->kind != down->kind) {
                log("fast decode path off: mixed projection encodings in one MLP");
                return;
            }
            mlp_kind[static_cast<std::size_t>(layer_index)] = gate->kind;
            mlp.gate = gate->weight;
            mlp.up = up->weight;
            mlp.down = down->weight;
            mlp.gate_scale = gate->global_scale;
            mlp.up_scale = up->global_scale;
            mlp.down_scale = down->global_scale;
        }
        // Per-layer MLP entries (shared expert or dense MLP) never move.
        if (!dev::copy_h2d(mlp_table, mlp_shadow.data(),
                           mlp_shadow.size() * sizeof(dev::ExpertWeights), stream) ||
            !dev::stream_synchronize(stream))
            fail("fast MLP table upload failed: " + dev::last_error());
        if (refresh_fast_table() != 0U) {
            log("fast decode path off: preload did not leave every expert resident");
            return;
        }
        upload_fast_table();
        if (!sync_stream()) fail("fast residency table upload failed: " + dev::last_error());
        // Hybrid decode's mailboxes must exist before the token graph is
        // captured: the captured sequence publishes and awaits through them.
        setup_hybrid();
        // Without a captured graph the host enqueues layer by layer, so it
        // serves each hybrid layer inside the enqueue (STRATA_FLINT_FAST_CHECK=1
        // additionally needs this: it drains after every op, and capture
        // forbids that).
        const bool capture_forced_off = hybrid_enabled && fast_check && capture_env != 0U;
        if (capture_forced_off) {
            capture_env = 0U;
            log("fast decode path: token graph capture disabled (STRATA_FLINT_FAST_CHECK=1 "
                "drains after every op)");
        }
        if (hybrid_enabled && capture_env == 0U) hybrid_inline = true;
        if (capture_env == 0U) {
            if (!capture_forced_off)
                log("fast decode path: token graph capture disabled (STRATA_FLINT_FAST_GRAPH=0)");
        } else if (!capture_fast_graph()) {
            log("fast decode path off: graph capture failed: " + dev::last_error());
            dev::graph_destroy(token_graph);
            token_graph = nullptr;
            return;
        }
        fast_enabled = true;
        log(std::string("fast decode path on: ") +
            (token_graph != nullptr ? "one captured token graph" : "uncaptured token sequence") +
            ", device routing, fused expert FFN, prefetch pool " +
            std::to_string(fast_pool_slots) + " slots");
    }

    // Counts the previous token's routing against the residency snapshot it ran
    // with, and measures how well the previous token's selection predicted this
    // one's.
    void classify_fast_routes() {
        auto& metrics = *active_metrics;
        std::vector<std::uint64_t>& previous = fast_prev_selection;
        // `previous` is the set the last token used (what prefetch predicted),
        // `current` the set it actually used now.
        previous.assign(static_cast<std::size_t>(layers_count) * 4U, 0U);
        std::vector<std::uint64_t>& current = fast_current_selection;
        current.assign(static_cast<std::size_t>(layers_count) * 4U, 0U);
        const auto mask = [](std::vector<std::uint64_t>& bits, int layer, int expert) {
            bits[static_cast<std::size_t>(layer) * 4U + static_cast<std::size_t>(expert >> 6)] |=
                1ULL << static_cast<unsigned>(expert & 63);
        };
        const auto contains = [](const std::vector<std::uint64_t>& bits, int layer, int expert) {
            return (bits[static_cast<std::size_t>(layer) * 4U +
                         static_cast<std::size_t>(expert >> 6)] &
                    (1ULL << static_cast<unsigned>(expert & 63))) != 0U;
        };
        for (int layer = 0; layer < layers_count; ++layer) {
            for (int rank = 0; rank < top_k; ++rank) {
                const auto index = static_cast<std::size_t>(layer) * static_cast<std::size_t>(top_k) +
                                   static_cast<std::size_t>(rank);
                const int expert = fast_ids_host[index];
                if (expert < 0 || expert >= experts) continue;
                ++metrics.expert_requests;
                const auto tier = tier_snapshot[static_cast<std::size_t>(layer) *
                                                    static_cast<std::size_t>(experts) +
                                                static_cast<std::size_t>(expert)];
                if (tier == dev::kTierVram) ++metrics.vram_hits;
                else ++metrics.ram_hits;
                // Usefulness of the prefetch pool: was this selection served
                // by a live promoted slot? (The quota is not counted.)
                const auto pooled = pool_index.find(static_cast<std::int64_t>(layer) *
                                                        flint::kFlintCacheStreamStride +
                                                    expert);
                if (pooled != pool_index.end() && pool[static_cast<std::size_t>(pooled->second)].live)
                    ++fast_pool_hits;
                mask(current, layer, expert);
                const int predicted = index < fast_previous_ids.size() ? fast_previous_ids[index] : -1;
                if (predicted >= 0) mask(previous, layer, predicted);
            }
            for (int expert = 0; expert < experts; ++expert) {
                if (contains(current, layer, expert) && contains(previous, layer, expert))
                    ++fast_prediction_hits;
            }
            fast_predictions += static_cast<std::uint64_t>(top_k);
        }
        for (int layer = 0; layer < layers_count; ++layer)
            metrics.substitutions += fast_substitutions_host[layer];
        fast_previous_ids.assign(fast_ids_host,
                                 fast_ids_host + static_cast<std::size_t>(layers_count) * top_k);
    }

    // Runs at the token boundary: folds completed prefetch batches into the
    // residency table, releases pool slots whose expert this token did not use,
    // and starts promoting the RAM-tier experts this token selected for the
    // next tokens. All copies ride the copy stream, so they overlap the token
    // that follows.
    void maintain_fast_cache() {
        if (!pending_flips.empty() && dev::event_query(copy_batch_event)) {
            for (const auto& [key, index] : pending_flips) {
                auto& slot = pool[static_cast<std::size_t>(index)];
                slot.pending = false;
                slot.live = true;
                slot.use = ++fast_pool_clock;
                const std::size_t layer = static_cast<std::size_t>(key) /
                                          static_cast<std::size_t>(flint::kFlintCacheStreamStride);
                const std::size_t expert = static_cast<std::size_t>(key) %
                                           static_cast<std::size_t>(flint::kFlintCacheStreamStride);
                const void* base = vram_arena + (tiers_slot_count + static_cast<std::size_t>(index)) *
                                                    record_bytes;
                auto& entry = weight_shadow[layer * static_cast<std::size_t>(experts) + expert];
                entry.gate = static_cast<const std::uint8_t*>(base) + projection_bytes[0];
                entry.up = static_cast<const std::uint8_t*>(base) + projection_bytes[1];
                entry.down = static_cast<const std::uint8_t*>(base) + projection_bytes[2];
                tier_shadow[layer * static_cast<std::size_t>(experts) + expert] = dev::kTierVram;
                fast_table_dirty = true;
            }
            pending_flips.clear();
            profile.complete_copy_batch();
        }
        if (!fast_have_routes) return;

        // The experts the token that just finished selected, as bitmaps
        // (built by classify_fast_routes()).
        const auto& selected = fast_current_selection;
        const auto& predicted = fast_prev_selection;
        const auto in_set = [](const std::vector<std::uint64_t>& bits, std::int64_t key) {
            const auto layer = static_cast<int>(key / flint::kFlintCacheStreamStride);
            const auto expert = static_cast<int>(key % flint::kFlintCacheStreamStride);
            if (layer < 0 || layer * 4 + 4 > static_cast<int>(bits.size())) return false;
            return (bits[static_cast<std::size_t>(layer) * 4U +
                        static_cast<std::size_t>(expert >> 6)] &
                    (1ULL << static_cast<unsigned>(expert & 63))) != 0U;
        };
        const auto selected_now = [&](std::int64_t key) { return in_set(selected, key); };
        const auto selected_before = [&](std::int64_t key) { return in_set(predicted, key); };

        // Touch the pool entries this token used: the pool is an LRU over the
        // experts that keep coming back, not over one token's routes.
        for (auto& slot : pool) {
            if (slot.live && !slot.pending && selected_now(slot.key))
                slot.use = ++fast_pool_clock;
        }

        // Promote the RAM-tier experts this token selected *and* the previous
        // token also selected: a single hit is noise (adjacent tokens share
        // under a fifth of their routes here), a repeat is the signal that the
        // expert is worth a VRAM slot. Victims are the pool's least recently
        // used entries, so the hot set stays.
        std::uint64_t bytes = 0U;
        std::size_t copies = 0U;
        profile.begin_copy_batch(copy_stream);
        for (int layer = 0; layer < layers_count; ++layer) {
            for (int rank = 0; rank < top_k; ++rank) {
                const int expert = fast_ids_host[static_cast<std::size_t>(layer) *
                                                     static_cast<std::size_t>(top_k) +
                                                 static_cast<std::size_t>(rank)];
                if (expert < 0 || expert >= experts) continue;
                const std::int64_t key = static_cast<std::int64_t>(layer) *
                                             flint::kFlintCacheStreamStride +
                                         expert;
                if (pool_index.find(key) != pool_index.end()) continue;
                if (!selected_before(key)) continue;
                const std::size_t tier_index = static_cast<std::size_t>(layer) *
                                                   static_cast<std::size_t>(experts) +
                                               static_cast<std::size_t>(expert);
                if (tier_shadow[tier_index] != dev::kTierRam) continue;
                const int ram = tiers.ram_slot_of(layer, static_cast<std::uint32_t>(expert));
                if (ram < 0) continue;
                // A free slot first, then the pool's LRU entry.
                int index = -1;
                for (std::size_t candidate = 0; candidate < pool.size(); ++candidate) {
                    if (pool[candidate].key < 0 && !pool[candidate].pending) {
                        index = static_cast<int>(candidate);
                        break;
                    }
                }
                if (index < 0) {
                    std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
                    for (std::size_t candidate = 0; candidate < pool.size(); ++candidate) {
                        const auto& slot = pool[candidate];
                        if (!slot.live || slot.pending) continue;
                        if (slot.use >= oldest) continue;
                        const auto victim_layer = static_cast<std::size_t>(slot.key) /
                                                  static_cast<std::size_t>(flint::kFlintCacheStreamStride);
                        const auto victim_expert = static_cast<std::size_t>(slot.key) %
                                                   static_cast<std::size_t>(flint::kFlintCacheStreamStride);
                        const int victim_ram = tiers.ram_slot_of(static_cast<int>(victim_layer),
                                                                 static_cast<std::uint32_t>(victim_expert));
                        // Without a RAM copy the victim's slot is its only
                        // home; never overwrite it.
                        if (victim_ram < 0) continue;
                        oldest = slot.use;
                        index = static_cast<int>(candidate);
                    }
                    if (index < 0) break;
                    auto& victim = pool[static_cast<std::size_t>(index)];
                    const auto victim_layer = static_cast<std::size_t>(victim.key) /
                                              static_cast<std::size_t>(flint::kFlintCacheStreamStride);
                    const auto victim_expert = static_cast<std::size_t>(victim.key) %
                                               static_cast<std::size_t>(flint::kFlintCacheStreamStride);
                    const int victim_ram = tiers.ram_slot_of(static_cast<int>(victim_layer),
                                                             static_cast<std::uint32_t>(victim_expert));
                    const void* base = ram_device[static_cast<std::size_t>(victim_ram)];
                    auto& victim_entry =
                        weight_shadow[victim_layer * static_cast<std::size_t>(experts) + victim_expert];
                    victim_entry.gate = static_cast<const std::uint8_t*>(base) + projection_bytes[0];
                    victim_entry.up = static_cast<const std::uint8_t*>(base) + projection_bytes[1];
                    victim_entry.down = static_cast<const std::uint8_t*>(base) + projection_bytes[2];
                    tier_shadow[victim_layer * static_cast<std::size_t>(experts) + victim_expert] =
                        dev::kTierRam;
                    pool_index.erase(victim.key);
                    victim.key = -1;
                    victim.live = false;
                    fast_table_dirty = true;
                }
                void* destination =
                    vram_arena + (tiers_slot_count + static_cast<std::size_t>(index)) * record_bytes;
                if (!dev::copy_h2d(destination, ram_slots[static_cast<std::size_t>(ram)],
                                   static_cast<std::size_t>(record_bytes), copy_stream))
                    fail("fast prefetch upload failed: " + dev::last_error());
                auto& slot = pool[static_cast<std::size_t>(index)];
                slot.key = key;
                slot.live = false;
                slot.pending = true;
                pool_index[key] = index;
                pending_flips.emplace_back(key, index);
                bytes += record_bytes;
                ++copies;
                fast_copy_bytes += record_bytes;
            }
        }
        if (copies > 0U) {
            dev::event_record(copy_batch_event, copy_stream);
            profile.count_launch(ProfileSlot::Copy, static_cast<std::uint64_t>(copies));
        }
        profile.end_copy_batch(bytes);
    }

    void fast_forward_token(std::uint32_t token) {
        const int position = static_cast<int>(sequence.size());
        if (position >= static_cast<int>(max_context))
            fail("sequence exceeds maximum_context_tokens");
        if (fast_have_routes) classify_fast_routes();
        maintain_fast_cache();
        if (fast_table_dirty) upload_fast_table();
        tier_snapshot = tier_shadow;
        fast_scalars_host[0] = static_cast<int>(token);
        fast_scalars_host[1] = position;
        if (hybrid_enabled) {
            // One sequence number per token; every layer's tag rides on it, so
            // no reply from an earlier token can satisfy this one. The mapped
            // scalar must be visible before the first kernel of the launch.
            *hybrid_epoch_host += 1U;
            *hybrid_timeout_host = 0U;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            hybrid_pool->begin_burst();
        }
        profile.begin_token();
        if (token_graph != nullptr) {
            if (profile.enabled()) profile.mark(ProfileSlot::Graph);
            if (!dev::graph_launch(token_graph, stream))
                fail("fast token graph launch failed: " + dev::last_error());
            profile.add_launches(fast_capture_launches);
        } else {
            enqueue_fast_token(false, true);
        }
        // The GPU now runs the token; the host answers its publishes in layer
        // order (uncaptured tokens already answered them inside the enqueue).
        if (hybrid_enabled && !hybrid_inline) serve_hybrid_token();
        if (hybrid_enabled) hybrid_pool->end_burst();
        if (!sync_stream())
            fail("fast token readback failed: " + dev::last_error());
        if (hybrid_enabled && hybrid_load_acquire(hybrid_timeout_host) != 0U)
            fail("hybrid decode: the GPU timed out waiting for a CPU expert reply");
        if (hybrid_enabled) ++hybrid_served_tokens;
        profile.finish_token();
        sequence.push_back(token);
        fast_have_routes = true;
    }

    // ------------------------------------------------------------- forward --
    void run_moe(int layer_index, const flint::RoutingDecision& decision) {
        auto& metrics = *active_metrics;
        const auto& entry = layers[static_cast<std::size_t>(layer_index)];
        // Classify, admit and claim every slot this layer needs before any
        // bytes move. The policy keeps the resident quota and RAM exclusive
        // and names the demotions those admissions cause.
        flint::FlintExpertTiers::Placement placement;
        if (!tiers.place(layer_index,
                         std::span<const std::uint32_t>(decision.ids, flint::kFlintTopK),
                         placement))
            fail("host expert cache cannot place the selected experts");
        // Demote quota victims on the compute stream, before the new expert is
        // uploaded over that slot.
        profile.mark(ProfileSlot::Copy);
        for (std::size_t index = 0; index < placement.demotion_count; ++index) {
            const auto& demotion = placement.demotions[index];
            const auto* source =
                vram_arena + static_cast<std::size_t>(demotion.from_vram) * record_bytes;
            auto* destination = ram_slots[static_cast<std::size_t>(demotion.to_ram)];
            if (!dev::copy_d2h(destination, source, static_cast<std::size_t>(record_bytes), stream))
                fail("expert demotion failed: " + dev::last_error());
            profile.count_launch(ProfileSlot::Copy);
            profile.add_copy(record_bytes);
            ram_pending[static_cast<std::size_t>(demotion.to_ram)] = 1U;
        }
        int to_read[flint::kFlintTopK];
        int read_slot[flint::kFlintTopK];
        int read_count = 0;
        bool host_write_pending = false;
        for (std::uint32_t rank = 0; rank < flint::kFlintTopK; ++rank) {
            const auto& planned = placement.ranks[rank];
            ++metrics.expert_requests;
            if (planned.vram_hit) {
                ++metrics.vram_hits;
                continue;
            }
            if (!planned.ssd) {
                ++metrics.ram_hits;
                continue;
            }
            if (planned.ram_slot < 0)
                fail("host expert cache has no slot for a routed expert");
            ++metrics.ssd_reads;
            metrics.ssd_bytes += record_bytes;
            bool duplicate = false;
            for (int index = 0; index < read_count; ++index)
                if (read_slot[index] == planned.ram_slot) duplicate = true;
            if (duplicate) continue;
            if (ram_pending[static_cast<std::size_t>(planned.ram_slot)] != 0U)
                host_write_pending = true;
            read_slot[read_count] = planned.ram_slot;
            to_read[read_count++] = static_cast<int>(rank);
        }
        // A reused RAM slot may still be feeding an enqueued upload. One sync
        // covers every slot because it drains the whole stream.
        if (host_write_pending) {
            if (!dev::stream_synchronize(stream))
                fail("stream sync before RAM reuse failed: " + dev::last_error());
            std::fill(ram_pending.begin(), ram_pending.end(), 0U);
        }
        if (read_count > 0) {
            io_pool->parallel_for(static_cast<std::size_t>(read_count), [&](std::size_t task) {
                const auto rank = static_cast<std::size_t>(to_read[task]);
                read_expert(layer_index, static_cast<int>(decision.ids[rank]),
                            ram_slots[static_cast<std::size_t>(read_slot[task])], bounce[task]);
            });
        }
        // Upload every miss in rank order and release promoted RAM mappings.
        // A promoted expert then lives only in VRAM; the slot stays
        // copy-pending so a host write into it synchronizes first.
        profile.mark(ProfileSlot::Copy);
        for (std::uint32_t rank = 0; rank < flint::kFlintTopK; ++rank) {
            const auto& planned = placement.ranks[rank];
            if (planned.vram_hit) continue;
            upload_expert(planned.ram_slot, planned.vram_slot);
            profile.count_launch(ProfileSlot::Copy);
            profile.add_copy(record_bytes);
            if (planned.promote)
                tiers.uploaded(layer_index, decision.ids[rank], planned.ram_slot);
        }
        // Shared expert first, then routed experts accumulated in rank order,
        // then the two additions: routed + shared, as the reference block does.
        profile.mark(ProfileSlot::Dense);
        dev::linear(entry.shared_gate, normed, shared_gate, stream);
        dev::linear(entry.shared_up, normed, shared_up, stream);
        dev::silu_mul(shared_gate, shared_up, shared_mid, shared_intermediate, stream);
        dev::linear(entry.shared_down, shared_mid, shared_out, stream);
        profile.count_launch(ProfileSlot::Dense, 4U);
        profile.mark(ProfileSlot::Routed);
        if (!dev::memset_async(routed_out, 0,
                               static_cast<std::size_t>(hidden) * sizeof(float), stream))
            fail("routed-output clear failed: " + dev::last_error());
        profile.count_launch(ProfileSlot::Routed);
        for (std::uint32_t rank = 0; rank < flint::kFlintTopK; ++rank) {
            const auto* weight =
                vram_arena +
                static_cast<std::size_t>(placement.ranks[rank].vram_slot) * record_bytes;
            const auto& record = checkpoint.experts[
                static_cast<std::size_t>(layer_index) * static_cast<std::size_t>(experts) +
                decision.ids[rank]];
            dev::Linear gate;
            gate.rows = moe_intermediate;
            gate.columns = hidden;
            gate.kind = weight_kind(projection_encodings[0]);
            gate.weight = weight;
            gate.global_scale = record.projections[0].global_scale;
            dev::Linear up = gate;
            up.weight = weight + projection_bytes[1];
            up.global_scale = record.projections[1].global_scale;
            dev::Linear down;
            down.rows = hidden;
            down.columns = moe_intermediate;
            down.kind = weight_kind(projection_encodings[2]);
            down.weight = weight + projection_bytes[2];
            down.global_scale = record.projections[2].global_scale;
            dev::linear(gate, normed, expert_gate, stream);
            dev::linear(up, normed, expert_up, stream);
            dev::silu_mul(expert_gate, expert_up, expert_mid, moe_intermediate, stream);
            dev::linear(down, expert_mid, expert_out, stream);
            dev::add_scaled(expert_out, routed_out, decision.weights[rank], hidden, stream);
            profile.count_launch(ProfileSlot::Routed, 5U);
        }
        // The block returns routed + shared over every row; the decoder then
        // adds the residual. Keep that order so the floating-point result
        // matches the serial path.
        dev::add_scaled(shared_out, routed_out, 1.0F, hidden, stream);
        dev::add_scaled(routed_out, x, 1.0F, hidden, stream);
        profile.count_launch(ProfileSlot::Routed, 2U);
    }

    // ---------------------------------------------------------- prefill --
    // Places one wave, then demotes, reads and uploads everything it needs.
    // Reads run on the IO pool while the previous wave's kernels execute; the
    // demotions and uploads are enqueued after them on the compute stream, so
    // a slot this wave recycles is never overwritten before its rows finish.
    void load_wave(int layer_index, const flint::PrefillWave& wave,
                   flint::FlintExpertTiers::WavePlacement& placement) {
        // `prefill_gpu_misses` is the layer's miss list minus the experts the
        // CPU owns for this chunk; `prefill_pin_keys` keeps their RAM records
        // off this wave's eviction path while the CPU reads them.
        const std::span<const std::uint32_t> wave_experts(prefill_gpu_misses.data() + wave.begin,
                                                          wave.count);
        const std::span<const std::int64_t> pinned(prefill_pin_keys.data(),
                                                   prefill_pin_keys.size());
        if (!tiers.place_wave(layer_index, wave_experts, wave.first_rank, placement, pinned))
            fail("host expert cache cannot place a prefill wave");
        for (std::size_t index = 0; index < placement.demotion_count; ++index) {
            const auto& demotion = placement.demotions[index];
            const auto* source =
                vram_arena + static_cast<std::size_t>(demotion.from_vram) * record_bytes;
            auto* destination = ram_slots[static_cast<std::size_t>(demotion.to_ram)];
            if (!dev::copy_d2h(destination, source, static_cast<std::size_t>(record_bytes), stream))
                fail("expert demotion failed: " + dev::last_error());
            prefill_profile.add_copy(record_bytes);
            prefill_profile.count_launch(ProfileSlot::PrefillUpload);
            ram_pending[static_cast<std::size_t>(demotion.to_ram)] = 1U;
        }
        // A host read into a RAM slot still feeding an enqueued upload must
        // wait for the stream; one sync covers every slot.
        bool host_write_pending = false;
        for (std::size_t index = 0; index < wave.count; ++index) {
            const auto& plan = placement.entries[index];
            if (plan.ssd && ram_pending[static_cast<std::size_t>(plan.ram_slot)] != 0U)
                host_write_pending = true;
        }
        if (host_write_pending) {
            if (!dev::stream_synchronize(stream))
                fail("stream sync before RAM reuse failed: " + dev::last_error());
            std::fill(ram_pending.begin(), ram_pending.end(), 0U);
        }
        // The IO pool is shared by every slot of a wave; each task gets its
        // own bounce buffer, so read in batches no larger than that pool.
        for (std::size_t begin = 0; begin < wave.count; begin += bounce.size()) {
            const std::size_t batch = std::min(bounce.size(), wave.count - begin);
            io_pool->parallel_for(batch, [&](std::size_t task) {
                const std::size_t index = begin + task;
                if (!placement.entries[index].ssd) return;
                read_expert(layer_index, static_cast<int>(wave_experts[index]),
                            ram_slots[static_cast<std::size_t>(placement.entries[index].ram_slot)],
                            bounce[task]);
            });
        }
        for (std::size_t index = 0; index < wave.count; ++index) {
            const auto& plan = placement.entries[index];
            upload_expert(plan.ram_slot, plan.vram_slot);
            prefill_profile.add_copy(record_bytes);
            prefill_profile.count_launch(ProfileSlot::PrefillUpload);
            if (plan.promote) tiers.uploaded(layer_index, wave_experts[index], plan.ram_slot);
        }
    }

    void run_moe_chunk(int layer_index, int m) {
        auto& metrics = *active_metrics;
        auto& entry = layers[static_cast<std::size_t>(layer_index)];
        const auto hidden_rows = static_cast<std::size_t>(m) * static_cast<std::size_t>(hidden);

        // Shared expert over every row; it does not depend on routing.
        prefill_profile.mark(ProfileSlot::PrefillDense);
        dev::linear_batched(entry.shared_gate, normed, shared_gate, m, stream);
        dev::linear_batched(entry.shared_up, normed, shared_up, m, stream);
        dev::silu_mul(shared_gate, shared_up, shared_mid, m * shared_intermediate, stream);
        dev::linear_batched(entry.shared_down, shared_mid, shared_out, m, stream);
        prefill_profile.count_launch(ProfileSlot::PrefillDense, 4U);

        // Route every row exactly. Substitution is a decode-only approximation
        // and never applies here, so the top-k raw scores are all that prefill
        // needs from the router.
        prefill_profile.mark(ProfileSlot::PrefillRouter);
        dev::linear_batched(entry.router, normed, router_logits, m, stream);
        dev::router_topk_batched(router_logits, m, experts, top_k, route_ids_device,
                                 route_scores_device, stream);
        prefill_profile.count_launch(ProfileSlot::PrefillRouter, 2U);
        const auto route_count = static_cast<std::size_t>(m) * static_cast<std::size_t>(top_k);
        const bool route_timed = prefill_profile.enabled();
        const auto route_start = route_timed ? Clock::now() : Clock::time_point{};
        if (!dev::copy_d2h(route_ids_host, route_ids_device, route_count * sizeof(int), stream) ||
            !dev::copy_d2h(route_scores_host, route_scores_device,
                           route_count * sizeof(float), stream) ||
            !dev::stream_synchronize(stream))
            fail("router readback failed: " + dev::last_error());

        const auto expert_count = static_cast<std::size_t>(experts);
        std::fill(group_counts.begin(), group_counts.end(), 0);
        std::fill(group_mass.begin(), group_mass.end(), 0.0F);
        for (int row = 0; row < m; ++row) {
            const auto base = static_cast<std::size_t>(row) * static_cast<std::size_t>(top_k);
            flint::RoutingCandidate row_candidates[flint::kFlintTopK];
            for (int rank = 0; rank < top_k; ++rank)
                row_candidates[rank] = flint::RoutingCandidate{
                    static_cast<std::uint32_t>(route_ids_host[base + static_cast<std::size_t>(rank)]),
                    route_scores_host[base + static_cast<std::size_t>(rank)]};
            const auto decision = flint::select_exact_routes(std::span<const flint::RoutingCandidate>(
                row_candidates, static_cast<std::size_t>(top_k)));
            for (int rank = 0; rank < top_k; ++rank) {
                const auto expert = static_cast<std::size_t>(decision.ids[rank]);
                ++group_counts[expert];
                group_mass[expert] += decision.weights[rank];
                routed_ids[base + static_cast<std::size_t>(rank)] = static_cast<int>(expert);
                routed_weights[base + static_cast<std::size_t>(rank)] = decision.weights[rank];
            }
        }

        expert_order.clear();
        for (std::size_t expert = 0; expert < expert_count; ++expert)
            if (group_counts[expert] > 0) expert_order.push_back(static_cast<std::uint32_t>(expert));
        std::sort(expert_order.begin(), expert_order.end(),
                  [&](std::uint32_t left, std::uint32_t right) {
                      const auto left_mass = group_mass[left];
                      const auto right_mass = group_mass[right];
                      if (left_mass != right_mass) return left_mass > right_mass;
                      return left < right;
                  });

        // Residents are classified before the schedule is built: the CPU set is
        // a subset of the misses, and the grouped row space is ordered around
        // it. Touching only mutates the LRU, so moving this ahead of the
        // schedule upload changes nothing else.
        hit_experts.clear();
        hit_slots.clear();
        miss_experts.clear();
        for (const auto expert : expert_order) {
            const auto hit = tiers.touch(layer_index, expert);
            if (hit.slot >= 0) {
                hit_experts.push_back(expert);
                hit_slots.push_back(hit.slot);
            } else {
                miss_experts.push_back(expert);
            }
        }

        // Experts the CPU computes this layer: RAM-tier records with few route
        // rows, where one pinned read beats a PCIe upload. SSD-tier misses stay
        // on the upload path (the NVMe read is already the cost).
        prefill_cpu_experts.clear();
        prefill_gpu_misses.clear();
        prefill_pin_keys.clear();
        std::fill(prefill_cpu_member.begin(), prefill_cpu_member.end(), 0U);
        std::size_t cpu_rows = 0;
        const unsigned cpu_row_cap = prefill_row_cap(m);
        const bool cpu_available = hybrid_requested && hybrid_nvfp4 && hybrid_pool != nullptr &&
                                   cpu_row_cap > 0U && prefill_down_host != nullptr;
        if (cpu_available) {
            for (const auto expert : miss_experts) {
                const auto rows = static_cast<unsigned>(group_counts[expert]);
                if (rows > cpu_row_cap) continue;
                if (cpu_rows + rows > prefill_down_capacity) break;
                const int ram = tiers.ram_slot_of(layer_index, expert);
                if (ram < 0) continue;
                prefill_cpu_experts.push_back(expert);
                prefill_cpu_member[expert] = 1U;
                prefill_pin_keys.push_back(
                    static_cast<std::int64_t>(layer_index) * flint::kFlintCacheStreamStride +
                    static_cast<std::int64_t>(expert));
                cpu_rows += rows;
            }
        }
        for (const auto expert : miss_experts)
            if (prefill_cpu_member[expert] == 0U) prefill_gpu_misses.push_back(expert);

        // The CPU rows go first in the grouped row space, so their results
        // reach group_down in one contiguous upload below; every other expert
        // follows in the layer's mass-descending order.
        int next_group_row = 0;
        for (const auto expert : prefill_cpu_experts) {
            group_offsets[expert] = next_group_row;
            next_group_row += group_counts[expert];
        }
        for (const auto expert : expert_order) {
            if (prefill_cpu_member[expert] != 0U) continue;
            group_offsets[expert] = next_group_row;
            next_group_row += group_counts[expert];
        }
        for (const auto expert : expert_order) group_cursor[expert] = group_offsets[expert];
        for (int row = 0; row < m; ++row) {
            const auto base_index = static_cast<std::size_t>(row) * static_cast<std::size_t>(top_k);
            for (int rank = 0; rank < top_k; ++rank) {
                const auto expert = static_cast<std::size_t>(
                    routed_ids[base_index + static_cast<std::size_t>(rank)]);
                const auto index = static_cast<std::size_t>(group_cursor[expert]++);
                grouped_rows[index] = row;
                // Slots are row-major (one entry per route, in rank order) and
                // name the grouped row that route computed to; the weights
                // array keeps the grouped row order the scatter indexes by slot.
                group_slots_host[base_index + static_cast<std::size_t>(rank)] =
                    static_cast<int>(index);
                group_row_weights_host[index] =
                    routed_weights[base_index + static_cast<std::size_t>(rank)];
            }
        }
        if (!dev::copy_h2d(route_rows_device, grouped_rows.data(),
                           route_count * sizeof(int), stream) ||
            !dev::copy_h2d(group_slots_device, group_slots_host,
                           route_count * sizeof(int), stream) ||
            !dev::copy_h2d(group_row_weights_device, group_row_weights_host,
                           route_count * sizeof(float), stream))
            fail("routing schedule upload failed: " + dev::last_error());
        if (route_timed)
            prefill_profile.add_host_time(ProfileSlot::PrefillRoutingHost,
                                          seconds_since(route_start));

        metrics.expert_requests += route_count;
        group_slot = 0;
        group_slots_used = 0;
        if (!dev::memset_async(routed_out, 0, hidden_rows * sizeof(float), stream))
            fail("routed-output clear failed: " + dev::last_error());

        // Grouped expert FFN: descriptors are built in pinned host memory and
        // uploaded per group, then three launches cover every expert of the
        // group and one scatter covers every route. The two descriptor slots
        // ping-pong: a slot's pinned source may only be rewritten after its
        // async upload completed (the event), which the next use waits on.
        auto run_group = [&]() {
            const std::size_t selections = group_selection.size();
            if (selections == 0U) return;
            if (group_slots_used >= kGroupSlots) {
                if (!dev::stream_synchronize(stream))
                    fail("grouped descriptor slot sync failed: " + dev::last_error());
                group_slot = 0;
                group_slots_used = 0;
            }
            const int slot = group_slot++;
            ++group_slots_used;
            auto* entries = group_entries_host[slot];
            // Single-row experts keep the FP32 GEMV path the old per-expert
            // code used (linear_batched dispatches m == 1 to linear()); the
            // FP16 tile path is only equivalent in the FP32-bound sense for
            // them, and a short prompt routes many experts exactly one row.
            std::size_t grouped_count = 0;
            int max_rows = 0;
            for (std::size_t index = 0; index < selections; ++index) {
                const auto expert = group_selection[index].first;
                const auto vram_slot = group_selection[index].second;
                const auto& record = checkpoint.experts[
                    static_cast<std::size_t>(layer_index) * static_cast<std::size_t>(experts) +
                    expert];
                auto* base = vram_arena + static_cast<std::size_t>(vram_slot) * record_bytes;
                const int rows = group_counts[expert];
                if (rows == 1) continue;
                auto& item = entries[grouped_count++];
                item.gate = base + projection_bytes[0];
                item.up = base + projection_bytes[1];
                item.down = base + projection_bytes[2];
                item.gate_scale = record.projections[0].global_scale;
                item.up_scale = record.projections[1].global_scale;
                item.down_scale = record.projections[2].global_scale;
                item.row_offset = group_offsets[expert];
                item.rows = rows;
                max_rows = std::max(max_rows, rows);
            }
            if (grouped_count != 0U) {
                if (!dev::copy_h2d(group_entries_device[slot], entries,
                                   grouped_count * sizeof(dev::GroupedExpertWeights), stream))
                    fail("grouped expert entry upload failed: " + dev::last_error());
                dev::linear_batched_grouped(group_entries_device[slot],
                                            static_cast<int>(grouped_count), 0, normed, nullptr,
                                            route_rows_device, hidden, moe_intermediate,
                                            max_rows, group_gate, stream);
                dev::linear_batched_grouped(group_entries_device[slot],
                                            static_cast<int>(grouped_count), 1, normed, nullptr,
                                            route_rows_device, hidden, moe_intermediate,
                                            max_rows, group_up, stream);
                dev::linear_batched_grouped(group_entries_device[slot],
                                            static_cast<int>(grouped_count), 2, group_gate,
                                            group_up, nullptr, moe_intermediate, hidden, max_rows,
                                            group_down, stream);
            }
            for (std::size_t index = 0; index < selections; ++index) {
                const auto expert = group_selection[index].first;
                if (group_counts[expert] != 1) continue;
                const auto vram_slot = group_selection[index].second;
                const auto& record = checkpoint.experts[
                    static_cast<std::size_t>(layer_index) * static_cast<std::size_t>(experts) +
                    expert];
                const auto* base = vram_arena + static_cast<std::size_t>(vram_slot) * record_bytes;
                const int row_index = group_offsets[expert];
                const int source = grouped_rows[static_cast<std::size_t>(row_index)];
                const float* source_x = normed + static_cast<std::size_t>(source) * hidden;
                float* gate_out = group_gate + static_cast<std::size_t>(row_index) *
                                                   static_cast<std::size_t>(moe_intermediate);
                float* up_out = group_up + static_cast<std::size_t>(row_index) *
                                               static_cast<std::size_t>(moe_intermediate);
                float* down_out = group_down + static_cast<std::size_t>(row_index) *
                                                   static_cast<std::size_t>(hidden);
                dev::Linear gate;
                gate.rows = moe_intermediate;
                gate.columns = hidden;
                gate.kind = weight_kind(projection_encodings[0]);
                gate.weight = base + projection_bytes[0];
                gate.global_scale = record.projections[0].global_scale;
                dev::Linear up = gate;
                up.weight = base + projection_bytes[1];
                up.global_scale = record.projections[1].global_scale;
                dev::Linear down;
                down.rows = hidden;
                down.columns = moe_intermediate;
                down.kind = weight_kind(projection_encodings[2]);
                down.weight = base + projection_bytes[2];
                down.global_scale = record.projections[2].global_scale;
                dev::linear(gate, source_x, gate_out, stream);
                dev::linear(up, source_x, up_out, stream);
                dev::silu_mul(gate_out, up_out, expert_mid, moe_intermediate, stream);
                dev::linear(down, expert_mid, down_out, stream);
            }
            group_selection.clear();
        };

        // The CPU half: copy the layer's activation rows once, then start the
        // batch before any GPU work is enqueued so the CPU decodes its records
        // while the GPU computes the residents and the waves.
        if (!prefill_cpu_experts.empty()) {
            if (!dev::copy_d2h(prefill_x_host, normed,
                               static_cast<std::size_t>(m) * static_cast<std::size_t>(hidden) *
                                   sizeof(float),
                               stream) ||
                !dev::stream_synchronize(stream))
                fail("prefill activation copy failed: " + dev::last_error());
            prefill_batch.clear();
            for (const auto expert : prefill_cpu_experts) {
                const int ram = tiers.ram_slot_of(layer_index, expert);
                if (ram < 0)
                    fail("prefill CPU expert lost its RAM record");
                const auto& record = checkpoint.experts[
                    static_cast<std::size_t>(layer_index) * static_cast<std::size_t>(experts) +
                    expert];
                const auto* ram_base = ram_slots[static_cast<std::size_t>(ram)];
                flint::cpu::BatchExpert item;
                item.view.gate = ram_base + projection_bytes[0];
                item.view.up = ram_base + projection_bytes[1];
                item.view.down = ram_base + projection_bytes[2];
                item.view.gate_scale = record.projections[0].global_scale;
                item.view.up_scale = record.projections[1].global_scale;
                item.view.down_scale = record.projections[2].global_scale;
                item.out_offset = group_offsets[expert];
                item.rows = group_counts[expert];
                prefill_batch.push_back(item);
            }
            hybrid_pool->submit_batch(prefill_x_host, grouped_rows.data(), prefill_batch.data(),
                                      static_cast<int>(prefill_batch.size()), prefill_down_host);
            prefill_batch_pending = true;
        }

        // Resident experts run first, before anything is admitted: a wave can
        // therefore only recycle slots whose rows were already computed.
        prefill_profile.mark(ProfileSlot::PrefillResident);
        for (std::size_t index = 0; index < hit_experts.size(); ++index) {
            metrics.vram_hits += static_cast<std::uint64_t>(group_counts[hit_experts[index]]);
            group_selection.emplace_back(hit_experts[index], hit_slots[index]);
        }
        run_group();
        prefill_profile.count_launch(ProfileSlot::PrefillResident, 3U);
        tiers.begin_layer(layer_index);

        const auto layout = tiers.layout();
        flint::plan_prefill_waves(prefill_gpu_misses.size(), layout.resident_per_layer,
                                  layout.stream_slots, waves);
        flint::FlintExpertTiers::WavePlacement current;
        flint::FlintExpertTiers::WavePlacement next;
        if (!waves.empty()) {
            prefill_profile.mark(ProfileSlot::PrefillUpload);
            load_wave(layer_index, waves.front(), current);
            for (std::size_t index = 0; index < waves.size(); ++index) {
                const auto& wave = waves[index];
                prefill_profile.mark(ProfileSlot::PrefillStreamed);
                for (std::size_t item = 0; item < wave.count; ++item) {
                    const auto& plan = current.entries[item];
                    const auto expert = prefill_gpu_misses[wave.begin + item];
                    if (plan.ssd) {
                        ++metrics.ssd_reads;
                        metrics.ssd_bytes += record_bytes;
                    } else {
                        metrics.ram_hits += static_cast<std::uint64_t>(group_counts[expert]);
                    }
                    group_selection.emplace_back(expert, plan.vram_slot);
                }
                run_group();
                prefill_profile.count_launch(ProfileSlot::PrefillStreamed, 3U);
                if (index + 1U >= waves.size()) break;
                // Everything this layer protected so far has been computed.
                prefill_profile.mark(ProfileSlot::PrefillUpload);
                tiers.begin_layer(layer_index);
                load_wave(layer_index, waves[index + 1U], next);
                std::swap(current, next);
            }
        }

        // Collect the CPU half once the GPU's share is enqueued: its packed
        // rows are the first `cpu_rows` rows of group_down, so one upload feeds
        // the same deterministic scatter (the route weights are applied there,
        // exactly as they are for the GPU rows).
        if (!prefill_cpu_experts.empty()) {
            const auto cpu_start = Clock::now();
            hybrid_pool->wait_batch();
            prefill_batch_pending = false;
            prefill_cpu_seconds += seconds_since(cpu_start);
            prefill_cpu_experts_served += prefill_cpu_experts.size();
            prefill_cpu_rows_served += cpu_rows;
            metrics.ram_hits += static_cast<std::uint64_t>(cpu_rows);
            if (!dev::copy_h2d(group_down, prefill_down_host,
                               cpu_rows * static_cast<std::size_t>(hidden) * sizeof(float),
                               stream))
                fail("prefill CPU result upload failed: " + dev::last_error());
            prefill_profile.count_launch(ProfileSlot::PrefillStreamed);
        }

        // One deterministic scatter over every route, then the residual adds.
        prefill_profile.mark(ProfileSlot::PrefillStreamed);
        dev::scatter_add_grouped(group_down, group_slots_device, group_row_weights_device, m,
                                 top_k, hidden, routed_out, stream);
        prefill_profile.count_launch(ProfileSlot::PrefillStreamed);
        // The block returns routed + shared over every row; the decoder then
        // adds the residual. Keep that order so the floating-point result
        // matches the serial path.
        prefill_profile.mark(ProfileSlot::PrefillOther);
        dev::add_scaled(shared_out, routed_out, 1.0F, static_cast<int>(hidden_rows), stream);
        dev::add_scaled(routed_out, x, 1.0F, static_cast<int>(hidden_rows), stream);
        prefill_profile.count_launch(ProfileSlot::PrefillOther, 2U);
    }

    [[nodiscard]] bool sync_stream() {
        const auto start = Clock::now();
        const bool synced = dev::stream_synchronize(stream);
        profile.add_sync(seconds_since(start));
        return synced;
    }

    void emit_logits() {
        profile.mark(ProfileSlot::LmHead);
        dev::rms_norm(x, normed, final_norm, 1, hidden, eps, stream);
        dev::linear(lm_head, normed, logits_device, stream);
        profile.count_launch(ProfileSlot::LmHead, 2U);
        dev::copy_d2h(logits_host, logits_device,
                      static_cast<std::size_t>(vocab) * sizeof(float), stream);
        profile.count_launch(ProfileSlot::LmHead);
        profile.add_copy(static_cast<std::uint64_t>(vocab) * sizeof(float));
        if (!sync_stream()) fail("logits readback failed: " + dev::last_error());
    }

    void forward_token(std::uint32_t token, bool allow_substitution) {
        const auto position = static_cast<int>(sequence.size());
        if (position >= static_cast<int>(max_context))
            fail("sequence exceeds maximum_context_tokens");
        profile.mark(ProfileSlot::Norms);
        dev::embedding(embed_table, vocab, static_cast<int>(token), hidden, x, stream);
        profile.count_launch(ProfileSlot::Norms);
        for (int layer_index = 0; layer_index < layers_count; ++layer_index) {
            auto& entry = layers[static_cast<std::size_t>(layer_index)];
            dev::rms_norm(x, normed, entry.input_norm, 1, hidden, eps, stream);
            profile.count_launch(ProfileSlot::Norms);
            profile.mark(ProfileSlot::Attention);
            dev::linear(entry.q, normed, q, stream);
            dev::linear(entry.k, normed, k, stream);
            dev::linear(entry.v, normed, v, stream);
            dev::rms_norm(q, q, entry.q_norm, heads, head_dim, eps, stream);
            dev::rms_norm(k, k, entry.k_norm, kv_heads, head_dim, eps, stream);
            if (entry.rope)
                dev::rope(q, k, heads, kv_heads, head_dim, position, rope_theta, stream);
            dev::attention(q, k, v, entry.sinks, entry.k_cache, entry.v_cache, heads,
                           kv_heads, head_dim, position, entry.capacity, entry.window,
                           attention_out, attention_scratch, stream);
            // Same numbers as the fast path's linear_add(): one rounding.
            dev::linear_add(entry.o, attention_out, x, stream);
            // q, k, v linears, the two Q/K norms, RoPE, attention's append and
            // split kernels, and the fused o projection + residual.
            profile.count_launch(ProfileSlot::Attention,
                                 8U + (entry.rope ? 1U : 0U));
            profile.mark(ProfileSlot::Norms);
            dev::rms_norm(x, normed, entry.post_norm, 1, hidden, eps, stream);
            profile.count_launch(ProfileSlot::Norms);
            if (entry.dense) {
                profile.mark(ProfileSlot::Dense);
                dev::linear(entry.dense_gate, normed, dense_gate, stream);
                dev::linear(entry.dense_up, normed, dense_up, stream);
                dev::silu_mul(dense_gate, dense_up, dense_mid, dense_intermediate, stream);
                dev::linear_add(entry.dense_down, dense_mid, x, stream);
                profile.count_launch(ProfileSlot::Dense, 4U);
                continue;
            }
            profile.mark(ProfileSlot::Router);
            dev::linear(entry.router, normed, router_logits, stream);
            dev::router_topk(router_logits, experts, candidate_count, route_ids_device,
                             route_scores_device, stream);
            profile.count_launch(ProfileSlot::Router, 2U);
            if (!dev::copy_d2h(route_ids_host, route_ids_device,
                               static_cast<std::size_t>(candidate_count) * sizeof(int),
                               stream) ||
                !dev::copy_d2h(route_scores_host, route_scores_device,
                               static_cast<std::size_t>(candidate_count) * sizeof(float),
                               stream) ||
                !sync_stream())
                fail("router readback failed: " + dev::last_error());
            profile.add_copy(static_cast<std::uint64_t>(candidate_count) *
                             (sizeof(int) + sizeof(float)));
            for (int candidate = 0; candidate < candidate_count; ++candidate) {
                candidates[static_cast<std::size_t>(candidate)] = flint::RoutingCandidate{
                    static_cast<std::uint32_t>(route_ids_host[candidate]),
                    route_scores_host[candidate]};
            }
            // Snapshot before this layer admits anything: the exclusive
            // tier view is exactly where each expert's bytes live now.
            const auto residency = [&](std::uint32_t expert) {
                return tiers.tier(layer_index, expert);
            };
            const auto decision = flint::select_routes(
                std::span<const flint::RoutingCandidate>(candidates.data(),
                                                         static_cast<std::size_t>(candidate_count)),
                substitution_mode, substitute_protect,
                allow_substitution && substitution_mode != flint::SubstitutionMode::Off, residency);
            active_metrics->substitutions += decision.substitutions;
            run_moe(layer_index, decision);
        }
        sequence.push_back(token);
    }

    // One layer-major pass over up to `chunk_tokens` prompt positions.
    // `all_rows` computes lm_head for every row into the verification buffer
    // (speculative decoding reads one distribution per draft row).
    void prefill_chunk(std::span<const std::uint32_t> tokens, bool want_logits,
                       bool all_rows = false) {
        const auto m = static_cast<int>(tokens.size());
        const auto position0 = static_cast<int>(sequence.size());
        if (m <= 0) fail("no tokens");
        if (position0 + m > static_cast<int>(max_context))
            fail("sequence exceeds maximum_context_tokens");
        // Prompt chunks are profiled; verification forwards are not (the
        // request's prefill wall time does not include them).
        const bool chunk_profiled = prefill_profile.enabled() && !all_rows;
        if (chunk_profiled) prefill_profile.begin_token();
        for (int row = 0; row < m; ++row) chunk_ids[static_cast<std::size_t>(row)] =
            static_cast<int>(tokens[static_cast<std::size_t>(row)]);
        if (!dev::copy_h2d(chunk_ids_device, chunk_ids.data(),
                           static_cast<std::size_t>(m) * sizeof(int), stream))
            fail("token upload failed: " + dev::last_error());
        // embedding_batched validates the ids stream-ordered and syncs once;
        // do it first, before any chunk work is queued.
        prefill_profile.mark(ProfileSlot::PrefillOther);
        dev::embedding_batched(embed_table, vocab, chunk_ids_device, m, hidden, x, stream);
        prefill_profile.count_launch(ProfileSlot::PrefillOther);

        for (int layer_index = 0; layer_index < layers_count; ++layer_index) {
            auto& entry = layers[static_cast<std::size_t>(layer_index)];
            prefill_profile.mark(ProfileSlot::PrefillAttention);
            dev::rms_norm(x, normed, entry.input_norm, m, hidden, eps, stream);
            dev::linear_batched(entry.q, normed, q, m, stream);
            dev::linear_batched(entry.k, normed, k, m, stream);
            dev::linear_batched(entry.v, normed, v, m, stream);
            dev::rms_norm(q, q, entry.q_norm, m * heads, head_dim, eps, stream);
            dev::rms_norm(k, k, entry.k_norm, m * kv_heads, head_dim, eps, stream);
            if (entry.rope)
                dev::rope_batched(q, k, m, heads, kv_heads, head_dim, position0, rope_theta,
                                  stream);
            dev::attention_batched(q, k, v, entry.sinks, entry.k_cache, entry.v_cache, heads,
                                   kv_heads, head_dim, position0, m, entry.capacity, entry.window,
                                   attention_out, stream);
            dev::linear_batched(entry.o, attention_out, projection, m, stream);
            dev::add_scaled(projection, x, 1.0F, m * hidden, stream);
            prefill_profile.count_launch(ProfileSlot::PrefillAttention,
                                         9U + (entry.rope ? 1U : 0U));
            prefill_profile.mark(ProfileSlot::PrefillOther);
            dev::rms_norm(x, normed, entry.post_norm, m, hidden, eps, stream);
            if (entry.dense) {
                prefill_profile.mark(ProfileSlot::PrefillDense);
                dev::linear_batched(entry.dense_gate, normed, dense_gate, m, stream);
                dev::linear_batched(entry.dense_up, normed, dense_up, m, stream);
                dev::silu_mul(dense_gate, dense_up, dense_mid, m * dense_intermediate, stream);
                dev::linear_batched(entry.dense_down, dense_mid, projection, m, stream);
                dev::add_scaled(projection, x, 1.0F, m * hidden, stream);
                prefill_profile.count_launch(ProfileSlot::PrefillDense, 5U);
                continue;
            }
            run_moe_chunk(layer_index, m);
        }
        sequence.insert(sequence.end(), tokens.begin(), tokens.end());
        // Only the final prompt position needs logits: every other row would
        // be a full vocabulary projection nobody reads.
        if (want_logits) {
            prefill_profile.mark(ProfileSlot::PrefillLmHead);
            const float* last =
                x + static_cast<std::size_t>(m - 1) * static_cast<std::size_t>(hidden);
            dev::rms_norm(last, normed, final_norm, 1, hidden, eps, stream);
            dev::linear(lm_head, normed, logits_device, stream);
            prefill_profile.count_launch(ProfileSlot::PrefillLmHead, 2U);
            if (!dev::copy_d2h(logits_host, logits_device,
                               static_cast<std::size_t>(vocab) * sizeof(float), stream) ||
                !dev::stream_synchronize(stream))
                fail("logits readback failed: " + dev::last_error());
        } else if (all_rows) {
            if (verify_logits_device == nullptr)
                fail("speculative verification buffer is not allocated");
            dev::rms_norm(x, normed, final_norm, m, hidden, eps, stream);
            dev::linear_batched(lm_head, normed, verify_logits_device, m, stream);
            if (!dev::copy_d2h(verify_logits_host, verify_logits_device,
                               static_cast<std::size_t>(m) * static_cast<std::size_t>(vocab) *
                                   sizeof(float),
                               stream) ||
                !dev::stream_synchronize(stream))
                fail("verification logits readback failed: " + dev::last_error());
        }
        if (chunk_profiled) {
            // The events above include every block; fold them once the stream
            // is idle. One sync per chunk, profiling only.
            if (!dev::stream_synchronize(stream))
                fail("prefill profile sync failed: " + dev::last_error());
            prefill_profile.finish_token();
        }
    }

    // One batched verification forward: feeds the draft rows and leaves their
    // logits in verify_logits_host (row r is the logits after draft r-1).
    void verify_batch(std::span<const std::uint32_t> tokens) {
        prefill_chunk(tokens, false, true);
        if (fast_enabled) fast_tables_stale = true;
    }

    // build_speculation_row() over one verified row, with the history that row
    // conditions on (the generated prefix plus the draft tokens before it).
    void build_spec_row(std::size_t row, const float* logits, const SamplingOptions& sampling,
                        std::span<const std::uint32_t> drafts) {
        spec_counts.assign(sample_counts.begin(), sample_counts.end());
        spec_history.assign(sample_history.begin(), sample_history.end());
        for (std::size_t index = 0; index < row && index < drafts.size(); ++index) {
            const auto token = drafts[index];
            if (token < spec_counts.size()) ++spec_counts[token];
            spec_history.push_back(token);
        }
        const SamplingHistory history{spec_counts, spec_history};
        auto destination = std::span<double>(
            spec_rows.data() + row * static_cast<std::size_t>(vocab),
            static_cast<std::size_t>(vocab));
        const auto built = flint::build_speculation_row(
            std::span<const float>(logits, static_cast<std::size_t>(vocab)), sampling, history,
            destination);
        if (!built.ok()) fail(built.errors.front());
    }

    [[nodiscard]] std::span<const double> spec_row(std::size_t row) const {
        return std::span<const double>(
            spec_rows.data() + row * static_cast<std::size_t>(vocab),
            static_cast<std::size_t>(vocab));
    }

    [[nodiscard]] std::span<double> spec_row_mutable(std::size_t row) {
        return std::span<double>(spec_rows.data() + row * static_cast<std::size_t>(vocab),
                                 static_cast<std::size_t>(vocab));
    }

    void setup_speculation() {
        auto parsed = flint::speculation_settings_from_environment();
        if (!parsed.ok()) fail(parsed.errors.front());
        speculation = parsed.value;
        if (speculation.draft_tokens == 0U) return;
        drafter = std::make_unique<flint::NgramDrafter>(speculation);
        const auto rows = static_cast<std::size_t>(speculation.draft_tokens) + 1U;
        spec_rows.assign(rows * static_cast<std::size_t>(vocab), 0.0);
        verify_logits_device = dalloc_t<float>(rows * static_cast<std::size_t>(vocab),
                                              "verification logits");
        verify_logits_host = static_cast<float*>(
            palloc(rows * static_cast<std::size_t>(vocab) * sizeof(float),
                   "verification logits host"));
        const auto draft_limit = static_cast<std::uint32_t>(
            std::min<std::size_t>(speculation.draft_tokens,
                                  static_cast<std::size_t>(std::max(1, chunk_tokens))));
        if (draft_limit < speculation.draft_tokens)
            log("speculation drafts capped at " + std::to_string(draft_limit) +
                " by the prefill chunk (the sliding ring must hold a whole draft)");
        speculation.draft_tokens = draft_limit;
        drafter = std::make_unique<flint::NgramDrafter>(speculation);
        log("prompt-lookup speculation: up to " + std::to_string(speculation.draft_tokens) +
            " drafts per verified forward (STRATA_FLINT_SPECULATE=0 disables)");
    }

    void forward_pass(std::span<const std::uint32_t> tokens, bool want_logits, bool decode) {
        if (tokens.empty()) fail("no tokens");
        // Fast decode: the whole token is one captured graph, so there is no
        // host round trip and no per-layer synchronization. A prefill (or a
        // host-path token) may have moved experts between tiers, so the table
        // is rebuilt first; if an expert lost both copies the token falls back
        // to the host path, which can stream it back in.
        if (decode && fast_enabled && tokens.size() == 1U) {
            if (fast_tables_stale) {
                const auto missing = refresh_fast_table();
                fast_tables_stale = false;
                fast_residency_ok = missing == 0U;
                if (missing != 0U) {
                    if (!fast_residency_warned) {
                        log("decode falls back to the host path: " +
                            std::to_string(missing) +
                            " experts have neither a VRAM slot nor a RAM copy");
                        fast_residency_warned = true;
                    }
                } else {
                    fast_residency_warned = false;
                }
            }
            if (fast_residency_ok) {
                fast_forward_token(tokens.front());
                std::string error;
                if (!dev::check(error)) fail("CUDA: " + error);
                return;
            }
        }
        // Decode and the serial (chunk 1) reference keep the original
        // single-token path, bit for bit. Substitution stays decode-only, so
        // the serial prefill reference routes exactly like the batched one.
        if (decode || chunk_tokens <= 1) {
            const bool profile_token = decode && tokens.size() == 1U && profile.enabled();
            if (profile_token) profile.begin_token();
            for (const auto token : tokens) forward_token(token, decode);
            if (want_logits) emit_logits();
            if (profile_token) profile.finish_token();
            // The host path moves experts between tiers, so the device table
            // mirror is rebuilt before the next captured token.
            if (fast_enabled) fast_tables_stale = true;
        } else {
            std::size_t offset = 0;
            while (offset < tokens.size()) {
                const auto m = static_cast<int>(std::min<std::size_t>(
                    static_cast<std::size_t>(chunk_tokens), tokens.size() - offset));
                const auto remaining = tokens.size() - offset;
                const bool last = static_cast<std::size_t>(m) == remaining;
                prefill_chunk(tokens.subspan(offset, static_cast<std::size_t>(m)),
                              want_logits && last);
                offset += static_cast<std::size_t>(m);
            }
            // Prefill runs on the host-driven tier policy and may have moved
            // experts between tiers, so the device table is rebuilt before the
            // next captured token.
            if (fast_enabled) {
                fast_tables_stale = true;
                fast_have_routes = false;
            }
        }
        std::string error;
        if (!dev::check(error)) fail("CUDA: " + error);
    }

    void configure_substitution() {
        if (const char* value = std::getenv("STRATA_FLINT_SUBSTITUTE")) {
            auto mode = flint::parse_substitution_mode(value);
            if (!mode.ok()) fail(mode.errors.front());
            substitution_mode = mode.value;
        }
        std::uint64_t parsed = 0;
        if (const char* value = std::getenv("STRATA_FLINT_SUB_PROTECT")) {
            if (!parse_env_uint(value, parsed) || parsed > flint::kFlintTopK)
                fail("STRATA_FLINT_SUB_PROTECT must be an integer in 0..6");
            substitute_protect = static_cast<std::uint32_t>(parsed);
        }
        if (const char* value = std::getenv("STRATA_FLINT_SUB_CANDIDATES")) {
            if (!parse_env_uint(value, parsed) || parsed < flint::kFlintTopK ||
                parsed > flint::kFlintExpertLimit)
                fail("STRATA_FLINT_SUB_CANDIDATES must be an integer in 6..256");
            substitute_candidates = static_cast<std::uint32_t>(parsed);
        }
        candidate_count = substitution_mode == flint::SubstitutionMode::Off
                              ? static_cast<int>(flint::kFlintTopK)
                              : static_cast<int>(substitute_candidates);
        if (substitution_mode != flint::SubstitutionMode::Off)
            log("expert substitution ON (approximate decode): mode " +
                std::string(substitution_mode == flint::SubstitutionMode::Vram ? "vram" : "ssd") +
                ", ranks < " + std::to_string(substitute_protect) + " exact, candidates top-" +
                std::to_string(substitute_candidates));
    }

    // Parses the hybrid knobs once and creates the CPU pool, so prefill can use
    // it even when the decode fast path (and therefore the hybrid decode
    // handshake) is not active. `hybrid_nvfp4` is decided later, in
    // setup_expert_caches(), when the record encoding is known.
    void configure_hybrid() {
        hybrid_requested = true;
        std::uint64_t value = 0U;
        if (const char* text = std::getenv("STRATA_FLINT_HYBRID")) {
            if (!parse_env_uint(text, value) || value > 1U)
                fail("STRATA_FLINT_HYBRID must be 0 (off) or 1 (RAM-tier experts on the CPU)");
            hybrid_requested = value != 0U;
        }
        const unsigned cores = std::max(1U, std::thread::hardware_concurrency());
        hybrid_threads = std::min(8U, cores);
        if (const char* text = std::getenv("STRATA_FLINT_CPU_THREADS")) {
            if (!parse_env_uint(text, value) || value < 1U || value > 64U)
                fail("STRATA_FLINT_CPU_THREADS must be an integer in 1..64");
            hybrid_threads = static_cast<unsigned>(value);
        }
        if (const char* text = std::getenv("STRATA_FLINT_HYBRID_PREFILL_ROWS")) {
            if (!parse_env_uint(text, value) ||
                value > static_cast<std::uint64_t>(flint::cpu::kBatchRows))
                fail("STRATA_FLINT_HYBRID_PREFILL_ROWS must be an integer in 0..8");
            prefill_cpu_cap = static_cast<unsigned>(value);
            prefill_cpu_cap_set = true;
            prefill_cpu_max_rows = std::max(1U, prefill_cpu_cap);
        }
        if (!hybrid_requested) {
            log("hybrid off (STRATA_FLINT_HYBRID=0): every expert route stays on the GPU");
            return;
        }
        const auto isa = flint::cpu::best_isa();
        if (isa == flint::cpu::Isa::Scalar && std::getenv("STRATA_FLINT_HYBRID") == nullptr) {
            log("hybrid off: this CPU has no AVX2/AVX-512 (set STRATA_FLINT_HYBRID=1 to force "
                "the scalar kernel)");
            hybrid_requested = false;
            return;
        }
        if (prefill_cpu_cap_set && prefill_cpu_cap == 0U)
            log("hybrid prefill off: STRATA_FLINT_HYBRID_PREFILL_ROWS=0");
        hybrid_pool =
            std::make_unique<flint::cpu::ExpertPool>(hybrid_threads, hidden, moe_intermediate, isa);
        log("hybrid: " + std::to_string(hybrid_threads) + " CPU threads (" +
            flint::cpu::isa_name(isa) + "), RAM-tier experts on the CPU" +
            (prefill_cpu_cap_set && prefill_cpu_cap == 0U
                 ? ""
                 : " (prefill: RAM-tier experts on the CPU, row cap " +
                       (prefill_cpu_cap_set ? std::to_string(prefill_cpu_cap)
                                            : std::string("4 small / 8 large chunks")) +
                       ")"));
    }

    // Per-expert CPU row cap for one prefill chunk: the explicit environment
    // value when given, otherwise the measured small/large-chunk rule.
    [[nodiscard]] unsigned prefill_row_cap(int m) const noexcept {
        if (prefill_cpu_cap_set) return prefill_cpu_cap;
        return m <= kPrefillCpuSmallChunk ? kPrefillCpuSmallRows : kPrefillCpuLargeRows;
    }

    void configure_prefill() {
        std::uint64_t parsed = 0;
        if (const char* value = std::getenv("STRATA_FLINT_PREFILL_CHUNK")) {
            // Above 1024 the activation and grouped-row buffers grow linearly
            // with the chunk (about 0.4 GiB at 2048, roughly 200 expert slots
            // of VRAM) while the per-chunk expert uploads are amortized over
            // twice as many tokens.
            if (!parse_env_uint(value, parsed) || parsed < 1U || parsed > 2048U)
                fail("STRATA_FLINT_PREFILL_CHUNK must be an integer in 1..2048");
            chunk_tokens = static_cast<int>(parsed);
        }
        if (static_cast<std::uint32_t>(chunk_tokens) > max_context)
            chunk_tokens = static_cast<int>(max_context);
        if (const char* value = std::getenv("STRATA_FLINT_PRELOAD")) {
            if (!parse_env_uint(value, parsed))
                fail("STRATA_FLINT_PRELOAD must be 0 (disabled) or 1");
            preload_enabled = parsed != 0U;
        }
    }

    // Fills both tiers with the whole routed-expert set when VRAM residency
    // plus RAM can hold it, using large sequential reads, so the first prompt
    // does not have to stream its experts from NVMe.
    void preload_tiers() {
        if (!preload_enabled) return;
        const auto& layout = tiers.layout();
        const std::uint64_t resident_total =
            static_cast<std::uint64_t>(layout.resident_per_layer) * moe_layers.size();
        const std::uint64_t capacity = resident_total + ram_slots.size();
        if (capacity < total_experts_count) {
            log("preload skipped: " + std::to_string(total_experts_count) +
                " expert records do not fit VRAM residency + RAM (" + std::to_string(capacity) +
                " slots)");
            return;
        }
        const auto start = Clock::now();
        std::vector<std::uint32_t> all_experts(static_cast<std::size_t>(experts));
        for (std::size_t expert = 0; expert < all_experts.size(); ++expert)
            all_experts[expert] = static_cast<std::uint32_t>(expert);
        std::vector<flint::FlintExpertTiers::PreloadSlot> slots;
        std::uint64_t loaded = 0;
        for (const int layer : moe_layers) {
            if (!tiers.preload_layer(layer, all_experts, slots))
                fail("preload cannot map the expert set");
            for (std::size_t begin = 0; begin < slots.size(); begin += bounce.size()) {
                const std::size_t batch = std::min(bounce.size(), slots.size() - begin);
                io_pool->parallel_for(batch, [&](std::size_t task) {
                    const std::size_t index = begin + task;
                    const int vram_slot = slots[index].vram_slot;
                    if (vram_slot >= 0) {
                        read_expert(layer, static_cast<int>(index),
                                    preload_staging + index * record_bytes, bounce[task]);
                    } else {
                        read_expert(layer, static_cast<int>(index),
                                    ram_slots[static_cast<std::size_t>(slots[index].ram_slot)],
                                    bounce[task]);
                    }
                });
                // The staged quota records must reach VRAM before their
                // staging space is reused by the next batch.
                bool staged = false;
                for (std::size_t index = begin; index < begin + batch; ++index) {
                    const int vram_slot = slots[index].vram_slot;
                    if (vram_slot < 0) continue;
                    if (!dev::copy_h2d(
                            vram_arena + static_cast<std::size_t>(vram_slot) * record_bytes,
                            preload_staging + index * record_bytes,
                            static_cast<std::size_t>(record_bytes), stream))
                        fail("preload upload failed: " + dev::last_error());
                    staged = true;
                }
                if (staged && !dev::stream_synchronize(stream))
                    fail("preload upload failed: " + dev::last_error());
            }
            loaded += slots.size();
        }
        const auto elapsed = seconds_since(start);
        log("preloaded " + std::to_string(loaded) + " expert records (" +
            std::to_string((loaded * record_bytes) >> 30U) + " GiB) into VRAM residency + RAM in " +
            std::to_string(elapsed) + " s (" +
            std::to_string(elapsed > 0.0 ? static_cast<double>(loaded * record_bytes) /
                                               (elapsed * 1024.0 * 1024.0 * 1024.0)
                                         : 0.0) +
            " GiB/s)");
    }

    void initialize(const std::string& model_directory, const FlintRuntimeConfig& config) {
        cfg = config;
        if (cfg.maximum_context_tokens == 0U) fail("maximum_context_tokens must be positive");
        max_context = cfg.maximum_context_tokens;
        if (cfg.io_threads == 0U || cfg.io_threads > 64U)
            fail("io_threads must be between 1 and 64");

        std::string error;
        if (!dev::available())
            fail("CUDA is unavailable in this build; the Flint runtime has no host arithmetic fallback");
        if (!dev::initialize(cfg.device, error)) fail("CUDA initialize: " + error);
        if (!dev::check(error)) fail("CUDA check: " + error);

        configure_substitution();
        configure_prefill();
        auto loaded = flint::load_flint_checkpoint(model_directory);
        if (!loaded.ok()) fail(loaded.errors.front());
        checkpoint = std::move(loaded.value);
        model = checkpoint.config;
        if (max_context > static_cast<std::uint32_t>(model.max_position_embeddings))
            fail("maximum_context_tokens exceeds the checkpoint's max_position_embeddings");
        hidden = model.hidden_size;
        heads = model.num_attention_heads;
        kv_heads = model.num_key_value_heads;
        head_dim = model.head_dim;
        experts = model.num_experts;
        top_k = model.num_experts_per_tok;
        moe_intermediate = model.moe_intermediate_size;
        shared_intermediate = model.shared_expert_intermediate_size;
        dense_intermediate = model.intermediate_size;
        vocab = model.vocab_size;
        layers_count = model.num_hidden_layers;
        eps = static_cast<float>(model.rms_norm_eps);
        rope_theta = static_cast<float>(model.rope_theta);
        if (top_k != static_cast<int>(flint::kFlintTopK))
            fail("checkpoint top-k is not 6");

        // BF16 loads tokenizer.json; NVFP4 GGUF builds the same tokenizer from
        // the GGUF token/merge/type arrays. Both keep TokenizerContract::Flint.
        auto tokenizer_result = flint::load_flint_tokenizer(checkpoint);
        if (!tokenizer_result.ok()) fail("tokenizer: " + tokenizer_result.errors.front());
        tokenizer = std::move(tokenizer_result.value);

        direct_fds = std::make_unique<std::atomic<int>[]>(checkpoint.shard_paths.size());
        for (std::size_t i = 0; i < checkpoint.shard_paths.size(); ++i) direct_fds[i].store(-1);
        open_shards();
        stream = dev::stream_create();
        if (stream == nullptr) fail("cannot create a CUDA stream: " + dev::last_error());
        bool want_profile = false;
        std::uint64_t env_profile_value = 0;
        if (const char* value = std::getenv("STRATA_FLINT_PROFILE")) {
            if (!parse_env_uint(value, env_profile_value) || env_profile_value > 1U)
                fail("STRATA_FLINT_PROFILE must be 0 (off) or 1");
            want_profile = env_profile_value != 0U;
        }
        profile.configure(want_profile, stream);
        // One chunk of 1024 tokens keeps at most a few thousand blocks; a
        // roomier pool avoids folding events in the middle of a chunk.
        prefill_profile.configure(want_profile, stream, 8192);
        if (const char* value = std::getenv("STRATA_FLINT_DUMP_TOKENS")) {
            std::uint64_t parsed = 0;
            if (!parse_env_uint(value, parsed) || parsed > 1U)
                fail("STRATA_FLINT_DUMP_TOKENS must be 0 (off) or 1");
            dump_tokens = parsed != 0U;
        }
        staging_bytes = 64ULL << 20U;
        staging = static_cast<std::uint8_t*>(palloc(staging_bytes, "upload staging"));
        configure_hybrid();
        load_spine();
        allocate_state();
        setup_speculation();
        setup_expert_caches();
        reset();
        preload_tiers();
        setup_fast_path();
        initialized = true;
        log("ready: " + std::to_string(layers_count) + " layers, " + std::to_string(experts) +
            " experts, context " + std::to_string(max_context) + ", prefill chunk " +
            std::to_string(chunk_tokens) + " tokens, preload " +
            (preload_enabled ? "on" : "off"));
    }
};

FlintRuntime::FlintRuntime() : impl_(std::make_unique<Impl>()) {}
FlintRuntime::~FlintRuntime() = default;

ValidationResult FlintRuntime::initialize(const std::string& model_directory,
                                          const FlintRuntimeConfig& config) {
    ValidationResult result;
    if (impl_->initialized) {
        result.errors.emplace_back("Flint: runtime is already initialized");
        return result;
    }
    try {
        impl_->initialize(model_directory, config);
    } catch (const std::exception& exception) {
        impl_->teardown();
        result.errors.emplace_back(std::string("Flint: ") + exception.what());
    }
    return result;
}

void FlintRuntime::reset_sequence() {
    if (!impl_->initialized) return;
    impl_->reset();
}

ParseResult<std::vector<std::uint32_t>> FlintRuntime::tokenize(const std::string& text) const {
    ParseResult<std::vector<std::uint32_t>> result;
    if (!impl_->initialized) {
        result.errors.emplace_back("Flint runtime is not initialized");
        return result;
    }
    return impl_->tokenizer.encode(text);
}

std::string FlintRuntime::detokenize(std::span<const std::uint32_t> tokens) const {
    if (!impl_->initialized) return {};
    const auto decoded = impl_->tokenizer.decode(tokens);
    return decoded.ok() ? decoded.value : std::string();
}

ParseResult<std::vector<float>> FlintRuntime::forward_tokens(
    std::span<const std::uint32_t> tokens, FlintRunMetrics* metrics) {
    ParseResult<std::vector<float>> result;
    if (!impl_->initialized) {
        result.errors.emplace_back("Flint runtime is not initialized");
        return result;
    }
    auto& runtime = *impl_;
    // Reject ids the embedding table cannot hold before anything else: a larger
    // id would read outside the table, and a rejected call must leave an
    // existing sequence and its caches exactly as they were.
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        if (tokens[index] >= static_cast<std::uint32_t>(runtime.vocab)) {
            result.errors.emplace_back("token id " + std::to_string(tokens[index]) + " at index " +
                                       std::to_string(index) + " is outside the vocabulary of " +
                                       std::to_string(runtime.vocab) + " ids");
            return result;
        }
    }
    FlintRunMetrics local;
    runtime.active_metrics = metrics != nullptr ? metrics : &local;
    *runtime.active_metrics = FlintRunMetrics{};
    try {
        if (tokens.empty()) fail("no tokens");
        if (tokens.size() > runtime.max_context) fail("tokens exceed maximum_context_tokens");
        std::size_t reuse = 0;
        if (runtime.cfg.incremental_continuation && !runtime.sequence.empty() &&
            runtime.sequence.size() < tokens.size() &&
            std::equal(runtime.sequence.begin(), runtime.sequence.end(), tokens.begin())) {
            reuse = runtime.sequence.size();
        } else if (!runtime.sequence.empty()) {
            runtime.reset();
        }
        auto& metric = *runtime.active_metrics;
        metric.prompt_tokens = tokens.size();
        metric.reused_prompt_tokens = reuse;
        metric.prefill_tokens = tokens.size() - reuse;
        const auto start = Clock::now();
        runtime.forward_pass(tokens.subspan(reuse), true, false);
        metric.prefill_seconds = seconds_since(start);
        result.value.assign(runtime.logits_host,
                            runtime.logits_host + static_cast<std::size_t>(runtime.vocab));
    } catch (const std::exception& exception) {
        result.errors.emplace_back(exception.what());
        runtime.invalidate_expert_caches();
        try {
            runtime.reset();
        } catch (...) {
        }
    }
    runtime.active_metrics = &runtime.scratch_metrics;
    return result;
}

FlintGenerationResult FlintRuntime::generate_chat_stream(
    std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
    std::uint32_t maximum_new_tokens, const SamplingOptions& sampling,
    std::span<const std::string> stop, const std::string& reasoning_effort,
    const TokenStreamCallback& on_token) {
    FlintGenerationResult result;
    if (!impl_->initialized) {
        result.errors.emplace_back("Flint: runtime is not initialized");
        return result;
    }
    auto& runtime = *impl_;
    runtime.active_metrics = &result.metrics;
    runtime.fast_copy_bytes = 0U;
    runtime.fast_predictions = 0U;
    runtime.fast_prediction_hits = 0U;
    runtime.speculation_rounds = 0U;
    runtime.speculation_drafted = 0U;
    runtime.speculation_accepted = 0U;
    try {
        std::string message;
        if (!validate_chat_messages(messages, message)) fail(message);
        if (!validate_sampling_options(sampling, message)) fail(message);
        const auto prompt_text =
            render_flint_chat_prompt(messages, tools, reasoning_effort, true);
        auto encoded = runtime.tokenizer.encode(prompt_text);
        if (!encoded.ok()) fail("tokenizer: " + encoded.errors.front());
        result.prompt_token_ids = std::move(encoded.value);
        const auto& prompt = result.prompt_token_ids;
        result.metrics.prompt_tokens = prompt.size();
        if (prompt.size() + 1U > runtime.max_context) fail("prompt exceeds the context limit");
        std::size_t reuse = 0;
        if (runtime.cfg.incremental_continuation && !runtime.sequence.empty() &&
            runtime.sequence.size() < prompt.size() &&
            std::equal(runtime.sequence.begin(), runtime.sequence.end(), prompt.begin())) {
            reuse = runtime.sequence.size();
        } else if (!runtime.sequence.empty()) {
            if (runtime.cfg.verbose) {
                std::size_t mismatch = 0;
                while (mismatch < runtime.sequence.size() && mismatch < prompt.size() &&
                       runtime.sequence[mismatch] == prompt[mismatch])
                    ++mismatch;
                runtime.log("prefix reused 0 of " + std::to_string(runtime.sequence.size()) +
                            " cached tokens (prompt " + std::to_string(prompt.size()) +
                            "); first mismatch at token " + std::to_string(mismatch));
            }
            runtime.reset();
        }
        result.metrics.reused_prompt_tokens = reuse;
        const auto prefill_start = Clock::now();
        runtime.forward_pass(std::span<const std::uint32_t>(prompt).subspan(reuse), true, false);
        result.metrics.prefill_tokens = prompt.size() - reuse;
        result.metrics.prefill_seconds = seconds_since(prefill_start);

        std::mt19937_64 generator(sampling.seed);
        runtime.sample_counts.assign(static_cast<std::size_t>(runtime.vocab), 0U);
        runtime.sample_history.clear();
        const auto vocab_size = static_cast<std::size_t>(runtime.vocab);

        // Speculative decoding is exact for every sampler stage except future
        // entropy (which needs forward passes of its own), so a request that
        // asks for it decodes plainly.
        bool speculate = runtime.drafter != nullptr;
        if (speculate) {
            const auto supported = flint::speculation_supported(sampling);
            if (!supported.ok()) {
                speculate = false;
                if (runtime.cfg.verbose)
                    runtime.log("speculation off for this request: " + supported.errors.front());
            }
        }
        const auto acceptance = flint::speculation_acceptance_for(sampling);
        // The sampler's greedy pick applies penalties and truncation before its
        // argmax, so a raw-logit argmax is only equivalent when every stage is
        // at its identity value.
        const bool plain_greedy = sampling.temperature <= 0.0 && sampling.top_k == 0U &&
                                  sampling.top_p == 1.0 && sampling.min_p == 0.0 &&
                                  sampling.typical_p == 1.0 && sampling.xtc_probability == 0.0 &&
                                  sampling.presence_penalty == 0.0 &&
                                  sampling.frequency_penalty == 0.0 &&
                                  sampling.repetition_penalty == 1.0 &&
                                  sampling.dry_multiplier == 0.0 &&
                                  sampling.no_repeat_ngram == 0U &&
                                  sampling.future_entropy_candidates == 0U &&
                                  sampling.logit_bias.empty();
        if (speculate) runtime.drafter->reset(prompt);

        std::string text;
        std::uint32_t produced = 0U;
        bool finished = false;
        const auto decode_start = Clock::now();

        // Commits one emitted token: sampler history, EOS, output and stop
        // sequences. Returns false when the turn must end.
        const auto commit = [&](std::uint32_t token) -> bool {
            if (token < runtime.sample_counts.size()) ++runtime.sample_counts[token];
            runtime.sample_history.push_back(token);
            bool is_eos = false;
            for (const auto id : runtime.model.eos_token_ids)
                if (token == static_cast<std::uint32_t>(id)) is_eos = true;
            if (is_eos) {
                result.stopped = true;
                return false;
            }
            result.generated_token_ids.push_back(token);
            const auto piece = runtime.tokenizer.decode_token(token);
            if (piece.ok()) {
                text += piece.value;
                if (on_token && !on_token(token, piece.value)) return false;
            }
            for (const auto& suffix : stop) {
                if (!suffix.empty() && text.ends_with(suffix)) {
                    text.erase(text.size() - suffix.size());
                    result.stopped = true;
                    return false;
                }
            }
            ++produced;
            ++result.metrics.decode_tokens;
            return true;
        };

        // Feeds a committed token back to the model: one decode forward and
        // the drafter's history advance.
        const auto feed = [&](std::uint32_t token) {
            const std::uint32_t next[1] = {token};
            runtime.forward_pass(next, true, true);
            if (runtime.drafter) runtime.drafter->append(token);
        };

        // Log probabilities describe the state before the token, exactly as
        // sample_logits reports them; a speculative token is logged from its
        // own verified row.
        const auto log_token = [&](std::uint32_t token, const float* row) {
            if (sampling.return_logprobs && row != nullptr) {
                auto probe = generator;
                const SamplingHistory history{runtime.sample_counts, runtime.sample_history};
                const auto logged = sample_logits(
                    std::span<const float>(row, vocab_size), sampling, history, probe);
                if (logged.ok()) {
                    result.logprobs.push_back(logged);
                    return;
                }
            }
            TokenLogprob entry;
            entry.token = token;
            result.logprobs.push_back(std::move(entry));
        };

        const auto argmax_logits = [&](const float* values) {
            std::uint32_t best = 0U;
            float best_value = values[0];
            for (std::size_t index = 1; index < vocab_size; ++index) {
                if (values[index] > best_value) {
                    best_value = values[index];
                    best = static_cast<std::uint32_t>(index);
                }
            }
            return best;
        };
        const auto argmax_probabilities = [&](std::span<const double> values) {
            std::uint32_t best = 0U;
            double best_value = values[0];
            for (std::size_t index = 1; index < values.size(); ++index) {
                if (values[index] > best_value) {
                    best_value = values[index];
                    best = static_cast<std::uint32_t>(index);
                }
            }
            return best;
        };

        while (!finished && produced < maximum_new_tokens) {
            bool speculative = false;
            std::size_t matched = 0U;
            std::uint32_t correction = 0U;
            std::vector<std::uint32_t> draft;
            std::size_t start_position = runtime.sequence.size();

            if (speculate) {
                const auto proposal = runtime.drafter->draft();
                std::size_t budget = proposal.tokens.size();
                const std::size_t room_output = maximum_new_tokens - produced;
                const std::size_t room_context =
                    runtime.max_context > runtime.sequence.size()
                        ? static_cast<std::size_t>(runtime.max_context) - runtime.sequence.size()
                        : 0U;
                budget = std::min(budget, room_output > 1U ? room_output - 1U : 0U);
                budget = std::min(budget, room_context > 1U ? room_context - 1U : 0U);
                // The sliding ring must hold every row of one verification.
                budget = std::min<std::size_t>(
                    budget, static_cast<std::size_t>(std::max(1, runtime.chunk_tokens)));
                if (budget > 0U) {
                    draft.assign(proposal.tokens.begin(),
                                 proposal.tokens.begin() + static_cast<std::ptrdiff_t>(budget));
                    const auto drafts = std::span<const std::uint32_t>(draft.data(), draft.size());
                    runtime.verify_batch(drafts);
                    const auto row_logits = [&](std::size_t row) {
                        return row == 0U
                                   ? runtime.logits_host
                                   : runtime.verify_logits_host + (row - 1U) * vocab_size;
                    };
                    if (acceptance == flint::SpeculationAcceptance::Greedy) {
                        if (plain_greedy) {
                            while (matched < draft.size() &&
                                   argmax_logits(row_logits(matched)) == draft[matched])
                                ++matched;
                            correction = argmax_logits(row_logits(matched));
                        } else {
                            for (; matched < draft.size(); ++matched) {
                                runtime.build_spec_row(matched, row_logits(matched), sampling,
                                                       drafts);
                                if (argmax_probabilities(runtime.spec_row(matched)) !=
                                    draft[matched])
                                    break;
                            }
                            if (matched == draft.size())
                                runtime.build_spec_row(matched, row_logits(matched), sampling,
                                                       drafts);
                            correction = argmax_probabilities(runtime.spec_row(matched));
                        }
                    } else {
                        for (; matched < draft.size(); ++matched) {
                            runtime.build_spec_row(matched, row_logits(matched), sampling, drafts);
                            if (!flint::accept_draft_token(runtime.spec_row(matched), draft[matched],
                                                           generator))
                                break;
                        }
                        if (matched == draft.size()) {
                            runtime.build_spec_row(matched, row_logits(matched), sampling, drafts);
                            correction = flint::sample_row(runtime.spec_row(matched), generator);
                        } else {
                            // The residual draw: this row with the rejected
                            // draft removed, renormalized.
                            auto residual = runtime.spec_row_mutable(matched);
                            residual[draft[matched]] = 0.0;
                            double sum = 0.0;
                            for (const double value : residual) sum += value;
                            if (sum > 0.0) {
                                for (auto& value : residual) value /= sum;
                                correction = flint::sample_row(residual, generator);
                            } else {
                                correction = argmax_probabilities(runtime.spec_row(matched));
                            }
                        }
                    }
                    ++runtime.speculation_rounds;
                    runtime.speculation_drafted += draft.size();
                    runtime.speculation_accepted += matched;
                    speculative = true;
                }
            }

            if (!speculative) {
                const SamplingHistory history{runtime.sample_counts, runtime.sample_history};
                const auto sampled = sample_logits(
                    std::span<const float>(runtime.logits_host, vocab_size), sampling, history,
                    generator);
                if (!sampled.ok()) fail(sampled.errors.front());
                result.logprobs.push_back(sampled);
                const auto token = sampled.token;
                if (!commit(token)) break;
                if (produced >= maximum_new_tokens) break;
                if (runtime.sequence.size() + 1U >= runtime.max_context) break;
                feed(token);
                continue;
            }

            // The draft rows are in the K/V ring, but only the accepted prefix
            // is part of the sequence; the rewind makes the next forward
            // overwrite the rejected rows.
            std::size_t committed = 0U;
            for (std::size_t index = 0; index < matched; ++index) {
                log_token(draft[index], index == 0U
                                            ? runtime.logits_host
                                            : runtime.verify_logits_host + (index - 1U) * vocab_size);
                if (!commit(draft[index])) {
                    finished = true;
                    break;
                }
                ++committed;
                if (produced >= maximum_new_tokens) break;
            }
            runtime.sequence.resize(start_position + committed);
            {
                const auto accepted_tokens =
                    std::span<const std::uint32_t>(draft.data(), committed);
                if (runtime.drafter) runtime.drafter->append_tokens(accepted_tokens);
            }
            bool correction_emitted = false;
            if (!finished && produced < maximum_new_tokens) {
                log_token(correction, matched == 0U
                                          ? runtime.logits_host
                                          : runtime.verify_logits_host + (matched - 1U) * vocab_size);
                correction_emitted = commit(correction);
                if (!correction_emitted) finished = true;
            }
            if (finished || produced >= maximum_new_tokens) break;
            if (runtime.sequence.size() + 1U >= runtime.max_context) break;
            feed(correction);
        }
        result.metrics.decode_seconds = seconds_since(decode_start);
        result.text = std::move(text);
        if (runtime.dump_tokens) {
            // Machine-readable greedy/sampled ids, so two decode paths can be
            // compared token for token without reparsing the rendering.
            std::fprintf(stderr, "[flint tokens] prompt=%zu generated=%zu ids=",
                         result.prompt_token_ids.size(), result.generated_token_ids.size());
            for (const auto token : result.generated_token_ids)
                std::fprintf(stderr, "%u,", token);
            std::fprintf(stderr, "\n");
        }
    } catch (const std::exception& exception) {
        result.errors.emplace_back(std::string("Flint: ") + exception.what());
        runtime.invalidate_expert_caches();
        try {
            runtime.reset();
        } catch (...) {
        }
    }
    runtime.active_metrics = &runtime.scratch_metrics;
    runtime.profile.report(result.metrics.decode_tokens, result.metrics.decode_seconds);
    runtime.prefill_profile.report_prefill(result.metrics.prefill_tokens,
                                           result.metrics.prefill_seconds);
    if (runtime.cfg.verbose) {
        const auto& metric = result.metrics;
        std::fprintf(
            stderr,
            "[flint] prompt %llu (reused %llu) prefill %.2fs (%.1f tok/s) | decode %llu in %.2fs "
            "(%.2f tok/s) | experts %llu req: vram %llu ram %llu ssd %llu (%.2f GiB) | quota "
            "%zu/layer, tiers exclusive | substitutions %llu (%s)\n",
            static_cast<unsigned long long>(metric.prompt_tokens),
            static_cast<unsigned long long>(metric.reused_prompt_tokens),
            metric.prefill_seconds,
            metric.prefill_seconds > 0.0
                ? static_cast<double>(metric.prefill_tokens) / metric.prefill_seconds
                : 0.0,
            static_cast<unsigned long long>(metric.decode_tokens), metric.decode_seconds,
            metric.decode_seconds > 0.0
                ? static_cast<double>(metric.decode_tokens) / metric.decode_seconds
                : 0.0,
            static_cast<unsigned long long>(metric.expert_requests),
            static_cast<unsigned long long>(metric.vram_hits),
            static_cast<unsigned long long>(metric.ram_hits),
            static_cast<unsigned long long>(metric.ssd_reads),
            static_cast<double>(metric.ssd_bytes) / static_cast<double>(1ULL << 30U),
            runtime.tiers.layout().resident_per_layer,
            static_cast<unsigned long long>(metric.substitutions),
            runtime.substitution_mode == flint::SubstitutionMode::Vram
                ? "vram"
                : runtime.substitution_mode == flint::SubstitutionMode::Ssd ? "ssd" : "off");
        if (runtime.speculation_rounds > 0U) {
            std::fprintf(stderr,
                         "[flint] speculation: %llu verified rounds, %llu/%llu drafts accepted "
                         "(%.1f %%), %.2f tokens per forward\n",
                         static_cast<unsigned long long>(runtime.speculation_rounds),
                         static_cast<unsigned long long>(runtime.speculation_accepted),
                         static_cast<unsigned long long>(runtime.speculation_drafted),
                         runtime.speculation_drafted > 0U
                             ? 100.0 * static_cast<double>(runtime.speculation_accepted) /
                                   static_cast<double>(runtime.speculation_drafted)
                             : 0.0,
                         runtime.speculation_rounds > 0U
                             ? static_cast<double>(metric.decode_tokens) /
                                   static_cast<double>(runtime.speculation_rounds)
                             : 0.0);
        }
        if (runtime.fast_enabled) {
            const auto tokens = std::max<std::uint64_t>(1U, metric.decode_tokens);
            std::fprintf(stderr,
                         "[flint] fast path: one captured graph + device routing; prefetch "
                         "%.1f MiB/token, pool %zu slots, pool hits %llu, predictor %llu/%llu "
                         "(%.1f %%)\n",
                         static_cast<double>(runtime.fast_copy_bytes) /
                             static_cast<double>(tokens) / (1024.0 * 1024.0),
                         runtime.fast_pool_slots,
                         static_cast<unsigned long long>(runtime.fast_pool_hits),
                         static_cast<unsigned long long>(runtime.fast_prediction_hits),
                         static_cast<unsigned long long>(runtime.fast_predictions),
                         runtime.fast_predictions > 0U
                             ? 100.0 * static_cast<double>(runtime.fast_prediction_hits) /
                                   static_cast<double>(runtime.fast_predictions)
                             : 0.0);
        }
        if (runtime.prefill_cpu_experts_served > 0U) {
            std::fprintf(stderr,
                         "[flint] hybrid prefill: %llu experts / %llu rows computed on the CPU, "
                         "%.1f ms CPU wall over %llu prompt tokens (row cap %s)\n",
                         static_cast<unsigned long long>(runtime.prefill_cpu_experts_served),
                         static_cast<unsigned long long>(runtime.prefill_cpu_rows_served),
                         1000.0 * runtime.prefill_cpu_seconds,
                         static_cast<unsigned long long>(metric.prefill_tokens),
                         runtime.prefill_cpu_cap_set
                             ? std::to_string(runtime.prefill_cpu_cap).c_str()
                             : "4 small / 8 large");
        }
        if (runtime.hybrid_enabled) {
            const auto tokens = std::max<std::uint64_t>(1U, runtime.hybrid_served_tokens);
            std::fprintf(stderr,
                         "[flint] hybrid decode: %.1f RAM ranks/token, %.3f CPU ms/token, %.3f "
                         "wait ms/token (%llu tokens, %u CPU threads, %s)\n",
                         static_cast<double>(runtime.hybrid_ram_ranks) /
                             static_cast<double>(tokens),
                         1000.0 * runtime.hybrid_cpu_seconds / static_cast<double>(tokens),
                         1000.0 * runtime.hybrid_wait_seconds / static_cast<double>(tokens),
                         static_cast<unsigned long long>(runtime.hybrid_served_tokens),
                         runtime.hybrid_threads,
                         runtime.hybrid_pool
                             ? flint::cpu::isa_name(runtime.hybrid_pool->isa())
                             : flint::cpu::isa_name(flint::cpu::Isa::Scalar));
        }
    }
    return result;
}

// Reproduces chat_template.jinja: the tool preamble is inserted before the
// first non-system message, or before the final generation prompt when every
// message is a system message.
std::string render_flint_chat_prompt(std::span<const ChatMessage> messages,
                                     std::span<const ChatTool> tools,
                                     const std::string& reasoning_effort,
                                     bool enable_thinking) {
    (void)reasoning_effort;
    (void)enable_thinking;
    const std::string preamble = flint_tool_preamble(tools);
    bool tools_pending = !tools.empty();
    std::string out;
    for (const auto& message : messages) {
        if (tools_pending && message.role != ChatRole::System) {
            out += preamble;
            tools_pending = false;
        }
        switch (message.role) {
            case ChatRole::System:
                out += "<|system|>";
                out += flint_text(message.content);
                break;
            case ChatRole::User:
                out += "<|user|>";
                out += flint_text(message.content);
                break;
            case ChatRole::Assistant:
                // Content, reasoning and tool JSON are verbatim: they are what
                // the runtime generated (or re-rendered) for this turn, and
                // escaping them would tokenize differently from the cached
                // sequence and force a full re-prefill.
                out += "<|assistant|>";
                if (!message.reasoning.empty()) {
                    out += kThinkOpen;
                    out += message.reasoning;
                    out += kThinkClose;
                }
                out += message.content;
                for (const auto& call : message.tool_calls) {
                    append_flint_tool_call(out, call);
                }
                break;
            case ChatRole::Tool:
                out += "<|observation|><tool_response>";
                out += flint_text(message.content);
                out += "</tool_response>";
                break;
        }
    }
    if (tools_pending) out += preamble;
    out += "<|assistant|>";
    return out;
}

}  // namespace strata
