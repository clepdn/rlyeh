#include "inkling2_runtime_device.hpp"

#include "strata/kernels/ggml_q8_0.hpp"
#include "strata/kernels/ggml_quant_device.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <vector>

namespace strata::inkling2 {
namespace {

bool ok(cudaError_t status, const char* action, std::string& error) {
    if (status == cudaSuccess) return true;
    error = std::string("Inkling 2 CUDA: ") + action + ": " + cudaGetErrorString(status);
    return false;
}

#include "inkling2_runtime_ops.inc.cuh"

constexpr int kLayers = 24;
constexpr int kTableEntries = kLayers * kMoeExperts;

// selected[i] = table[layer][ids[i]]: the VRAM slot or mapped pinned record
// of every route of one visit.
__global__ void resolve_routes(const MoeExpert* table, const int* ids, int routes, MoeExpert* selected) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < routes) selected[i] = table[ids[i]];
}

// Hybrid decode, one token: VRAM residents go to `selected`; the others are
// listed for the CPU workers with the normed input, then `request` is
// released with a fresh sequence number. cpu = {count, ranks...} on device.
__global__ void resolve_hybrid(const MoeExpert* table, const std::int8_t* resident, const int* ids, int layer,
                               const float* x, MoeExpert* selected, CpuMailbox* box, unsigned* seq, int* cpu,
                               const int* failed) {
    // A timeout leaves the previous request owned by the CPU. Never write
    // over it; let the remaining visits drain without issuing new requests.
    if (*failed) {
        if (threadIdx.x == 0) {
            cpu[0] = 0;
            for (int r = 0; r < kMoeTop; ++r) selected[r] = table[ids[r]];
        }
        return;
    }
    __shared__ int count;
    if (threadIdx.x == 0) {
        int c = 0;
        for (int r = 0; r < kMoeTop; ++r) {
            const int e = ids[r];
            if (resident[e]) {
                selected[r] = table[e];
            } else {
                selected[r] = MoeExpert{nullptr, nullptr, 1.0F, 1.0F};
                box->rank[c] = r;
                box->expert[c] = e;
                cpu[1 + c] = r;
                ++c;
            }
        }
        box->count = static_cast<std::uint32_t>(c);
        box->layer = static_cast<std::uint32_t>(layer);
        cpu[0] = c;
        count = c;
    }
    __syncthreads();
    if (count == 0) return;
    for (int i = threadIdx.x; i < kMoeHidden; i += blockDim.x) box->x[i] = x[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned next = *seq + 1U;
        *seq = next;
        __threadfence_system();
        *static_cast<volatile std::uint32_t*>(&box->request) = next;
    }
}

// One block per CPU route: wait for the workers' reply, then move that
// route's down projection into the workspace. A missing reply sets `failed`
// after about two seconds instead of hanging the stream.
__global__ void gather_cpu(const CpuMailbox* box, const int* cpu, const unsigned* seq, float* down, int* failed) {
    const int count = cpu[0];
    if (static_cast<int>(blockIdx.x) >= count) return;
    __shared__ bool ready;
    if (threadIdx.x == 0) {
        const unsigned want = *seq;
        const auto* reply = static_cast<const volatile std::uint32_t*>(&box->reply);
        const long long start = clock64();
        bool okay = true;
        while (*reply != want) {
            if (clock64() - start > 4000000000LL) {
                atomicExch(failed, 1);
                okay = false;
                break;
            }
        }
        ready = okay;
    }
    __syncthreads();
    const auto* src = reinterpret_cast<const float4*>(box->out[blockIdx.x]);
    auto* dst = reinterpret_cast<float4*>(down + static_cast<std::size_t>(cpu[1 + blockIdx.x]) * kMoeHidden);
    for (int i = threadIdx.x; i < kMoeHidden / 4; i += blockDim.x) {
        dst[i] = ready ? __ldcv(src + i) : make_float4(0, 0, 0, 0);
    }
}

struct VisitEvents {
    cudaEvent_t attention_begin{};
    cudaEvent_t attention_end{};
    cudaEvent_t moe_begin{};
    cudaEvent_t project_begin{};
    cudaEvent_t project_end{};
    cudaEvent_t moe_end{};
    cudaEvent_t gather_begin{};
    cudaEvent_t visit_begin{};
};

}  // namespace

struct RuntimeDevice::State {
    explicit State(const RuntimeOptions& o)
        : device(o.device), profiling(o.profile), chunk(static_cast<int>(o.chunk)),
          span(static_cast<int>(o.prefill_span > o.chunk ? o.prefill_span : 0)),
          rows(static_cast<int>(o.prefill_span > o.chunk ? o.prefill_span : o.chunk)),
          stride(o.chunk * kHidden), route_pitch(rows * kMoeTop) {}
    ~State() {
        (void)cudaSetDevice(device);
        if (stream) (void)cudaStreamSynchronize(stream);
        if (copy_stream) (void)cudaStreamSynchronize(copy_stream);
        attention.reset(); // stream remains live until S4 releases its state
        for (auto event : events) if (event) (void)cudaEventDestroy(event);
        if (copy_done) (void)cudaEventDestroy(copy_done);
        if (table_ready) (void)cudaEventDestroy(table_ready);
        for (auto ptr : vram) if (ptr) (void)cudaFree(ptr);
        for (auto ptr : pinned) if (ptr) (void)cudaFreeHost(ptr);
        if (table_host) (void)cudaFreeHost(table_host);
        if (resident_host) (void)cudaFreeHost(resident_host);
        if (box) (void)cudaFreeHost(box);
        if (failed_host) (void)cudaFreeHost(failed_host);
        if (logits_host) (void)cudaFreeHost(logits_host);
        if (routes_host) (void)cudaFreeHost(routes_host);
        if (copy_stream) (void)cudaStreamDestroy(copy_stream);
        if (stream) (void)cudaStreamDestroy(stream);
    }

    const int device;
    const bool profiling;
    const int chunk;
    // Visit-major page length (0: chunked path) and the row count of the
    // page-sized buffers: residual streams, FFN input, router and expert
    // workspace, and the route log. `chunk`-sized buffers keep the same row
    // count as before.
    const int span;
    const int rows;
    const int stride;       // row stride of the chunk-sized buffers
    const int route_pitch;  // route-log row stride per visit
    cudaStream_t stream{};
    std::unique_ptr<Inkling2Attention> attention;
    std::vector<void*> vram;
    std::vector<void*> pinned;
    std::vector<cudaEvent_t> events;
    std::array<VisitEvents, kAttentionVisits> visit_events{};
    cudaEvent_t begin{}, end{};
    RuntimeProfile totals;
    std::uint32_t* ids{};
    float* current{};
    float* other{};
    std::array<float*, kMaxStreams - 1> blocks{};
    float* bank_first{};
    float* bank_last{};
    float* attn_inputs{};
    float* msg_a{};
    float* msg_kv{};
    float* controllers{};
    float* ffn_input{};   // [rows, hidden]: normalized MoE input of the page
    float* attn_out{};    // [chunk, hidden]: one tile's attention output
    float* rank{};
    float* ffn_history{};
    MoeWorkspace moe;
    // Expert residency. table[layer * 128 + expert] is read by resolve_routes;
    // table_host is its pinned staging mirror, uploaded before a forward when
    // it changed. mapped[] holds every expert's pinned-RAM entry.
    MoeExpert* table{};
    MoeExpert* table_host{};
    std::int8_t* resident{};       // device [24 * 128], uploaded with the table
    std::int8_t* resident_host{};  // pinned staging
    // Hybrid decode handshake (see CpuMailbox).
    CpuMailbox* box{};             // host address; mapped
    CpuMailbox* box_device{};
    unsigned* seq{};
    int* cpu{};
    int* failed{};
    int* failed_host{};
    float* logits_host{};   // pinned staging for the forward's outputs
    int* routes_host{};
    bool hybrid{};
    MoeExpert* selected{};
    std::vector<MoeExpert> mapped;
    std::array<std::vector<std::byte*>, 2> slot_base;
    std::array<std::size_t, 2> record_bytes{};
    std::vector<std::int8_t> active;
    struct Copy {
        int key;
        MoeExpert entry;
    };
    std::vector<Copy> in_flight;
    cudaStream_t copy_stream{};
    cudaEvent_t copy_done{};
    cudaEvent_t table_ready{};
    bool copying{};
    bool table_dirty{};
    bool grouped{};
    MoeGroup* groups{};    // [128] per visit, expert order
    int* route_list{};     // [chunk * top-k]
    int* route_log{};  // [visit][chunk][top-k]; moe.ids points into it per visit
    std::vector<std::int32_t> routes;
    int route_tokens{};
    float* logits{};
    std::vector<float> trace_buffer;

    template<typename T>
    bool alloc(T*& out, std::size_t count, std::string& error) {
        vram.push_back(nullptr);
        if (!ok(cudaMalloc(&vram.back(), count * sizeof(T)), "allocate device buffer", error)) return false;
        out = static_cast<T*>(vram.back());
        totals.vram_bytes += count * sizeof(T);
        return true;
    }

    bool event(cudaEvent_t& out, std::string& error) {
        events.push_back(nullptr);
        if (!ok(cudaEventCreate(&events.back()), "allocate timing event", error)) return false;
        out = events.back();
        return true;
    }
    bool mark(cudaEvent_t e, std::string& error) const {
        return !profiling || ok(cudaEventRecord(e, stream), "record timing event", error);
    }
    bool sum(double& ms, cudaEvent_t a, cudaEvent_t b, std::string& error) const {
        float duration{};
        if (!ok(cudaEventElapsedTime(&duration, a, b), "read timing events", error)) return false;
        ms += duration;
        return true;
    }

    bool upload_table(std::string& error) {
        table_dirty = false;
        return ok(cudaMemcpyAsync(table, table_host, kTableEntries * sizeof(MoeExpert), cudaMemcpyHostToDevice,
                                  stream), "upload expert table", error) &&
               ok(cudaMemcpyAsync(resident, resident_host, kTableEntries, cudaMemcpyHostToDevice, stream),
                  "upload residency table", error);
    }
    bool copy(float* dst, const float* src, int n, std::string& error) const {
        return ok(cudaMemcpyAsync(dst, src, static_cast<std::size_t>(n) * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream), "copy residual stream", error);
    }
    bool trace(const ResidualTrace& cb, ResidualStage stage, int visit, int pos,
               const float* data, int n, std::string& error) {
        if (!cb) return true;
        trace_buffer.resize(n);
        if (!ok(cudaMemcpyAsync(trace_buffer.data(), data, trace_buffer.size() * sizeof(float),
                                cudaMemcpyDeviceToHost, stream), "read residual trace", error) ||
            !ok(cudaStreamSynchronize(stream), "wait for residual trace", error)) return false;
        cb(stage, visit, pos, trace_buffer);
        return true;
    }
    void mix(MixInputs src, const float* query, int rows, float* out, int tokens, float eps,
             const float* norm_weight = nullptr) const {
        MixProblems problems{};
        problems.p[0] = {query, out};
        mix_fused<<<dim3(tokens, rows, 1), kReduction, 0, stream>>>(src, problems, stride, eps, norm_weight);
    }
    void mix2(MixInputs src, const float* q0, float* out0, const float* q1, float* out1, int rows, int tokens,
              float eps) const {
        MixProblems problems{};
        problems.p[0] = {q0, out0};
        problems.p[1] = {q1, out1};
        mix_fused<<<dim3(tokens, rows, 2), kReduction, 0, stream>>>(src, problems, stride, eps, nullptr);
    }
    void control3(const ControlProblems& problems, int count, int tokens, float eps) const {
        controller_down_multi<<<dim3(tokens, kRank, count), kReduction, 0, stream>>>(problems, rank, tokens, eps);
        controller_apply_multi<<<dim3(kHidden / (kReduction / 32), tokens, count), kReduction, 0, stream>>>(
            problems, rank, tokens);
    }
    void control(const ControllerWeights& w, const float* x, const float* msg, float* out,
                 int tokens, float eps) const {
        ControlProblems c{};
        c.p[0] = {x, msg, w.down, w.gain, w.forget, out};
        control3(c, 1, tokens, eps);
    }
};

RuntimeDevice::RuntimeDevice() = default;
RuntimeDevice::~RuntimeDevice() = default;
int RuntimeDevice::count() noexcept { return ggml_quant_device_count(); }

bool RuntimeDevice::initialize(const RuntimeOptions& options, std::string& error) {
    int major{}, minor{};
    if (!ggml_quant_device_initialize(options.device, major, minor, error)) return false;
    auto s = std::make_unique<State>(options);
    if (!ok(cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking), "create stream", error)) return false;
    s->attention = std::make_unique<Inkling2Attention>();
    std::size_t free_before{}, free_after{}, capacity{};
    if (!ok(cudaMemGetInfo(&free_before, &capacity), "read VRAM capacity", error) ||
        !s->attention->initialize(static_cast<int>(options.context), static_cast<int>(options.chunk), s->stream, error) ||
        !ok(cudaMemGetInfo(&free_after, &capacity), "read VRAM capacity", error)) return false;
    // S4 owns its own KV, attention workspace and attention-conv histories.
    s->totals.vram_bytes = free_before > free_after ? free_before - free_after : 0;
    // Page-sized buffers hold the per-token state a visit-major page carries
    // between visits; tile-sized ones are consumed inside one chunk of a visit
    // and keep the chunked path's footprint.
    const std::size_t chunk = options.chunk, tile = chunk * kHidden;
    const std::size_t rows = static_cast<std::size_t>(s->rows), page = rows * kHidden;
    const std::size_t routes = rows * kMoeTop;
    auto& m = s->moe;
    if (!s->alloc(s->ids, rows, error) || !s->alloc(s->current, page, error) ||
        !s->alloc(s->other, page, error) || !s->alloc(s->bank_first, page, error) ||
        !s->alloc(s->bank_last, page, error) ||
        !s->alloc(s->attn_inputs, 3 * tile, error) || !s->alloc(s->msg_a, 2 * tile, error) ||
        !s->alloc(s->msg_kv, 2 * tile, error) || !s->alloc(s->controllers, 3 * tile, error) ||
        !s->alloc(s->rank, 3 * chunk * kRank, error) || !s->alloc(s->logits, 200058, error) ||
        !s->alloc(s->ffn_history, kAttentionVisits * (kMoeConvTaps - 1) * kHidden, error) ||
        !s->alloc(m.logits, rows * kMoeExperts, error) ||
        !s->alloc(s->route_log, kAttentionVisits * routes, error) ||
        !s->alloc(m.weights, routes, error) || !s->alloc(m.situ, routes * kMoeIntermediate, error) ||
        !s->alloc(m.down, routes * kHidden, error)) return false;
    for (auto& block : s->blocks) if (!s->alloc(block, page, error)) return false;
    // Only the visit-major page path uses these, so the chunked path's
    // footprint and arena stay exactly as they were.
    if (s->span > 0 && (!s->alloc(s->ffn_input, page, error) || !s->alloc(s->attn_out, tile, error))) {
        return false;
    }
    m.ids = s->route_log;
    s->grouped = options.grouped_prefill;
    if (!s->alloc(s->table, kTableEntries, error) || !s->alloc(s->selected, routes, error) ||
        !s->alloc(s->resident, kTableEntries, error) || !s->alloc(s->seq, 1, error) ||
        !s->alloc(s->groups, kMoeExperts, error) || !s->alloc(s->route_list, routes, error) ||
        !s->alloc(s->cpu, 1 + kMoeTop, error) || !s->alloc(s->failed, 1, error) ||
        !ok(cudaHostAlloc(reinterpret_cast<void**>(&s->resident_host), kTableEntries, cudaHostAllocDefault),
            "allocate residency table", error) ||
        !ok(cudaHostAlloc(reinterpret_cast<void**>(&s->failed_host), sizeof(int), cudaHostAllocDefault),
            "allocate status word", error) ||
        !ok(cudaHostAlloc(reinterpret_cast<void**>(&s->logits_host), 200058 * sizeof(float), cudaHostAllocDefault),
            "allocate logits staging", error) ||
        !ok(cudaHostAlloc(reinterpret_cast<void**>(&s->routes_host), kAttentionVisits * routes * sizeof(int),
                          cudaHostAllocDefault), "allocate route staging", error) ||
        !ok(cudaHostAlloc(reinterpret_cast<void**>(&s->box), sizeof(CpuMailbox), cudaHostAllocMapped),
            "allocate CPU mailbox", error) ||
        !ok(cudaHostGetDevicePointer(reinterpret_cast<void**>(&s->box_device), s->box, 0), "map CPU mailbox", error) ||
        !ok(cudaMemset(s->seq, 0, sizeof(unsigned)), "clear mailbox sequence", error) ||
        !ok(cudaMemset(s->failed, 0, sizeof(int)), "clear status word", error) ||
        !ok(cudaHostAlloc(reinterpret_cast<void**>(&s->table_host), kTableEntries * sizeof(MoeExpert),
                          cudaHostAllocDefault), "allocate expert table", error) ||
        !ok(cudaStreamCreateWithFlags(&s->copy_stream, cudaStreamNonBlocking), "create copy stream", error) ||
        !ok(cudaEventCreateWithFlags(&s->copy_done, cudaEventDisableTiming), "create copy event", error) ||
        !ok(cudaEventCreateWithFlags(&s->table_ready, cudaEventDisableTiming), "create table event", error)) {
        return false;
    }
    if (s->profiling) {
        if (!s->event(s->begin, error) || !s->event(s->end, error)) return false;
        for (auto& ev : s->visit_events) {
            if (!s->event(ev.attention_begin, error) || !s->event(ev.attention_end, error) ||
                !s->event(ev.moe_begin, error) || !s->event(ev.project_begin, error) ||
                !s->event(ev.project_end, error) || !s->event(ev.moe_end, error) ||
                !s->event(ev.gather_begin, error) || !s->event(ev.visit_begin, error)) return false;
        }
    }
    state_ = std::move(s);
    return reset(error);
}

void* RuntimeDevice::save_weight(const void* source, std::size_t bytes, bool mapped, std::string& error,
                                bool expert) {
    auto& s = *state_;
    if (mapped) {
        s.pinned.push_back(nullptr);
        if (!ok(cudaHostAlloc(&s.pinned.back(), bytes, cudaHostAllocMapped), "allocate mapped experts", error)) return nullptr;
        void* address{};
        if (!ok(cudaHostGetDevicePointer(&address, s.pinned.back(), 0), "map expert address", error)) return nullptr;
        std::memcpy(s.pinned.back(), source, bytes);
        (expert ? s.totals.pinned_expert_bytes : s.totals.pinned_other_bytes) += bytes;
        return address;
    }
    std::byte* dest{};
    if (!s.alloc(dest, bytes, error) ||
        !ok(cudaMemcpy(dest, source, bytes, cudaMemcpyHostToDevice), "upload weight", error)) return nullptr;
    return dest;
}

bool RuntimeDevice::configure_experts(const RuntimeWeights& w, const RuntimeOptions& options,
                                     std::array<std::size_t, 2>& slots, std::string& error) {
    auto& s = *state_;
    slots = {0, 0};
    s.mapped.assign(kTableEntries, MoeExpert{});
    s.active.assign(kTableEntries, 0);
    std::array<std::size_t, 2> traffic{};
    for (int p = 0; p < kLayers; ++p) {
        const auto& l = w.layer[p];
        const int cls = l.experts.format == MoeExpertFormat::Nvfp4 ? 0 : 1;
        std::vector<float> gu(kMoeExperts, 1.0F), dn(kMoeExperts, 1.0F);
        if (cls == 0 && (!ok(cudaMemcpy(gu.data(), l.experts.gate_up_scales, sizeof(float) * kMoeExperts,
                                        cudaMemcpyDeviceToHost), "read expert scales", error) ||
                         !ok(cudaMemcpy(dn.data(), l.experts.down_scales, sizeof(float) * kMoeExperts,
                                        cudaMemcpyDeviceToHost), "read expert scales", error))) return false;
        const auto record = l.gate_up_bytes + l.down_bytes;
        if (s.record_bytes[cls] != 0 && s.record_bytes[cls] != record) {
            error = "Inkling 2: expert record sizes differ within a format";
            return false;
        }
        s.record_bytes[cls] = record;
        int visits = 0;
        for (const int phys : w.physical) visits += phys == p;
        traffic[cls] += static_cast<std::size_t>(visits) * record;
        for (int e = 0; e < kMoeExperts; ++e) {
            s.mapped[p * kMoeExperts + e] = {static_cast<const std::byte*>(l.experts.gate_up) + e * l.gate_up_bytes,
                                             static_cast<const std::byte*>(l.experts.down) + e * l.down_bytes,
                                             gu[e], dn[e]};
        }
    }
    std::copy(s.mapped.begin(), s.mapped.end(), s.table_host);
    std::memset(s.resident_host, 0, kTableEntries);
    std::memset(s.box, 0, sizeof(CpuMailbox));
    s.table_dirty = true;
    std::size_t free{}, capacity{};
    if (!ok(cudaMemGetInfo(&free, &capacity), "read free VRAM", error)) return false;
    const double headroom = options.vram_headroom_gib * 1073741824.0;
    double budget = static_cast<double>(free) - headroom;
    if (options.expert_cache_gib >= 0.0) budget = std::min(budget, options.expert_cache_gib * 1073741824.0);
    if (budget < 0.0) budget = 0.0;
    // Split by each class's share of a token's expert bytes.
    const double share1 = static_cast<double>(traffic[1]) / static_cast<double>(traffic[0] + traffic[1]);
    std::array<std::size_t, 2> want{
        static_cast<std::size_t>(budget * (1.0 - share1) / static_cast<double>(s.record_bytes[0])),
        static_cast<std::size_t>(budget * share1 / static_cast<double>(s.record_bytes[1]))};
    for (int cls = 0; cls < 2; ++cls) {
        want[cls] = std::min<std::size_t>(want[cls], static_cast<std::size_t>(kTableEntries));
        // Allocate in chunks so a fragmented heap still yields most slots.
        constexpr std::size_t kChunkSlots = 32;
        for (std::size_t done = 0; done < want[cls];) {
            const auto n = std::min(kChunkSlots, want[cls] - done);
            std::byte* base{};
            if (cudaMalloc(&base, n * s.record_bytes[cls]) != cudaSuccess) {
                (void)cudaGetLastError();
                break;
            }
            s.vram.push_back(base);
            s.totals.vram_bytes += n * s.record_bytes[cls];
            s.totals.expert_cache_bytes += n * s.record_bytes[cls];
            for (std::size_t i = 0; i < n; ++i) s.slot_base[cls].push_back(base + i * s.record_bytes[cls]);
            done += n;
        }
        slots[cls] = s.slot_base[cls].size();
    }
    s.totals.expert_cache_slots = slots[0] + slots[1];
    return true;
}

bool RuntimeDevice::promotions_idle(bool& idle, std::string& error) {
    auto& s = *state_;
    idle = !s.copying;
    if (idle) return true;
    const auto status = cudaEventQuery(s.copy_done);
    if (status == cudaErrorNotReady) return true;
    // The staging table may still be the source of the victims' upload.
    if (!ok(status, "wait for expert copies", error) ||
        !ok(cudaEventSynchronize(s.table_ready), "wait for expert table", error)) return false;
    idle = true;
    for (const auto& c : s.in_flight) {
        s.table_host[c.key] = c.entry;
        s.resident_host[c.key] = 1;
        s.active[c.key] = 1;
    }
    s.in_flight.clear();
    s.copying = false;
    s.table_dirty = true;
    return true;
}

bool RuntimeDevice::promote(const RuntimeWeights& w, std::span<const ExpertPromotion> promotions,
                            std::string& error) {
    auto& s = *state_;
    if (promotions.empty()) return true;
    if (s.copying) {
        error = "Inkling 2: expert promotion while copies are in flight";
        return false;
    }
    // Victims fall back to their mapped copy before the slot is overwritten:
    // the table upload is stream-ordered after the last forward and before
    // the copies, which wait for it.
    for (const auto& p : promotions) {
        if (p.victim_layer >= 0) {
            const int victim = p.victim_layer * kMoeExperts + static_cast<int>(p.victim_expert);
            s.table_host[victim] = s.mapped[victim];
            s.resident_host[victim] = 0;
            s.active[victim] = 0;
        }
    }
    if (!s.upload_table(error) ||
        !ok(cudaEventRecord(s.table_ready, s.stream), "order expert table", error) ||
        !ok(cudaStreamWaitEvent(s.copy_stream, s.table_ready, 0), "order expert copies", error)) return false;
    s.table_dirty = false;
    for (const auto& p : promotions) {
        const int key = p.layer * kMoeExperts + static_cast<int>(p.expert);
        const auto& l = w.layer[p.layer];
        std::byte* slot = s.slot_base[p.record_class][p.slot];
        const auto& src = s.mapped[key];
        if (!ok(cudaMemcpyAsync(slot, src.gate_up, l.gate_up_bytes, cudaMemcpyDefault, s.copy_stream),
                "copy expert", error) ||
            !ok(cudaMemcpyAsync(slot + l.gate_up_bytes, src.down, l.down_bytes, cudaMemcpyDefault, s.copy_stream),
                "copy expert", error)) return false;
        s.in_flight.push_back({key, {slot, slot + l.gate_up_bytes, src.gate_up_scale, src.down_scale}});
        s.totals.promotions += 1;
        s.totals.promoted_bytes += l.gate_up_bytes + l.down_bytes;
    }
    s.copying = true;
    return ok(cudaEventRecord(s.copy_done, s.copy_stream), "record expert copies", error);
}

bool RuntimeDevice::wait_promotions(std::string& error) {
    auto& s = *state_;
    return !s.copying || ok(cudaEventSynchronize(s.copy_done), "wait for expert copies", error);
}

CpuMailbox* RuntimeDevice::mailbox() noexcept { return state_->box; }
std::span<const MoeExpert> RuntimeDevice::mapped_experts() const noexcept { return state_->mapped; }
void RuntimeDevice::set_hybrid(bool enabled) noexcept { state_->hybrid = enabled; }

bool RuntimeDevice::vram_resident(int layer, int expert) const noexcept {
    const auto& s = *state_;
    const int key = layer * kMoeExperts + expert;
    return key >= 0 && key < static_cast<int>(s.active.size()) && s.active[key] != 0;
}

bool RuntimeDevice::reset(std::string& error) {
    auto& s = *state_;
    if (!ok(cudaSetDevice(s.device), "select device", error) ||
        !ok(cudaStreamSynchronize(s.stream), "drain compute stream", error)) return false;
    if (s.hybrid && std::atomic_ref(s.box->request).load(std::memory_order_acquire) !=
                        std::atomic_ref(s.box->reply).load(std::memory_order_acquire)) {
        error = "Inkling 2: CPU expert reply still pending; retry reset after the workers finish";
        return false;
    }
    s.route_tokens = 0;
    s.routes.clear();
    return ok(cudaMemsetAsync(s.failed, 0, sizeof(int), s.stream), "clear CPU handshake status", error) &&
           s.attention->reset(error) &&
           ok(cudaMemsetAsync(s.ffn_history, 0, kAttentionVisits * (kMoeConvTaps - 1) * kHidden * sizeof(float),
                              s.stream), "clear FFN histories", error) &&
           ok(cudaStreamSynchronize(s.stream), "reset sequence", error);
}

bool RuntimeDevice::forward(const RuntimeWeights& w, int position, std::span<const std::uint32_t> ids,
                            std::span<float> logits, const ResidualTrace& trace, std::string& error) {
    auto& s = *state_;
    const auto launch_start = std::chrono::steady_clock::now();
    const int tokens = static_cast<int>(ids.size());
    const int size = tokens * kHidden;
    bool idle{};
    if (!ok(cudaSetDevice(s.device), "select device", error) || !promotions_idle(idle, error)) return false;
    // On launch failure or a throwing trace callback, no publication may
    // race the CPU workers parking when this call returns.
    struct DrainOnError {
        cudaStream_t stream;
        ~DrainOnError() { if (stream) (void)cudaStreamSynchronize(stream); }
    } drain{s.stream};
    if (!s.mark(s.begin, error) ||
        !ok(cudaMemcpyAsync(s.ids, ids.data(), ids.size_bytes(), cudaMemcpyHostToDevice, s.stream),
            "upload token IDs", error)) return false;
    if (s.table_dirty && !s.upload_table(error)) return false;
    float* cur = s.current;
    float* branch = s.other;
    embed_rows<<<tokens, kReduction, 0, s.stream>>>(static_cast<const GgmlBlockQ8_0*>(w.embedding), s.ids, cur);
    rms_rows<<<tokens, kReduction, 0, s.stream>>>(cur, w.embedding_norm, cur, w.eps);
    if (!s.trace(trace, ResidualStage::Embedding, -1, position, cur, size, error)) return false;

    int saved = 0;
    const int core_length = w.core_end - w.core_begin;
    const int core_limit = w.core_begin + core_length * w.core_loops;
    const MixInputs bank{{s.bank_first, s.bank_last}, 2};
    auto mix_current = [&](const float* queries, int rows, float* out, int n, const float* norm = nullptr) {
        MixInputs mix{};
        // Match the reference order: latest saved block first, current last.
        for (int i = 0; i < saved; ++i) mix.ptr[i] = s.blocks[saved - i - 1];
        mix.ptr[saved] = cur + (tokens - n) * kHidden;
        if (n != tokens) {
            for (int i = 0; i < saved; ++i) mix.ptr[i] += (tokens - n) * kHidden;
        }
        mix.count = saved + 1;
        s.mix(mix, queries, rows, out, n, w.eps, norm);
    };
    for (int v = 0; v < kAttentionVisits; ++v) {
        const int p = w.physical[v];
        const auto& l = w.layer[p];
        const auto& ev = s.visit_events[v];
        if (!s.mark(ev.visit_begin, error)) return false;
        const bool messages = v >= w.core_begin + core_length && v < core_limit;
        if (messages && p == w.core_begin) {
            // E and the prelude stream B0 stay in slots 0,1. Snapshot B1
            // and B2 of the previous pass, and restart from B0, not B2.
            if (!s.copy(s.bank_first, s.blocks[2], size, error) ||
                !s.copy(s.bank_last, cur, size, error) ||
                !s.copy(cur, s.blocks[1], size, error)) return false;
            saved = 1;
        }
        const float* q = cur;
        const float* k = cur;
        const float* val = cur;
        if (l.attn_query) {
            mix_current(l.attn_query, l.sliding ? 1 : 3, s.attn_inputs, tokens);
            q = s.attn_inputs;
            k = l.sliding ? q : q + s.stride;
            val = l.sliding ? q : k + s.stride;
        }
        if (messages) {
            const int offset = 2 * (p - w.core_begin) * kHidden;
            s.mix2(bank, w.loop_query + offset, s.msg_a, w.loop_kv_query + offset, s.msg_kv, 2, tokens, w.eps);
            ControlProblems c{};
            const ControllerWeights* cw = l.control.data();
            c.p[0] = {q, s.msg_a, cw[0].down, cw[0].gain, cw[0].forget, s.controllers};
            c.p[1] = {k, s.msg_kv, cw[1].down, cw[1].gain, cw[1].forget, s.controllers + s.stride};
            c.p[2] = {val, s.msg_kv + s.stride, cw[2].down, cw[2].gain, cw[2].forget, s.controllers + 2 * s.stride};
            s.control3(c, 3, tokens, w.eps);
            q = s.controllers;
            k = q + s.stride;
            val = k + s.stride;
        }
        if (!s.mark(ev.attention_begin, error) ||
            !s.attention->forward(v, position, tokens, l.attention, {q, k, val}, branch, error) ||
            !s.mark(ev.attention_end, error)) {
            error = "Inkling 2 attention visit " + std::to_string(v) + ": " + error;
            return false;
        }
        if (p % w.residual_block_size == 0) {
            // Re-entering the core pushes the same B0; avoid aliased copies.
            if (!(messages && p == w.core_begin) && !s.copy(s.blocks[saved], cur, size, error)) return false;
            ++saved;
            std::swap(cur, branch);
        } else {
            add_residual<<<(size + 255) / 256, 256, 0, s.stream>>>(cur, branch, size);
        }
        if (!s.trace(trace, ResidualStage::Attention, v, position, cur, size, error)) return false;
        if (messages) {
            mix_current(l.ffn_query, 1, s.attn_inputs, tokens);
            s.control(l.control[3], s.attn_inputs, s.msg_a + s.stride, s.controllers, tokens, w.eps);
            rms_rows<<<tokens, kReduction, 0, s.stream>>>(s.controllers, l.ffn_norm, s.attn_inputs, w.eps);
        } else {
            mix_current(l.ffn_query, 1, s.attn_inputs, tokens, l.ffn_norm);  // fused rms_rows
        }
        MoeWorkspace moe = s.moe;
        moe.ids = s.route_log + v * s.route_pitch;
        MoeExpertAccess experts = l.experts;
        experts.selected = s.selected;
        if (!s.mark(ev.moe_begin, error) ||
            !moe_route(l.router, s.attn_inputs, tokens, moe, {}, s.stream, error)) {
            error = "Inkling 2 MoE visit " + std::to_string(v) + ": " + error;
            return false;
        }
        const bool hybrid = s.hybrid && tokens == 1;
        const bool grouped = s.grouped && tokens > 1;
        if (grouped) {
            if (!s.mark(ev.project_begin, error) ||
                !moe_build_groups(s.table + p * kMoeExperts, moe.ids, tokens, s.groups, s.route_list, s.stream, error) ||
                !moe_project_grouped(l.experts.format, s.groups, kMoeExperts, tokens, s.route_list, s.attn_inputs,
                                     tokens, w.beta, w.linear_beta, moe, s.stream, error)) {
                error = "Inkling 2 MoE visit " + std::to_string(v) + ": " + error;
                return false;
            }
        } else if (hybrid) {
            resolve_hybrid<<<1, 256, 0, s.stream>>>(s.table + p * kMoeExperts, s.resident + p * kMoeExperts,
                                                    moe.ids, p, s.attn_inputs, s.selected, s.box_device, s.seq, s.cpu,
                                                    s.failed);
        } else {
            resolve_routes<<<(tokens * kMoeTop + 255) / 256, 256, 0, s.stream>>>(
                s.table + p * kMoeExperts, moe.ids, tokens * kMoeTop, s.selected);
        }
        if (!grouped && (!s.mark(ev.project_begin, error) ||
            !moe_project(experts, s.attn_inputs, tokens, w.beta, w.linear_beta, moe, {}, s.stream, error))) {
            error = "Inkling 2 MoE visit " + std::to_string(v) + ": " + error;
            return false;
        }
        if (!s.mark(ev.gather_begin, error)) return false;
        if (hybrid) {
            gather_cpu<<<kMoeTop, 256, 0, s.stream>>>(s.box_device, s.cpu, s.seq, moe.down, s.failed);
        }
        if (!s.mark(ev.project_end, error) ||
            !moe_combine(l.ffn_conv, s.ffn_history + v * (kMoeConvTaps - 1) * kHidden,
                         branch, tokens, moe, {}, s.stream, error) || !s.mark(ev.moe_end, error)) {
            error = "Inkling 2 MoE visit " + std::to_string(v) + ": " + error;
            return false;
        }
        add_residual<<<(size + 255) / 256, 256, 0, s.stream>>>(cur, branch, size);
        if (!s.trace(trace, ResidualStage::Ffn, v, position, cur, size, error)) return false;
    }
    if (trace) {
        mix_current(w.output_query, 1, s.attn_inputs, tokens);
        rms_rows<<<tokens, kReduction, 0, s.stream>>>(s.attn_inputs, w.output_norm, s.attn_inputs, w.eps);
        if (!s.trace(trace, ResidualStage::OutputNorm, -1, position, s.attn_inputs, size, error)) return false;
    }
    if (!logits.empty()) {
        if (!trace) mix_current(w.output_query, 1, s.attn_inputs, 1, w.output_norm);
        const float* last = s.attn_inputs + (trace ? (tokens - 1) * kHidden : 0);
        if (!ggml_q8_0_matvec_device(w.output, w.vocab, kHidden, last, 1, s.logits, s.stream, error)) return false;
        softcap_logits<<<(w.vocab + 255) / 256, 256, 0, s.stream>>>(s.logits, w.vocab, w.softcap);
        if (!ok(cudaMemcpyAsync(s.logits_host, s.logits, logits.size_bytes(), cudaMemcpyDeviceToHost,
                               s.stream), "read logits", error)) return false;
    }
    {
        s.route_tokens = tokens;
        if (!ok(cudaMemcpy2DAsync(s.routes_host, tokens * kMoeTop * sizeof(int), s.route_log,
                                  s.route_pitch * sizeof(int), tokens * kMoeTop * sizeof(int),
                                  kAttentionVisits, cudaMemcpyDeviceToHost, s.stream), "read routes", error)) return false;
    }
    if (s.hybrid && tokens == 1 && (!ok(cudaMemcpyAsync(s.failed_host, s.failed, sizeof(int), cudaMemcpyDeviceToHost, s.stream),
                         "read CPU handshake status", error))) return false;
    if (!ok(cudaPeekAtLastError(), "launch forward", error) || !s.mark(s.end, error)) return false;
    s.totals.launch_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - launch_start).count();
    if (!ok(cudaStreamSynchronize(s.stream), "wait for forward", error)) return false;
    drain.stream = nullptr;
    if (!logits.empty()) std::memcpy(logits.data(), s.logits_host, logits.size_bytes());
    s.routes.assign(s.routes_host, s.routes_host + static_cast<std::size_t>(kAttentionVisits) * tokens * kMoeTop);
    if (s.hybrid && tokens == 1 && *s.failed_host != 0) {
        error = "Inkling 2: CPU expert workers did not answer";
        return false;
    }
    if (s.profiling) {
        if (!s.sum(s.totals.total_ms, s.begin, s.end, error)) return false;
        for (const auto& ev : s.visit_events) {
            if (!s.sum(s.totals.attention_ms, ev.attention_begin, ev.attention_end, error) ||
                !s.sum(s.totals.moe_ms, ev.moe_begin, ev.moe_end, error) ||
                !s.sum(s.totals.projection_ms, ev.project_begin, ev.project_end, error) ||
                !s.sum(s.totals.gather_ms, ev.gather_begin, ev.project_end, error) ||
                !s.sum(s.totals.pre_attention_ms, ev.visit_begin, ev.attention_begin, error) ||
                !s.sum(s.totals.pre_moe_ms, ev.attention_end, ev.moe_begin, error)) return false;
        }
    }
    return true;
}

bool RuntimeDevice::forward_span(const RuntimeWeights& w, int position, std::span<const std::uint32_t> ids,
                                 std::span<float> logits, const ResidualTrace& trace, std::string& error) {
    auto& s = *state_;
    const auto launch_start = std::chrono::steady_clock::now();
    const int tokens = static_cast<int>(ids.size());
    // Fail closed on a partition that would move. A page from any chunk-aligned
    // start keeps the chunked boundaries (both paths step by chunk from the
    // current position), so this is deliberately strict: a caller that appends
    // one token and then a page is refused here rather than reasoned about.
    // The executor appends one prompt then one-token decodes, so it never is.
    if (s.span <= 0 || tokens <= 1 || tokens > s.span || position < 0 || position % s.chunk != 0) {
        error = "Inkling 2: a prefill page must hold 2.." + std::to_string(s.span) +
                " tokens from a chunk-aligned position";
        return false;
    }
    // Attention, the loop messages and the controllers are still issued one
    // chunk at a time: a different tile length would change the attention
    // split shape and the grouped projection's kernel variant, and with them
    // the reduction order. The expert step is the only part that spans the page.
    const int size = tokens * kHidden;
    bool idle{};
    if (!ok(cudaSetDevice(s.device), "select device", error) || !promotions_idle(idle, error)) return false;
    struct DrainOnError {
        cudaStream_t stream;
        ~DrainOnError() { if (stream) (void)cudaStreamSynchronize(stream); }
    } drain{s.stream};
    if (!s.mark(s.begin, error) ||
        !ok(cudaMemcpyAsync(s.ids, ids.data(), ids.size_bytes(), cudaMemcpyHostToDevice, s.stream),
            "upload token IDs", error)) return false;
    if (s.table_dirty && !s.upload_table(error)) return false;
    float* cur = s.current;
    float* branch = s.other;
    embed_rows<<<tokens, kReduction, 0, s.stream>>>(static_cast<const GgmlBlockQ8_0*>(w.embedding), s.ids, cur);
    rms_rows<<<tokens, kReduction, 0, s.stream>>>(cur, w.embedding_norm, cur, w.eps);
    if (!s.trace(trace, ResidualStage::Embedding, -1, position, cur, size, error)) return false;

    int saved = 0;
    const int core_length = w.core_end - w.core_begin;
    const int core_limit = w.core_begin + core_length * w.core_loops;
    // Stream mix of the tile at `offset` of the page, over `streams` saved
    // blocks plus the current stream. Inputs are page rows, the result is a
    // chunk-sized tile buffer, so the stream count is the only state that
    // crosses a visit here.
    auto mix_rows = [&](int streams, const float* queries, int query_rows, float* out, int offset, int n,
                        const float* norm = nullptr) {
        // `out` is a tile-sized buffer written with the chunk row stride, so a
        // multi-row result is only valid for a full chunk.
        MixInputs mix{};
        for (int i = 0; i < streams; ++i) {
            mix.ptr[i] = s.blocks[streams - i - 1] + static_cast<std::size_t>(offset) * kHidden;
        }
        mix.ptr[streams] = cur + static_cast<std::size_t>(offset) * kHidden;
        mix.count = streams + 1;
        s.mix(mix, queries, query_rows, out, n, w.eps, norm);
    };
    for (int v = 0; v < kAttentionVisits; ++v) {
        const int p = w.physical[v];
        const auto& l = w.layer[p];
        const auto& ev = s.visit_events[v];
        if (!s.mark(ev.visit_begin, error)) return false;
        const bool messages = v >= w.core_begin + core_length && v < core_limit;
        const bool restart = messages && p == w.core_begin;
        if (restart) {
            // E and the prelude stream B0 stay in slots 0,1. Snapshot B1 and
            // B2 of the previous pass and restart from B0, not B2. Page-wide:
            // the shift does not depend on the tile.
            if (!s.copy(s.bank_first, s.blocks[2], size, error) ||
                !s.copy(s.bank_last, cur, size, error) ||
                !s.copy(cur, s.blocks[1], size, error)) return false;
            saved = 1;
        }
        const bool block_start = p % w.residual_block_size == 0;
        for (int offset = 0; offset < tokens; offset += s.chunk) {
            const int n = std::min(s.chunk, tokens - offset);
            const auto row = static_cast<std::size_t>(offset) * kHidden;
            const int nsize = n * kHidden;
            const float* q = cur + row;
            const float* k = q;
            const float* val = q;
            if (l.attn_query) {
                mix_rows(saved, l.attn_query, l.sliding ? 1 : 3, s.attn_inputs, offset, n);
                q = s.attn_inputs;
                k = l.sliding ? q : q + s.stride;
                val = l.sliding ? q : k + s.stride;
            }
            if (messages) {
                const int msg_offset = 2 * (p - w.core_begin) * kHidden;
                MixInputs mix{};
                mix.ptr[0] = s.bank_first + row;
                mix.ptr[1] = s.bank_last + row;
                mix.count = 2;
                s.mix2(mix, w.loop_query + msg_offset, s.msg_a, w.loop_kv_query + msg_offset, s.msg_kv, 2, n,
                       w.eps);
                ControlProblems c{};
                const ControllerWeights* cw = l.control.data();
                c.p[0] = {q, s.msg_a, cw[0].down, cw[0].gain, cw[0].forget, s.controllers};
                c.p[1] = {k, s.msg_kv, cw[1].down, cw[1].gain, cw[1].forget, s.controllers + s.stride};
                c.p[2] = {val, s.msg_kv + s.stride, cw[2].down, cw[2].gain, cw[2].forget,
                          s.controllers + 2 * s.stride};
                s.control3(c, 3, n, w.eps);
                q = s.controllers;
                k = q + s.stride;
                val = k + s.stride;
            }
            // The visit's timing spans are recorded once: before its first
            // tile and after its last one, so attention_ms covers the visit's
            // whole tile loop. Reading an event pair before the stream has
            // reached it would fail with cudaErrorNotReady, so every sum
            // happens after the synchronize at the end of this call.
            const bool first_tile = offset == 0;
            const bool last_tile = offset + n == tokens;
            if ((first_tile && !s.mark(ev.attention_begin, error)) ||
                !s.attention->forward(v, position + offset, n, l.attention, {q, k, val}, s.attn_out, error) ||
                (last_tile && !s.mark(ev.attention_end, error))) {
                error = "Inkling 2 attention visit " + std::to_string(v) + ": " + error;
                return false;
            }
            if (block_start) {
                // Row-wise per tile: save the incoming stream, then replace it
                // with the visit's output. The counter and the swap are per
                // visit and land after the visit's last tile.
                if (!restart && !s.copy(s.blocks[saved] + row, cur + row, nsize, error)) return false;
                if (!s.copy(cur + row, s.attn_out, nsize, error)) return false;
            } else {
                add_residual<<<(nsize + 255) / 256, 256, 0, s.stream>>>(cur + row, s.attn_out, nsize);
            }
            if (!s.trace(trace, ResidualStage::Attention, v, position + offset, cur + row, nsize, error)) {
                return false;
            }
            // The FFN input is mixed AFTER this visit's bank save, exactly as
            // forward() mixes it after `++saved`: at a block-start visit it
            // includes the incoming stream that visit just saved.
            const int ffn_streams = saved + (block_start ? 1 : 0);
            if (messages) {
                mix_rows(ffn_streams, l.ffn_query, 1, s.attn_inputs, offset, n);
                s.control(l.control[3], s.attn_inputs, s.msg_a + s.stride, s.controllers, n, w.eps);
                rms_rows<<<n, kReduction, 0, s.stream>>>(s.controllers, l.ffn_norm, s.ffn_input + row, w.eps);
            } else {
                mix_rows(ffn_streams, l.ffn_query, 1, s.ffn_input + row, offset, n, l.ffn_norm);
            }
        }
        if (block_start) ++saved;
        // Expert step over the whole page: one record read per routed expert.
        MoeWorkspace moe = s.moe;
        moe.ids = s.route_log + v * s.route_pitch;
        MoeExpertAccess experts = l.experts;
        experts.selected = s.selected;
        if (!s.mark(ev.moe_begin, error) ||
            !moe_route(l.router, s.ffn_input, tokens, moe, {}, s.stream, error)) {
            error = "Inkling 2 MoE visit " + std::to_string(v) + ": " + error;
            return false;
        }
        if (s.grouped) {
            if (!s.mark(ev.project_begin, error) ||
                !moe_build_groups(s.table + p * kMoeExperts, moe.ids, tokens, s.groups, s.route_list, s.stream,
                                  error) ||
                !moe_project_grouped(l.experts.format, s.groups, kMoeExperts, tokens, s.route_list, s.ffn_input,
                                     tokens, w.beta, w.linear_beta, moe, s.stream, error)) {
                error = "Inkling 2 MoE visit " + std::to_string(v) + ": " + error;
                return false;
            }
        } else {
            resolve_routes<<<(tokens * kMoeTop + 255) / 256, 256, 0, s.stream>>>(
                s.table + p * kMoeExperts, moe.ids, tokens * kMoeTop, s.selected);
            if (!s.mark(ev.project_begin, error) ||
                !moe_project(experts, s.ffn_input, tokens, w.beta, w.linear_beta, moe, {}, s.stream, error)) {
                error = "Inkling 2 MoE visit " + std::to_string(v) + ": " + error;
                return false;
            }
        }
        if (!s.mark(ev.gather_begin, error)) return false;
        if (!s.mark(ev.project_end, error) ||
            !moe_combine(l.ffn_conv, s.ffn_history + v * (kMoeConvTaps - 1) * kHidden, branch, tokens, moe, {},
                         s.stream, error) || !s.mark(ev.moe_end, error)) {
            error = "Inkling 2 MoE visit " + std::to_string(v) + ": " + error;
            return false;
        }
        add_residual<<<(size + 255) / 256, 256, 0, s.stream>>>(cur, branch, size);
        if (!s.trace(trace, ResidualStage::Ffn, v, position, cur, size, error)) return false;
    }
    if (trace) {
        for (int offset = 0; offset < tokens; offset += s.chunk) {
            const int n = std::min(s.chunk, tokens - offset);
            mix_rows(saved, w.output_query, 1, s.attn_out, offset, n);
            rms_rows<<<n, kReduction, 0, s.stream>>>(s.attn_out, w.output_norm, s.attn_out, w.eps);
            if (!s.trace(trace, ResidualStage::OutputNorm, -1, position + offset, s.attn_out, n * kHidden,
                         error)) return false;
        }
    }
    if (!logits.empty()) {
        mix_rows(saved, w.output_query, 1, s.attn_inputs, tokens - 1, 1, w.output_norm);
        if (!ggml_q8_0_matvec_device(w.output, w.vocab, kHidden, s.attn_inputs, 1, s.logits, s.stream, error)) {
            return false;
        }
        softcap_logits<<<(w.vocab + 255) / 256, 256, 0, s.stream>>>(s.logits, w.vocab, w.softcap);
        if (!ok(cudaMemcpyAsync(s.logits_host, s.logits, logits.size_bytes(), cudaMemcpyDeviceToHost,
                                s.stream), "read logits", error)) return false;
    }
    {
        s.route_tokens = tokens;
        if (!ok(cudaMemcpy2DAsync(s.routes_host, tokens * kMoeTop * sizeof(int), s.route_log,
                                  s.route_pitch * sizeof(int), tokens * kMoeTop * sizeof(int),
                                  kAttentionVisits, cudaMemcpyDeviceToHost, s.stream), "read routes", error)) {
            return false;
        }
    }
    if (!ok(cudaPeekAtLastError(), "launch forward", error) || !s.mark(s.end, error)) return false;
    s.totals.launch_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - launch_start).count();
    if (!ok(cudaStreamSynchronize(s.stream), "wait for forward", error)) return false;
    drain.stream = nullptr;
    if (!logits.empty()) std::memcpy(logits.data(), s.logits_host, logits.size_bytes());
    s.routes.assign(s.routes_host, s.routes_host + static_cast<std::size_t>(kAttentionVisits) * tokens * kMoeTop);
    if (s.profiling) {
        if (!s.sum(s.totals.total_ms, s.begin, s.end, error)) return false;
        for (const auto& ev : s.visit_events) {
            if (!s.sum(s.totals.attention_ms, ev.attention_begin, ev.attention_end, error) ||
                !s.sum(s.totals.moe_ms, ev.moe_begin, ev.moe_end, error) ||
                !s.sum(s.totals.projection_ms, ev.project_begin, ev.project_end, error) ||
                !s.sum(s.totals.gather_ms, ev.gather_begin, ev.project_end, error) ||
                !s.sum(s.totals.pre_attention_ms, ev.visit_begin, ev.attention_begin, error) ||
                !s.sum(s.totals.pre_moe_ms, ev.attention_end, ev.moe_begin, error)) return false;
        }
    }
    return true;
}

RuntimeProfile RuntimeDevice::profile() const noexcept { return state_->totals; }
std::span<const std::int32_t> RuntimeDevice::last_routes(int& tokens) const noexcept {
    tokens = state_->route_tokens;
    return state_->routes;
}
void RuntimeDevice::clear_timings() noexcept {
    auto& t = state_->totals;
    t.total_ms = t.attention_ms = t.moe_ms = t.projection_ms = t.gather_ms = t.pre_attention_ms = t.pre_moe_ms = t.launch_ms = 0.0;
    t.promotions = t.promoted_bytes = 0;
}

}  // namespace strata::inkling2
