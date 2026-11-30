#include "inkling2_runtime_device.hpp"

#include "strata/models/inkling2/inkling2_cartridge.hpp"

#include "strata/models/inkling2/inkling2_kv4.hpp"

#include "strata/kernels/ggml_q8_0.hpp"
#include "strata/kernels/ggml_quant_device.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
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
// A cartridge carries whole rings: its FFN section is the FFN post-conv ring, so
// the two widths are the same constant or the mount lands on the wrong stride.
static_assert(kCartridgeHistory == kMoeConvHistory, "a cartridge's FFN section must be the FFN ring");
// Below this many tokens a visit has too few routes per expert for a ring
// copy to pay: a decode step reads its eight routes where they are.
constexpr int kStageMinTokens = 32;

// Copy a token-major FP32 activation span into one BF16 tap slot.
__global__ void capture_taps(const float* source, std::uint16_t* destination, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned bits = __float_as_uint(source[i]);
    bits = (bits + 0x7FFFu + ((bits >> 16) & 1U)) >> 16;
    destination[i] = static_cast<std::uint16_t>(bits);
}

// One BF16 emission of the embedding stage for `embed_token`.
__global__ void bf16_row(const float* source, std::uint16_t* destination, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned bits = __float_as_uint(source[i]);
    bits = (bits + 0x7FFFu + ((bits >> 16) & 1U)) >> 16;
    destination[i] = static_cast<std::uint16_t>(bits);
}

// A hybrid multi-token forward groups the routes it can serve from VRAM and
// hands the rest to the CPU workers, so the grouped projection needs a table in
// which a non-resident expert reads as absent: moe_project_grouped skips a group
// whose matrices are null. The residency of every expert is fixed for the
// duration of one forward, so this runs once per forward.
__global__ void mark_hybrid_table(const MoeExpert* table, const std::int8_t* resident, MoeExpert* out,
                                  int entries) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= entries) return;
    out[i] = resident[i] ? table[i] : MoeExpert{nullptr, nullptr, 1.0F, 1.0F};
}

// selected[i] = table[layer][ids[i]]: the VRAM slot or mapped pinned record
// of every route of one visit.
__global__ void resolve_routes(const MoeExpert* table, const int* ids, int routes, MoeExpert* selected) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < routes) selected[i] = table[ids[i]];
}

// Point one wave's groups at their staged VRAM copies. moe_build_groups writes
// one group per expert in expert order (empty ones included), so group i of the
// full table is expert i; `slot` holds the visit's ring slot per expert, or -1
// for an expert whose group keeps reading its mapped record.
__global__ void retarget_groups(MoeGroup* groups, int first_expert, int count, const std::int32_t* slot,
                               std::byte* const* ring, std::size_t gate_up_bytes) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto placed = slot[first_expert + i];
    if (placed < 0) return;
    std::byte* record = ring[placed];
    groups[i].expert.gate_up = record;
    groups[i].expert.down = record + gate_up_bytes;
}

// Hybrid decode, one token: VRAM residents go to `selected`; the others are
// listed for the CPU workers with the normed input, then `request` is
// released with a fresh sequence number. cpu = {count, ranks...} on device.
__global__ void resolve_hybrid(const MoeExpert* table, const std::int8_t* resident, const int* ids, int layer,
                               int tokens, const float* x, MoeExpert* selected, CpuMailbox* box, unsigned* seq,
                               int* cpu, const int* failed) {
    // A timeout leaves the previous request owned by the CPU. Never write
    // over it; let the remaining visits drain without issuing new requests.
    if (*failed) {
        if (threadIdx.x == 0) {
            cpu[0] = 0;
            for (int r = 0; r < tokens * kMoeTop; ++r) selected[r] = table[ids[r]];
        }
        return;
    }
    __shared__ int count;
    if (threadIdx.x == 0) {
        int c = 0;
        for (int r = 0; r < tokens * kMoeTop; ++r) {
            const int e = ids[r];
            if (resident[e]) {
                selected[r] = table[e];
            } else {
                selected[r] = MoeExpert{nullptr, nullptr, 1.0F, 1.0F};
                box->route[c] = r;
                box->expert[c] = e;
                box->token[c] = r / kMoeTop;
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
    // Every row's normed input goes over, because the routes of one request can
    // belong to different sequences.
    for (int i = threadIdx.x; i < tokens * kMoeHidden; i += blockDim.x) {
        box->x[i / kMoeHidden][i % kMoeHidden] = x[i];
    }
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

// FFN post-conv history of one sequence: one ring of kMoeConvHistory slots per
// channel and visit (see inkling2_moe.hpp: it is addressed by position, so a
// verify that keeps fewer positions than it consumed needs no rewinding).
constexpr std::size_t ffn_history_bytes() noexcept {
    return sizeof(float) * kAttentionVisits * kMoeConvHistory * kHidden;
}

}  // namespace

struct RuntimeDevice::State {
    explicit State(const RuntimeOptions& o)
        : device(o.device), profiling(o.profile), chunk(static_cast<int>(o.chunk)),
          span(static_cast<int>(o.prefill_span > o.chunk ? o.prefill_span : 0)),
          rows(static_cast<int>(o.prefill_span > o.chunk ? o.prefill_span : o.chunk)),
          stride(o.chunk * kHidden), route_pitch(rows * kMoeTop),
          sequences(static_cast<int>(o.sequences)),
          max_rows(static_cast<int>(std::min<std::uint32_t>(o.sequences, kAttentionDecodeRows))),
          logit_rows(o.speculation ? kAttentionDecodeRows : max_rows), speculation(o.speculation),
          ffn_stride(static_cast<int>(o.sequences) * kMoeConvHistory * kHidden),
          loopcd(o.loopcd) {}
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
        if (loopcd_host) (void)cudaFreeHost(loopcd_host);
        if (loopcd_weight_host) (void)cudaFreeHost(loopcd_weight_host);
        if (copy_stream) (void)cudaStreamDestroy(copy_stream);
        if (stream) (void)cudaStreamDestroy(stream);
    }

    const int device;
    const bool profiling;
    const int chunk;
    // Visit-major page length (0: chunked path) and the row count of the
    // page-sized buffers: residual streams, FFN input, router and expert
    // workspace, and the route log. `chunk`-sized buffers keep the same row
    // count as before. `span` must agree with PrefillSpanPlan::visit_major().
    const int span;
    const int rows;
    const int stride;       // row stride of the chunk-sized buffers
    const int route_pitch;  // route-log row stride per visit
    // Independent sequences this device holds (RuntimeOptions::sequences) and
    // the widest decode batch it accepts, one row per sequence.
    const int sequences;
    const int max_rows;
    // Rows of logits the forward can report. The speculative verify needs one
    // row per candidate (up to kAttentionDecodeRows) for one sequence.
    const int logit_rows;
    // Whether this device writes the speculation taps every forward.
    const bool speculation;
    // Floats of FFN post-conv history per logical visit: every sequence's
    // [hidden][taps - 1] taps, sequence-major, so a one-sequence device keeps
    // today's layout and a batched combine finds a sequence's taps at
    // history + sequence * hidden * (taps - 1). One visit per stride, so the
    // whole history is kAttentionVisits * ffn_stride floats -- not the other way
    // round: a stride that already counted the visits would reserve 48x the
    // memory this model has (a quarter of a GiB of arena at four slots).
    const int ffn_stride;
    // LoopCD (docs/models/inkling2-loopcd.md): the residual bank and current
    // stream captured when the first core pass ends, the depth mix and head pass
    // that turn them into the reference logits z1, and the per-row guidance
    // weight. Every buffer exists only when the spec is not Off.
    const LoopcdSpec loopcd;
    float* loopcd_bank{};    // [kMaxStreams][max_rows][kHidden]
    float* loopcd_mix{};     // [max_rows][kHidden]
    float* loopcd_logits{};  // [max_rows * kLogitsVocabulary] z1 on the device
    float* loopcd_weight{};  // [max_rows]
    float* loopcd_host{};        // pinned z1 staging
    float* loopcd_weight_host{}; // pinned weight staging
    int loopcd_streams{};        // states captured from the last forward (bank + current)
    int loopcd_rows{};           // rows of that capture
    int loopcd_vocab{};          // unpadded vocabulary of that forward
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
    float* ffn_input{};   // [rows, hidden]: normalized MoE input of the page
    float* attn_out{};    // [chunk, hidden]: one tile's attention output
    float* rank{};
    float* ffn_history{};
    int* row_sequence{};   // [max_rows]: the sequence of each batched decode row
    // [sequences]: each sequence's next position, uploaded per batched step for
    // the MoE post-conv ring (docs/models/inkling2-mtp.md, "State rollback").
    int* seq_positions{};
    std::vector<int> seq_position_staging;
    MoeWorkspace moe;
    // Expert residency. table[layer * 128 + expert] is read by resolve_routes;
    // table_host is its pinned staging mirror, uploaded before a forward when
    // it changed. mapped[] holds every expert's pinned-RAM entry.
    MoeExpert* table{};
    MoeExpert* table_host{};
    // Same table with every non-resident expert nulled, for the grouped
    // projection of a hybrid multi-token forward.
    MoeExpert* hybrid_table{};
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
    // All-VRAM mode: the record set itself is the resident copy.
    bool vram_experts{};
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
    // Mapped pinned allocations: the expert records are host memory and the
    // kernels see their device-side addresses. A bulk upload names the *host*
    // address with cudaMemcpyHostToDevice; a mapped device address would be a
    // device-to-device copy by contract (the copy-kernel path, not the DMA
    // engine). Both measured the same total here, and the host address is what
    // the transfer actually means.
    std::vector<std::pair<const void*, const void*>> mapped_host;  // device base -> host base
    [[nodiscard]] const void* host_of(const void* device) const {
        for (const auto& [dev, host] : mapped_host) {
            if (dev == device) return host;
        }
        return nullptr;
    }
    bool copying{};
    bool table_dirty{};
    bool grouped{};
    // Staged expert uploads (RuntimeOptions::staging_gib). The ring is not its
    // own allocation: it borrows the highest-indexed arena slots of each record
    // class for a prefill page and gives them back -- empty, still scored --
    // afterwards, so decode sees exactly the arena it would have had with
    // staging off (ExpertFrequencyCache::reserve_slots/release_slots). Two
    // buffers per class alternate per visit, so a visit's copies wait on the
    // projection two visits back. A ring record is an arena slot addressed by
    // pointer, not by a stride: an arena slot is record-sized already.
    bool staged{};
    std::array<int, 2> stage_borrowed{};                  // arena slots the ring takes
    std::array<int, 2> stage_capacity{};                  // records per buffer = borrowed / 2
    std::array<std::byte**, 2> stage_ptrs{};              // device: one pointer per ring record
    std::array<std::vector<std::byte*>, 2> stage_host{};  // the same, for issuing the copies
    std::array<int, 2> stage_next{};      // the buffer this class's next visit fills
    bool stage_active{};                  // a prefill page holds the borrow right now
    bool stage_sync{};                    // STRATA_INKLING2_STAGE_SYNC: debug serialization
    // Rows a chunk-sized forward never touches of the page-sized sweep buffers
    // (the residual streams, the FFN input, the routed situ/down workspace and
    // the route log's row-major companions). They are the *tail* of each buffer:
    // a chunked forward or a decode token indexes rows [0, chunk), so the rest is
    // free VRAM outside a page. carve_page_slots() turns those tails into arena
    // slots, so with the 4096-token page on, decode still sees the slot count a
    // page-less run would.
    struct PageTail {
        float* base;
        std::size_t floats;
    };
    std::vector<PageTail> page_tails;
    std::array<int, 2> stage_page_slots{};  // arena slots carved from the page tails
    std::array<std::int32_t, kMoeExperts> stage_slot_host{};
    std::int32_t* stage_slot{};  // the same map on the device, read by retarget_groups
    // The layer whose records are in the ring now, the ring's class and the
    // timing slot of its copies; project_visit consumes them.
    int staged_layer{-1};
    int staged_class{};
    int staged_buffer{};
    int staged_timing{};
    std::vector<std::int32_t> ids_host;
    std::array<std::array<cudaEvent_t, 2>, 2> stage_freed{};  // [class][buffer] that buffer's projection is done
    std::array<std::array<int, 2>, 2> stage_busy{};           // ... and it owes its free event
    // Copy timing: a small ring of event triples, one per wave. The host runs
    // far ahead of the device, so a wave's events can only be read once the
    // stream has actually reached them; the ring is drained after the forward
    // synchronizes, and a slot whose events are still outstanding is skipped and
    // read on a later forward (its numbers are lost, never wrong).
    static constexpr int kStageTiming = 64;   // >= one forward's visits, so a page's copies are all timed
    std::array<cudaEvent_t, kStageTiming> stage_copied{};      // copies landed; the compute wait
    std::array<cudaEvent_t, kStageTiming> stage_copy_begin{};
    // The projection kernel itself, timed on the compute stream right after the
    // staged-copy wait: projection_ms minus this is what the copies cost.
    std::array<cudaEvent_t, kStageTiming> stage_kernel_begin{};
    std::array<cudaEvent_t, kStageTiming> stage_kernel_end{};
    std::array<int, kStageTiming> stage_timing_pending{};
    int stage_timing_next{};
    // SM75 tensor cores for the grouped expert products: the device has them
    // and the option allows them.
    bool tensor_core_experts{};
    MoeGroup* groups{};    // [128] per visit, expert order
    int* route_list{};     // [chunk * top-k]
    int* route_log{};  // [visit][chunk][top-k]; moe.ids points into it per visit
    std::vector<std::int32_t> routes;
    int route_tokens{};
    float* logits{};
    // BF16 [5][rows][hidden]: see RuntimeDevice::taps(). Allocated only when
    // RuntimeOptions::speculation asked for it.
    std::uint16_t* taps{};
    std::vector<float> trace_buffer;
    // Positions of every sequence: the tokens each one has consumed, i.e. where
    // its next forward starts. forward()/forward_span()/forward_batch() are the
    // only writers.
    std::vector<std::uint32_t> positions;
    // The FFN post-conv history of one visit: [sequence][hidden][taps - 1].
    [[nodiscard]] float* ffn_history_of(int visit) noexcept {
        return ffn_history + static_cast<std::size_t>(visit) * static_cast<std::size_t>(ffn_stride);
    }
    // Shared inventory for planning and allocating the runtime's device buffers.
    // Attention allocates and accounts for its own visit caches and workspace.
    // A visit-major page carries the per-token state (the residual streams, the
    // normalized FFN input, the router and expert workspace and the route log)
    // for `rows` = max(span, page) tokens, while everything consumed inside one
    // chunk of a visit stays `page`-sized, so the admission loop is what keeps
    // the page honest against real VRAM.
    template<typename Reserve>
    bool workspace(std::size_t page, Reserve reserve) {
        const std::size_t rows = span > 0 && static_cast<std::size_t>(span) > page
                                     ? static_cast<std::size_t>(span) : page;
        const std::size_t elements = rows * kHidden, tile = page * kHidden, routes = rows * kMoeTop;
        auto& m = moe;
        if (!reserve(ids, rows) || !reserve(current, elements) || !reserve(other, elements) ||
            !reserve(bank_first, elements) || !reserve(bank_last, elements) ||
            !reserve(attn_inputs, 3 * tile) || !reserve(rank, 3 * page * kRank) ||
            !reserve(logits, static_cast<std::size_t>(logit_rows) * kLogitsVocabulary) ||
            // Five BF16 slots of `rows` hidden values each; the reserve counts
            // float-sized elements for the footprint report, so this
            // over-counts, which is the safe direction. The taps exist only when
            // speculation asked for them, and this term must then be "the reserve
            // failed", not "speculation is off": as `!speculation || ...` it was
            // true for every ordinary runtime and made this whole chain (which
            // reads "some reserve failed") return false -- the four runtime
            // goldens' "initialize: allocate the device buffers", at every chunk.
            (speculation && !reserve(taps, static_cast<std::size_t>(rows) * kHidden * 5U)) ||
            !reserve(ffn_history, static_cast<std::size_t>(ffn_stride) * kAttentionVisits) ||
            !reserve(m.logits, rows * kMoeExperts) || !reserve(route_log, kAttentionVisits * routes) ||
            !reserve(m.weights, routes) || !reserve(m.situ, routes * kMoeIntermediate) ||
            !reserve(m.down, routes * kHidden)) return false;
        for (auto& block : blocks) if (!reserve(block, elements)) return false;
        // Only the visit-major page path uses these; without a span the
        // chunked path's footprint and arena are exactly what they were.
        if (span > 0 && (!reserve(ffn_input, elements) || !reserve(attn_out, tile))) return false;
        // LoopCD's reference buffers exist only when the guidance is on: the
        // captured loop-exit bank (kMaxStreams rows of `hidden` per row of a
        // forward), the mix/head workspace and the vocabulary-sized z1 row.
        if (loopcd.enabled() &&
            (!reserve(loopcd_bank, static_cast<std::size_t>(kMaxStreams) * static_cast<std::size_t>(max_rows) *
                                      static_cast<std::size_t>(kHidden)) ||
             !reserve(loopcd_mix, static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(kHidden)) ||
             !reserve(loopcd_logits, static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(kLogitsVocabulary)) ||
             !reserve(loopcd_weight, static_cast<std::size_t>(max_rows)))) return false;
        return reserve(row_sequence, kAttentionDecodeRows) && reserve(seq_positions, sequences) &&
               reserve(table, kTableEntries) && reserve(hybrid_table, kTableEntries) &&
               reserve(selected, routes) && reserve(resident, kTableEntries) &&
               reserve(seq, 1) && reserve(groups, kMoeExperts) && reserve(route_list, routes) &&
               reserve(cpu, 1 + kMoeMaxRoutes) && reserve(failed, 1);
    }

    template<typename T>
    bool alloc(T*& out, std::size_t count, std::string& error) {
        vram.push_back(nullptr);
        const std::size_t bytes = count * sizeof(T);
        // The size is the only thing that names a buffer here (workspace() walks
        // this same inventory in the same order), so a refusal has to carry it.
        const std::string what = "allocate a device buffer of " + std::to_string(count) + " x " +
                                 std::to_string(sizeof(T)) + " B (" + std::to_string(bytes >> 20) + " MiB)";
        if (!ok(cudaMalloc(&vram.back(), bytes), what.c_str(), error)) return false;
        out = static_cast<T*>(vram.back());
        totals.vram_bytes += bytes;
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

    // LoopCD: capture the state the output interface consumes when the first
    // core pass ends -- the depth bank the pass retired plus the current stream.
    // `every_row` keeps every row of a batched decode step; otherwise only the
    // last row of the chunk is kept, because that is the row with logits.
    bool loopcd_capture(int streams, const float* cur, int tokens, bool every_row, std::string& error) {
        if (!loopcd.enabled()) return true;
        if (streams < 0 || streams >= kMaxStreams) {
            error = "Inkling 2: the first core pass retired " + std::to_string(streams) +
                    " residual streams; LoopCD holds at most " + std::to_string(kMaxStreams - 1);
            return false;
        }
        loopcd_streams = streams + 1;
        loopcd_rows = every_row ? tokens : 1;
        const int first_row = every_row ? 0 : tokens - 1;
        for (int i = 0; i <= streams; ++i) {
            // The order mix_current() uses -- latest bank first, current stream
            // last -- so that a pass-1 exit that is also the output exit feeds
            // the same pointers in the same order and reproduces its bits.
            const float* src = (i < streams ? blocks[static_cast<std::size_t>(streams - 1 - i)] : cur) +
                               static_cast<std::size_t>(first_row) * kHidden;
            if (!ok(cudaMemcpyAsync(loopcd_bank + static_cast<std::size_t>(i) * max_rows * kHidden, src,
                                    static_cast<std::size_t>(loopcd_rows) * kHidden * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream),
                    "capture loop-exit stream", error)) return false;
        }
        return true;
    }

    // LoopCD: z1 = the same output interface (depth mix, output_norm, head,
    // softcap) applied to the captured state, then the per-row guidance weight
    // from the final logits in `final` and the combine in place, so the logits
    // the caller samples from are the guided ones.
    bool loopcd_finish(const RuntimeWeights& w, float* final, std::string& error) {
        if (!loopcd.enabled()) return true;
        if (loopcd_streams <= 0 || loopcd_rows <= 0) {
            error = "Inkling 2: LoopCD found no loop-exit state to guide with";
            return false;
        }
        const int rows = loopcd_rows;
        const int width = rows * w.vocab;
        loopcd_vocab = w.vocab;
        MixInputs bank{};
        for (int i = 0; i < loopcd_streams; ++i) {
            bank.ptr[i] = loopcd_bank + static_cast<std::size_t>(i) * max_rows * kHidden;
        }
        bank.count = loopcd_streams;
        mix(bank, w.output_query, 1, loopcd_mix, rows, w.eps, w.output_norm);
        if (!ggml_q8_0_matvec_device(w.output, w.vocab, kHidden, loopcd_mix, rows, loopcd_logits, stream,
                                     error)) return false;
        softcap_logits<<<(width + 255) / 256, 256, 0, stream>>>(loopcd_logits, width, w.softcap);
        loopcd_weight_rows<<<rows, kReduction, 0, stream>>>(
            final, loopcd_weight, w.vocab, loopcd.mode == LoopcdMode::Adaptive ? 1 : 0,
            static_cast<float>(loopcd.strength));
        loopcd_combine_rows<<<(width + 255) / 256, 256, 0, stream>>>(final, loopcd_logits, loopcd_weight,
                                                                     w.vocab, width);
        if (!ok(cudaMemcpyAsync(loopcd_host, loopcd_logits,
                                static_cast<std::size_t>(width) * sizeof(float), cudaMemcpyDeviceToHost,
                                stream), "read LoopCD reference logits", error) ||
            !ok(cudaMemcpyAsync(loopcd_weight_host, loopcd_weight,
                                static_cast<std::size_t>(rows) * sizeof(float), cudaMemcpyDeviceToHost,
                                stream), "read LoopCD weights", error)) return false;
        return true;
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

    // Drain the copy-timing ring. Only called when the compute stream has been
    // synchronized, which means every copy a recorded wave issued has landed; a
    // slot that has not reported yet (a later forward re-recorded it) is skipped.
    bool flush_stage_timings(std::string& error) {
        if (!profiling) return true;
        for (int slot = 0; slot < kStageTiming; ++slot) {
            if (!stage_timing_pending[slot]) continue;
            if (cudaEventQuery(stage_kernel_end[slot]) == cudaErrorNotReady) {
                (void)cudaGetLastError();
                continue;
            }
            float copy{}, kernel{};
            if (!ok(cudaEventElapsedTime(&copy, stage_copy_begin[slot], stage_copied[slot]),
                    "read staged copy time", error) ||
                !ok(cudaEventElapsedTime(&kernel, stage_kernel_begin[slot], stage_kernel_end[slot]),
                    "read staged projection time", error)) {
                return false;
            }
            totals.stage_copy_ms += copy;
            totals.project_kernel_ms += kernel;
            stage_timing_pending[slot] = 0;
        }
        return true;
    }

    // Copy this visit's non-resident expert records into the VRAM ring, on the
    // copy stream, before the visit's own work is enqueued. The routing is not
    // known yet -- and does not have to be: the records are copied whole and the
    // projection of a group whose expert sits in the ring reads the same bytes
    // from VRAM instead of from mapped pinned RAM. Because the copies are issued
    // here, they run underneath the visit's attention tiles, which is the whole
    // point: the upload is 30-50 ms per visit against 150 ms of attention.
    //
    // When the ring cannot hold every non-resident record of the layer, the
    // experts that the previous page's same visit routed to most are copied and
    // the rest keep reading their mapped record.
    bool stage_layer(int visit, int p, const LayerWeights& l, int tokens, std::string& error) {
        staged_layer = -1;
        const int cls_l = l.experts.format == MoeExpertFormat::Nvfp4 ? 0 : 1;
        if (!staged || tokens < kStageMinTokens) return true;
        if (!stage_active || stage_capacity[cls_l] <= 0) return true;
        const auto* resident_layer = resident_host + static_cast<std::size_t>(p) * kMoeExperts;
        std::array<std::int32_t, kMoeExperts> order{};
        std::array<std::int64_t, kMoeExperts> weight{};
        int pending = 0;
        for (int e = 0; e < kMoeExperts; ++e) {
            if (resident_layer[e] != 0) continue;
            order[pending++] = e;
            weight[e] = 0;
        }
        if (pending == 0) return true;
        if (route_tokens == tokens &&
            routes.size() >= static_cast<std::size_t>(visit + 1) * static_cast<std::size_t>(tokens) * kMoeTop) {
            const auto* ids = routes.data() + static_cast<std::size_t>(visit) * static_cast<std::size_t>(tokens) * kMoeTop;
            for (int i = 0; i < tokens * kMoeTop; ++i) weight[static_cast<std::size_t>(ids[i])] += 1;
        }
        std::sort(order.begin(), order.begin() + pending,
                  [&](std::int32_t a, std::int32_t b) { return weight[a] > weight[b]; });
        const int copied = std::min(pending, stage_capacity[cls_l]);
        stage_slot_host.fill(-1);
        for (int i = 0; i < copied; ++i) stage_slot_host[static_cast<std::size_t>(order[i])] = i;
        const auto begun = std::chrono::steady_clock::now();
        const int buffer = stage_next[cls_l];
        stage_next[cls_l] = 1 - buffer;
        // The buffer is free once the visit that projected out of it -- two
        // visits back -- has finished.
        if (stage_busy[cls_l][buffer] &&
            !ok(cudaStreamWaitEvent(copy_stream, stage_freed[cls_l][buffer], 0), "order staged copies", error)) {
            return false;
        }
        const int timing = stage_timing_next;
        stage_timing_next = (stage_timing_next + 1) % kStageTiming;
        if (profiling && !ok(cudaEventRecord(stage_copy_begin[timing], copy_stream), "record staged copy", error)) {
            return false;
        }
        const auto* host_gate_up = static_cast<const std::byte*>(host_of(l.experts.gate_up));
        const auto* host_down = static_cast<const std::byte*>(host_of(l.experts.down));
        if (host_gate_up == nullptr || host_down == nullptr) return true;
        const auto& ring = stage_host[cls_l];
        for (int i = 0; i < copied; ++i) {
            const auto e = static_cast<std::size_t>(order[i]);
            std::byte* record = ring[static_cast<std::size_t>(buffer) * static_cast<std::size_t>(stage_capacity[cls_l]) +
                                    static_cast<std::size_t>(i)];
            if (!ok(cudaMemcpyAsync(record, host_gate_up + e * l.gate_up_bytes, l.gate_up_bytes,
                                    cudaMemcpyHostToDevice, copy_stream), "stage expert gate/up", error) ||
                !ok(cudaMemcpyAsync(record + l.gate_up_bytes, host_down + e * l.down_bytes, l.down_bytes,
                                    cudaMemcpyHostToDevice, copy_stream), "stage expert down", error)) {
                return false;
            }
        }
        if (!ok(cudaEventRecord(stage_copied[timing], copy_stream), "record staged copies", error) ||
            !ok(cudaMemcpyAsync(stage_slot, stage_slot_host.data(), sizeof(stage_slot_host), cudaMemcpyHostToDevice,
                                stream), "upload staged slots", error)) {
            return false;
        }
        if (stage_sync) (void)cudaStreamSynchronize(copy_stream);
        totals.staged_experts += static_cast<std::uint64_t>(copied);
        totals.staged_bytes += static_cast<std::uint64_t>(copied) * (l.gate_up_bytes + l.down_bytes);
        totals.stage_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begun).count();
        if (profiling) stage_timing_pending[timing] = 1;
        staged_layer = p;
        staged_class = cls_l;
        staged_buffer = buffer;
        staged_timing = timing;
        return true;
    }

    // Grouped expert projection of one visit. The groups of an expert whose
    // record stage_layer put in the ring are retargeted at it first (the bytes
    // are the same bytes, so the arithmetic is untouched), and the projection
    // waits for the copies, which by then have had the whole visit to land.
    bool project_visit(const LayerWeights& l, int p, const MoeWorkspace& moe, const float* x, int tokens,
                       float beta, float linear_beta, std::string& error) {
        if (!moe_build_groups(table + p * kMoeExperts, moe.ids, tokens, groups, route_list, stream, error)) {
            return false;
        }
        auto project = [&] {
            return moe_project_grouped(l.experts.format, groups, kMoeExperts, tokens, route_list, x, tokens,
                                       beta, linear_beta, moe, stream, error, tensor_core_experts);
        };
        if (staged_layer != p) return project();
        const int cls_l = staged_class;
        const int buffer = staged_buffer;
        const int timing = staged_timing;
        staged_layer = -1;
        if (!ok(cudaStreamWaitEvent(stream, stage_copied[timing], 0), "wait for staged copies", error)) {
            return false;
        }
        if (profiling && !ok(cudaEventRecord(stage_kernel_begin[timing], stream), "record staged projection", error)) {
            return false;
        }
        retarget_groups<<<(kMoeExperts + 127) / 128, 128, 0, stream>>>(
            groups, 0, kMoeExperts, stage_slot,
            stage_ptrs[cls_l] + static_cast<std::size_t>(buffer) * static_cast<std::size_t>(stage_capacity[cls_l]),
            l.gate_up_bytes);
        if (!project()) return false;
        if (profiling && !ok(cudaEventRecord(stage_kernel_end[timing], stream), "record staged projection", error)) {
            return false;
        }
        if (!ok(cudaEventRecord(stage_freed[cls_l][buffer], stream), "order staged ring reuse", error)) return false;
        stage_busy[cls_l][buffer] = 1;
        if (stage_sync) (void)cudaStreamSynchronize(stream);
        return true;
    }
};

RuntimeDevice::RuntimeDevice() = default;
RuntimeDevice::~RuntimeDevice() = default;
int RuntimeDevice::count() noexcept { return ggml_quant_device_count(); }

bool RuntimeDevice::initialize(RuntimeOptions& options, std::uint64_t spine_bytes,
                               std::uint64_t expert_bytes, std::string& error) {
    int major{}, minor{};
    // Every stage is named in `stage`, and a failure that left no message of its
    // own is reported as its stage. The name stays out of `error` while the stage
    // runs: a non-empty `error` means "something already failed" to callers that
    // check it as a flag, so writing it here would break the stage it names.
    std::string stage = "read the device";
    const auto fail = [&error, &stage]() {
        if (error.empty()) error = "Inkling 2 CUDA: " + stage;
        return false;
    };
    if (!ggml_quant_device_initialize(options.device, major, minor, error)) return fail();
    std::size_t free_start{}, capacity{};
    if (!ok(cudaMemGetInfo(&free_start, &capacity), "read VRAM capacity", error)) return fail();
    // Exact budget: the context (and its FP16 KV) is fixed by the request; only
    // the prefill page may shrink. A page is admitted when, after attention's
    // real allocation, the rest of the workspace, the spine weights and the
    // configured reserve still fit. The remainder becomes the expert arena.
    const auto reserve = static_cast<std::uint64_t>(options.vram_headroom_gib * 1073741824.0);
    std::unique_ptr<State> s;
    std::string attention_error;
    stage = "admit a prefill page";
    for (auto page = options.chunk;; page /= 2) {
        auto trial = options;
        trial.chunk = page;
        s = std::make_unique<State>(trial);
        std::size_t free_before{}, free_after{};
        s->attention = std::make_unique<Inkling2Attention>();
        std::uint64_t workspace = 0;
        s->workspace(page, [&](auto*&, std::size_t count) { workspace += count * sizeof(float); return true; });
        if (ok(cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking), "create stream", error) &&
            ok(cudaMemGetInfo(&free_before, &capacity), "read VRAM capacity", error) &&
            s->attention->initialize(static_cast<int>(options.context), static_cast<int>(page),
                                     s->sequences, s->stream, attention_error, options.kv4,
                                     {options.sparse, static_cast<int>(options.sparse_top_pages)}) &&
            ok(cudaMemGetInfo(&free_after, &capacity), "read VRAM capacity", error)) {
            // workspace() counts float-sized elements; the few int/pointer-width
            // buffers are no larger than 4 bytes per element, except the table.
            workspace += kTableEntries * (sizeof(MoeExpert) - sizeof(float));
            // Plus whatever this runtime will still allocate for itself (the
            // speculative drafter, created after the spine and before the arena):
            // it is neither arena nor reserve, and a placement decided without it
            // would hand the drafter's bytes to the arena or to all-VRAM mode.
            workspace += options.reserved_bytes;
            // All-VRAM is a placement decision, not a cache policy: it needs
            // room for every record beside the spine, the workspace and the
            // reserve, and it costs the page nothing, because a smaller page
            // only hands the arena's VRAM to the records. Auto keeps the old
            // admission exactly when the records do not fit.
            const VramExpertPlan plan = plan_vram_experts(
                {options.vram_experts, free_after, spine_bytes, workspace, reserve, expert_bytes});
            if (plan.base_fits && (options.vram_experts != VramExpertMode::On || plan.records_fit)) {
                s->vram_experts = plan.enabled;
                s->totals.vram_bytes = free_before - free_after;
                s->totals.attention_bytes = free_before - free_after;
                // The eight full-attention visits' ring: kKvHeads * 128 halves
                // per token, or the four-bit vector when the compressed cache
                // is on.
                const std::uint64_t full_rows = 8ULL * options.context;
                s->totals.full_kv_bytes = options.kv4
                    ? 2U * full_rows * kAttentionKvHeads * kKv4VectorBytes
                    : full_rows * (kAttentionKvHeads * kAttentionHeadSize) * 2 * sizeof(std::uint16_t);
                options.chunk = page;
                break;
            }
            attention_error = plan.base_fits
                ? "the whole expert set must fit beside the spine, scratch and reserve"
                : "spine, scratch and reserve do not fit";
        }
        if (page <= 1) {
            error = "Inkling 2: context " + std::to_string(options.context) + " does not fit in " +
                    std::to_string(free_start >> 20) + " MiB of free VRAM with " +
                    std::to_string(spine_bytes >> 20) + " MiB spine weights and a " +
                    std::to_string(reserve >> 20) + " MiB reserve (" + attention_error + ")" +
                    (options.vram_experts == VramExpertMode::On
                         ? "; STRATA_INKLING2_VRAM_EXPERTS=on needs room for all " +
                               std::to_string(expert_bytes >> 20) + " MiB of expert records"
                         : std::string()) +
                    "; lower --context-size or STRATA_INKLING2_VRAM_HEADROOM_GIB";
            return false;
        }
        s.reset();
    }
    s->totals.prefill_chunk_tokens = options.chunk;
    s->positions.assign(static_cast<std::size_t>(s->sequences), 0U);
    stage = "allocate the device workspace";
    if (!s->workspace(options.chunk, [&](auto*& ptr, std::size_t count) { return s->alloc(ptr, count, error); }))
        return fail();
    s->totals.workspace_bytes = s->totals.vram_bytes - s->totals.attention_bytes;
    // The page-sized sweep buffers keep a chunk's worth of rows live in every
    // chunked forward and in every decode token; the rest is idle outside a page.
    if (s->span > 0 && s->rows > s->chunk) {
        const auto row = static_cast<std::size_t>(kHidden);
        const auto live = static_cast<std::size_t>(s->chunk);
        // `live_rows` is what a chunk-sized forward touches, in the buffer's own
        // row units -- NOT `chunk` for the route-indexed buffers: a chunk of
        // `chunk` tokens owns `chunk * kMoeTop` route rows of `moe.situ`,
        // `moe.down`, `moe.weights` and `moe.ids`' companions. Cutting those tails
        // at `chunk` route rows lends the arena memory that a decode step writes
        // (the loop messages live in `moe.down`'s first `6 * chunk` rows, and the
        // routed projections in the first `chunk * kMoeTop`), which turns into a
        // NaN two decode steps later: it did.
        auto tail = [&](float* base, std::size_t rows, std::size_t stride, std::size_t live_rows) {
            if (base == nullptr || rows <= live_rows) return;
            s->page_tails.push_back({base + live_rows * stride, (rows - live_rows) * stride});
        };
        tail(s->current, s->rows, row, live);
        tail(s->other, s->rows, row, live);
        tail(s->bank_first, s->rows, row, live);
        tail(s->bank_last, s->rows, row, live);
        for (auto* block : s->blocks) tail(block, s->rows, row, live);
        // The FFN input exists only on the page path, so none of it is live in a
        // chunked forward or a decode token.
        tail(s->ffn_input, s->rows, row, 0);
        tail(s->moe.logits, s->rows, kMoeExperts, live);
        tail(s->moe.weights, static_cast<std::size_t>(s->rows) * kMoeTop, 1, live * kMoeTop);
        tail(s->moe.situ, static_cast<std::size_t>(s->rows) * kMoeTop, kMoeIntermediate, live * kMoeTop);
        tail(s->moe.down, static_cast<std::size_t>(s->rows) * kMoeTop, kHidden, live * kMoeTop);
    }
    s->moe.ids = s->route_log;
    s->grouped = options.grouped_prefill;
    {
        int device_id = 0, major = 0, minor = 0;
        s->tensor_core_experts = options.tensor_core_experts && cudaGetDevice(&device_id) == cudaSuccess &&
                                 cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_id) ==
                                     cudaSuccess &&
                                 cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device_id) ==
                                     cudaSuccess &&
                                 (major > 7 || (major == 7 && minor >= 5));
    }
    const std::size_t routes = static_cast<std::size_t>(s->rows) * kMoeTop;
    stage = "allocate the host staging";
    if (!ok(cudaHostAlloc(reinterpret_cast<void**>(&s->resident_host), kTableEntries, cudaHostAllocDefault),
            "allocate residency table", error) ||
        !ok(cudaHostAlloc(reinterpret_cast<void**>(&s->failed_host), sizeof(int), cudaHostAllocDefault),
            "allocate status word", error) ||
        !ok(cudaHostAlloc(reinterpret_cast<void**>(&s->logits_host),
                          static_cast<std::size_t>(s->logit_rows) * kLogitsVocabulary * sizeof(float),
                          cudaHostAllocDefault),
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
        return fail();
    }
    if (s->loopcd.enabled() &&
        (!ok(cudaHostAlloc(reinterpret_cast<void**>(&s->loopcd_host),
                           static_cast<std::size_t>(s->max_rows) * kLogitsVocabulary * sizeof(float),
                           cudaHostAllocDefault), "allocate LoopCD logits staging", error) ||
         !ok(cudaHostAlloc(reinterpret_cast<void**>(&s->loopcd_weight_host),
                           static_cast<std::size_t>(s->max_rows) * sizeof(float), cudaHostAllocDefault),
             "allocate LoopCD weight staging", error))) {
        return false;
    }
    // Staged uploads need the ring (sized in configure_experts, once the record
    // sizes are known), the slot map the retarget kernel reads, and two events
    // per ring half to order copies against projections.
    // Default on for the cards the measurements cover: SM75+ with an expert arena.
    // All-VRAM mode has nothing to stage (every record is resident), and a
    // pre-SM75 card has no tensor cores for the arithmetic the ring is for.
    s->staged = options.staging_gib > 0.0 && options.grouped_prefill && !s->vram_experts &&
                s->tensor_core_experts;
    s->stage_sync = options.stage_sync != 0;
    if (s->staged) {
        if (!s->alloc(s->stage_slot, kMoeExperts, error)) return false;
        for (int cls_idx = 0; cls_idx < 2; ++cls_idx) {
            for (int buffer = 0; buffer < 2; ++buffer) {
                if (!s->event(s->stage_freed[cls_idx][buffer], error)) return false;
            }
        }
        for (int slot = 0; slot < State::kStageTiming; ++slot) {
            if (!s->event(s->stage_copied[slot], error) || !s->event(s->stage_copy_begin[slot], error) ||
                !s->event(s->stage_kernel_begin[slot], error) || !s->event(s->stage_kernel_end[slot], error)) {
                return false;
            }
        }
    }
    if (s->profiling) {
        if (!s->event(s->begin, error) || !s->event(s->end, error)) return fail();
        for (auto& ev : s->visit_events) {
            if (!s->event(ev.attention_begin, error) || !s->event(ev.attention_end, error) ||
                !s->event(ev.moe_begin, error) || !s->event(ev.project_begin, error) ||
                !s->event(ev.project_end, error) || !s->event(ev.moe_end, error) ||
                !s->event(ev.gather_begin, error) || !s->event(ev.visit_begin, error)) return fail();
        }
    }
    state_ = std::move(s);
    stage = "reset the fresh device";
    if (!reset(error)) return fail();
    return true;
}

void* RuntimeDevice::save_weight(const void* source, std::size_t bytes, bool mapped, std::string& error,
                                bool expert) {
    auto& s = *state_;
    if (mapped) {
        if (expert && s.vram_experts) {
            // All-VRAM: stream the records from the mmapped checkpoint into
            // their final VRAM address in bounded chunks. No pinned copy is
            // made, so the resident set is the only copy and there is nothing
            // to promote later; N replicas then pin nothing.
            std::byte* dest{};
            if (!s.alloc(dest, bytes, error)) return nullptr;
            const auto chunk = static_cast<std::size_t>(
                std::min<std::uint64_t>(kExpertUploadChunkBytes, static_cast<std::uint64_t>(bytes)));
            const auto* src = static_cast<const std::byte*>(source);
            for (std::size_t off = 0; off < bytes; off += chunk) {
                const auto n = std::min(chunk, bytes - off);
                if (!ok(cudaMemcpyAsync(dest + off, src + off, n, cudaMemcpyHostToDevice, s.stream),
                        "upload expert records", error)) return nullptr;
            }
            if (!ok(cudaStreamSynchronize(s.stream), "wait for expert records", error)) return nullptr;
            s.totals.vram_expert_bytes += bytes;
            s.totals.expert_cache_bytes += bytes;
            return dest;
        }
        s.pinned.push_back(nullptr);
        if (!ok(cudaHostAlloc(&s.pinned.back(), bytes, cudaHostAllocMapped), "allocate mapped experts", error)) return nullptr;
        void* address{};
        if (!ok(cudaHostGetDevicePointer(&address, s.pinned.back(), 0), "map expert address", error)) return nullptr;
        s.mapped_host.emplace_back(address, s.pinned.back());
        std::memcpy(s.pinned.back(), source, bytes);
        (expert ? s.totals.pinned_expert_bytes : s.totals.pinned_other_bytes) += bytes;
        return address;
    }
    std::byte* dest{};
    if (!s.alloc(dest, bytes, error) ||
        !ok(cudaMemcpy(dest, source, bytes, cudaMemcpyHostToDevice), "upload weight", error)) return nullptr;
    s.totals.spine_bytes += bytes;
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
    if (s.vram_experts) {
        // The records are already at their final VRAM addresses, so the table
        // points at them and every expert is resident from the first forward.
        // There is no arena and no slot: the whole record set is the resident
        // copy, and promote() refuses a plan over it. The CPU workers stay off
        // (the runtime clears cpu_threads), because these are device pointers.
        std::memset(s.resident_host, 1, kTableEntries);
        std::fill(s.active.begin(), s.active.end(), 1);
        s.totals.expert_cache_slots = 0;
        s.totals.expert_cache_bytes = s.totals.vram_expert_bytes;
        std::size_t free{}, capacity{};
        if (!ok(cudaMemGetInfo(&free, &capacity), "read remaining VRAM", error)) return false;
        s.totals.free_vram_bytes = free;
        return true;
    }
    std::size_t free{}, capacity{};
    if (!ok(cudaMemGetInfo(&free, &capacity), "read free VRAM", error)) return false;
    const double headroom = options.vram_headroom_gib * 1073741824.0;
    // How much of the arena a prefill page may borrow as its staging ring.
    double staging_bytes = options.staging_gib * 1073741824.0;
    if (options.expert_cache_gib >= 0.0) staging_bytes = std::min(staging_bytes, options.expert_cache_gib * 1073741824.0);
    double budget = static_cast<double>(free) - headroom;
    if (options.expert_cache_gib >= 0.0) budget = std::min(budget, options.expert_cache_gib * 1073741824.0);
    // Everything a prefill page needs and a decode step does not becomes arena
    // slots and is borrowed for the page: the staging ring, and the tails of the
    // page-sized sweep buffers, which a chunked forward or a decode token never
    // touches. Decode therefore sees at least the slots a page-less run would,
    // never fewer -- neither the ring nor the page costs it anything. Per class
    // the layout is [arena chunks][page-tail slots][ring slots], so
    // ExpertFrequencyCache::reserve_slots' "top n" takes exactly the page and the
    // ring, and nothing else.
    const double total_traffic = static_cast<double>(traffic[0] + traffic[1]);
    if (s.staged && staging_bytes > 0.0) {
        for (int cls = 0; cls < 2; ++cls) {
            if (s.record_bytes[cls] == 0 || total_traffic == 0.0 || budget <= 0.0) continue;
            const double share = static_cast<double>(traffic[cls]) / total_traffic;
            const auto pitch = (s.record_bytes[cls] + 255) & ~std::size_t{255};
            // Two buffers of at most one layer's records each.
            auto borrow = std::min<std::size_t>(static_cast<std::size_t>(staging_bytes * share) / pitch,
                                                2 * static_cast<std::size_t>(kMoeExperts));
            borrow = std::min(borrow, static_cast<std::size_t>(budget / static_cast<double>(pitch)));
            borrow -= borrow % 2;
            if (borrow < 2) continue;
            std::byte* ring{};
            if (cudaMalloc(&ring, borrow * pitch) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
            }
            s.vram.push_back(ring);
            budget -= static_cast<double>(borrow * pitch);
            s.stage_borrowed[cls] = static_cast<int>(borrow);
            s.stage_capacity[cls] = static_cast<int>(borrow / 2);
            s.stage_host[cls].resize(borrow);
            for (std::size_t i = 0; i < borrow; ++i) s.stage_host[cls][i] = ring + i * pitch;
            if (!s.alloc(s.stage_ptrs[cls], borrow, error) ||
                !ok(cudaMemcpy(s.stage_ptrs[cls], s.stage_host[cls].data(), borrow * sizeof(std::byte*),
                               cudaMemcpyHostToDevice), "upload staging ring", error)) {
                return false;
            }
            s.totals.vram_bytes += borrow * pitch;
            s.totals.staging_bytes += borrow * s.record_bytes[cls];
        }
    }
    if (budget < 0.0) budget = 0.0;
    // Split by each class's share of a token's expert bytes. A class no layer
    // uses has no record size (`traffic` and `record_bytes` are both zero), and
    // dividing by it used to produce a NaN whose cast to size_t is a huge count:
    // a model stored entirely in one format then asked for a full arena of
    // zero-byte slots in the other class. Give it none.
    std::array<std::size_t, 2> want{};
    const double share1 = traffic[0] + traffic[1] != 0
                              ? static_cast<double>(traffic[1]) / static_cast<double>(traffic[0] + traffic[1])
                              : 0.5;
    if (traffic[0] + traffic[1] != 0) {
        for (int cls = 0; cls < 2; ++cls) {
            if (s.record_bytes[cls] == 0 || traffic[cls] == 0) continue;
            const double share = cls == 1 ? share1 : 1.0 - share1;
            want[cls] = static_cast<std::size_t>(budget * share / static_cast<double>(s.record_bytes[cls]));
        }
    }
    for (int cls = 0; cls < 2; ++cls) {
        want[cls] = std::min<std::size_t>(want[cls], static_cast<std::size_t>(kTableEntries));
        if (s.record_bytes[cls] == 0) want[cls] = 0;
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
    }
    // The page-sized sweep buffers' tails: idle outside a page, arena slots
    // inside its loan.
    if (s.staged && staging_bytes > 0.0 && !s.page_tails.empty() && options.lend_page_tails != 0U &&
        s.record_bytes[0] != 0 && s.record_bytes[1] != 0) {
        std::array<std::size_t, 2> pitch{(s.record_bytes[0] + 255) & ~std::size_t{255},
                                         (s.record_bytes[1] + 255) & ~std::size_t{255}};
        std::array<double, 2> assigned{};
        std::uint32_t index = 0;
        for (const auto& tail : s.page_tails) {
            const bool lent = ((options.lend_page_tails >> index) & 1U) != 0U;
            ++index;
            if (!lent) continue;
            const auto bytes = tail.floats * sizeof(float);
            const int cls = assigned[0] * share1 <= assigned[1] * (1.0 - share1) ? 0 : 1;
            if (bytes < pitch[cls]) continue;
            const auto n = bytes / pitch[cls];
            auto* base = reinterpret_cast<std::byte*>(tail.base);
            for (std::size_t i = 0; i < n; ++i) s.slot_base[cls].push_back(base + i * pitch[cls]);
            assigned[cls] += static_cast<double>(n * pitch[cls]);
            s.stage_page_slots[cls] += static_cast<int>(n);
        }
    }
    // The ring slots go on top of each class's list: they are the page's, and
    // they are the last thing reserve_slots() takes.
    for (int cls = 0; cls < 2; ++cls) {
        for (auto* record : s.stage_host[cls]) s.slot_base[cls].push_back(record);
        slots[cls] = s.slot_base[cls].size();
    }
    s.totals.expert_cache_slots = slots[0] + slots[1];
    if (!ok(cudaMemGetInfo(&free, &capacity), "read remaining VRAM", error)) return false;
    s.totals.free_vram_bytes = free;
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
    if (s.vram_experts) {
        if (promotions.empty()) return true;
        error = "Inkling 2: the whole expert set is already in VRAM; there is nothing to promote";
        return false;
    }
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
        // The record's host address: a mapped device address would make this a
        // device-to-device copy (see mapped_host).
        const auto* host_gate_up = static_cast<const std::byte*>(s.host_of(l.experts.gate_up));
        const auto* host_down = static_cast<const std::byte*>(s.host_of(l.experts.down));
        const auto e = static_cast<std::size_t>(p.expert);
        const bool bulk = host_gate_up != nullptr && host_down != nullptr;
        if (!ok(cudaMemcpyAsync(slot, bulk ? static_cast<const void*>(host_gate_up + e * l.gate_up_bytes) : src.gate_up,
                                l.gate_up_bytes, bulk ? cudaMemcpyHostToDevice : cudaMemcpyDefault, s.copy_stream),
                "copy expert", error) ||
            !ok(cudaMemcpyAsync(slot + l.gate_up_bytes,
                                bulk ? static_cast<const void*>(host_down + e * l.down_bytes) : src.down,
                                l.down_bytes, bulk ? cudaMemcpyHostToDevice : cudaMemcpyDefault, s.copy_stream),
                "copy expert", error)) return false;
        s.in_flight.push_back({key, {slot, slot + l.gate_up_bytes, src.gate_up_scale, src.down_scale}});
        s.totals.promotions += 1;
        s.totals.promoted_bytes += l.gate_up_bytes + l.down_bytes;
    }
    s.copying = true;
    return ok(cudaEventRecord(s.copy_done, s.copy_stream), "record expert copies", error);
}

std::array<std::size_t, 2> RuntimeDevice::staged_slots() const noexcept {
    const auto& s = *state_;
    return {static_cast<std::size_t>(s.stage_borrowed[0] + s.stage_page_slots[0]),
            static_cast<std::size_t>(s.stage_borrowed[1] + s.stage_page_slots[1])};
}

bool RuntimeDevice::begin_staging(std::string& error) {
    auto& s = *state_;
    if (!s.staged || s.stage_borrowed[0] + s.stage_borrowed[1] + s.stage_page_slots[0] + s.stage_page_slots[1] == 0) {
        return true;
    }
    s.stage_active = true;
    s.stage_next = {0, 0};
    error.clear();
    return true;
}

void RuntimeDevice::end_staging() noexcept { state_->stage_active = false; }

bool RuntimeDevice::drop_slots(std::span<const ExpertSlotRelease> released, std::string& error) {
    auto& s = *state_;
    for (const auto& slot : released) {
        const int key = slot.layer * kMoeExperts + static_cast<int>(slot.expert);
        if (key < 0 || key >= kTableEntries) {
            error = "Inkling 2: released slot names an unknown expert";
            return false;
        }
        // The record stops being read from VRAM: the staging ring owns the slot's
        // memory for this page. The cache keeps its score, so the expert comes
        // back on its own.
        s.table_host[key] = s.mapped[static_cast<std::size_t>(key)];
        s.resident_host[key] = 0;
        s.active[static_cast<std::size_t>(key)] = 0;
    }
    if (!released.empty()) s.table_dirty = true;
    return true;
}

bool RuntimeDevice::wait_promotions(std::string& error) {
    auto& s = *state_;
    return !s.copying || ok(cudaEventSynchronize(s.copy_done), "wait for expert copies", error);
}

CpuMailbox* RuntimeDevice::mailbox() noexcept { return state_->box; }
std::span<const MoeExpert> RuntimeDevice::mapped_experts() const noexcept { return state_->mapped; }
void RuntimeDevice::set_hybrid(bool enabled) noexcept { state_->hybrid = enabled; }

bool RuntimeDevice::vram_experts() const noexcept { return state_ && state_->vram_experts; }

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
    std::fill(s.positions.begin(), s.positions.end(), 0U);
    return ok(cudaMemsetAsync(s.failed, 0, sizeof(int), s.stream), "clear CPU handshake status", error) &&
           s.attention->reset(error) &&
           ok(cudaMemsetAsync(s.ffn_history, 0,
                              static_cast<std::size_t>(s.ffn_stride) * kAttentionVisits * sizeof(float),
                              s.stream), "clear FFN histories", error) &&
           ok(cudaStreamSynchronize(s.stream), "reset sequence", error);
}

bool RuntimeDevice::reset(int sequence, std::string& error) {
    if (!state_) {
        error = "Inkling 2: initialize before resetting a sequence";
        return false;
    }
    auto& s = *state_;
    if (sequence < 0 || sequence >= s.sequences) {
        error = "Inkling 2: sequence index out of range";
        return false;
    }
    if (!ok(cudaSetDevice(s.device), "select device", error) ||
        !ok(cudaStreamSynchronize(s.stream), "drain compute stream", error)) return false;
    if (s.hybrid && std::atomic_ref(s.box->request).load(std::memory_order_acquire) !=
                        std::atomic_ref(s.box->reply).load(std::memory_order_acquire)) {
        error = "Inkling 2: CPU expert reply still pending; retry reset after the workers finish";
        return false;
    }
    s.positions[static_cast<std::size_t>(sequence)] = 0U;
    s.route_tokens = 0;
    s.routes.clear();
    const std::size_t taps = static_cast<std::size_t>(kHidden) * kMoeConvHistory;
    bool cleared = ok(cudaMemsetAsync(s.failed, 0, sizeof(int), s.stream), "clear CPU handshake status", error) &&
                   s.attention->reset(sequence, error);
    for (int v = 0; v < kAttentionVisits && cleared; ++v) {
        cleared = ok(cudaMemsetAsync(s.ffn_history_of(v) + static_cast<std::size_t>(sequence) * taps, 0,
                                     taps * sizeof(float), s.stream), "clear FFN history", error);
    }
    return cleared && ok(cudaStreamSynchronize(s.stream), "reset sequence", error);
}

int RuntimeDevice::sequences() const noexcept { return state_ ? state_->sequences : 0; }

int RuntimeDevice::position(int sequence) const noexcept {
    if (!state_ || sequence < 0 || sequence >= state_->sequences) return -1;
    return static_cast<int>(state_->positions[static_cast<std::size_t>(sequence)]);
}

bool RuntimeDevice::forward(const RuntimeWeights& w, int position, std::span<const std::uint32_t> ids,
                            std::span<float> logits, const ResidualTrace& trace, std::string& error) {
    return run_rows<false>(w, 0, position, ids, nullptr, nullptr, logits, trace, error);
}

bool RuntimeDevice::forward_sequence(const RuntimeWeights& w, int sequence, int position,
                                     std::span<const std::uint32_t> ids, std::span<float> logits,
                                     const ResidualTrace& trace, std::string& error) {
    auto& s = *state_;
    if (sequence < 0 || sequence >= s.sequences) {
        error = "Inkling 2: forward_sequence names an unknown sequence";
        return false;
    }
    if (ids.empty() || ids.size() > static_cast<std::size_t>(s.chunk)) {
        error = "Inkling 2: forward_sequence takes 1 to chunk tokens";
        return false;
    }
    if (position != static_cast<int>(s.positions[static_cast<std::size_t>(sequence)])) {
        error = "Inkling 2: forward_sequence was given a stale position";
        return false;
    }
    if (sequence == 0) return forward(w, position, ids, logits, trace, error);
    return run_rows<false>(w, sequence, position, ids, nullptr, nullptr, logits, trace, error);
}

bool RuntimeDevice::forward_verify(const RuntimeWeights& w, int sequence, int position,
                                   std::span<const std::uint32_t> ids, std::span<float> logits,
                                   std::string& error) {
    auto& s = *state_;
    if (sequence < 0 || sequence >= s.sequences) {
        error = "Inkling 2: forward_verify names an unknown sequence";
        return false;
    }
    if (ids.size() < 2 || ids.size() > static_cast<std::size_t>(s.logit_rows) ||
        logits.size() != ids.size() * static_cast<std::size_t>(w.vocab)) {
        error = "Inkling 2: forward_verify takes 2 to " + std::to_string(kAttentionDecodeRows) +
                " tokens and one vocabulary row per token";
        return false;
    }
    if (position != static_cast<int>(s.positions[static_cast<std::size_t>(sequence)])) {
        error = "Inkling 2: forward_verify was given a stale position";
        return false;
    }
    return run_rows<false>(w, sequence, position, ids, nullptr, nullptr, logits, {}, error, true);
}

bool RuntimeDevice::rewind(int sequence, int position, std::string& error) {
    auto& s = *state_;
    if (sequence < 0 || sequence >= s.sequences) {
        error = "Inkling 2: rewind names an unknown sequence";
        return false;
    }
    const auto index = static_cast<std::size_t>(sequence);
    if (position < 0 || position > static_cast<int>(s.positions[index])) {
        error = "Inkling 2: rewind must move a sequence back, not forward";
        return false;
    }
    if (!s.attention->rewind(sequence, position, error)) return false;
    s.positions[index] = static_cast<std::uint32_t>(position);
    return true;
}

bool RuntimeDevice::forward_batch(const RuntimeWeights& w, std::span<const int> positions,
                                  std::span<const int> sequences, std::span<const std::uint32_t> ids,
                                  std::span<float> logits, std::string& error) {
    auto& s = *state_;
    const int rows = static_cast<int>(ids.size());
    if (positions.size() != ids.size() || sequences.size() != ids.size() || rows < 1) {
        error = "Inkling 2: a batched decode step needs one position and one sequence per row";
        return false;
    }
    if (rows > kAttentionDecodeRows || rows > s.chunk || rows > s.max_rows) {
        error = "Inkling 2: a batched decode step takes at most 8 rows and no more than the "
                "prefill chunk and the sequence capacity";
        return false;
    }
    if (logits.size() != ids.size() * static_cast<std::size_t>(w.vocab)) {
        error = "Inkling 2: batched decode logits must hold one vocabulary row per row";
        return false;
    }
    for (int i = 0; i < rows; ++i) {
        const int sequence = sequences[i];
        if (sequence < 0 || sequence >= s.sequences ||
            positions[i] != static_cast<int>(s.positions[static_cast<std::size_t>(sequence)])) {
            error = "Inkling 2: a batched decode row names an unknown sequence or a stale position";
            return false;
        }
        if (ids[i] >= static_cast<std::uint32_t>(w.vocab)) {
            error = "Inkling 2: invalid token ID " + std::to_string(ids[i]);
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (sequences[j] == sequence) {
                error = "Inkling 2: a batched decode step names a sequence twice";
                return false;
            }
        }
    }
    if (rows == 1 && sequences[0] == 0) {
        // One row of sequence 0 is exactly today's forward().
        return forward(w, positions[0], ids, logits, {}, error);
    }
    return run_rows<true>(w, 0, 0, ids, sequences.data(), positions.data(), logits, {}, error);
}

template <bool Batch>
bool RuntimeDevice::run_rows(const RuntimeWeights& w, int sequence, int position,
                             std::span<const std::uint32_t> ids, const int* sequences,
                             const int* row_positions, std::span<float> logits,
                             const ResidualTrace& trace, std::string& error, bool all_rows) {
    auto& s = *state_;
    const auto launch_start = std::chrono::steady_clock::now();
    const int tokens = static_cast<int>(ids.size());
    const int size = tokens * kHidden;
    if constexpr (Batch) {
        // Rows of different sequences have no one position to name a trace with.
        if (trace) {
            error = "Inkling 2: a batched decode step does not record residual traces";
            return false;
        }
    } else {
        // The sequence's consumed length after this call, which is what a state
        // snapshot's size is computed from.
        s.positions[static_cast<std::size_t>(sequence)] = static_cast<std::uint32_t>(position + tokens);
    }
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
    if constexpr (Batch) {
        if (!ok(cudaMemcpyAsync(s.row_sequence, sequences, sizeof(int) * static_cast<std::size_t>(tokens),
                                cudaMemcpyHostToDevice, s.stream), "upload decode row map", error)) return false;
        s.seq_position_staging.assign(s.sequences, 0);
        for (int i = 0; i < tokens; ++i) {
            s.seq_position_staging[static_cast<std::size_t>(sequences[i])] = row_positions[i];
        }
        if (!ok(cudaMemcpyAsync(s.seq_positions, s.seq_position_staging.data(),
                                sizeof(int) * static_cast<std::size_t>(s.sequences), cudaMemcpyHostToDevice,
                                s.stream), "upload decode positions", error)) return false;
    }
    if (s.table_dirty && !s.upload_table(error)) return false;
    // Residency cannot change inside a forward, so one nulled copy serves every
    // visit's grouped projection.
    const bool hybrid_forward = s.hybrid && (Batch || tokens <= kAttentionDecodeRows);
    if (hybrid_forward) {
        mark_hybrid_table<<<(kTableEntries + 255) / 256, 256, 0, s.stream>>>(s.table, s.resident, s.hybrid_table,
                                                                           kTableEntries);
        if (!ok(cudaGetLastError(), "mark hybrid expert table", error)) return false;
    }
    float* cur = s.current;
    float* branch = s.other;
    embed_rows<<<tokens, kReduction, 0, s.stream>>>(static_cast<const GgmlBlockQ8_0*>(w.embedding), s.ids, cur);
    rms_rows<<<tokens, kReduction, 0, s.stream>>>(cur, w.embedding_norm, cur, w.eps);
    if (s.taps != nullptr) {
        capture_taps<<<(static_cast<std::size_t>(size) + 255) / 256, 256, 0, s.stream>>>(
            cur, s.taps + static_cast<std::size_t>(4) * s.rows * kHidden, size);
        if (!ok(cudaGetLastError(), "capture embedding taps", error)) return false;
    }
    if (!s.trace(trace, ResidualStage::Embedding, -1, position, cur, size, error)) return false;

    int saved = 0;
    const int core_length = w.core_end - w.core_begin;
    const int core_limit = w.core_begin + core_length * w.core_loops;
    // LoopCD guides the rows this forward answers with, so a chunk that produces
    // no logits (a non-final prefill chunk) captures nothing.
    const bool loopcd = s.loopcd.enabled() && !logits.empty();
    const MixInputs bank{{s.bank_first, s.bank_last}, 2};
    // These seven token-major spans are live only before expert projection
    // in each visit. The same stream then reuses their storage for routed down
    // projections; even the last message is consumed by the FFN controller
    // and normalization before any expert writes moe.down.
    static_assert(kMoeTop >= 7 && kMoeHidden == kHidden);
    float* const msg_a = s.moe.down;
    float* const msg_kv = msg_a + 2 * s.stride;
    float* const controllers = msg_kv + 2 * s.stride;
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
        // Stage this visit's experts before its work, so the copies run
        // underneath the attention of this visit (project_visit waits).
        if (!s.stage_layer(v, p, l, tokens, error)) {
            error = "Inkling 2 MoE visit " + std::to_string(v) + ": " + error;
            return false;
        }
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
            s.mix2(bank, w.loop_query + offset, msg_a, w.loop_kv_query + offset, msg_kv, 2, tokens, w.eps);
            ControlProblems c{};
            const ControllerWeights* cw = l.control.data();
            c.p[0] = {q, msg_a, cw[0].down, cw[0].gain, cw[0].forget, controllers};
            c.p[1] = {k, msg_kv, cw[1].down, cw[1].gain, cw[1].forget, controllers + s.stride};
            c.p[2] = {val, msg_kv + s.stride, cw[2].down, cw[2].gain, cw[2].forget, controllers + 2 * s.stride};
            s.control3(c, 3, tokens, w.eps);
            q = controllers;
            k = q + s.stride;
            val = k + s.stride;
        }
        if (!s.mark(ev.attention_begin, error)) {
            error = "Inkling 2 attention visit " + std::to_string(v) + ": " + error;
            return false;
        }
        const bool attended = [&] {
            if constexpr (Batch) {
                return s.attention->forward_decode(v, tokens, sequences, row_positions, l.attention,
                                                   {q, k, val}, branch, error);
            } else {
                // A verify forward asks for the row-exact partition: its rows
                // are compared against one-token forwards.
                return s.attention->forward(v, position, tokens, l.attention, {q, k, val}, branch, error,
                                            nullptr, sequence, all_rows);
            }
        }();
        if (!attended || !s.mark(ev.attention_end, error)) {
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
            s.control(l.control[3], s.attn_inputs, msg_a + s.stride, controllers, tokens, w.eps);
            rms_rows<<<tokens, kReduction, 0, s.stream>>>(controllers, l.ffn_norm, s.attn_inputs, w.eps);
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
        // Hybrid: the non-resident routes go to the CPU workers. One token per
        // sequence, a batched step, and a short contiguous chunk (a speculative
        // verify, at most kAttentionDecodeRows rows) all fit the mailbox's
        // rows * top-k routes; a wider prefill chunk stays on the grouped GPU
        // path because its misses would swamp the workers.
        const bool hybrid = hybrid_forward;
        // A multi-token forward groups the resident routes by expert so one
        // record read serves every token that routes to it, and the CPU covers
        // the rest. A batched step keeps the per-route projection.
        const bool grouped = s.grouped && tokens > 1 && !Batch;
        if (grouped) {
            if (hybrid) {
                resolve_hybrid<<<1, 256, 0, s.stream>>>(s.table + p * kMoeExperts, s.resident + p * kMoeExperts,
                                                        moe.ids, p, tokens, s.attn_inputs, s.selected,
                                                        s.box_device, s.seq, s.cpu, s.failed);
            }
            if (!s.mark(ev.project_begin, error) ||
                !s.project_visit(l, p, moe, s.attn_inputs, tokens, w.beta, w.linear_beta, error)) {
                error = "Inkling 2 MoE visit " + std::to_string(v) + ": " + error;
                return false;
            }
        } else if (hybrid) {
            resolve_hybrid<<<1, 256, 0, s.stream>>>(s.table + p * kMoeExperts, s.resident + p * kMoeExperts,
                                                    moe.ids, p, tokens, s.attn_inputs, s.selected, s.box_device,
                                                    s.seq, s.cpu, s.failed);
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
            gather_cpu<<<kMoeMaxRoutes, 256, 0, s.stream>>>(s.box_device, s.cpu, s.seq, moe.down, s.failed);
        }
        if (!s.mark(ev.project_end, error)) {
            error = "Inkling 2 MoE visit " + std::to_string(v) + ": " + error;
            return false;
        }
        const bool combined = [&] {
            if constexpr (Batch) {
                return moe_combine_rows(l.ffn_conv, s.ffn_history_of(v), s.row_sequence, s.seq_positions, 1,
                                        branch, tokens, moe, s.stream, error);
            } else {
                const std::size_t taps = static_cast<std::size_t>(kHidden) * kMoeConvHistory;
                return moe_combine(l.ffn_conv,
                                   s.ffn_history_of(v) + static_cast<std::size_t>(sequence) * taps,
                                   branch, tokens, position, moe, {}, s.stream, error);
            }
        }();
        if (!combined || !s.mark(ev.moe_end, error)) {
            error = "Inkling 2 MoE visit " + std::to_string(v) + ": " + error;
            return false;
        }
        add_residual<<<(size + 255) / 256, 256, 0, s.stream>>>(cur, branch, size);
        if (s.taps != nullptr && (v == 4 || v == 22 || v == 40)) {
            // The stream entering visit 5, 23 or 41: the target taps the start
            // of a visit, which is where the previous visit left the residual.
            const int slot = v == 4 ? 0 : v == 22 ? 1 : 2;
            capture_taps<<<(static_cast<std::size_t>(size) + 255) / 256, 256, 0, s.stream>>>(
                cur, s.taps + static_cast<std::size_t>(slot) * s.rows * kHidden, size);
            if (!ok(cudaGetLastError(), "capture visit taps", error)) return false;
        }
        if (!s.trace(trace, ResidualStage::Ffn, v, position, cur, size, error)) return false;
        // LoopCD samples the state the output interface would consume if this
        // pass were the last one: the bank the pass retired plus the current
        // stream, read exactly where the next pass's restart reads it.
        if (loopcd && v + 1 == w.core_end && !s.loopcd_capture(saved, cur, tokens, Batch, error)) return false;
    }
    if constexpr (Batch) {
        if (!logits.empty()) {
            // Every row needs its own logits row: row i answers at
            // logits[i * vocab].
            const int width = tokens * w.vocab;
            mix_current(w.output_query, 1, s.attn_inputs, tokens, w.output_norm);
            if (!ggml_q8_0_matvec_device(w.output, w.vocab, kHidden, s.attn_inputs, tokens, s.logits, s.stream,
                                        error)) return false;
            softcap_logits<<<(width + 255) / 256, 256, 0, s.stream>>>(s.logits, width, w.softcap);
            if (loopcd && !s.loopcd_finish(w, s.logits, error)) return false;
            if (!ok(cudaMemcpyAsync(s.logits_host, s.logits, logits.size_bytes(), cudaMemcpyDeviceToHost,
                                    s.stream), "read logits", error)) return false;
        }
    } else {
        const bool normed_rows = trace || s.taps != nullptr;
        if (normed_rows) {
            mix_current(w.output_query, 1, s.attn_inputs, tokens);
            rms_rows<<<tokens, kReduction, 0, s.stream>>>(s.attn_inputs, w.output_norm, s.attn_inputs, w.eps);
            if (trace &&
                !s.trace(trace, ResidualStage::OutputNorm, -1, position, s.attn_inputs, size, error)) return false;
        }
        if (s.taps != nullptr) {
            // The fourth tap: the final normalized hidden of every row.
            capture_taps<<<(static_cast<std::size_t>(size) + 255) / 256, 256, 0, s.stream>>>(
                s.attn_inputs, s.taps + static_cast<std::size_t>(3) * s.rows * kHidden, size);
            if (!ok(cudaGetLastError(), "capture output taps", error)) return false;
        }
        if (!logits.empty() && all_rows) {
            // The verify step answers at every candidate position, one matvec
            // call for the whole chunk so the head is read once.
            if (!normed_rows) mix_current(w.output_query, 1, s.attn_inputs, tokens, w.output_norm);
            const int width = tokens * w.vocab;
            if (!ggml_q8_0_matvec_device(w.output, w.vocab, kHidden, s.attn_inputs, tokens, s.logits, s.stream,
                                        error)) return false;
            softcap_logits<<<(width + 255) / 256, 256, 0, s.stream>>>(s.logits, width, w.softcap);
            if (!ok(cudaMemcpyAsync(s.logits_host, s.logits,
                                    static_cast<std::size_t>(width) * sizeof(float), cudaMemcpyDeviceToHost,
                                    s.stream), "read logits", error)) return false;
        } else if (!logits.empty()) {
            if (!normed_rows) mix_current(w.output_query, 1, s.attn_inputs, 1, w.output_norm);
            const float* last = s.attn_inputs + (normed_rows ? (tokens - 1) * kHidden : 0);
            if (!ggml_q8_0_matvec_device(w.output, w.vocab, kHidden, last, 1, s.logits, s.stream, error)) return false;
            softcap_logits<<<(w.vocab + 255) / 256, 256, 0, s.stream>>>(s.logits, w.vocab, w.softcap);
            if (loopcd && !s.loopcd_finish(w, s.logits, error)) return false;
            if (!ok(cudaMemcpyAsync(s.logits_host, s.logits, logits.size_bytes(), cudaMemcpyDeviceToHost,
                                   s.stream), "read logits", error)) return false;
        }
    }
    {
        s.route_tokens = tokens;
        if (!ok(cudaMemcpy2DAsync(s.routes_host, tokens * kMoeTop * sizeof(int), s.route_log,
                                  s.route_pitch * sizeof(int), tokens * kMoeTop * sizeof(int),
                                  kAttentionVisits, cudaMemcpyDeviceToHost, s.stream), "read routes", error)) return false;
    }
    const bool hybrid_step = s.hybrid && (Batch || tokens == 1);
    if (hybrid_step && (!ok(cudaMemcpyAsync(s.failed_host, s.failed, sizeof(int), cudaMemcpyDeviceToHost, s.stream),
                         "read CPU handshake status", error))) return false;
    if (!ok(cudaPeekAtLastError(), "launch forward", error) || !s.mark(s.end, error)) return false;
    s.totals.launch_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - launch_start).count();
    if (!ok(cudaStreamSynchronize(s.stream), "wait for forward", error)) return false;
    drain.stream = nullptr;
    if (!logits.empty()) std::memcpy(logits.data(), s.logits_host, logits.size_bytes());
    if constexpr (Batch) {
        // Each row consumed one token of its own sequence.
        for (int i = 0; i < tokens; ++i) ++s.positions[static_cast<std::size_t>(sequences[i])];
    }
    s.routes.assign(s.routes_host, s.routes_host + static_cast<std::size_t>(kAttentionVisits) * tokens * kMoeTop);
    if (hybrid_step && *s.failed_host != 0) {
        error = "Inkling 2: CPU expert workers did not answer";
        return false;
    }
    if (s.profiling) {
        if (!s.flush_stage_timings(error) || !s.sum(s.totals.total_ms, s.begin, s.end, error)) return false;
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
    // A page may start anywhere: both paths step by chunk from whatever
    // position the sequence is at (a prefix-reuse suffix or a snapshot restore
    // starts mid-conversation), so the tile partition is still the chunked one.
    if (s.span <= 0 || tokens <= 1 || tokens > s.span || position < 0) {
        error = "Inkling 2: a prefill page must hold 2.." + std::to_string(s.span) + " tokens";
        return false;
    }
    // Attention, the loop messages and the controllers are still issued one
    // chunk at a time: a different tile length would change the attention
    // split shape and the grouped projection's kernel variant, and with them
    // the reduction order. The expert step is the only part that spans the page.
    const int size = tokens * kHidden;
    // The sequence's consumed length after this call, which is what a state
    // snapshot's size is computed from. forward_span only serves sequence 0.
    s.positions[0] = static_cast<std::uint32_t>(position + tokens);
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

    // These seven token-major spans are live only before expert projection in
    // each visit, so they reuse the routed-down storage exactly as forward()
    // does; the last message is consumed before any expert writes moe.down.
    static_assert(kMoeTop >= 7 && kMoeHidden == kHidden);
    float* const msg_a = s.moe.down;
    float* const msg_kv = msg_a + 2 * s.stride;
    float* const controllers = msg_kv + 2 * s.stride;
    int saved = 0;
    const int core_length = w.core_end - w.core_begin;
    const int core_limit = w.core_begin + core_length * w.core_loops;
    const bool loopcd = s.loopcd.enabled() && !logits.empty();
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
        // Stage this visit's experts now, so the copies run underneath its
        // attention tiles and are only waited for by the projection below.
        if (!s.stage_layer(v, p, l, tokens, error)) {
            error = "Inkling 2 MoE visit " + std::to_string(v) + ": " + error;
            return false;
        }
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
                s.mix2(mix, w.loop_query + msg_offset, msg_a, w.loop_kv_query + msg_offset, msg_kv, 2, n,
                       w.eps);
                ControlProblems c{};
                const ControllerWeights* cw = l.control.data();
                c.p[0] = {q, msg_a, cw[0].down, cw[0].gain, cw[0].forget, controllers};
                c.p[1] = {k, msg_kv, cw[1].down, cw[1].gain, cw[1].forget, controllers + s.stride};
                c.p[2] = {val, msg_kv + s.stride, cw[2].down, cw[2].gain, cw[2].forget,
                          controllers + 2 * s.stride};
                s.control3(c, 3, n, w.eps);
                q = controllers;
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
                s.control(l.control[3], s.attn_inputs, msg_a + s.stride, controllers, n, w.eps);
                rms_rows<<<n, kReduction, 0, s.stream>>>(controllers, l.ffn_norm, s.ffn_input + row, w.eps);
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
                !s.project_visit(l, p, moe, s.ffn_input, tokens, w.beta, w.linear_beta, error)) {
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
            !moe_combine(l.ffn_conv, s.ffn_history_of(v), branch, tokens, position, moe, {},
                         s.stream, error) || !s.mark(ev.moe_end, error)) {
            error = "Inkling 2 MoE visit " + std::to_string(v) + ": " + error;
            return false;
        }
        add_residual<<<(size + 255) / 256, 256, 0, s.stream>>>(cur, branch, size);
        if (!s.trace(trace, ResidualStage::Ffn, v, position, cur, size, error)) return false;
        // LoopCD: the page's last row of the first core pass's exhaustion, taken
        // after this visit's residual add and after its bank save, so it is the
        // state the next pass's restart reads.
        if (loopcd && v + 1 == w.core_end && !s.loopcd_capture(saved, cur, tokens, false, error)) return false;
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
        if (loopcd && !s.loopcd_finish(w, s.logits, error)) return false;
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
        if (!s.flush_stage_timings(error) || !s.sum(s.totals.total_ms, s.begin, s.end, error)) return false;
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
void* RuntimeDevice::stream() const noexcept { return state_ ? state_->stream : nullptr; }

const std::uint16_t* RuntimeDevice::taps() const noexcept { return state_ ? state_->taps : nullptr; }

bool RuntimeDevice::embed_token(const RuntimeWeights& w, std::uint32_t token, std::uint16_t* out,
                                std::string& error) {
    if (!state_) {
        error = "Inkling 2 device is not initialized";
        return false;
    }
    auto& s = *state_;
    if (out == nullptr || token >= static_cast<std::uint32_t>(w.vocab)) {
        error = "Inkling 2: invalid embedding request";
        return false;
    }
    // The anchor of a draft block is a token no forward has consumed yet, so its
    // embedding stage is computed here: the same embed_rows + rms_rows pair the
    // forward runs, into scratch, then rounded the way the taps are.
    if (!ok(cudaMemcpyAsync(s.ids, &token, sizeof(token), cudaMemcpyHostToDevice, s.stream),
            "upload anchor token", error)) {
        return false;
    }
    embed_rows<<<1, kReduction, 0, s.stream>>>(static_cast<const GgmlBlockQ8_0*>(w.embedding), s.ids, s.current);
    rms_rows<<<1, kReduction, 0, s.stream>>>(s.current, w.embedding_norm, s.current, w.eps);
    bf16_row<<<(kHidden + 255) / 256, 256, 0, s.stream>>>(s.current, out, kHidden);
    return ok(cudaGetLastError(), "embed anchor", error) &&
           ok(cudaStreamSynchronize(s.stream), "wait for anchor embedding", error);
}

std::span<const float> RuntimeDevice::first_loop_logits(const int rows) const noexcept {
    if (!state_ || !state_->loopcd.enabled() || rows <= 0 || rows > state_->max_rows) return {};
    return {state_->loopcd_host,
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(state_->loopcd_vocab)};
}

std::span<const float> RuntimeDevice::loopcd_weights(const int rows) const noexcept {
    if (!state_ || !state_->loopcd.enabled() || rows <= 0 || rows > state_->max_rows) return {};
    return {state_->loopcd_weight_host, static_cast<std::size_t>(rows)};
}

std::span<const std::int32_t> RuntimeDevice::last_routes(int& tokens) const noexcept {
    tokens = state_->route_tokens;
    return state_->routes;
}
void RuntimeDevice::clear_timings() noexcept {
    auto& t = state_->totals;
    t.total_ms = t.attention_ms = t.moe_ms = t.projection_ms = t.gather_ms = t.pre_attention_ms = t.pre_moe_ms = t.launch_ms = 0.0;
    t.promotions = t.promoted_bytes = 0;
}

// Prompt-boundary snapshots of one sequence. The layout is the attention state
// followed by the FFN post-conv history, which together are every piece of
// per-token state a forward carries across calls: the residual banks, loop
// controllers, rank buffers and MoE workspace are all scratch inside one
// forward. Size follows the consumed position (see Inkling2Attention::state_bytes).
std::size_t RuntimeDevice::sequence_state_bytes() const noexcept {
    return sequence_state_bytes(0, position(0));
}

std::size_t RuntimeDevice::sequence_state_bytes(int position) const noexcept {
    return sequence_state_bytes(0, position);
}

std::size_t RuntimeDevice::sequence_state_bytes(int sequence, int position) const noexcept {
    if (!state_ || !state_->attention || position < 0 || sequence < 0 || sequence >= state_->sequences) return 0U;
    return state_->attention->state_bytes(sequence, position) + ffn_history_bytes();
}

bool RuntimeDevice::save_sequence(std::span<std::byte> out, std::string& error) {
    return save_sequence(out, 0, error);
}

bool RuntimeDevice::save_sequence(std::span<std::byte> out, int sequence, std::string& error) {
    if (!state_ || !state_->attention) {
        error = "Inkling 2: initialize before saving sequence state";
        return false;
    }
    auto& s = *state_;
    const auto at = position(sequence);
    if (out.size() != sequence_state_bytes(sequence, at)) {
        error = "Inkling 2: sequence state buffer has the wrong size for this position";
        return false;
    }
    if (!ok(cudaSetDevice(s.device), "select device", error)) return false;
    const auto attention_bytes = s.attention->state_bytes(sequence, at);
    if (!s.attention->save_state(out.first(attention_bytes), sequence, at, error)) return false;
    // One copy per visit: a sequence's taps are [hidden][taps - 1] inside the
    // visit's sequence-major table.
    const std::size_t taps = static_cast<std::size_t>(kHidden) * kMoeConvHistory;
    for (int v = 0; v < kAttentionVisits; ++v) {
        const auto* source = s.ffn_history_of(v) + static_cast<std::size_t>(sequence) * taps;
        auto* destination = out.data() + attention_bytes + static_cast<std::size_t>(v) * taps * sizeof(float);
        if (!ok(cudaMemcpyAsync(destination, source, taps * sizeof(float), cudaMemcpyDeviceToHost, s.stream),
                "copy FFN conv history to host", error)) return false;
    }
    if (!ok(cudaStreamSynchronize(s.stream), "wait for the FFN conv history copy", error)) return false;
    return true;
}

bool RuntimeDevice::restore_sequence(std::span<const std::byte> in, int position, std::string& error) {
    return restore_sequence(in, position, 0, error);
}

bool RuntimeDevice::restore_sequence(std::span<const std::byte> in, int position, int sequence,
                                     std::string& error) {
    if (!state_ || !state_->attention) {
        error = "Inkling 2: initialize before restoring sequence state";
        return false;
    }
    if (in.size() != sequence_state_bytes(sequence, position)) {
        error = "Inkling 2: sequence state buffer has the wrong size for this position";
        return false;
    }
    auto& s = *state_;
    if (!ok(cudaSetDevice(s.device), "select device", error)) return false;
    const auto attention_bytes = s.attention->state_bytes(sequence, position);
    if (!s.attention->restore_state(in.first(attention_bytes), sequence, position, error)) return false;
    const std::size_t taps = static_cast<std::size_t>(kHidden) * kMoeConvHistory;
    for (int v = 0; v < kAttentionVisits; ++v) {
        auto* destination = s.ffn_history_of(v) + static_cast<std::size_t>(sequence) * taps;
        const auto* source = in.data() + attention_bytes + static_cast<std::size_t>(v) * taps * sizeof(float);
        if (!ok(cudaMemcpyAsync(destination, source, taps * sizeof(float), cudaMemcpyHostToDevice, s.stream),
                "copy FFN conv history back", error)) return false;
    }
    if (!ok(cudaStreamSynchronize(s.stream), "wait for the FFN conv history copy", error)) return false;
    s.positions[static_cast<std::size_t>(sequence)] = static_cast<std::uint32_t>(position);
    return true;
}


bool RuntimeDevice::kv4() const noexcept {
    return state_ && state_->attention && state_->attention->kv4();
}

std::size_t RuntimeDevice::cartridge_bytes(int tokens, bool rings) const noexcept {
    if (!state_ || !state_->attention || tokens <= 0) return 0U;
    return state_->attention->cartridge_bytes(tokens, rings);
}

bool RuntimeDevice::save_cartridge(std::span<std::byte> out, int sequence, int prefix, int tokens,
                                   bool rings, std::string& error) {
    if (!state_ || !state_->attention) {
        error = "Inkling 2: initialize before saving a cartridge";
        return false;
    }
    auto& s = *state_;
    if (sequence < 0 || sequence >= s.sequences || tokens <= 0 || out.size() != cartridge_bytes(tokens, rings)) {
        error = "Inkling 2: cartridge buffer has the wrong size for this span";
        return false;
    }
    if (!ok(cudaSetDevice(s.device), "select device", error)) return false;
    if (!s.attention->save_cartridge(out, sequence, prefix, tokens, rings, error)) return false;
    if (!rings) {
        error.clear();
        return true;
    }
    const auto layout = cartridge_state_layout(static_cast<std::uint32_t>(tokens),
                                               CartridgeGeometry{kv4(), rings});
    // The whole FFN ring per visit, not the three taps a shift register used to
    // keep: the ring is indexed by position (docs/models/inkling2-mtp.md, "State
    // rollback"), so a cartridge has to carry every slot.
    const std::size_t taps = static_cast<std::size_t>(kHidden) * kMoeConvHistory;
    for (int v = 0; v < kAttentionVisits; ++v) {
        const auto* source = s.ffn_history_of(v) + static_cast<std::size_t>(sequence) * taps;
        auto* destination = out.data() + layout.ffn_off + static_cast<std::size_t>(v) * taps * sizeof(float);
        if (!ok(cudaMemcpyAsync(destination, source, taps * sizeof(float), cudaMemcpyDeviceToHost, s.stream),
                "copy FFN conv history into the cartridge", error)) return false;
    }
    if (!ok(cudaStreamSynchronize(s.stream), "wait for the cartridge FFN copy", error)) return false;
    error.clear();
    return true;
}

bool RuntimeDevice::mount_cartridge(std::span<const std::byte> in, int sequence, int tokens, int at,
                                    bool rings, std::string& error) {
    if (!state_ || !state_->attention) {
        error = "Inkling 2: initialize before mounting a cartridge";
        return false;
    }
    auto& s = *state_;
    // The attention object owns the context capacity, so it validates at + tokens.
    if (sequence < 0 || sequence >= s.sequences || tokens <= 0 || at < 0 ||
        in.size() != cartridge_bytes(tokens, rings)) {
        error = "Inkling 2: a mounted cartridge needs a valid span and a matching buffer";
        return false;
    }
    if (!ok(cudaSetDevice(s.device), "select device", error)) return false;
    if (!s.attention->mount_cartridge(in, sequence, tokens, at, rings, error)) return false;
    // The next forward starts at the end of the mounted span, exactly as after
    // restore_sequence: forward_sequence refuses a position that disagrees with
    // this counter.
    s.positions[static_cast<std::size_t>(sequence)] = static_cast<std::uint32_t>(at + tokens);
    if (!rings) {
        error.clear();
        return true;
    }
    const auto layout = cartridge_state_layout(static_cast<std::uint32_t>(tokens),
                                               CartridgeGeometry{kv4(), rings});
    const std::size_t taps = static_cast<std::size_t>(kHidden) * kMoeConvHistory;
    for (int v = 0; v < kAttentionVisits; ++v) {
        auto* destination = s.ffn_history_of(v) + static_cast<std::size_t>(sequence) * taps;
        const auto* source = in.data() + layout.ffn_off + static_cast<std::size_t>(v) * taps * sizeof(float);
        if (!ok(cudaMemcpyAsync(destination, source, taps * sizeof(float), cudaMemcpyHostToDevice, s.stream),
                "copy FFN conv history out of the cartridge", error)) return false;
    }
    if (!ok(cudaStreamSynchronize(s.stream), "wait for the cartridge FFN mount", error)) return false;
    error.clear();
    return true;
}

}  // namespace strata::inkling2
