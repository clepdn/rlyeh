#include "inkling2_runtime_device.hpp"

#include "strata/kernels/ggml_q8_0.hpp"
#include "strata/kernels/ggml_quant_device.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

struct VisitEvents {
    cudaEvent_t attention_begin{};
    cudaEvent_t attention_end{};
    cudaEvent_t moe_begin{};
    cudaEvent_t project_begin{};
    cudaEvent_t project_end{};
    cudaEvent_t moe_end{};
};

}  // namespace

struct RuntimeDevice::State {
    explicit State(const RuntimeOptions& o)
        : device(o.device), profiling(o.profile), recording(o.record_routes), chunk(static_cast<int>(o.chunk)),
          stride(o.chunk * kHidden) {}
    ~State() {
        (void)cudaSetDevice(device);
        if (stream) (void)cudaStreamSynchronize(stream);
        attention.reset(); // stream remains live until S4 releases its state
        for (auto event : events) if (event) (void)cudaEventDestroy(event);
        for (auto ptr : vram) if (ptr) (void)cudaFree(ptr);
        for (auto ptr : pinned) if (ptr) (void)cudaFreeHost(ptr);
        if (stream) (void)cudaStreamDestroy(stream);
    }

    const int device;
    const bool profiling;
    const bool recording;
    const int chunk;
    const int stride;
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
    float* mix_rms{};
    float* mix_logits{};
    float* attn_inputs{};
    float* msg_a{};
    float* msg_kv{};
    float* controllers{};
    float* rank{};
    float* ffn_history{};
    MoeWorkspace moe;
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
    void mix(MixInputs src, const float* query, int rows, float* out, int tokens, float eps) const {
        normalize_streams<<<dim3(tokens, src.count), kReduction, 0, stream>>>(src, mix_rms, tokens, eps);
        mix_scores<<<dim3(tokens, src.count, rows), kReduction, 0, stream>>>(mix_rms, query, mix_logits, tokens);
        mix_values<<<dim3(tokens, rows), kReduction, 0, stream>>>(mix_rms, mix_logits, out, tokens, src.count, stride);
    }
    void control(const ControllerWeights& w, const float* x, const float* msg, float* out,
                 int tokens, float eps) const {
        controller_down<<<dim3(tokens, kRank), kReduction, 0, stream>>>(x, msg, w.down, rank, eps);
        controller_apply<<<dim3(kHidden / (kReduction / 32), tokens), kReduction, 0, stream>>>(
            x, msg, rank, w.gain, w.forget, out);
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
    const std::size_t chunk = options.chunk, elements = chunk * kHidden, routes = chunk * kMoeTop;
    auto& m = s->moe;
    if (!s->alloc(s->ids, chunk, error) || !s->alloc(s->current, elements, error) ||
        !s->alloc(s->other, elements, error) || !s->alloc(s->bank_first, elements, error) ||
        !s->alloc(s->bank_last, elements, error) || !s->alloc(s->mix_rms, kMaxStreams * elements, error) ||
        !s->alloc(s->mix_logits, 3 * kMaxStreams * chunk, error) ||
        !s->alloc(s->attn_inputs, 3 * elements, error) || !s->alloc(s->msg_a, 2 * elements, error) ||
        !s->alloc(s->msg_kv, 2 * elements, error) || !s->alloc(s->controllers, 3 * elements, error) ||
        !s->alloc(s->rank, chunk * kRank, error) || !s->alloc(s->logits, 200058, error) ||
        !s->alloc(s->ffn_history, kAttentionVisits * (kMoeConvTaps - 1) * kHidden, error) ||
        !s->alloc(m.logits, chunk * kMoeExperts, error) ||
        !s->alloc(s->route_log, kAttentionVisits * routes, error) ||
        !s->alloc(m.weights, routes, error) || !s->alloc(m.situ, routes * kMoeIntermediate, error) ||
        !s->alloc(m.down, routes * kHidden, error)) return false;
    for (auto& block : s->blocks) if (!s->alloc(block, elements, error)) return false;
    m.ids = s->route_log;
    if (s->profiling) {
        if (!s->event(s->begin, error) || !s->event(s->end, error)) return false;
        for (auto& ev : s->visit_events) {
            if (!s->event(ev.attention_begin, error) || !s->event(ev.attention_end, error) ||
                !s->event(ev.moe_begin, error) || !s->event(ev.project_begin, error) ||
                !s->event(ev.project_end, error) || !s->event(ev.moe_end, error)) return false;
        }
    }
    state_ = std::move(s);
    return reset(error);
}

void* RuntimeDevice::save_weight(const void* source, std::size_t bytes, bool mapped, std::string& error) {
    auto& s = *state_;
    if (mapped) {
        s.pinned.push_back(nullptr);
        if (!ok(cudaHostAlloc(&s.pinned.back(), bytes, cudaHostAllocMapped), "allocate mapped experts", error)) return nullptr;
        void* address{};
        if (!ok(cudaHostGetDevicePointer(&address, s.pinned.back(), 0), "map expert address", error)) return nullptr;
        std::memcpy(s.pinned.back(), source, bytes);
        s.totals.pinned_expert_bytes += bytes;
        return address;
    }
    std::byte* dest{};
    if (!s.alloc(dest, bytes, error) ||
        !ok(cudaMemcpy(dest, source, bytes, cudaMemcpyHostToDevice), "upload weight", error)) return nullptr;
    return dest;
}

bool RuntimeDevice::reset(std::string& error) {
    auto& s = *state_;
    return ok(cudaSetDevice(s.device), "select device", error) &&
           s.attention->reset(error) &&
           ok(cudaMemsetAsync(s.ffn_history, 0, kAttentionVisits * (kMoeConvTaps - 1) * kHidden * sizeof(float),
                              s.stream), "clear FFN histories", error) &&
           ok(cudaStreamSynchronize(s.stream), "reset sequence", error);
}

bool RuntimeDevice::forward(const RuntimeWeights& w, int position, std::span<const std::uint32_t> ids,
                            std::span<float> logits, const ResidualTrace& trace, std::string& error) {
    auto& s = *state_;
    const int tokens = static_cast<int>(ids.size());
    const int size = tokens * kHidden;
    if (!ok(cudaSetDevice(s.device), "select device", error) || !s.mark(s.begin, error) ||
        !ok(cudaMemcpyAsync(s.ids, ids.data(), ids.size_bytes(), cudaMemcpyHostToDevice, s.stream),
            "upload token IDs", error)) return false;
    float* cur = s.current;
    float* branch = s.other;
    embed_rows<<<tokens, kReduction, 0, s.stream>>>(static_cast<const GgmlBlockQ8_0*>(w.embedding), s.ids, cur);
    rms_rows<<<tokens, kReduction, 0, s.stream>>>(cur, w.embedding_norm, cur, w.eps);
    if (!s.trace(trace, ResidualStage::Embedding, -1, position, cur, size, error)) return false;

    int saved = 0;
    const int core_length = w.core_end - w.core_begin;
    const int core_limit = w.core_begin + core_length * w.core_loops;
    const MixInputs bank{{s.bank_first, s.bank_last}, 2};
    auto mix_current = [&](const float* queries, int rows, float* out, int n) {
        MixInputs mix{};
        // Match the reference order: latest saved block first, current last.
        for (int i = 0; i < saved; ++i) mix.ptr[i] = s.blocks[saved - i - 1];
        mix.ptr[saved] = cur + (tokens - n) * kHidden;
        if (n != tokens) {
            for (int i = 0; i < saved; ++i) mix.ptr[i] += (tokens - n) * kHidden;
        }
        mix.count = saved + 1;
        s.mix(mix, queries, rows, out, n, w.eps);
    };
    for (int v = 0; v < kAttentionVisits; ++v) {
        const int p = w.physical[v];
        const auto& l = w.layer[p];
        const auto& ev = s.visit_events[v];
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
            s.mix(bank, w.loop_query + offset, 2, s.msg_a, tokens, w.eps);
            s.mix(bank, w.loop_kv_query + offset, 2, s.msg_kv, tokens, w.eps);
            s.control(l.control[0], q, s.msg_a, s.controllers, tokens, w.eps);
            s.control(l.control[1], k, s.msg_kv, s.controllers + s.stride, tokens, w.eps);
            s.control(l.control[2], val, s.msg_kv + s.stride, s.controllers + 2 * s.stride, tokens, w.eps);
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
        mix_current(l.ffn_query, 1, s.attn_inputs, tokens);
        const float* ffn = s.attn_inputs;
        if (messages) {
            s.control(l.control[3], ffn, s.msg_a + s.stride, s.controllers, tokens, w.eps);
            ffn = s.controllers;
        }
        rms_rows<<<tokens, kReduction, 0, s.stream>>>(ffn, l.ffn_norm, s.attn_inputs, w.eps);
        MoeWorkspace moe = s.moe;
        moe.ids = s.route_log + v * s.chunk * kMoeTop;
        if (!s.mark(ev.moe_begin, error) ||
            !moe_route(l.router, s.attn_inputs, tokens, moe, {}, s.stream, error) ||
            !s.mark(ev.project_begin, error) ||
            !moe_project(l.experts, s.attn_inputs, tokens, w.beta, w.linear_beta, moe, {}, s.stream, error) ||
            !s.mark(ev.project_end, error) ||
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
        if (!trace) {
            mix_current(w.output_query, 1, s.attn_inputs, 1);
            rms_rows<<<1, kReduction, 0, s.stream>>>(s.attn_inputs, w.output_norm, s.attn_inputs, w.eps);
        }
        const float* last = s.attn_inputs + (trace ? (tokens - 1) * kHidden : 0);
        if (!ggml_q8_0_matvec_device(w.output, w.vocab, kHidden, last, 1, s.logits, s.stream, error)) return false;
        softcap_logits<<<(w.vocab + 255) / 256, 256, 0, s.stream>>>(s.logits, w.vocab, w.softcap);
        if (!ok(cudaMemcpyAsync(logits.data(), s.logits, logits.size_bytes(), cudaMemcpyDeviceToHost,
                               s.stream), "read logits", error)) return false;
    }
    if (s.recording) {
        s.routes.resize(static_cast<std::size_t>(kAttentionVisits) * tokens * kMoeTop);
        s.route_tokens = tokens;
        if (!ok(cudaMemcpy2DAsync(s.routes.data(), tokens * kMoeTop * sizeof(int), s.route_log,
                                  s.chunk * kMoeTop * sizeof(int), tokens * kMoeTop * sizeof(int),
                                  kAttentionVisits, cudaMemcpyDeviceToHost, s.stream), "read routes", error)) return false;
    }
    if (!ok(cudaPeekAtLastError(), "launch forward", error) || !s.mark(s.end, error) ||
        !ok(cudaStreamSynchronize(s.stream), "wait for forward", error)) return false;
    if (s.profiling) {
        if (!s.sum(s.totals.total_ms, s.begin, s.end, error)) return false;
        for (const auto& ev : s.visit_events) {
            if (!s.sum(s.totals.attention_ms, ev.attention_begin, ev.attention_end, error) ||
                !s.sum(s.totals.moe_ms, ev.moe_begin, ev.moe_end, error) ||
                !s.sum(s.totals.projection_ms, ev.project_begin, ev.project_end, error)) return false;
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
    t.total_ms = t.attention_ms = t.moe_ms = t.projection_ms = 0.0;
}

}  // namespace strata::inkling2
