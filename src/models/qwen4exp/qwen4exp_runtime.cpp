#include "strata/models/qwen4exp/qwen4exp_runtime.hpp"

#include "../../platform/json_cursor.hpp"
#include "strata/models/common/tokenizer.hpp"
#include "strata/models/qwen4exp/qwen4exp_device.hpp"
#include "strata/platform/safetensors.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysinfo.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>

namespace strata {
namespace dev = qwen4exp::dev;

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }

// ------------------------------------------------------------ the contract --
struct TextConfig {
    int hidden{}, layers{}, heads{}, kv_heads{}, head_dim{};
    int lin_k_heads{}, lin_v_heads{}, lin_k_dim{}, lin_v_dim{}, conv_kernel{};
    int experts{}, top_k{}, moe_inter{}, shared_inter{};
    int hc_count{}, hc_lowrank{}, vocab{};
    int idx_heads{}, idx_kv_heads{}, idx_dim{}, idx_budget{}, idx_ratio{};
    int ngram_size{}, heads_per_ngram{}, ple_embed_dim{}, ple_conv_kernel{};
    int eos{};
    double rms_eps{}, rope_theta{}, partial_rotary{};
    std::string output_gate_type;
    std::string hidden_act;
    std::vector<std::string> layer_types;
    std::vector<int> ple_layer_ids;
};

TextConfig parse_config(const std::string& directory) {
    const auto text = load_bounded_text_file(directory + "/config.json", 8ULL << 20U);
    if (!text.ok()) fail("cannot read config.json: " + text.errors.front());
    TextConfig c;
    detail::JsonCursor cur(text.value);
    bool saw_text = false;
    std::string model_type;
    cur.expect('{');
    for (;;) {
        const auto key = cur.parse_string();
        cur.expect(':');
        if (key == "model_type") {
            model_type = cur.parse_string();
        } else if (key == "text_config") {
            saw_text = true;
            cur.expect('{');
            for (;;) {
                const auto k = cur.parse_string();
                cur.expect(':');
                const auto num = [&]() { return static_cast<int>(cur.parse_number()); };
                if (k == "hidden_size") c.hidden = num();
                else if (k == "num_hidden_layers") c.layers = num();
                else if (k == "num_attention_heads") c.heads = num();
                else if (k == "num_key_value_heads") c.kv_heads = num();
                else if (k == "head_dim") c.head_dim = num();
                else if (k == "linear_num_key_heads") c.lin_k_heads = num();
                else if (k == "linear_num_value_heads") c.lin_v_heads = num();
                else if (k == "linear_key_head_dim") c.lin_k_dim = num();
                else if (k == "linear_value_head_dim") c.lin_v_dim = num();
                else if (k == "linear_conv_kernel_dim") c.conv_kernel = num();
                else if (k == "num_experts") c.experts = num();
                else if (k == "num_experts_per_tok") c.top_k = num();
                else if (k == "moe_intermediate_size") c.moe_inter = num();
                else if (k == "shared_expert_intermediate_size") c.shared_inter = num();
                else if (k == "hc_count") c.hc_count = num();
                else if (k == "hc_lowrank") c.hc_lowrank = num();
                else if (k == "vocab_size") c.vocab = num();
                else if (k == "indexer_n_heads") c.idx_heads = num();
                else if (k == "indexer_kv_heads") c.idx_kv_heads = num();
                else if (k == "indexer_head_dim") c.idx_dim = num();
                else if (k == "indexer_budget") c.idx_budget = num();
                else if (k == "indexer_compress_ratio") c.idx_ratio = num();
                else if (k == "ngram_size") c.ngram_size = num();
                else if (k == "heads_per_ngram") c.heads_per_ngram = num();
                else if (k == "ple_embed_dim") c.ple_embed_dim = num();
                else if (k == "ple_conv_kernel_size") c.ple_conv_kernel = num();
                else if (k == "eos_token_id") c.eos = num();
                else if (k == "rms_norm_eps") c.rms_eps = cur.parse_number();
                else if (k == "output_gate_type") c.output_gate_type = cur.parse_string();
                else if (k == "hidden_act") c.hidden_act = cur.parse_string();
                else if (k == "layer_types") {
                    cur.expect('[');
                    if (!cur.consume(']')) {
                        for (;;) {
                            c.layer_types.push_back(cur.parse_string());
                            if (cur.consume(']')) break;
                            cur.expect(',');
                        }
                    }
                } else if (k == "ple_layer_ids") {
                    cur.expect('[');
                    if (!cur.consume(']')) {
                        for (;;) {
                            c.ple_layer_ids.push_back(static_cast<int>(cur.parse_number()));
                            if (cur.consume(']')) break;
                            cur.expect(',');
                        }
                    }
                } else if (k == "rope_parameters") {
                    cur.expect('{');
                    for (;;) {
                        const auto rk = cur.parse_string();
                        cur.expect(':');
                        if (rk == "rope_theta") c.rope_theta = cur.parse_number();
                        else if (rk == "partial_rotary_factor") c.partial_rotary = cur.parse_number();
                        else if (rk == "rope_type") {
                            if (cur.parse_string() != "default") fail("unsupported rope_type");
                        } else cur.skip_value();
                        if (cur.consume('}')) break;
                        cur.expect(',');
                    }
                } else {
                    cur.skip_value();
                }
                if (cur.consume('}')) break;
                cur.expect(',');
            }
        } else {
            cur.skip_value();
        }
        if (cur.consume('}')) break;
        cur.expect(',');
    }
    if (model_type != "qwen4_exp" || !saw_text) fail("config.json is not a qwen4_exp checkpoint");
    // Shape constraints the device kernels are written for. A checkpoint that
    // violates one is rejected rather than run approximately.
    const auto need = [](bool condition, const char* what) {
        if (!condition) fail(std::string("unsupported Qwen4-Exp shape: ") + what);
    };
    need(c.layers > 0 && static_cast<int>(c.layer_types.size()) == c.layers, "layer_types");
    need(c.hidden % 32 == 0, "hidden_size % 32");
    need(c.head_dim == 256, "head_dim == 256");
    need(c.heads % c.kv_heads == 0, "GQA grouping");
    need(c.lin_k_dim == 128 && c.lin_v_dim == 128, "linear head dims == 128");
    need(c.lin_v_heads % c.lin_k_heads == 0, "linear value/key heads");
    need(c.conv_kernel == 4, "linear_conv_kernel_dim == 4");
    need(c.moe_inter % 32 == 0 && c.shared_inter % 32 == 0, "intermediate sizes % 32");
    need(c.experts <= 1024 && c.top_k <= 32, "router sizes");
    need(c.idx_kv_heads == 1 && c.idx_dim == 128 && c.idx_heads <= 4, "QSA indexer shape");
    need(c.idx_budget % c.idx_ratio == 0, "indexer budget");
    need(c.ngram_size == 3, "ngram_size == 3");
    need(c.ple_layer_ids.size() <= 1, "at most one PLE layer");
    need(c.hidden_act == "silu", "hidden_act silu");
    need(c.output_gate_type == "sigmoid" || c.output_gate_type == "silu", "output gate");
    need(static_cast<int>(c.head_dim * c.partial_rotary) <= c.idx_dim, "rotary dim");
    if (c.ple_embed_dim == 0) c.ple_embed_dim = c.hidden;
    for (const auto& t : c.layer_types)
        need(t == "linear_attention" || t == "full_attention", "layer type");
    return c;
}

// ---------------------------------------------------------- tensor index --
struct TensorRef {
    int shard{-1};
    std::uint64_t offset{};  // absolute file offset
    std::uint64_t bytes{};
    SafetensorsDtype dtype{SafetensorsDtype::Other};
    std::vector<std::uint64_t> shape;
};

struct ExpertSegment {
    int shard{-1};
    std::uint64_t begin{};     // 4 KiB aligned file offset
    std::uint64_t bytes{};     // 4 KiB multiple
    std::uint64_t ram_off{};   // offset in the RAM slot (4 KiB aligned)
    std::uint64_t vram_off{};  // offset in the VRAM slot (payloads 16 B aligned)
};

struct ExpertRecord {
    // The six large tensors (payload + CSF fixed stream per projection) are
    // contiguous per shard; a few experts straddle two shards.
    ExpertSegment seg[3];
    int nseg{};
    std::uint64_t dev_w[3]{};      // gate, up, down payload offsets in the VRAM slot
    std::uint64_t dev_fixed[3]{};  // CSF fixed streams in the VRAM slot
    std::uint64_t exc_index{};     // first u32 of gate exceptions in the pinned table
    std::uint32_t exc_count[3]{};
    float global[3]{};
    // raw tensor positions while indexing
    int t_shard[6]{-1, -1, -1, -1, -1, -1};
    std::uint64_t t_off[6]{};  // w gate, w up, w down, fx gate, fx up, fx down (absolute)
    std::uint64_t t_bytes[6]{};
    int exc_shard[3]{-1, -1, -1};
    int g_shard[3]{-1, -1, -1};
    std::uint64_t exc_abs[3]{};
    std::uint64_t g_abs[3]{};
    std::uint8_t seen{};
};

int proj_index(std::string_view p) {
    if (p == "gate_proj") return 0;
    if (p == "up_proj") return 1;
    if (p == "down_proj") return 2;
    return -1;
}

bool parse_uint(std::string_view s, int& out) {
    if (s.empty()) return false;
    int v = 0;
    for (char ch : s) {
        if (ch < '0' || ch > '9') return false;
        v = v * 10 + (ch - '0');
    }
    out = v;
    return true;
}

class ThreadPool {
public:
    explicit ThreadPool(unsigned n) {
        for (unsigned i = 0; i < n; ++i) workers_.emplace_back([this] { loop(); });
    }
    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& w : workers_) w.join();
    }
    // Runs fn(i) for i in [0, n) on the pool and the caller; returns when done.
    void parallel_for(std::size_t n, const std::function<void(std::size_t)>& fn) {
        if (n == 0) return;
        std::atomic<std::size_t> next{0};
        std::atomic<std::size_t> done{0};
        std::exception_ptr first_error;
        std::mutex error_mu;
        const auto body = [&]() {
            for (;;) {
                const auto i = next.fetch_add(1);
                if (i >= n) break;
                try {
                    fn(i);
                } catch (...) {
                    std::lock_guard<std::mutex> lock(error_mu);
                    if (!first_error) first_error = std::current_exception();
                }
                done.fetch_add(1);
            }
        };
        {
            std::lock_guard<std::mutex> lock(mu_);
            for (std::size_t w = 0; w < workers_.size(); ++w) tasks_.push_back(body);
        }
        cv_.notify_all();
        body();
        while (done.load() < n) std::this_thread::yield();
        // drain tasks that never ran (all work already claimed)
        std::unique_lock<std::mutex> lock(mu_);
        idle_cv_.wait(lock, [&] { return tasks_.empty() && running_ == 0; });
        lock.unlock();
        if (first_error) std::rethrow_exception(first_error);
    }

    // Fire-and-forget; the task must not throw.
    void submit(std::function<void()> task) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            tasks_.insert(tasks_.begin(), std::move(task));
        }
        cv_.notify_one();
    }

private:
    void loop() {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [&] { return stop_ || !tasks_.empty(); });
                if (stop_ && tasks_.empty()) return;
                task = std::move(tasks_.back());
                tasks_.pop_back();
                ++running_;
            }
            task();
            {
                std::lock_guard<std::mutex> lock(mu_);
                --running_;
            }
            idle_cv_.notify_all();
        }
    }
    std::vector<std::thread> workers_;
    std::vector<std::function<void()>> tasks_;
    std::mutex mu_;
    std::condition_variable cv_, idle_cv_;
    int running_{};
    bool stop_{};
};

// Fixed-capacity LRU over slot indices keyed by (layer*experts + expert).
class SlotLru {
public:
    void reset(std::size_t slots) {
        key_.assign(slots, -1);
        prev_.assign(slots, -1);
        next_.assign(slots, -1);
        pinned_.assign(slots, 0U);
        busy_.assign(slots, 0U);
        map_.clear();
        map_.reserve(slots * 2);
        head_ = tail_ = -1;
        for (std::size_t i = 0; i < slots; ++i) push_front(static_cast<int>(i));
    }
    [[nodiscard]] std::size_t capacity() const noexcept { return key_.size(); }
    int find(std::int64_t key) const {
        const auto it = map_.find(key);
        return it == map_.end() ? -1 : it->second;
    }
    void touch(int slot) { unlink(slot); push_front(slot); }
    // Evicts the least recently used unpinned slot and assigns it to key.
    int acquire(std::int64_t key) {
        int s = tail_;
        while (s >= 0 && (pinned_[static_cast<std::size_t>(s)] != 0U || busy_[static_cast<std::size_t>(s)] != 0U))
            s = prev_[static_cast<std::size_t>(s)];
        if (s < 0) return -1;
        auto& old = key_[static_cast<std::size_t>(s)];
        if (old >= 0) map_.erase(old);
        old = key;
        map_[key] = s;
        touch(s);
        return s;
    }
    void invalidate(int slot) {
        auto& k = key_[static_cast<std::size_t>(slot)];
        if (k >= 0) map_.erase(k);
        k = -1;
        unlink(slot);
        push_back(slot);
    }
    void pin(int slot) { pinned_[static_cast<std::size_t>(slot)] = 1U; }
    void unpin_all() { std::fill(pinned_.begin(), pinned_.end(), 0U); }
    // Busy slots (asynchronous read in flight) survive unpin_all.
    void set_busy(int slot, bool busy) { busy_[static_cast<std::size_t>(slot)] = busy ? 1U : 0U; }
    [[nodiscard]] std::int64_t key_of(int slot) const { return key_[static_cast<std::size_t>(slot)]; }
    // Moves a slot to the eviction end without dropping its contents.
    void demote(int slot) { unlink(slot); push_back(slot); }

private:
    void unlink(int s) {
        const auto u = static_cast<std::size_t>(s);
        if (prev_[u] >= 0) next_[static_cast<std::size_t>(prev_[u])] = next_[u]; else head_ = next_[u];
        if (next_[u] >= 0) prev_[static_cast<std::size_t>(next_[u])] = prev_[u]; else tail_ = prev_[u];
        prev_[u] = next_[u] = -1;
    }
    void push_front(int s) {
        const auto u = static_cast<std::size_t>(s);
        prev_[u] = -1;
        next_[u] = head_;
        if (head_ >= 0) prev_[static_cast<std::size_t>(head_)] = s;
        head_ = s;
        if (tail_ < 0) tail_ = s;
    }
    void push_back(int s) {
        const auto u = static_cast<std::size_t>(s);
        next_[u] = -1;
        prev_[u] = tail_;
        if (tail_ >= 0) next_[static_cast<std::size_t>(tail_)] = s;
        tail_ = s;
        if (head_ < 0) head_ = s;
    }
    std::vector<std::int64_t> key_;
    std::vector<int> prev_, next_;
    std::vector<std::uint8_t> pinned_, busy_;
    std::unordered_map<std::int64_t, int> map_;
    int head_{-1}, tail_{-1};
};

}  // namespace

struct Qwen4ExpRuntime::Impl {
    // ---------------------------------------------------------------- setup
    TextConfig c;
    Qwen4ExpRuntimeConfig cfg;
    std::string dir;
    ModelTokenizer tokenizer;
    std::vector<std::string> shard_paths;
    std::vector<int> fds, dfds;
    std::unordered_map<std::string, TensorRef> tensors;  // non-expert tensors
    std::vector<ExpertRecord> experts;                   // [layer * E + e]
    std::unique_ptr<ThreadPool> pool;

    // derived sizes
    int D{}, HC{}, HCD{}, R{}, E{}, K{}, I{}, SI{}, V{};
    int Hq{}, Hkv{}, hd{}, rot{};
    int lk{}, lv{}, ldk{}, ldv{}, conv_dim{}, key_dim{}, value_dim{};
    int idx_n{}, idx_d{}, idx_ratio{}, idx_topk{}, sel_stride{};
    int ple_layer{-1};
    float eps{};
    std::uint32_t max_ctx{};
    int P{}, S{};  // pass tokens, chunk tokens

    // ---------------------------------------------------------- device state
    struct Hc { const float* norm{}; dev::Linear down, up, inject; };
    struct Layer {
        bool linear{};
        Hc attn_hc, mlp_hc;
        dev::Linear qkv, z, a, b, out;                // GDN
        const std::uint16_t *conv{}, *a_log{}, *dt_bias{}, *gnorm{};
        dev::Linear q, k, v, o, idx;                  // attention
        const std::uint16_t *q_norm{}, *k_norm{}, *idx_qn{}, *idx_kn{};
        dev::Linear router, sh_gate, sh_up, sh_down, sh_gate_proj;
        int linear_index{-1}, attn_index{-1};
    };
    std::vector<Layer> layers;
    Hc final_hc;
    dev::Linear lm_head;
    struct Ple {
        dev::Linear key, value;
        const float *norm_key{}, *norm_query{}, *norm_conv{};
        const std::uint16_t* conv{};
        std::uint64_t mult[3]{};
        std::vector<std::uint64_t> offsets, vocab_sizes;
        float global{};
        std::uint64_t rows_per_shard{};
        int row_bytes{}, scale_bytes{};
        std::vector<TensorRef> w_shards, s_shards;
        // Packed copy (row = payload then scales, 90 bytes): one read per row.
        int packed_fd{-1};
        bool packed_direct{};
        std::size_t packed_align{512};
        std::uint8_t* packed_buf{};
        std::size_t packed_buf_rows{};
    } ple;
    void open_packed_engrams(std::uint64_t total_rows);
    void ple_fetch_packed(const std::uint64_t* rows, std::size_t n, std::uint8_t* rows_out, std::uint8_t* scales_out,
                          std::size_t rows_stride, std::size_t scales_stride, std::size_t scales_at);
    TensorRef embed;

    std::vector<void*> device_allocations;
    void* dalloc(std::size_t bytes, const char* what) {
        void* p = dev::device_alloc(bytes);
        if (p == nullptr) fail(std::string("VRAM allocation failed for ") + what + " (" +
                               std::to_string(bytes >> 20U) + " MiB): " + dev::last_error());
        device_allocations.push_back(p);
        return p;
    }
    template <class T> T* dalloc_t(std::size_t count, const char* what) {
        return static_cast<T*>(dalloc(count * sizeof(T), what));
    }
    std::vector<void*> pinned_allocations;
    void* palloc(std::size_t bytes, const char* what) {
        void* p = dev::host_alloc_pinned(bytes);
        if (p == nullptr) fail(std::string("pinned host allocation failed for ") + what + " (" +
                               std::to_string(bytes >> 20U) + " MiB): " + dev::last_error());
        pinned_allocations.push_back(p);
        return p;
    }

    dev::Stream stream{};
    // Optional per-category device timing (STRATA_QWEN4EXP_PROFILE=1).
    bool profile{};
    // Timeline dump (STRATA_QWEN4EXP_TIMELINE=1): host + device marks of one step.
    bool timeline{};
    struct Mark { std::string what; int layer; double host_ms; dev::Event ev; dev::Stream st; };
    std::vector<Mark> marks;
    std::vector<dev::Event> mark_pool;
    std::size_t mark_used{};
    Clock::time_point tl_base;
    dev::Event tl_base_ev{};
    void tmark(std::string what, int layer, dev::Stream st) {
        if (!timeline) return;
        Mark mk{std::move(what), layer, std::chrono::duration<double, std::milli>(Clock::now() - tl_base).count(), nullptr, st};
        if (st != nullptr) {
            if (mark_used == mark_pool.size()) mark_pool.push_back(dev::event_create());
            mk.ev = mark_pool[mark_used++];
            dev::event_record(mk.ev, st);
        }
        marks.push_back(mk);
    }
    std::vector<dev::Event> prof_events;
    std::vector<int> prof_kinds;  // category of the interval ending at event i
    std::size_t prof_used{};
    void prof_mark(int kind) {
        if (!profile) return;
        if (prof_used == prof_events.size()) { prof_events.push_back(dev::event_create()); prof_kinds.push_back(0); }
        dev::event_record(prof_events[prof_used], stream);
        prof_kinds[prof_used] = kind;
        ++prof_used;
    }
    void prof_collect() {
        if (!profile || prof_used < 2) { prof_used = 0; return; }
        dev::event_synchronize(prof_events[prof_used - 1]);
        for (std::size_t i = 1; i < prof_used; ++i) {
            const double ms = dev::event_elapsed_ms(prof_events[i - 1], prof_events[i]);
            active_metrics->gpu_ms[prof_kinds[i]] += ms;
        }
        prof_used = 0;
    }
    std::uint64_t spine_bytes{};

    // states
    std::vector<float*> conv_state, rec_state;          // per linear layer
    std::vector<std::uint16_t*> k_cache, v_cache;        // per attention layer
    std::vector<float*> idx_raw, idx_blocks;             // per attention layer
    float* ple_conv_state{};

    // pass / chunk buffers
    float *hidden{}, *moe_x{}, *moe_out{}, *mlp_inj{};
    int* route_ids_d{};
    float* route_w_d{};
    // Expert substitution (opt-in, approximate; decode only): the router's
    // top `sub_cand` are fetched and a non-resident pick at rank >= sub_protect
    // is replaced by the best-ranked resident expert outside the top K.
    int substitute{};  // 0 off, 1 avoid VRAM misses, 2 avoid only NVMe reads
    int sub_protect{4};
    int sub_cand{20};
    int* sub_ids_d{};
    float* sub_w_d{};
    int* sub_ids_h{};
    float* sub_w_h{};
    void substitute_routes(int li);
    float *normed{}, *hdown{}, *hup{}, *mixed{}, *inj{}, *block{};
    float *qkv{}, *zbuf{}, *abuf{}, *bbuf{}, *gbuf{}, *betabuf{}, *core{};
    float *qg{}, *kbuf{}, *vbuf{}, *qbuf{}, *att{}, *idxqk{}, *scores{};
    int* sel{};
    float *rlogits{}, *sh_gu{}, *sh_h{}, *sh_g{};
    int* pred_ids_d{};
    int* pred2_ids_d{};
    int* pred2_ids_h{};
    int prefetch_depth2_ranks{4};
    float* pred_w_d{};
    int* pred_ids_h{};
    std::vector<std::vector<int>> pred_by_layer;
    float *p_emb{}, *p_key{}, *p_keyn{}, *p_val{}, *p_qn{}, *p_gated{}, *p_convn{};
    std::uint8_t *p_rows_d{}, *p_scales_d{};
    float* logits{};
    std::uint16_t* emb_rows_d{};
    // moe batch
    int moe_cap{};  // entries per batch
    int max_groups{};
    float *h_scratch{}, *partial{};
    // pinned staging
    std::uint16_t* emb_rows_h{};
    std::uint8_t *p_rows_h{}, *p_scales_h{};
    int* route_ids_h{};
    float* route_w_h{};
    dev::ExpertSlot* slots_h{};
    int *gbeg_h{}, *tok_h{}, *entry_of_h{};
    float* rw_h{};
    float* logits_h{};
    std::uint8_t* table_h{};
    std::uint8_t* table_d{};
    std::uint8_t* staging{};
    std::size_t staging_bytes{};

    // expert tiers
    std::uint32_t* exc_table{};  // pinned
    std::uint64_t exc_total{};
    std::uint64_t ram_slot_bytes{}, vram_slot_bytes{}, exc_slot_bytes{};
    std::uint64_t scale_bytes[3]{};
    int rows_[3]{}, cols_[3]{};  // per proj: rows, scale columns
    std::vector<std::uint8_t*> ram_slots;
    SlotLru ram_lru;
    std::uint8_t* vram_arena{};
    std::size_t vram_slots{};
    SlotLru vram_lru;
    // Pipelining: uploads run on their own stream. A VRAM slot is written only
    // after the last kernel that read it (used event) and read only after its
    // upload finished (ready event). A RAM slot is overwritten only after the
    // upload that read it completed, and never while an asynchronous read
    // into it is in flight.
    dev::Stream xstream{};  // speculative uploads
    dev::Stream dstream{};  // demand uploads (urgent)
    // CSF expansion kernels run on their own streams so copies stay back to
    // back on the copy streams (a kernel between two copies leaves the link idle).
    dev::Stream dkstream{}, xkstream{};
    std::vector<dev::Event> vram_copied;
    std::vector<std::uint8_t> vram_ready_valid;
    std::vector<dev::Event> vram_ready, vram_used;
    std::vector<std::uint8_t> vram_used_valid;
    std::vector<dev::Event> ram_uploaded;
    std::vector<std::uint8_t> ram_upload_pending;
    std::unique_ptr<std::atomic<int>[]> ram_reading;  // 1 while an async read is in flight
    std::unique_ptr<ThreadPool> prefetch_pool;
    std::vector<int> inflight;  // RAM slots with an asynchronous read submitted
    std::vector<std::uint8_t> vram_prefetched;  // uploaded speculatively, not yet used
    // Frequency-protected residency: `resident` slots are excluded from LRU
    // eviction and hold the experts with the highest decayed use counts; the
    // remaining slots stream (current layer, prefetches).
    std::vector<std::uint8_t> vram_resident;
    std::vector<int> resident_slots;
    std::size_t resident_capacity{};
    std::vector<float> expert_score;  // [layer * E + e], decayed per forward pass
    void note_use(int slot, std::int64_t key);
    std::atomic<int> prefetch_errors{0};
    dev::Event batch_ready{};
    dev::Event demand_done{};  // last demand upload of the current layer
    bool prefetch_enabled{true};
    int prefetch_vram_ranks{3};
    int prefetch_ram_ranks{10};
    std::FILE* trace{};
    static constexpr int kPrefetchMaxTokens = 4;
    static constexpr int kPredictMaxTokens = 96;  // below this, prefill read-ahead follows predictions
    int pass_tokens{};  // tokens in the current pass (set by forward_pass)

    // sequence
    std::vector<std::uint32_t> seq;  // tokens fed so far
    std::mt19937_64 sampler;
    Qwen4ExpRunMetrics* active_metrics{};
    Qwen4ExpRunMetrics scratch_metrics;

    ~Impl() {
        if (trace != nullptr) std::fclose(trace);
        if (ple.packed_fd >= 0) ::close(ple.packed_fd);
        std::free(ple.packed_buf);
        prefetch_pool.reset();
        for (auto* s : {&xstream, &dstream, &dkstream, &xkstream}) {
            if (*s != nullptr) {
                dev::stream_synchronize(*s);
                dev::stream_destroy(*s);
            }
        }
        for (auto e : vram_ready) dev::event_destroy(e);
        for (auto e : vram_used) dev::event_destroy(e);
        for (auto e : vram_copied) dev::event_destroy(e);
        for (auto e : ram_uploaded) dev::event_destroy(e);
        if (batch_ready != nullptr) dev::event_destroy(batch_ready);
        if (demand_done != nullptr) dev::event_destroy(demand_done);
        if (stream != nullptr) {
            dev::stream_synchronize(stream);
            dev::stream_destroy(stream);
        }
        for (void* p : device_allocations) dev::device_free(p);
        for (void* p : pinned_allocations) dev::host_free_pinned(p);
        for (int fd : fds) if (fd >= 0) ::close(fd);
        for (int fd : dfds) if (fd >= 0) ::close(fd);
    }

    void log(const std::string& message) const {
        if (cfg.verbose || cfg.load_progress) std::fprintf(stderr, "[qwen4exp] %s\n", message.c_str());
    }

    // ---------------------------------------------------------------- io
    void pread_all(int fd, void* dst, std::uint64_t bytes, std::uint64_t offset) const {
        auto* out = static_cast<std::uint8_t*>(dst);
        std::uint64_t done = 0;
        while (done < bytes) {
            const auto n = ::pread(fd, out + done, static_cast<std::size_t>(bytes - done),
                                   static_cast<off_t>(offset + done));
            if (n < 0) {
                if (errno == EINTR) continue;
                fail(std::string("pread failed: ") + std::strerror(errno));
            }
            if (n == 0) fail("pread hit end of file");
            done += static_cast<std::uint64_t>(n);
        }
    }

    const TensorRef& tensor(const std::string& name) const {
        const auto it = tensors.find(name);
        if (it == tensors.end()) fail("missing tensor " + name);
        return it->second;
    }
    void expect_shape(const TensorRef& t, std::initializer_list<std::uint64_t> shape,
                      SafetensorsDtype dtype, const std::string& name) const {
        if (t.dtype != dtype || t.shape != std::vector<std::uint64_t>(shape))
            fail("tensor " + name + " has unexpected dtype/shape");
    }

    // Uploads a tensor's bytes to a fresh device allocation.
    void* upload(const TensorRef& t, const char* what) {
        void* d = dalloc(t.bytes, what);
        std::uint64_t done = 0;
        while (done < t.bytes) {
            const auto n = std::min<std::uint64_t>(staging_bytes, t.bytes - done);
            pread_all(fds[static_cast<std::size_t>(t.shard)], staging, n, t.offset + done);
            if (!dev::copy_h2d(static_cast<std::uint8_t*>(d) + done, staging, n, stream) ||
                !dev::stream_synchronize(stream))
                fail("upload failed: " + dev::last_error());
            done += n;
        }
        spine_bytes += t.bytes;
        return d;
    }
    dev::Linear linear_mxfp8(const std::string& base, int rows, int cols) {
        const auto& w = tensor(base + ".weight");
        const auto& s = tensor(base + ".weight_scale");
        expect_shape(w, {static_cast<std::uint64_t>(rows), static_cast<std::uint64_t>(cols)},
                     SafetensorsDtype::F8E4M3, base);
        expect_shape(s, {static_cast<std::uint64_t>(rows), static_cast<std::uint64_t>(cols / 32)},
                     SafetensorsDtype::U8, base + ".weight_scale");
        dev::Linear l;
        l.kind = dev::WeightKind::Mxfp8;
        l.rows = rows;
        l.columns = cols;
        l.weight = static_cast<const std::uint8_t*>(upload(w, base.c_str()));
        l.scale = static_cast<const std::uint8_t*>(upload(s, base.c_str()));
        return l;
    }
    dev::Linear linear_bf16(const std::string& name, int rows, int cols) {
        const auto& w = tensor(name);
        expect_shape(w, {static_cast<std::uint64_t>(rows), static_cast<std::uint64_t>(cols)},
                     SafetensorsDtype::Bf16, name);
        dev::Linear l;
        l.kind = dev::WeightKind::Bf16;
        l.rows = rows;
        l.columns = cols;
        l.weight = static_cast<const std::uint8_t*>(upload(w, name.c_str()));
        return l;
    }
    const std::uint16_t* vec_bf16(const std::string& name, std::uint64_t n) {
        const auto& t = tensor(name);
        if (t.dtype != SafetensorsDtype::Bf16 || t.bytes != n * 2) fail("tensor " + name + " unexpected");
        return static_cast<const std::uint16_t*>(upload(t, name.c_str()));
    }
    const float* vec_f32(const std::string& name, std::uint64_t n) {
        const auto& t = tensor(name);
        if (t.dtype != SafetensorsDtype::F32 || t.bytes != n * 4) fail("tensor " + name + " unexpected");
        return static_cast<const float*>(upload(t, name.c_str()));
    }
    Hc load_hc(const std::string& base, bool inject) {
        Hc h;
        h.norm = vec_f32(base + ".hc_norm.weight", static_cast<std::uint64_t>(HCD));
        h.down = linear_bf16(base + ".input_mix_weight_down.weight", R, HCD);
        h.up = linear_bf16(base + ".input_mix_weight_up.weight", HCD, R);
        if (inject) h.inject = linear_bf16(base + ".block_inject_weight.weight", HC, HCD);
        return h;
    }

    void index_checkpoint();
    void load_weights();
    void allocate_state_and_buffers();
    void setup_expert_tiers();
    void reset();

    // forward
    void hc_read(const Hc& h, const float* x, int M, float* mixed_out, float* inj_out);
    void forward_pass(std::span<const std::uint32_t> tokens, bool want_logits);
    void run_layer_chunk(int li, int c0, int M, int pos0, std::span<const std::uint32_t> tokens);
    void run_moe(int li, int T);
    void ple_prepare_rows(std::span<const std::uint32_t> tokens, std::size_t first_index);
    // Makes the experts resident; `uploaded` lists (in upload order) the
    // indices that needed a demand upload. Callers order compute-stream waits.
    void ensure_experts_resident(int li, const std::vector<int>& expert_ids,
                                 std::vector<int>& vram_slot_of, std::vector<int>& uploaded);
    void prefetch_experts(int li, const int* ids, int count, int ram_ranks, int vram_ranks, int rank_stride = 0);
    void read_expert_into(int li, int expert, int ram_slot);
    int acquire_ram_slot(std::int64_t key);
    int upload_to_vram(int li, int expert, int ram_slot, dev::Stream on);
};

void Qwen4ExpRuntime::Impl::index_checkpoint() {
    const auto index = load_safetensors_index(dir);
    if (!index.ok()) fail("cannot read the safetensors index: " + index.errors.front());
    for (const auto& shard : index.value.shards) {
        const auto path = dir + "/" + shard;
        shard_paths.push_back(path);
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) fail("cannot open " + path + ": " + std::strerror(errno));
        fds.push_back(fd);
        // O_DIRECT keeps streamed experts out of the page cache, so the
        // pinned RAM tier is the only host copy. Fall back to buffered reads
        // where the filesystem refuses it.
        int dfd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        dfds.push_back(dfd);
    }
    experts.assign(static_cast<std::size_t>(c.layers) * static_cast<std::size_t>(E), ExpertRecord{});
    const std::string_view expert_prefix = "model.language_model.layers.";
    for (std::size_t s = 0; s < shard_paths.size(); ++s) {
        auto shard = load_safetensors_shard(shard_paths[s], 256ULL << 20U);
        if (!shard.ok()) fail("cannot parse " + shard_paths[s] + ": " + shard.errors.front());
        for (auto& t : shard.value.tensors) {
            const std::string_view name = t.name;
            if (name.starts_with("model.visual.") || name.starts_with("mtp.")) continue;
            const auto ex = name.find(".mlp.experts.");
            if (name.starts_with(expert_prefix) && ex != std::string_view::npos) {
                int layer = 0, expert = 0;
                const auto layer_text = name.substr(expert_prefix.size(), ex - expert_prefix.size());
                auto rest = name.substr(ex + std::string_view(".mlp.experts.").size());
                const auto dot = rest.find('.');
                if (!parse_uint(layer_text, layer) || dot == std::string_view::npos ||
                    !parse_uint(rest.substr(0, dot), expert) || layer >= c.layers || expert >= E)
                    fail("unexpected expert tensor " + t.name);
                rest = rest.substr(dot + 1);
                const auto dot2 = rest.find('.');
                const int pi = proj_index(rest.substr(0, dot2));
                if (pi < 0 || dot2 == std::string_view::npos) fail("unexpected expert tensor " + t.name);
                const auto suffix = rest.substr(dot2 + 1);
                auto& rec = experts[static_cast<std::size_t>(layer) * static_cast<std::size_t>(E) +
                                    static_cast<std::size_t>(expert)];
                const int si = static_cast<int>(s);
                const std::uint64_t abs = t.absolute_begin;
                const auto u = static_cast<std::size_t>(pi);
                if (suffix == "weight") {
                    if (t.dtype != SafetensorsDtype::U8) fail("expert payload dtype " + t.name);
                    rec.t_off[u] = abs; rec.t_bytes[u] = t.bytes(); rec.t_shard[u] = si;
                    rec.seen |= static_cast<std::uint8_t>(1U << u);
                } else if (suffix == "weight_scale.nvfp4_csf_fixed") {
                    if (t.dtype != SafetensorsDtype::U8) fail("CSF fixed dtype " + t.name);
                    rec.t_off[3 + u] = abs; rec.t_bytes[3 + u] = t.bytes(); rec.t_shard[3 + u] = si;
                    rec.seen |= static_cast<std::uint8_t>(1U << (3 + u));
                } else if (suffix == "weight_scale.nvfp4_csf_exceptions") {
                    if (t.dtype != SafetensorsDtype::U32 || t.shape.size() != 1) fail("CSF exceptions " + t.name);
                    rec.exc_abs[u] = abs;
                    rec.exc_shard[u] = si;
                    rec.exc_count[u] = static_cast<std::uint32_t>(t.shape[0]);
                } else if (suffix == "weight_scale_2") {
                    if (t.dtype != SafetensorsDtype::F32 || t.bytes() != 4) fail("global scale " + t.name);
                    rec.g_abs[u] = abs;
                    rec.g_shard[u] = si;
                    rec.seen |= 0x40U;
                } else if (suffix == "input_scale") {
                    // Activation scale for a W4A4 path. This runtime is W4A16
                    // (activations stay FP32), so it is intentionally unused.
                } else {
                    fail("unexpected expert tensor " + t.name);
                }
                continue;
            }
            TensorRef r;
            r.shard = static_cast<int>(s);
            r.offset = t.absolute_begin;
            r.bytes = t.bytes();
            r.dtype = t.dtype;
            r.shape = t.shape;
            tensors.emplace(t.name, std::move(r));
        }
    }
    // Shapes and contiguous spans.
    const std::uint64_t w_bytes[3] = {static_cast<std::uint64_t>(I) * D / 2, static_cast<std::uint64_t>(I) * D / 2,
                                      static_cast<std::uint64_t>(D) * I / 2};
    rows_[0] = rows_[1] = I; cols_[0] = cols_[1] = D / 16;
    rows_[2] = D; cols_[2] = I / 16;
    for (int p = 0; p < 3; ++p) scale_bytes[p] = static_cast<std::uint64_t>(rows_[p]) * cols_[p];
    std::uint64_t max_span = 0, total_exc = 0, max_exc = 0;
    for (auto& rec : experts) {
        if ((rec.seen & 0x7fU) != 0x7fU) fail("checkpoint is missing routed expert tensors");
        for (int p = 0; p < 3; ++p) {
            if (rec.t_bytes[p] != w_bytes[p]) fail("routed expert payload has unexpected size");
            const std::uint64_t fixed = static_cast<std::uint64_t>(rows_[p] / 16) * 16U *
                                        (1U + static_cast<std::uint64_t>(cols_[p]) / 2U);
            if (rec.t_bytes[3 + p] != fixed) fail("CSF fixed stream has unexpected size");
            if (rec.exc_shard[p] < 0 || rec.g_shard[p] < 0) fail("routed expert metadata is missing");
        }
        rec.nseg = 0;
        std::uint64_t ram_at = 0;
        bool used[6] = {};
        for (int first = 0; first < 6; ++first) {
            if (used[first]) continue;
            const int shard = rec.t_shard[first];
            std::uint64_t lo = ~0ULL, hi = 0, sum = 0;
            std::uint64_t misalign = rec.t_off[first] & 15U;
            for (int i = 0; i < 6; ++i) {
                if (rec.t_shard[i] != shard) continue;
                used[i] = true;
                lo = std::min(lo, rec.t_off[i]);
                hi = std::max(hi, rec.t_off[i] + rec.t_bytes[i]);
                sum += rec.t_bytes[i];
                if ((rec.t_off[i] & 15U) != misalign) fail("expert tensors are not co-aligned within a shard");
            }
            if (hi - lo > sum + (64U << 10U)) fail("routed expert tensors are not contiguous in their shard");
            if (rec.nseg >= 3) fail("routed expert spans too many shards");
            auto& sg = rec.seg[rec.nseg];
            sg.shard = shard;
            sg.begin = lo & ~4095ULL;
            sg.bytes = ((hi + 4095ULL) & ~4095ULL) - sg.begin;
            sg.ram_off = ram_at;
            const std::uint64_t shift = (16U - ((lo - sg.begin) & 15U)) & 15U;
            sg.vram_off = ram_at + 16U * static_cast<std::uint64_t>(rec.nseg) + shift;
            for (int i = 0; i < 6; ++i) {
                if (rec.t_shard[i] != shard) continue;
                const std::uint64_t dev_off = sg.vram_off + (rec.t_off[i] - sg.begin);
                if (i < 3) rec.dev_w[i] = dev_off; else rec.dev_fixed[i - 3] = dev_off;
            }
            ram_at += sg.bytes;
            ++rec.nseg;
        }
        max_span = std::max(max_span, ram_at);
        rec.exc_index = total_exc;
        const std::uint64_t n = rec.exc_count[0] + rec.exc_count[1] + rec.exc_count[2];
        total_exc += n;
        max_exc = std::max(max_exc, n);
    }
    ram_slot_bytes = max_span;
    exc_total = total_exc;
    exc_slot_bytes = ((max_exc * 4U) + 255U) & ~255ULL;
    vram_slot_bytes = ((ram_slot_bytes + 48U + exc_slot_bytes + scale_bytes[0] + scale_bytes[1] + scale_bytes[2]) +
                       4095U) & ~4095ULL;

    // Exceptions and global scales: one read of each shard's small-tensor region.
    exc_table = static_cast<std::uint32_t*>(palloc(std::max<std::uint64_t>(total_exc, 1) * 4U, "CSF exceptions"));
    for (std::size_t s = 0; s < shard_paths.size(); ++s) {
        const int si = static_cast<int>(s);
        std::uint64_t lo = ~0ULL, hi = 0;
        for (const auto& rec : experts) {
            for (int p = 0; p < 3; ++p) {
                if (rec.exc_shard[p] == si) {
                    lo = std::min(lo, rec.exc_abs[p]);
                    hi = std::max(hi, rec.exc_abs[p] + std::uint64_t{4} * rec.exc_count[p]);
                }
                if (rec.g_shard[p] == si) {
                    lo = std::min(lo, rec.g_abs[p]);
                    hi = std::max(hi, rec.g_abs[p] + std::uint64_t{4});
                }
            }
        }
        if (lo == ~0ULL) continue;
        if (hi - lo > (512ULL << 20U)) fail("expert metadata region is unexpectedly large");
        std::vector<std::uint8_t> region(static_cast<std::size_t>(hi - lo));
        pread_all(fds[s], region.data(), hi - lo, lo);
        for (auto& rec : experts) {
            std::uint64_t at = rec.exc_index;
            for (int p = 0; p < 3; ++p) {
                if (rec.exc_shard[p] == si)
                    std::memcpy(exc_table + at, region.data() + (rec.exc_abs[p] - lo), 4ULL * rec.exc_count[p]);
                at += rec.exc_count[p];
                if (rec.g_shard[p] == si) {
                    std::memcpy(&rec.global[p], region.data() + (rec.g_abs[p] - lo), 4);
                    if (!(rec.global[p] > 0.0F) || !std::isfinite(rec.global[p])) fail("invalid expert global scale");
                }
            }
        }
    }
    // Validate exception positions once, so a malformed table fails at load
    // rather than corrupting device memory later.
    for (const auto& rec : experts) {
        std::uint64_t at = rec.exc_index;
        for (int p = 0; p < 3; ++p) {
            const std::uint32_t limit = static_cast<std::uint32_t>(scale_bytes[p]);
            for (std::uint32_t i = 0; i < rec.exc_count[p]; ++i) {
                if ((exc_table[at + i] & 0xffffffU) >= limit) fail("CSF exception outside its scale tensor");
                // The fused decoder binary-searches each block's rows.
                if (i > 0 && (exc_table[at + i] & 0xffffffU) <= (exc_table[at + i - 1] & 0xffffffU))
                    fail("CSF exceptions are not strictly increasing in position");
            }
            at += rec.exc_count[p];
        }
    }
    log("indexed " + std::to_string(tensors.size()) + " dense tensors, " + std::to_string(experts.size()) +
        " routed experts (" + std::to_string(ram_slot_bytes >> 10U) + " KiB span, " +
        std::to_string(total_exc) + " CSF exceptions)");
}

void Qwen4ExpRuntime::Impl::load_weights() {
    const auto t0 = Clock::now();
    const std::string lm = "model.language_model.";
    layers.resize(static_cast<std::size_t>(c.layers));
    int lin = 0, attn_count = 0;
    for (int li = 0; li < c.layers; ++li) {
        auto& L = layers[static_cast<std::size_t>(li)];
        const std::string b = lm + "layers." + std::to_string(li) + ".";
        L.linear = c.layer_types[static_cast<std::size_t>(li)] == "linear_attention";
        L.attn_hc = load_hc(b + "attn_hyper_connection", true);
        L.mlp_hc = load_hc(b + "mlp_hyper_connection", true);
        if (L.linear) {
            L.linear_index = lin++;
            L.qkv = linear_mxfp8(b + "linear_attn.in_proj_qkv", conv_dim, D);
            L.z = linear_mxfp8(b + "linear_attn.in_proj_z", value_dim, D);
            L.a = linear_mxfp8(b + "linear_attn.in_proj_a", lv, D);
            L.b = linear_mxfp8(b + "linear_attn.in_proj_b", lv, D);
            L.out = linear_mxfp8(b + "linear_attn.out_proj", D, value_dim);
            const auto& cw = tensor(b + "linear_attn.conv1d.weight");
            expect_shape(cw, {static_cast<std::uint64_t>(conv_dim), 1, 4}, SafetensorsDtype::Bf16, "conv1d");
            L.conv = static_cast<const std::uint16_t*>(upload(cw, "conv1d"));
            L.a_log = vec_bf16(b + "linear_attn.A_log", static_cast<std::uint64_t>(lv));
            L.dt_bias = vec_bf16(b + "linear_attn.dt_bias", static_cast<std::uint64_t>(lv));
            L.gnorm = vec_bf16(b + "linear_attn.norm.weight", static_cast<std::uint64_t>(ldv));
        } else {
            L.attn_index = attn_count++;
            L.q = linear_mxfp8(b + "self_attn.q_proj", Hq * hd * 2, D);
            L.k = linear_mxfp8(b + "self_attn.k_proj", Hkv * hd, D);
            L.v = linear_mxfp8(b + "self_attn.v_proj", Hkv * hd, D);
            L.o = linear_mxfp8(b + "self_attn.o_proj", D, Hq * hd);
            L.q_norm = vec_bf16(b + "self_attn.q_norm.weight", static_cast<std::uint64_t>(hd));
            L.k_norm = vec_bf16(b + "self_attn.k_norm.weight", static_cast<std::uint64_t>(hd));
            L.idx = linear_mxfp8(b + "self_attn.indexer.index_qk_proj", (idx_n + 1) * idx_d, D);
            L.idx_qn = vec_bf16(b + "self_attn.indexer.q_layernorm.weight", static_cast<std::uint64_t>(idx_d));
            L.idx_kn = vec_bf16(b + "self_attn.indexer.k_layernorm.weight", static_cast<std::uint64_t>(idx_d));
        }
        L.router = linear_bf16(b + "mlp.gate.weight", E, D);
        L.sh_gate = linear_mxfp8(b + "mlp.shared_expert.gate_proj", SI, D);
        L.sh_up = linear_mxfp8(b + "mlp.shared_expert.up_proj", SI, D);
        L.sh_down = linear_mxfp8(b + "mlp.shared_expert.down_proj", D, SI);
        L.sh_gate_proj = linear_bf16(b + "mlp.shared_expert_gate.weight", 1, D);
        if (cfg.load_progress && (::isatty(2) != 0 || (li + 1) % 12 == 0))
            std::fprintf(stderr, "%s[qwen4exp] spine layer %d/%d  %.2f GiB%s", ::isatty(2) != 0 ? "\r" : "", li + 1,
                         c.layers, static_cast<double>(spine_bytes) / static_cast<double>(1ULL << 30U),
                         ::isatty(2) != 0 ? "" : "\n");
    }
    if (cfg.load_progress && ::isatty(2) != 0) std::fprintf(stderr, "\n");
    final_hc = load_hc(lm + "hyper_connection_mixer", false);
    lm_head = linear_bf16("lm_head.weight", V, D);
    embed = tensor(lm + "embed_tokens.weight");
    expect_shape(embed, {static_cast<std::uint64_t>(V), static_cast<std::uint64_t>(D)}, SafetensorsDtype::Bf16,
                 "embed_tokens");

    if (ple_layer >= 0) {
        const std::string b = lm + "layers." + std::to_string(ple_layer) + ".ple.";
        const int ple_dim = c.ple_embed_dim;
        ple.key = linear_bf16(b + "key_proj.weight", HCD, ple_dim);
        ple.value = linear_bf16(b + "value_proj.weight", D, ple_dim);
        ple.norm_key = vec_f32(b + "norm_key.weight", static_cast<std::uint64_t>(HCD));
        ple.norm_query = vec_f32(b + "norm_query.weight", static_cast<std::uint64_t>(HCD));
        ple.norm_conv = vec_f32(b + "norm_conv.weight", static_cast<std::uint64_t>(HCD));
        const auto& cw = tensor(b + "conv1d.weight");
        expect_shape(cw, {static_cast<std::uint64_t>(HCD), 1, static_cast<std::uint64_t>(c.ple_conv_kernel)},
                     SafetensorsDtype::Bf16, "ple conv1d");
        ple.conv = static_cast<const std::uint16_t*>(upload(cw, "ple conv1d"));
        const auto read_i64 = [&](const std::string& name, std::size_t n) {
            const auto& t = tensor(name);
            if (t.dtype != SafetensorsDtype::I64 || t.bytes != n * 8) fail("tensor " + name + " unexpected");
            std::vector<std::uint64_t> v(n);
            pread_all(fds[static_cast<std::size_t>(t.shard)], v.data(), t.bytes, t.offset);
            return v;
        };
        const auto heads = static_cast<std::size_t>((c.ngram_size - 1) * c.heads_per_ngram);
        const auto mult = read_i64(b + "ple_embedding.layer_multipliers", static_cast<std::size_t>(c.ngram_size));
        for (int i = 0; i < 3; ++i) ple.mult[i] = mult[static_cast<std::size_t>(i)];
        ple.offsets = read_i64(b + "ple_embedding.ngram_heads_offsets", heads);
        ple.vocab_sizes = read_i64(b + "ple_embedding.ngram_heads_vocab_sizes", heads);
        // Products token * multiplier must not overflow int64 as in the reference.
        for (int i = 0; i < 3; ++i)
            if (ple.mult[i] == 0 || ple.mult[i] > (0x7fffffffffffffffULL / static_cast<std::uint64_t>(V)))
                fail("PLE multiplier would overflow");
        const auto& g = tensor(b + "ple_embedding.ngram_embedding.weight_scale_2");
        pread_all(fds[static_cast<std::size_t>(g.shard)], &ple.global, 4, g.offset);
        ple.row_bytes = ple_dim / static_cast<int>(heads) / 2;
        ple.scale_bytes = ple_dim / static_cast<int>(heads) / 16;
        std::uint64_t total_rows = 0;
        for (int sidx = 0;; ++sidx) {
            const auto w = tensors.find(b + "ple_embedding.ngram_embedding.shard_" + std::to_string(sidx) + ".weight");
            if (w == tensors.end()) break;
            const auto& sc = tensor(b + "ple_embedding.ngram_embedding.shard_" + std::to_string(sidx) + ".weight_scale");
            if (w->second.shape.size() != 2 || w->second.shape[1] != static_cast<std::uint64_t>(ple.row_bytes) ||
                sc.shape.size() != 2 || sc.shape[1] != static_cast<std::uint64_t>(ple.scale_bytes) ||
                sc.shape[0] != w->second.shape[0])
                fail("PLE shard shape mismatch");
            if (sidx == 0) ple.rows_per_shard = w->second.shape[0];
            if (w->second.shape[0] != ple.rows_per_shard) fail("PLE shards are not uniform");
            ple.w_shards.push_back(w->second);
            ple.s_shards.push_back(sc);
            total_rows += w->second.shape[0];
        }
        const auto last = ple.offsets.back() + ple.vocab_sizes.back();
        if (ple.w_shards.empty() || total_rows < last) fail("PLE table is incomplete");
        log("PLE layer " + std::to_string(ple_layer) + ": " + std::to_string(ple.w_shards.size()) + " shards, " +
            std::to_string(total_rows) + " rows on disk (read on demand)");
        open_packed_engrams(total_rows);
    }
    log("spine resident in VRAM: " + std::to_string(spine_bytes >> 20U) + " MiB in " +
        std::to_string(seconds_since(t0)) + " s");
}

void Qwen4ExpRuntime::Impl::allocate_state_and_buffers() {
    const int nlin = static_cast<int>(std::count_if(layers.begin(), layers.end(), [](const Layer& l) { return l.linear; }));
    const int natt = c.layers - nlin;
    for (int i = 0; i < nlin; ++i) {
        conv_state.push_back(dalloc_t<float>(static_cast<std::size_t>(conv_dim) * 3, "conv state"));
        rec_state.push_back(dalloc_t<float>(static_cast<std::size_t>(lv) * ldk * ldv, "recurrent state"));
    }
    const std::size_t ctx = max_ctx;
    for (int i = 0; i < natt; ++i) {
        k_cache.push_back(dalloc_t<std::uint16_t>(ctx * static_cast<std::size_t>(Hkv * hd), "k cache"));
        v_cache.push_back(dalloc_t<std::uint16_t>(ctx * static_cast<std::size_t>(Hkv * hd), "v cache"));
        idx_raw.push_back(dalloc_t<float>(ctx * static_cast<std::size_t>(idx_d), "indexer keys"));
        idx_blocks.push_back(dalloc_t<float>((ctx / static_cast<std::size_t>(idx_ratio) + 1) *
                                                 static_cast<std::size_t>(idx_d), "indexer blocks"));
    }
    if (ple_layer >= 0)
        ple_conv_state = dalloc_t<float>(static_cast<std::size_t>(HCD) * (c.ple_conv_kernel - 1) * 3, "ple conv state");

    const auto Pz = static_cast<std::size_t>(P), Sz = static_cast<std::size_t>(S);
    hidden = dalloc_t<float>(Pz * HCD, "hidden");
    moe_x = dalloc_t<float>(Pz * D, "moe input");
    moe_out = dalloc_t<float>(Pz * D, "moe output");
    mlp_inj = dalloc_t<float>(Pz * HC, "mlp injection");
    route_ids_d = dalloc_t<int>(Pz * K, "route ids");
    route_w_d = dalloc_t<float>(Pz * K, "route weights");
    if (substitute != 0) {
        sub_ids_d = dalloc_t<int>(static_cast<std::size_t>(sub_cand), "substitution ids");
        sub_w_d = dalloc_t<float>(static_cast<std::size_t>(sub_cand), "substitution weights");
        sub_ids_h = static_cast<int*>(palloc(static_cast<std::size_t>(sub_cand) * 4, "substitution ids"));
        sub_w_h = static_cast<float*>(palloc(static_cast<std::size_t>(sub_cand) * 4, "substitution weights"));
    }
    pred_ids_d = dalloc_t<int>(Pz * K, "pred ids");
    pred2_ids_d = dalloc_t<int>(Pz * K, "pred2 ids");
    pred2_ids_h = static_cast<int*>(palloc(Pz * K * 4, "pred2 ids"));
    pred_w_d = dalloc_t<float>(Pz * K, "pred w");
    pred_ids_h = static_cast<int*>(palloc(Pz * K * 4, "pred ids"));
    normed = dalloc_t<float>(Sz * HCD, "hc normed");
    hdown = dalloc_t<float>(Sz * R, "hc down");
    hup = dalloc_t<float>(Sz * HCD, "hc up");
    mixed = dalloc_t<float>(Sz * D, "mixed");
    inj = dalloc_t<float>(Sz * HC, "inj");
    block = dalloc_t<float>(Sz * D, "block out");
    qkv = dalloc_t<float>(Sz * conv_dim, "qkv");
    zbuf = dalloc_t<float>(Sz * value_dim, "z");
    abuf = dalloc_t<float>(Sz * lv, "a");
    bbuf = dalloc_t<float>(Sz * lv, "b");
    gbuf = dalloc_t<float>(Sz * lv, "g");
    betabuf = dalloc_t<float>(Sz * lv, "beta");
    core = dalloc_t<float>(Sz * value_dim, "core");
    qg = dalloc_t<float>(Sz * Hq * hd * 2, "qg");
    kbuf = dalloc_t<float>(Sz * Hkv * hd, "k");
    vbuf = dalloc_t<float>(Sz * Hkv * hd, "v");
    qbuf = dalloc_t<float>(Sz * Hq * hd, "q");
    att = dalloc_t<float>(Sz * Hq * hd, "att");
    idxqk = dalloc_t<float>(Sz * (idx_n + 1) * idx_d, "index qk");
    scores = dalloc_t<float>(Sz * (ctx / static_cast<std::size_t>(idx_ratio) + 2), "index scores");
    sel = dalloc_t<int>(Sz * sel_stride, "selection");
    rlogits = dalloc_t<float>(Sz * E, "router logits");
    sh_gu = dalloc_t<float>(Sz * 2 * SI, "shared gu");
    sh_h = dalloc_t<float>(Sz * SI, "shared h");
    sh_g = dalloc_t<float>(Sz * 4, "shared gate");
    emb_rows_d = dalloc_t<std::uint16_t>(Sz * D, "embedding rows");
    if (ple_layer >= 0) {
        const int heads = (c.ngram_size - 1) * c.heads_per_ngram;
        p_emb = dalloc_t<float>(Sz * c.ple_embed_dim, "ple emb");
        p_key = dalloc_t<float>(Sz * HCD, "ple key");
        p_keyn = dalloc_t<float>(Sz * HCD, "ple key n");
        p_val = dalloc_t<float>(Sz * D, "ple value");
        p_qn = dalloc_t<float>(Sz * HCD, "ple query n");
        p_gated = dalloc_t<float>(Sz * HCD, "ple gated");
        p_convn = dalloc_t<float>(Sz * HCD, "ple conv n");
        p_rows_d = dalloc_t<std::uint8_t>(Sz * heads * ple.row_bytes, "ple rows");
        p_scales_d = dalloc_t<std::uint8_t>(Sz * heads * ple.scale_bytes, "ple scales");
        p_rows_h = static_cast<std::uint8_t*>(palloc(Pz * heads * ple.row_bytes, "ple rows"));
        p_scales_h = static_cast<std::uint8_t*>(palloc(Pz * heads * ple.scale_bytes, "ple scales"));
    }
    logits = dalloc_t<float>(static_cast<std::size_t>(V), "logits");
    moe_cap = std::max(4096, K * 64);
    max_groups = E;
    h_scratch = dalloc_t<float>(static_cast<std::size_t>(moe_cap) * I, "expert h");
    partial = dalloc_t<float>(static_cast<std::size_t>(moe_cap) * D, "expert partial");

    emb_rows_h = static_cast<std::uint16_t*>(palloc(Sz * D * 2, "embedding staging"));
    route_ids_h = static_cast<int*>(palloc(Pz * K * 4, "route ids"));
    route_w_h = static_cast<float*>(palloc(Pz * K * 4, "route weights"));
    slots_h = static_cast<dev::ExpertSlot*>(palloc(static_cast<std::size_t>(max_groups) * sizeof(dev::ExpertSlot), "slots"));
    gbeg_h = static_cast<int*>(palloc((static_cast<std::size_t>(max_groups) + 1) * 4, "gbeg"));
    tok_h = static_cast<int*>(palloc(static_cast<std::size_t>(moe_cap) * 4, "tok"));
    rw_h = static_cast<float*>(palloc(static_cast<std::size_t>(moe_cap) * 4, "rw"));
    entry_of_h = static_cast<int*>(palloc(Pz * K * 4, "entry map"));
    logits_h = static_cast<float*>(palloc(static_cast<std::size_t>(V) * 4, "logits"));
    {
        const std::size_t table_cap = static_cast<std::size_t>(max_groups) * sizeof(dev::ExpertSlot) +
                                      (static_cast<std::size_t>(max_groups) + 1) * 4 +
                                      static_cast<std::size_t>(moe_cap) * 8 + Pz * K * 4 + 256;
        table_h = static_cast<std::uint8_t*>(palloc(table_cap, "routing tables"));
        table_d = dalloc_t<std::uint8_t>(table_cap, "routing tables");
    }
}

void Qwen4ExpRuntime::Impl::setup_expert_tiers() {
    // RAM tier.
    struct sysinfo si{};
    ::sysinfo(&si);
    const std::uint64_t total_ram = static_cast<std::uint64_t>(si.totalram) * si.mem_unit;
    std::uint64_t host_bytes = cfg.host_expert_cache_bytes;
    if (host_bytes == 0) {
        // Decode speed scales with this tier (every RAM miss is an NVMe read
        // on the critical path), so take what the system reports available
        // now, keeping 3 GiB for this process's other allocations and the OS.
        std::uint64_t available = 0;
        if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
            char line[256];
            unsigned long long kb = 0;
            while (std::fgets(line, sizeof line, f) != nullptr)
                if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) { available = kb * 1024ULL; break; }
            std::fclose(f);
        }
        if (available == 0) available = static_cast<std::uint64_t>(static_cast<double>(total_ram) * 0.60);
        const std::uint64_t keep = 3ULL << 30U;
        host_bytes = available > keep ? available - keep : 0;
    }
    const std::uint64_t layer_floor = static_cast<std::uint64_t>(E) * ram_slot_bytes + (256ULL << 20U);
    if (host_bytes < layer_floor) host_bytes = layer_floor;
    const std::uint64_t chunk_slots = std::max<std::uint64_t>(1, (1ULL << 30U) / ram_slot_bytes);
    std::uint64_t want = host_bytes / ram_slot_bytes;
    const std::uint64_t all = experts.size();
    want = std::min(want, all);
    for (std::uint64_t made = 0; made < want;) {
        const auto n = std::min(chunk_slots, want - made);
        void* p = dev::host_alloc_pinned(static_cast<std::size_t>(n * ram_slot_bytes));
        if (p == nullptr) {
            if (made * ram_slot_bytes < layer_floor) fail("cannot pin the minimum host expert cache: " + dev::last_error());
            log("pinned host allocation stopped early: " + dev::last_error());
            break;
        }
        pinned_allocations.push_back(p);
        for (std::uint64_t i = 0; i < n; ++i)
            ram_slots.push_back(static_cast<std::uint8_t*>(p) + i * ram_slot_bytes);
        made += n;
    }
    ram_lru.reset(ram_slots.size());

    // VRAM tier: whatever is left after headroom.
    std::size_t free_b = 0, total_b = 0;
    dev::device_memory(free_b, total_b);
    const std::uint64_t headroom = cfg.vram_headroom_bytes;
    std::uint64_t avail = free_b > headroom ? free_b - headroom : 0;
    std::size_t n = static_cast<std::size_t>(avail / vram_slot_bytes);
    const std::size_t minimum = static_cast<std::size_t>(K) * 2;
    if (n < minimum) fail("not enough VRAM for the routed-expert working set (" + std::to_string(n) + " slots)");
    while (n >= minimum) {
        vram_arena = static_cast<std::uint8_t*>(dev::device_alloc(n * vram_slot_bytes));
        if (vram_arena != nullptr) break;
        n -= n / 16 + 1;
    }
    if (vram_arena == nullptr) fail("cannot allocate the VRAM expert arena");
    device_allocations.push_back(vram_arena);
    vram_slots = n;
    vram_lru.reset(n);
    for (std::size_t i = 0; i < vram_slots; ++i) {
        vram_ready.push_back(dev::event_create());
        vram_used.push_back(dev::event_create());
        vram_copied.push_back(dev::event_create());
    }
    vram_used_valid.assign(vram_slots, 0U);
    vram_ready_valid.assign(vram_slots, 0U);
    vram_prefetched.assign(vram_slots, 0U);
    vram_resident.assign(vram_slots, 0U);
    {
        std::size_t stream_slots = static_cast<std::size_t>(3 * K + 16);
        if (const char* v = std::getenv("STRATA_QWEN4EXP_STREAM_SLOTS")) stream_slots = static_cast<std::size_t>(std::atoi(v));
        stream_slots = std::min(stream_slots, vram_slots);
        resident_capacity = vram_slots > stream_slots ? vram_slots - stream_slots : 0;
    }
    expert_score.assign(experts.size(), 0.0F);
    for (std::size_t i = 0; i < ram_slots.size(); ++i) ram_uploaded.push_back(dev::event_create());
    ram_upload_pending.assign(ram_slots.size(), 0U);
    ram_reading = std::make_unique<std::atomic<int>[]>(ram_slots.size());
    for (std::size_t i = 0; i < ram_slots.size(); ++i) ram_reading[i].store(0);
    batch_ready = dev::event_create();
    demand_done = dev::event_create();
    dev::device_memory(free_b, total_b);
    log("expert tiers: VRAM " + std::to_string(vram_slots) + " slots (" +
        std::to_string((vram_slots * vram_slot_bytes) >> 20U) + " MiB), RAM " + std::to_string(ram_slots.size()) +
        " slots (" + std::to_string((ram_slots.size() * ram_slot_bytes) >> 20U) + " MiB) of " +
        std::to_string(experts.size()) + " experts (" +
        std::to_string((experts.size() * ram_slot_bytes) >> 30U) + " GiB on NVMe); VRAM free after load " +
        std::to_string(free_b >> 20U) + " MiB");
}

void Qwen4ExpRuntime::Impl::reset() {
    for (auto* p : conv_state) dev::memset_async(p, 0, static_cast<std::size_t>(conv_dim) * 3 * 4, stream);
    for (auto* p : rec_state)
        dev::memset_async(p, 0, static_cast<std::size_t>(lv) * ldk * ldv * 4, stream);
    if (ple_conv_state != nullptr)
        dev::memset_async(ple_conv_state, 0, static_cast<std::size_t>(HCD) * (c.ple_conv_kernel - 1) * 3 * 4, stream);
    dev::stream_synchronize(stream);
    dev::stream_synchronize(xstream);
    dev::stream_synchronize(dstream);
    dev::stream_synchronize(dkstream);
    dev::stream_synchronize(xkstream);
    seq.clear();
}

void Qwen4ExpRuntime::Impl::hc_read(const Hc& h, const float* x, int M, float* mixed_out, float* inj_out) {
    dev::rms_norm(x, HCD, normed, HCD, h.norm, dev::NormWeight::F32, true, M, HC, D, eps, stream);
    dev::linear(h.down, normed, HCD, hdown, R, M, false, stream);
    dev::silu_scaled(hdown, R, M, R, 1.0F / static_cast<float>(HC), stream);
    dev::linear(h.up, hdown, R, hup, HCD, M, false, stream);
    dev::hc_mix(hup, normed, mixed_out, M, D, HC, stream);
    if (inj_out != nullptr) {
        dev::linear(h.inject, normed, HCD, inj_out, HC, M, false, stream);
        dev::hc_injection(inj_out, M, HC, stream);
    }
}

namespace {
std::string read_small_file(const std::string& path) {
    std::string out;
    if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
        char buf[4096];
        std::size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0 && out.size() < (1U << 20U)) out.append(buf, n);
        std::fclose(f);
    }
    return out;
}

// Value text after `"key":` in a flat JSON object we wrote ourselves.
std::string manifest_value(const std::string& json, const std::string& key) {
    const auto k = json.find("\"" + key + "\"");
    if (k == std::string::npos) return {};
    auto i = json.find(':', k);
    if (i == std::string::npos) return {};
    ++i;
    while (i < json.size() && (json[i] == ' ' || json[i] == '\t' || json[i] == '\n')) ++i;
    auto j = i;
    if (j < json.size() && json[j] == '"') {
        const auto e = json.find('"', j + 1);
        return e == std::string::npos ? std::string() : json.substr(j + 1, e - j - 1);
    }
    while (j < json.size() && json[j] != ',' && json[j] != '}' && json[j] != '\n') ++j;
    return json.substr(i, j - i);
}
}  // namespace

// The checkpoint keeps each n-gram row's payload and scales in two tensors far
// apart, so a row costs two random reads. A packed copy (written and verified
// by scripts/pack_qwen4exp_engrams.py, typically on a low-latency device)
// stores them adjacent. It is used only if its manifest, size and a random
// sample of rows all agree with the checkpoint; otherwise rows come from the
// checkpoint as before.
void Qwen4ExpRuntime::Impl::open_packed_engrams(std::uint64_t total_rows) {
    std::string d = cfg.engram_directory;
    bool explicit_dir = !d.empty();
    if (d.empty()) {
        if (const char* v = std::getenv("STRATA_QWEN4EXP_ENGRAMS")) { d = v; explicit_dir = true; }
    }
    if (d == "off") return;
    if (d.empty()) {
        d = "/mnt/engrams/qwen4exp-ple";
        struct stat st{};
        if (::stat((d + "/manifest.json").c_str(), &st) != 0) return;
    }
    const auto refuse = [&](const std::string& why) {
        const std::string msg = "packed engram table at " + d + " not used: " + why;
        if (explicit_dir) fail(msg);
        log(msg + "; reading n-gram rows from the checkpoint");
    };
    if (ple.row_bytes != 80 || ple.scale_bytes != 10) return refuse("row layout differs from this checkpoint");
    const std::string m = read_small_file(d + "/manifest.json");
    if (m.empty()) return refuse("no manifest.json");
    constexpr std::uint64_t RB = 90;
    if (manifest_value(m, "format") != "strata-qwen4exp-ple-rows-v1" || manifest_value(m, "row_bytes") != "90" ||
        manifest_value(m, "payload_bytes") != "80" || manifest_value(m, "scale_bytes") != "10" ||
        manifest_value(m, "complete") != "true")
        return refuse("unrecognised or incomplete manifest");
    if (std::strtoull(manifest_value(m, "rows").c_str(), nullptr, 10) != total_rows ||
        std::strtoull(manifest_value(m, "rows_per_shard").c_str(), nullptr, 10) != ple.rows_per_shard)
        return refuse("row count differs from the checkpoint");
    const std::string path = d + "/ple_rows.bin";
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || static_cast<std::uint64_t>(st.st_size) != total_rows * RB)
        return refuse("ple_rows.bin is missing or has the wrong size");
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    bool direct = fd >= 0;
    if (fd < 0) fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return refuse(std::string("cannot open ple_rows.bin: ") + std::strerror(errno));
    std::size_t align = 512;
    if (direct) {
        // Some stacks only accept 4 KiB-aligned direct reads.
        void* probe = nullptr;
        if (::posix_memalign(&probe, 4096, 4096) != 0) fail("out of memory");
        if (::pread(fd, probe, 512, 512) != 512) {
            align = 4096;
            if (::pread(fd, probe, 4096, 4096) != 4096) {
                ::close(fd);
                fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
                direct = false;
                align = 1;
            }
        }
        std::free(probe);
    }
    ple.packed_fd = fd;
    ple.packed_direct = direct;
    ple.packed_align = align;
    // Spot-check: rows must match the checkpoint byte for byte.
    std::mt19937_64 rng(0x9E3779B97F4A7C15ULL ^ total_rows);
    constexpr std::size_t kCheck = 256;
    std::vector<std::uint64_t> rows(kCheck);
    for (auto& r : rows) r = rng() % total_rows;
    rows[0] = 0;
    rows[1] = total_rows - 1;
    std::vector<std::uint8_t> packed(kCheck * RB), ref(kCheck * RB);
    const auto rb = static_cast<std::uint64_t>(ple.row_bytes), sb = static_cast<std::uint64_t>(ple.scale_bytes);
    std::atomic<int> errors{0};
    pool->parallel_for(kCheck, [&](std::size_t i) {
        try {
            const auto row = rows[i];
            const auto& w = ple.w_shards[static_cast<std::size_t>(row / ple.rows_per_shard)];
            const auto& s = ple.s_shards[static_cast<std::size_t>(row / ple.rows_per_shard)];
            const auto local = row % ple.rows_per_shard;
            pread_all(fds[static_cast<std::size_t>(w.shard)], ref.data() + i * RB, rb, w.offset + local * rb);
            pread_all(fds[static_cast<std::size_t>(s.shard)], ref.data() + i * RB + rb, sb, s.offset + local * sb);
        } catch (...) { errors.fetch_add(1); }
    });
    if (errors.load() != 0) fail("cannot read n-gram rows from the checkpoint");
    ple_fetch_packed(rows.data(), kCheck, packed.data(), packed.data(), RB, RB, rb);
    for (std::size_t i = 0; i < kCheck; ++i) {
        if (std::memcmp(packed.data() + i * RB, ref.data() + i * RB, RB) != 0) {
            ::close(ple.packed_fd);
            ple.packed_fd = -1;
            return refuse("row " + std::to_string(rows[i]) + " differs from the checkpoint");
        }
    }
    log("n-gram rows: packed table " + path + (direct ? " (O_DIRECT, " + std::to_string(align) + "-byte reads)" : " (buffered)") +
        ", " + std::to_string(kCheck) + " sampled rows match the checkpoint");
}

// Fetch packed rows: row i's payload goes to rows_out + i * rows_stride and its
// scales to scales_out + i * scales_stride (+ scales_at for an interleaved
// destination).
void Qwen4ExpRuntime::Impl::ple_fetch_packed(const std::uint64_t* rows, std::size_t n, std::uint8_t* rows_out,
                                             std::uint8_t* scales_out, std::size_t rows_stride,
                                             std::size_t scales_stride, std::size_t scales_at) {
    constexpr std::uint64_t RB = 90;
    const std::size_t A = ple.packed_align > 1 ? ple.packed_align : 1;
    const std::size_t slot = ((RB + 2 * A - 2) / A) * A;  // covers any row with A-aligned reads
    if (ple.packed_buf_rows < n) {
        std::free(ple.packed_buf);
        void* p = nullptr;
        if (::posix_memalign(&p, 4096, std::max<std::size_t>(n, 64) * slot) != 0) fail("out of memory");
        ple.packed_buf = static_cast<std::uint8_t*>(p);
        ple.packed_buf_rows = std::max<std::size_t>(n, 64);
    }
    std::atomic<int> errors{0};
    const auto work = [&](std::size_t i) {
        const std::uint64_t off = rows[i] * RB;
        const std::uint64_t a = off / A * A;
        const std::size_t len = static_cast<std::size_t>(((off + RB - a) + A - 1) / A * A);
        std::uint8_t* buf = ple.packed_buf + i * slot;
        std::size_t got = 0;
        while (got < len) {
            const auto k = ::pread(ple.packed_fd, buf + got, len - got, static_cast<off_t>(a + got));
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) break;
            got += static_cast<std::size_t>(k);
        }
        if (got < off - a + RB) { errors.fetch_add(1); return; }
        const std::uint8_t* r = buf + (off - a);
        std::memcpy(rows_out + i * rows_stride, r, 80);
        std::memcpy(scales_out + i * scales_stride + scales_at, r + 80, 10);
    };
    if (n <= 2) for (std::size_t i = 0; i < n; ++i) work(i);
    else pool->parallel_for(n, work);
    if (errors.load() != 0) fail(std::string("packed n-gram row read failed: ") + std::strerror(errno));
}

// Host side of PLE: hash every token's n-gram context into 16 embedding rows
// and fetch their raw bytes (E2M1 + E4M3) from the checkpoint. Integer
// address arithmetic and I/O only; dequantization runs on the device.
void Qwen4ExpRuntime::Impl::ple_prepare_rows(std::span<const std::uint32_t> tokens, std::size_t first_index) {
    if (ple_layer < 0) return;
    const auto heads = static_cast<std::size_t>((c.ngram_size - 1) * c.heads_per_ngram);
    const auto eos = static_cast<std::uint32_t>(c.eos);
    const auto token_at = [&](std::int64_t index) -> std::uint32_t {
        if (index < 0) return eos;
        const auto u = static_cast<std::size_t>(index);
        return u < first_index ? seq[u] : tokens[u - first_index];
    };
    std::vector<std::uint64_t> rows(tokens.size() * heads);
    for (std::size_t m = 0; m < tokens.size(); ++m) {
        const auto j = static_cast<std::int64_t>(first_index + m);
        const std::uint64_t t0 = token_at(j);
        const std::uint64_t t1 = token_at(j - 1);
        // Shifts never cross an end-of-sequence token: everything at or
        // before the most recent EOS in the context reads as EOS.
        const std::uint64_t t2 = (t1 == eos) ? eos : token_at(j - 2);
        const std::uint64_t mixed2 = (t0 * ple.mult[0]) ^ (t1 * ple.mult[1]);
        const std::uint64_t mixed3 = mixed2 ^ (t2 * ple.mult[2]);
        for (std::size_t h = 0; h < heads; ++h) {
            const std::uint64_t mixed_ids = h < static_cast<std::size_t>(c.heads_per_ngram) ? mixed2 : mixed3;
            rows[m * heads + h] = mixed_ids % ple.vocab_sizes[h] + ple.offsets[h];
        }
    }
    const auto rb = static_cast<std::uint64_t>(ple.row_bytes), sb = static_cast<std::uint64_t>(ple.scale_bytes);
    const auto tp = Clock::now();
    if (ple.packed_fd >= 0) {
        ple_fetch_packed(rows.data(), rows.size(), p_rows_h, p_scales_h, static_cast<std::size_t>(rb),
                         static_cast<std::size_t>(sb), 0);
        active_metrics->ple_seconds += seconds_since(tp);
        return;
    }
    pool->parallel_for(rows.size(), [&](std::size_t i) {
        const auto row = rows[i];
        const auto shard = static_cast<std::size_t>(row / ple.rows_per_shard);
        const auto local = row % ple.rows_per_shard;
        const auto& w = ple.w_shards[shard];
        const auto& s = ple.s_shards[shard];
        pread_all(fds[static_cast<std::size_t>(w.shard)], p_rows_h + i * rb, rb, w.offset + local * rb);
        pread_all(fds[static_cast<std::size_t>(s.shard)], p_scales_h + i * sb, sb, s.offset + local * sb);
    });
    active_metrics->ple_seconds += seconds_since(tp);
}

void Qwen4ExpRuntime::Impl::run_layer_chunk(int li, int c0, int M, int pos0,
                                            std::span<const std::uint32_t>) {
    auto& L = layers[static_cast<std::size_t>(li)];
    float* h = hidden + static_cast<std::size_t>(c0) * HCD;
    if (li == ple_layer) {
        const int heads = (c.ngram_size - 1) * c.heads_per_ngram;
        const auto rbytes = static_cast<std::size_t>(M) * heads * ple.row_bytes;
        const auto sbytes = static_cast<std::size_t>(M) * heads * ple.scale_bytes;
        dev::copy_h2d(p_rows_d, p_rows_h + static_cast<std::size_t>(c0) * heads * ple.row_bytes, rbytes, stream);
        dev::copy_h2d(p_scales_d, p_scales_h + static_cast<std::size_t>(c0) * heads * ple.scale_bytes, sbytes, stream);
        dev::ple_dequant(p_rows_d, p_scales_d, ple.global, M, heads, ple.row_bytes, p_emb, stream);
        const int pd = c.ple_embed_dim;
        dev::linear(ple.key, p_emb, pd, p_key, HCD, M, false, stream);
        dev::rms_norm(p_key, HCD, p_keyn, HCD, ple.norm_key, dev::NormWeight::F32, true, M, HC, D, eps, stream);
        dev::linear(ple.value, p_emb, pd, p_val, D, M, false, stream);
        dev::rms_norm(h, HCD, p_qn, HCD, ple.norm_query, dev::NormWeight::F32, true, M, HC, D, eps, stream);
        dev::ple_gate(p_keyn, p_qn, p_val, p_gated, M, D, HC, stream);
        dev::rms_norm(p_gated, HCD, p_convn, HCD, ple.norm_conv, dev::NormWeight::F32, true, M, HC, D, eps, stream);
        dev::ple_conv_add(p_convn, p_gated, ple_conv_state, ple.conv, c.ple_conv_kernel, c.ngram_size, M, HCD, h,
                          stream);
    }
    prof_mark(0);
    tmark("attn+", li, stream);
    hc_read(L.attn_hc, h, M, mixed, inj);
    if (L.linear) {
        const auto gi = static_cast<std::size_t>(L.linear_index);
        dev::linear(L.qkv, mixed, D, qkv, conv_dim, M, false, stream);
        dev::linear(L.z, mixed, D, zbuf, value_dim, M, false, stream);
        dev::linear(L.a, mixed, D, abuf, lv, M, false, stream);
        dev::linear(L.b, mixed, D, bbuf, lv, M, false, stream);
        dev::gdn_conv(qkv, conv_dim, conv_state[gi], L.conv, M, conv_dim, stream);
        dev::gdn_prepare(qkv, conv_dim, abuf, bbuf, lv, L.a_log, L.dt_bias, gbuf, betabuf, M, lk, lv, ldk, stream);
        dev::gdn_recurrence(qkv, conv_dim, gbuf, betabuf, rec_state[gi], core, value_dim, M, lk, lv, ldk, ldv,
                            stream);
        dev::gdn_norm_gate(core, value_dim, zbuf, value_dim, L.gnorm, M, lv, ldv, eps,
                           c.output_gate_type == "sigmoid", stream);
        dev::linear(L.out, core, value_dim, block, D, M, false, stream);
    } else {
        const auto ai = static_cast<std::size_t>(L.attn_index);
        dev::AttentionShape sh;
        sh.query_heads = Hq;
        sh.kv_heads = Hkv;
        sh.head_dim = hd;
        sh.rotary_dim = rot;
        sh.rope_theta = static_cast<float>(c.rope_theta);
        sh.eps = eps;
        dev::linear(L.q, mixed, D, qg, Hq * hd * 2, M, false, stream);
        dev::linear(L.k, mixed, D, kbuf, Hkv * hd, M, false, stream);
        dev::linear(L.v, mixed, D, vbuf, Hkv * hd, M, false, stream);
        dev::attention_prepare(qg, kbuf, vbuf, L.q_norm, L.k_norm, sh, M, pos0, qbuf, k_cache[ai], v_cache[ai],
                               stream);
        const int ild = (idx_n + 1) * idx_d;
        dev::linear(L.idx, mixed, D, idxqk, ild, M, false, stream);
        dev::indexer_append(idxqk, ild, M, pos0, idx_n, idx_d, idx_ratio, rot, sh.rope_theta, L.idx_kn, eps,
                            idx_raw[ai], idx_blocks[ai], stream);
        // Selection only changes the result once some query sees more complete
        // blocks than the budget; below that it selects everything.
        const bool sparse = (pos0 + M) / idx_ratio > idx_topk;
        if (sparse)
            dev::indexer_select(idxqk, ild, M, pos0, idx_n, idx_d, idx_ratio, rot, sh.rope_theta, L.idx_qn, eps,
                                idx_blocks[ai], idx_topk, scores, sel, sel_stride, stream);
        dev::attention(qbuf, k_cache[ai], v_cache[ai], qg, sh, M, pos0, sparse ? sel : nullptr, sel_stride, att,
                       stream);
        dev::linear(L.o, att, Hq * hd, block, D, M, false, stream);
    }
    dev::hc_combine(h, block, inj, M, D, HC, stream);
    float* x = moe_x + static_cast<std::size_t>(c0) * D;
    float* mo = moe_out + static_cast<std::size_t>(c0) * D;
    hc_read(L.mlp_hc, h, M, x, mlp_inj + static_cast<std::size_t>(c0) * HC);
    dev::linear(L.router, x, D, rlogits, E, M, false, stream);
    dev::router_topk(rlogits, M, E, K, route_ids_d + static_cast<std::size_t>(c0) * K,
                     route_w_d + static_cast<std::size_t>(c0) * K, stream);
    if (substitute != 0 && pass_tokens == 1) dev::router_topk(rlogits, 1, E, sub_cand, sub_ids_d, sub_w_d, stream);
    if ((profile || prefetch_enabled) && li + 1 < c.layers && pass_tokens <= kPredictMaxTokens) {
        dev::linear(layers[static_cast<std::size_t>(li + 1)].router, x, D, rlogits, E, M, false, stream);
        dev::router_topk(rlogits, M, E, K, pred_ids_d + static_cast<std::size_t>(c0) * K,
                         pred_w_d + static_cast<std::size_t>(c0) * K, stream);
        if (pass_tokens <= kPrefetchMaxTokens && li + 2 < c.layers && prefetch_depth2_ranks > 0) {
            dev::linear(layers[static_cast<std::size_t>(li + 2)].router, x, D, rlogits, E, M, false, stream);
            dev::router_topk(rlogits, M, E, K, pred2_ids_d, pred_w_d, stream);
        }
    }
    dev::linear(L.sh_gate, x, D, sh_gu, 2 * SI, M, false, stream);
    dev::linear(L.sh_up, x, D, sh_gu + SI, 2 * SI, M, false, stream);
    dev::silu_mul(sh_gu, 2 * SI, sh_h, SI, M, SI, stream);
    dev::linear(L.sh_down, sh_h, SI, mo, D, M, false, stream);
    dev::linear(L.sh_gate_proj, x, D, sh_g, 1, M, false, stream);
    dev::sigmoid_scale_rows(mo, D, sh_g, M, D, stream);
    prof_mark(1);
    tmark("dense-", li, stream);
}

void Qwen4ExpRuntime::Impl::read_expert_into(int li, int expert, int ram_slot) {
    const auto& rec = experts[static_cast<std::size_t>(li) * E + static_cast<std::size_t>(expert)];
    std::uint8_t* dst = ram_slots[static_cast<std::size_t>(ram_slot)];
    for (int k = 0; k < rec.nseg; ++k) {
        const auto& sg = rec.seg[k];
        const int fd = dfds[static_cast<std::size_t>(sg.shard)];
        std::uint8_t* out = dst + sg.ram_off;
        if (fd < 0) {
            pread_all(fds[static_cast<std::size_t>(sg.shard)], out, sg.bytes, sg.begin);
            continue;
        }
        std::uint64_t done = 0;
        while (done < sg.bytes) {
            const auto n = ::pread(fd, out + done, static_cast<std::size_t>(sg.bytes - done),
                                   static_cast<off_t>(sg.begin + done));
            if (n < 0) {
                if (errno == EINTR) continue;
                fail(std::string("O_DIRECT expert read failed: ") + std::strerror(errno));
            }
            if (n == 0) break;  // end of file inside the aligned tail
            done += static_cast<std::uint64_t>(n);
        }
        if (done + 4096U < sg.bytes) fail("short expert read");
    }
}

int Qwen4ExpRuntime::Impl::acquire_ram_slot(std::int64_t key) {
    const int s = ram_lru.acquire(key);
    if (s < 0) fail("host expert cache has no evictable slot");
    const auto u = static_cast<std::size_t>(s);
    if (ram_upload_pending[u] != 0U) {
        // The previous occupant may still be the source of a queued upload.
        dev::event_synchronize(ram_uploaded[u]);
        ram_upload_pending[u] = 0U;
    }
    return s;
}

int Qwen4ExpRuntime::Impl::upload_to_vram(int li, int expert, int ram_slot, dev::Stream on) {
    const std::int64_t key = static_cast<std::int64_t>(li) * E + expert;
    const int s = vram_lru.acquire(key);
    if (s < 0) fail("VRAM expert cache has no evictable slot");
    const auto u = static_cast<std::size_t>(s);
    if (vram_used_valid[u] != 0U) dev::stream_wait_event(on, vram_used[u]);
    // The previous upload into this slot may still be running on the other copy stream.
    if (vram_ready_valid[u] != 0U) dev::stream_wait_event(on, vram_ready[u]);
    const auto& rec = experts[static_cast<std::size_t>(li) * E + static_cast<std::size_t>(expert)];
    std::uint8_t* base = vram_arena + u * vram_slot_bytes;
    const std::uint8_t* src = ram_slots[static_cast<std::size_t>(ram_slot)];
    for (int k = 0; k < rec.nseg; ++k) {
        const auto& sg = rec.seg[k];
        if (!dev::copy_h2d(base + sg.vram_off, src + sg.ram_off, sg.bytes, on))
            fail("expert upload: " + dev::last_error());
    }
    std::uint8_t* exc_dst = base + ram_slot_bytes + 48U;
    const auto nexc = static_cast<std::size_t>(rec.exc_count[0]) + rec.exc_count[1] + rec.exc_count[2];
    if (nexc > 0 && !dev::copy_h2d(exc_dst, exc_table + rec.exc_index, nexc * 4, on))
        fail("expert exception upload: " + dev::last_error());
    std::uint8_t* sc = base + ram_slot_bytes + 48U + exc_slot_bytes;
    const std::uint8_t* fixed[3];
    const std::uint32_t* excp[3];
    std::uint8_t* outs[3];
    int nexc3[3];
    std::size_t exc_at = 0;
    for (int p = 0; p < 3; ++p) {
        fixed[p] = base + rec.dev_fixed[p];
        excp[p] = reinterpret_cast<const std::uint32_t*>(exc_dst) + exc_at;
        nexc3[p] = static_cast<int>(rec.exc_count[p]);
        outs[p] = sc;
        exc_at += rec.exc_count[p];
        sc += scale_bytes[p];
    }
    dev::event_record(vram_copied[u], on);
    dev::Stream kst = on == dstream ? dkstream : xkstream;
    dev::stream_wait_event(kst, vram_copied[u]);
    dev::csf_decode_expert(fixed, excp, nexc3, outs, rows_, cols_, kst);
    dev::event_record(vram_ready[u], kst);
    dev::event_record(ram_uploaded[static_cast<std::size_t>(ram_slot)], on);
    ram_upload_pending[static_cast<std::size_t>(ram_slot)] = 1U;
    return s;
}

void Qwen4ExpRuntime::Impl::note_use(int slot, std::int64_t key) {
    auto& score = expert_score[static_cast<std::size_t>(key)];
    score += 1.0F;
    const auto u = static_cast<std::size_t>(slot);
    if (vram_resident[u] != 0U || resident_capacity == 0) return;
    if (resident_slots.size() < resident_capacity) {
        vram_resident[u] = 1U;
        vram_lru.set_busy(slot, true);
        resident_slots.push_back(slot);
        return;
    }
    std::size_t worst = 0;
    float worst_score = 3.4e38F;
    for (std::size_t i = 0; i < resident_slots.size(); ++i) {
        const auto k = vram_lru.key_of(resident_slots[i]);
        const float s = k >= 0 ? expert_score[static_cast<std::size_t>(k)] : -1.0F;
        if (s < worst_score) { worst_score = s; worst = i; }
    }
    if (score <= worst_score + 0.5F) return;
    const int out = resident_slots[worst];
    vram_resident[static_cast<std::size_t>(out)] = 0U;
    vram_lru.set_busy(out, false);
    vram_lru.demote(out);
    vram_resident[u] = 1U;
    vram_lru.set_busy(slot, true);
    resident_slots[worst] = slot;
}

void Qwen4ExpRuntime::Impl::ensure_experts_resident(int li, const std::vector<int>& ids,
                                                    std::vector<int>& vram_slot_of, std::vector<int>& uploaded) {
    uploaded.clear();
    auto& met = *active_metrics;
    vram_lru.unpin_all();
    ram_lru.unpin_all();
    vram_slot_of.assign(ids.size(), -1);
    std::vector<std::size_t> vram_miss;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const std::int64_t key = static_cast<std::int64_t>(li) * E + ids[i];
        ++met.expert_requests;
        const int s = vram_lru.find(key);
        if (s >= 0) {
            vram_lru.touch(s);
            vram_lru.pin(s);
            vram_slot_of[i] = s;
            ++met.vram_hits;
            if (vram_resident[static_cast<std::size_t>(s)] != 0U) ++met.resident_hits;
            if (vram_prefetched[static_cast<std::size_t>(s)] != 0U) {
                ++met.prefetch_hits;
                vram_prefetched[static_cast<std::size_t>(s)] = 0U;
            }
        } else {
            vram_miss.push_back(i);
        }
    }
    std::vector<int> ram_slot_of(ids.size(), -1);
    std::vector<std::size_t> ssd, waiting;
    for (const auto i : vram_miss) {
        const std::int64_t key = static_cast<std::int64_t>(li) * E + ids[i];
        int s = ram_lru.find(key);
        if (s >= 0) {
            ram_lru.touch(s);
            if (ram_reading[static_cast<std::size_t>(s)].load() != 0) waiting.push_back(i);
            else ++met.ram_hits;
        } else {
            s = acquire_ram_slot(key);
            ssd.push_back(i);
        }
        ram_lru.pin(s);
        ram_slot_of[i] = s;
    }
    // Uploads whose bytes are already in RAM go first so the copy engine is
    // busy while NVMe reads (and in-flight prefetch reads) complete.
    const auto upload = [&](std::size_t i) {
        const int s = upload_to_vram(li, ids[i], ram_slot_of[i], dstream);
        vram_lru.pin(s);
        vram_slot_of[i] = s;
        vram_prefetched[static_cast<std::size_t>(s)] = 0U;
        uploaded.push_back(static_cast<int>(i));
    };
    {
        std::size_t w = 0;
        for (const auto i : vram_miss) {
            const bool slow = std::find(ssd.begin(), ssd.end(), i) != ssd.end() ||
                              std::find(waiting.begin(), waiting.end(), i) != waiting.end();
            if (!slow) upload(i);
            (void)w;
        }
    }
    if (timeline)
        tmark("host:demand ram " + std::to_string(vram_miss.size() - ssd.size() - waiting.size()) + " ssd " +
                  std::to_string(ssd.size()) + " wait " + std::to_string(waiting.size()),
              li, nullptr);
    const auto t0 = Clock::now();
    if (!ssd.empty()) {
        pool->parallel_for(ssd.size(), [&](std::size_t j) {
            const auto i = ssd[j];
            read_expert_into(li, ids[i], ram_slot_of[i]);
        });
        met.ssd_reads += ssd.size();
        for (const auto i : ssd) {
            const auto& rec = experts[static_cast<std::size_t>(li) * E + static_cast<std::size_t>(ids[i])];
            for (int k = 0; k < rec.nseg; ++k) met.ssd_bytes += rec.seg[k].bytes;
        }
    }
    for (const auto i : waiting) {
        const auto s = static_cast<std::size_t>(ram_slot_of[i]);
        while (ram_reading[s].load() == 1) std::this_thread::yield();
        if (ram_reading[s].load() == 2) {
            ram_reading[s].store(0);
            read_expert_into(li, ids[i], ram_slot_of[i]);
        }
        ++met.ram_prefetch_waits;
    }
    met.ssd_seconds += seconds_since(t0);
    for (const auto i : ssd) upload(i);
    for (const auto i : waiting) upload(i);
    for (std::size_t i = 0; i < ids.size(); ++i) note_use(vram_slot_of[i], static_cast<std::int64_t>(li) * E + ids[i]);
}

// Approximate decode: keep the router's top `sub_protect` picks exactly; any
// lower-ranked pick that would have to be transferred is replaced by the
// best-ranked expert from ranks K..sub_cand-1 that is already resident. The
// final weights are the router's softmax probabilities renormalized over the
// chosen set, as for the exact top-K.
void Qwen4ExpRuntime::Impl::substitute_routes(int li) {
    const auto resident = [&](int e) {
        const std::int64_t key = static_cast<std::int64_t>(li) * E + e;
        if (vram_lru.find(key) >= 0) return true;
        if (substitute == 2) {
            const int s = ram_lru.find(key);
            return s >= 0 && ram_reading[static_cast<std::size_t>(s)].load() == 0;
        }
        return false;
    };
    int chosen[32];
    float w[32];
    bool used[32] = {};
    for (int k = 0; k < K; ++k) { chosen[k] = k; used[k] = true; }
    int next = K;
    for (int k = sub_protect; k < K; ++k) {
        if (resident(sub_ids_h[k])) continue;
        while (next < sub_cand && (used[next] || !resident(sub_ids_h[next]))) ++next;
        if (next >= sub_cand) break;
        used[k] = false;
        used[next] = true;
        chosen[k] = next++;
        ++active_metrics->substitutions;
    }
    float sum = 0.0F;
    for (int k = 0; k < K; ++k) { w[k] = sub_w_h[chosen[k]]; sum += w[k]; }
    for (int k = 0; k < K; ++k) {
        route_ids_h[k] = sub_ids_h[chosen[k]];
        route_w_h[k] = w[k] / sum;
    }
}

// Speculative residency for the next layer: predicted experts already in RAM
// are uploaded on the copy stream now; the rest are read from NVMe on the
// prefetch threads. Nothing here blocks on I/O.
void Qwen4ExpRuntime::Impl::prefetch_experts(int li, const int* ids, int count, int ram_ranks, int vram_ranks,
                                            int rank_stride) {
    auto& met = *active_metrics;
    // retire finished asynchronous reads
    for (std::size_t j = 0; j < inflight.size();) {
        const int s = inflight[j];
        const int st = ram_reading[static_cast<std::size_t>(s)].load();
        if (st == 1) { ++j; continue; }
        ram_lru.set_busy(s, false);
        if (st == 2) {
            ram_reading[static_cast<std::size_t>(s)].store(0);
            ram_lru.invalidate(s);
        }
        inflight[j] = inflight.back();
        inflight.pop_back();
    }
    std::vector<int> seen;
    for (int q = 0; q < count; ++q) {
        const int rank = q % (rank_stride > 0 ? rank_stride : K);
        if (rank >= ram_ranks) continue;
        const bool upload = rank < vram_ranks;
        const int e = ids[q];
        if (e < 0 || e >= E || std::find(seen.begin(), seen.end(), e) != seen.end()) continue;
        seen.push_back(e);
        const std::int64_t key = static_cast<std::int64_t>(li) * E + e;
        const int vs = vram_lru.find(key);
        if (vs >= 0) {
            vram_lru.touch(vs);
            continue;
        }
        int rs = ram_lru.find(key);
        if (rs >= 0) {
            ram_lru.touch(rs);
            if (!upload || ram_reading[static_cast<std::size_t>(rs)].load() != 0) continue;
            const int s = upload_to_vram(li, e, rs, xstream);
            vram_prefetched[static_cast<std::size_t>(s)] = 1U;
            ++met.prefetch_uploads;
            continue;
        }
        rs = acquire_ram_slot(key);
        ram_lru.set_busy(rs, true);
        ram_reading[static_cast<std::size_t>(rs)].store(1);
        inflight.push_back(rs);
        ++met.prefetch_reads;
        prefetch_pool->submit([this, li, e, rs] {
            try {
                read_expert_into(li, e, rs);
                ram_reading[static_cast<std::size_t>(rs)].store(0);
            } catch (...) {
                prefetch_errors.fetch_add(1);
                ram_reading[static_cast<std::size_t>(rs)].store(2);
            }
        });
    }
}

void Qwen4ExpRuntime::Impl::run_moe(int li, int T) {
    auto& met = *active_metrics;
    const auto tw = Clock::now();
    dev::copy_d2h(route_ids_h, route_ids_d, static_cast<std::size_t>(T) * K * 4, stream);
    dev::copy_d2h(route_w_h, route_w_d, static_cast<std::size_t>(T) * K * 4, stream);
    const bool subst = substitute != 0 && T == 1;
    if (subst) {
        dev::copy_d2h(sub_ids_h, sub_ids_d, static_cast<std::size_t>(sub_cand) * 4, stream);
        dev::copy_d2h(sub_w_h, sub_w_d, static_cast<std::size_t>(sub_cand) * 4, stream);
    }
    const bool predicted = (profile || prefetch_enabled) && li + 1 < c.layers && T <= kPredictMaxTokens;
    if (predicted) dev::copy_d2h(pred_ids_h, pred_ids_d, static_cast<std::size_t>(T) * K * 4, stream);
    const bool predicted2 = predicted && T <= kPrefetchMaxTokens && li + 2 < c.layers && prefetch_depth2_ranks > 0;
    if (predicted2) dev::copy_d2h(pred2_ids_h, pred2_ids_d, static_cast<std::size_t>(T) * K * 4, stream);
    if (!dev::stream_synchronize(stream)) fail("device error before routing: " + dev::last_error());
    met.routing_wait_seconds += seconds_since(tw);
    tmark("host:routed", li, nullptr);
    if (prefetch_errors.load() != 0) fail("asynchronous expert read failed");
    if (subst) substitute_routes(li);
    if (profile) {
        if (pred_by_layer.size() != static_cast<std::size_t>(c.layers)) pred_by_layer.assign(static_cast<std::size_t>(c.layers), {});
        auto& pr = pred_by_layer[static_cast<std::size_t>(li)];
        if (!pr.empty() && static_cast<int>(pr.size()) == T * K) {
            for (int m = 0; m < T; ++m)
                for (int q = 0; q < K && q < 16; ++q) {
                    bool hit = false;
                    for (int k = 0; k < K; ++k) hit = hit || route_ids_h[m * K + k] == pr[static_cast<std::size_t>(m * K + q)];
                    met.pred_rank_hits[q] += hit ? 1U : 0U;
                    ++met.pred_rank_total[q];
                }
            for (int m = 0; m < T; ++m)
                for (int k = 0; k < K; ++k) {
                    const int e = route_ids_h[m * K + k];
                    bool hit = false;
                    for (int q = 0; q < K; ++q) hit = hit || pr[static_cast<std::size_t>(m * K + q)] == e;
                    met.pred_hits += hit ? 1U : 0U;
                    ++met.pred_total;
                }
        }
        pr.clear();
        if (predicted) pred_by_layer[static_cast<std::size_t>(li + 1)].assign(pred_ids_h, pred_ids_h + T * K);
    }
    // entries grouped by expert, experts in id order, entries in (token, k) order
    std::vector<int> count(static_cast<std::size_t>(E), 0);
    for (int i = 0; i < T * K; ++i) {
        const int e = route_ids_h[i];
        if (e < 0 || e >= E) fail("router produced an invalid expert id");
        ++count[static_cast<std::size_t>(e)];
    }
    std::vector<int> unique;
    for (int e = 0; e < E; ++e) if (count[static_cast<std::size_t>(e)] > 0) unique.push_back(e);
    if (T >= 96 && prefetch_enabled) {
        // Prefill touches (nearly) every expert of every layer. Keep this
        // layer's experts most recent in the RAM tier, then stream the next
        // layer's experts from NVMe in the background while this one computes.
        for (const int e : unique) {
            const int rs = ram_lru.find(static_cast<std::int64_t>(li) * E + e);
            if (rs >= 0) ram_lru.touch(rs);
        }
        if (li + 1 < c.layers) {
            std::vector<int> all(static_cast<std::size_t>(E));
            for (int e = 0; e < E; ++e) all[static_cast<std::size_t>(e)] = e;
            prefetch_experts(li + 1, all.data(), E, E, 0, E);
        }
    }
    std::vector<std::vector<int>> members(static_cast<std::size_t>(E));
    for (int i = 0; i < T * K; ++i) members[static_cast<std::size_t>(route_ids_h[i])].push_back(i);
    // Deterministic batches: expert-id order, bounded by resident slots and
    // the per-batch entry capacity.
    const std::size_t stream_slots = vram_slots - resident_capacity;
    const std::size_t max_batch_experts =
        std::min<std::size_t>(stream_slots > 2 ? stream_slots - 2 : 1, static_cast<std::size_t>(max_groups));
    std::size_t u = 0;
    std::vector<int> slot_of, uploaded;
    while (u < unique.size()) {
        std::vector<int> batch;
        int entries = 0;
        while (u < unique.size() && batch.size() < max_batch_experts &&
               entries + count[static_cast<std::size_t>(unique[u])] <= moe_cap) {
            entries += count[static_cast<std::size_t>(unique[u])];
            batch.push_back(unique[u++]);
        }
        if (batch.empty()) fail("routed batch capacity is too small");
        const auto tr = Clock::now();
        ensure_experts_resident(li, batch, slot_of, uploaded);
        met.resolve_seconds += seconds_since(tr);
        tmark("host:resolved", li, nullptr);
        tmark("demand-up done", li, dstream);
        prof_mark(2);
        // Group order: experts already resident first (they compute while the
        // demand uploads are in flight), then demand uploads in arrival order.
        // Entry numbering follows this order; the final reduction sums in
        // routing-slot order, so the result does not depend on it.
        const auto G = batch.size();
        std::vector<std::uint8_t> is_uploaded(G, 0U);
        for (const int i : uploaded) is_uploaded[static_cast<std::size_t>(i)] = 1U;
        std::vector<int> order;
        order.reserve(G);
        for (std::size_t g = 0; g < G; ++g) if (is_uploaded[g] == 0U) order.push_back(static_cast<int>(g));
        const int ready_groups = static_cast<int>(order.size());
        for (const int i : uploaded) order.push_back(i);
        std::fill(entry_of_h, entry_of_h + static_cast<std::size_t>(T) * K, -1);
        int at = 0;
        for (std::size_t q = 0; q < G; ++q) {
            const auto g = static_cast<std::size_t>(order[q]);
            const auto& rec = experts[static_cast<std::size_t>(li) * E + static_cast<std::size_t>(batch[g])];
            const std::uint8_t* base = vram_arena + static_cast<std::size_t>(slot_of[g]) * vram_slot_bytes;
            const std::uint8_t* sc = base + ram_slot_bytes + 48U + exc_slot_bytes;
            dev::ExpertSlot slot{};
            slot.gate_weight = base + rec.dev_w[0];
            slot.up_weight = base + rec.dev_w[1];
            slot.down_weight = base + rec.dev_w[2];
            slot.gate_scale = sc;
            slot.up_scale = sc + scale_bytes[0];
            slot.down_scale = sc + scale_bytes[0] + scale_bytes[1];
            slot.gate_global = rec.global[0];
            slot.up_global = rec.global[1];
            slot.down_global = rec.global[2];
            slots_h[q] = slot;
            gbeg_h[q] = at;
            for (const int idx : members[static_cast<std::size_t>(batch[g])]) {
                tok_h[at] = idx / K;
                rw_h[at] = route_w_h[idx];
                entry_of_h[idx] = at;
                ++at;
            }
        }
        gbeg_h[G] = at;
        const auto align16 = [](std::size_t v) { return (v + 15U) & ~static_cast<std::size_t>(15U); };
        const std::size_t o_slots = 0;
        const std::size_t o_gbeg = align16(o_slots + G * sizeof(dev::ExpertSlot));
        const std::size_t o_tok = align16(o_gbeg + (G + 1) * 4);
        const std::size_t o_rw = align16(o_tok + static_cast<std::size_t>(at) * 4);
        const std::size_t o_entry = align16(o_rw + static_cast<std::size_t>(at) * 4);
        const std::size_t table_bytes = o_entry + static_cast<std::size_t>(T) * K * 4;
        std::memcpy(table_h + o_slots, slots_h, G * sizeof(dev::ExpertSlot));
        std::memcpy(table_h + o_gbeg, gbeg_h, (G + 1) * 4);
        std::memcpy(table_h + o_tok, tok_h, static_cast<std::size_t>(at) * 4);
        std::memcpy(table_h + o_rw, rw_h, static_cast<std::size_t>(at) * 4);
        std::memcpy(table_h + o_entry, entry_of_h, static_cast<std::size_t>(T) * K * 4);
        if (table_bytes <= 3840U) {
            // Small (decode) tables go through kernel parameters: no copy
            // engine on the critical path, nothing queued behind uploads.
            dev::write_words(reinterpret_cast<const std::uint32_t*>(table_h), static_cast<int>(table_bytes / 4), table_d,
                             stream);
        } else {
            dev::copy_h2d(table_d, table_h, table_bytes, stream);
        }
        const auto* slots_t = reinterpret_cast<const dev::ExpertSlot*>(table_d + o_slots);
        const auto* gbeg_t = reinterpret_cast<const int*>(table_d + o_gbeg);
        const auto* tok_t = reinterpret_cast<const int*>(table_d + o_tok);
        const auto* rw_t = reinterpret_cast<const float*>(table_d + o_rw);
        const auto* entry_t = reinterpret_cast<const int*>(table_d + o_entry);
        tmark("moe+", li, stream);
        const bool split = T <= kPrefetchMaxTokens;
        if (split) {
            for (int q = 0; q < ready_groups; ++q)
                dev::stream_wait_event(stream, vram_ready[static_cast<std::size_t>(slot_of[static_cast<std::size_t>(order[static_cast<std::size_t>(q)])])]);
            // `entries` passed per launch is the launched groups' own count: it
            // selects the kernel shape (per-token GEMV vs tiled).
            dev::moe_experts(slots_t, gbeg_t, 0, ready_groups, tok_t, rw_t, gbeg_h[ready_groups] - gbeg_h[0], moe_x, D,
                             h_scratch, partial, D, I, stream);
            for (std::size_t q = static_cast<std::size_t>(ready_groups); q < G; ++q) {
                dev::stream_wait_event(stream, vram_ready[static_cast<std::size_t>(slot_of[static_cast<std::size_t>(order[q])])]);
                dev::moe_experts(slots_t, gbeg_t, static_cast<int>(q), 1, tok_t, rw_t, gbeg_h[q + 1] - gbeg_h[q], moe_x, D,
                                 h_scratch, partial, D, I, stream);
            }
        } else {
            for (std::size_t g = 0; g < G; ++g) dev::stream_wait_event(stream, vram_ready[static_cast<std::size_t>(slot_of[g])]);
            dev::moe_experts(slots_t, gbeg_t, 0, static_cast<int>(G), tok_t, rw_t, at, moe_x, D, h_scratch, partial, D, I,
                             stream);
        }
        dev::moe_reduce(partial, entry_t, T, K, D, moe_out, stream);
        for (const int s : slot_of) {
            dev::event_record(vram_used[static_cast<std::size_t>(s)], stream);
            vram_used_valid[static_cast<std::size_t>(s)] = 1U;
        }
        prof_mark(3);
        tmark("moe-", li, stream);
        if (u < unique.size() && !dev::stream_synchronize(stream))
            fail("device error in routed experts: " + dev::last_error());
    }
    if (trace != nullptr && T == 1) {
        std::fprintf(trace, "%d", li);
        for (int k = 0; k < K; ++k) std::fprintf(trace, " %d", route_ids_h[k]);
        std::fprintf(trace, "\n");
    }
    if (predicted && prefetch_enabled) {
        // Speculative uploads queue behind this layer's demand uploads so they
        // never share the link with the critical path.
        dev::event_record(demand_done, dstream);
        dev::stream_wait_event(xstream, demand_done);
        // Decode: confident ranks also go to VRAM. Short prefill: the union of
        // every token's predictions is streamed into RAM only.
        if (T <= kPrefetchMaxTokens)
            prefetch_experts(li + 1, pred_ids_h, T * K, prefetch_ram_ranks, prefetch_vram_ranks);
        else
            prefetch_experts(li + 1, pred_ids_h, T * K, K, 0);
    }
    if (predicted2 && prefetch_enabled) prefetch_experts(li + 2, pred2_ids_h, T * K, prefetch_depth2_ranks, 0);
    tmark("host:prefetched", li, nullptr);
    tmark("prefetch-up done", li, xstream);
    dev::hc_combine(hidden, moe_out, mlp_inj, T, D, HC, stream);
}

void Qwen4ExpRuntime::Impl::forward_pass(std::span<const std::uint32_t> tokens, bool want_logits) {
    std::size_t done = 0;
    while (done < tokens.size()) {
        const auto Tp = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(P), tokens.size() - done));
        const auto pass = tokens.subspan(done, static_cast<std::size_t>(Tp));
        pass_tokens = Tp;
        const auto base = seq.size();
        if (base + static_cast<std::size_t>(Tp) > max_ctx)
            fail("context limit reached (" + std::to_string(max_ctx) + " tokens)");
        // input embeddings (raw BF16 rows; widened and replicated on device)
        for (int c0 = 0; c0 < Tp; c0 += S) {
            const int M = std::min(S, Tp - c0);
            for (int m = 0; m < M; ++m) {
                const auto t = pass[static_cast<std::size_t>(c0 + m)];
                if (t >= static_cast<std::uint32_t>(V)) fail("token id out of range");
                pread_all(fds[static_cast<std::size_t>(embed.shard)], emb_rows_h + static_cast<std::size_t>(m) * D,
                          static_cast<std::uint64_t>(D) * 2, embed.offset + static_cast<std::uint64_t>(t) * D * 2);
            }
            dev::copy_h2d(emb_rows_d, emb_rows_h, static_cast<std::size_t>(M) * D * 2, stream);
            dev::bf16_rows_to_f32(emb_rows_d, hidden + static_cast<std::size_t>(c0) * HCD, M, D, HC, stream);
            if (!dev::stream_synchronize(stream)) fail("embedding upload: " + dev::last_error());
        }
        ple_prepare_rows(pass, base);
        for (auto& s : expert_score) s *= 0.9F;
        if (timeline) {
            dev::stream_synchronize(stream);
            if (tl_base_ev == nullptr) tl_base_ev = dev::event_create();
            dev::event_record(tl_base_ev, stream);
            dev::stream_synchronize(stream);
            tl_base = Clock::now();
            marks.clear();
            mark_used = 0;
        }
        for (int li = 0; li < c.layers; ++li) {
            for (int c0 = 0; c0 < Tp; c0 += S)
                run_layer_chunk(li, c0, std::min(S, Tp - c0), static_cast<int>(base) + c0, pass);
            run_moe(li, Tp);
        }
        seq.insert(seq.end(), pass.begin(), pass.end());
        done += static_cast<std::size_t>(Tp);
        if (want_logits && done == tokens.size()) {
            hc_read(final_hc, hidden + static_cast<std::size_t>(Tp - 1) * HCD, 1, mixed, nullptr);
            dev::linear(lm_head, mixed, D, logits, V, 1, false, stream);
            dev::copy_d2h(logits_h, logits, static_cast<std::size_t>(V) * 4, stream);
            prof_mark(4);
        }
        if (!dev::stream_synchronize(stream)) fail("device error in forward pass: " + dev::last_error());
        prof_collect();
        if (timeline && Tp == 1) {
            dev::stream_synchronize(xstream);
            dev::stream_synchronize(dstream);
            std::FILE* f = std::fopen("/tmp/q4timeline.txt", "a");
            std::fprintf(f, "=== step\n");
            for (auto& mk : marks) {
                double ms = mk.host_ms;
                if (mk.ev != nullptr) ms = dev::event_elapsed_ms(tl_base_ev, mk.ev);
                std::fprintf(f, "%8.3f %2d %s%s\n", ms, mk.layer, mk.ev != nullptr ? "gpu:" : "", mk.what.c_str());
            }
            std::fclose(f);
        }
    }
}

// --------------------------------------------------------------- public --
Qwen4ExpRuntime::Qwen4ExpRuntime() : impl_(std::make_unique<Impl>()) {}
Qwen4ExpRuntime::~Qwen4ExpRuntime() = default;

ValidationResult Qwen4ExpRuntime::initialize(const std::string& model_directory,
                                             const Qwen4ExpRuntimeConfig& config) {
    ValidationResult result;
    impl_ = std::make_unique<Impl>();
    auto& m = *impl_;
    try {
        m.cfg = config;
        m.dir = model_directory;
        if (!dev::available()) fail("this build has no CUDA backend; Qwen4-Exp runs only on the GPU");
        std::string error;
        if (!dev::initialize(config.device, error)) fail(error);
        m.c = parse_config(model_directory);
        auto& c = m.c;
        m.D = c.hidden; m.HC = c.hc_count; m.HCD = m.D * m.HC; m.R = c.hc_lowrank;
        m.E = c.experts; m.K = c.top_k; m.I = c.moe_inter; m.SI = c.shared_inter; m.V = c.vocab;
        m.Hq = c.heads; m.Hkv = c.kv_heads; m.hd = c.head_dim;
        m.rot = static_cast<int>(c.head_dim * c.partial_rotary);
        m.lk = c.lin_k_heads; m.lv = c.lin_v_heads; m.ldk = c.lin_k_dim; m.ldv = c.lin_v_dim;
        m.key_dim = m.lk * m.ldk; m.value_dim = m.lv * m.ldv; m.conv_dim = 2 * m.key_dim + m.value_dim;
        m.idx_n = c.idx_heads; m.idx_d = c.idx_dim; m.idx_ratio = c.idx_ratio;
        m.idx_topk = c.idx_budget / c.idx_ratio;
        m.sel_stride = c.idx_budget + c.idx_ratio - 1;
        m.eps = static_cast<float>(c.rms_eps);
        m.ple_layer = c.ple_layer_ids.empty() ? -1 : c.ple_layer_ids.front() - 1;
        if (m.ple_layer >= 0 && c.layer_types[static_cast<std::size_t>(m.ple_layer)] != "linear_attention")
            fail("PLE is only defined on linear-attention layers");
        m.max_ctx = std::max<std::uint32_t>(config.maximum_context_tokens, 16U);
        m.P = static_cast<int>(config.prefill_pass_tokens == 0 ? 2048U : config.prefill_pass_tokens);
        m.P = std::max(1, std::min<int>(m.P, static_cast<int>(m.max_ctx)));
        m.S = static_cast<int>(std::max<std::uint32_t>(1U, std::min<std::uint32_t>(config.prefill_chunk_tokens,
                                                                                     static_cast<std::uint32_t>(m.P))));
        m.profile = std::getenv("STRATA_QWEN4EXP_PROFILE") != nullptr;
        m.timeline = std::getenv("STRATA_QWEN4EXP_TIMELINE") != nullptr;
        m.pool = std::make_unique<ThreadPool>(std::max(1U, config.io_threads));
        m.sampler.seed(config.sampling_seed);
        m.stream = dev::stream_create_priority(5);
        m.xstream = dev::stream_create_priority(0);
        m.dstream = dev::stream_create_priority(5);
        m.dkstream = dev::stream_create_priority(5);
        m.xkstream = dev::stream_create_priority(0);
        if (m.stream == nullptr || m.xstream == nullptr || m.dstream == nullptr || m.dkstream == nullptr ||
            m.xkstream == nullptr) fail("cannot create a CUDA stream: " + dev::last_error());
        m.prefetch_enabled = std::getenv("STRATA_QWEN4EXP_NO_PREFETCH") == nullptr;
        if (const char* v = std::getenv("STRATA_QWEN4EXP_PREFETCH_VRAM_RANKS")) m.prefetch_vram_ranks = std::atoi(v);
        if (const char* v = std::getenv("STRATA_QWEN4EXP_PREFETCH_RAM_RANKS")) m.prefetch_ram_ranks = std::atoi(v);
        if (const char* v = std::getenv("STRATA_QWEN4EXP_PREFETCH_DEPTH2_RANKS")) m.prefetch_depth2_ranks = std::atoi(v);
        if (const char* v = std::getenv("STRATA_QWEN4EXP_TRACE")) m.trace = std::fopen(v, "w");
        if (const char* v = std::getenv("STRATA_QWEN4EXP_SUBSTITUTE")) {
            const std::string_view s(v);
            m.substitute = s == "vram" ? 1 : s == "ssd" ? 2 : s == "off" || s.empty() ? 0 : -1;
            if (m.substitute < 0) fail("STRATA_QWEN4EXP_SUBSTITUTE must be off, vram or ssd");
        }
        if (const char* v = std::getenv("STRATA_QWEN4EXP_SUB_PROTECT")) m.sub_protect = std::atoi(v);
        if (const char* v = std::getenv("STRATA_QWEN4EXP_SUB_CANDIDATES")) m.sub_cand = std::atoi(v);
        if (m.substitute != 0) {
            if (m.sub_protect < 0 || m.sub_protect > 10) fail("STRATA_QWEN4EXP_SUB_PROTECT out of range");
            if (m.sub_cand < 10 || m.sub_cand > 32) fail("STRATA_QWEN4EXP_SUB_CANDIDATES must be 10..32");
            m.log("expert substitution ON (approximate): mode " + std::string(m.substitute == 1 ? "vram" : "ssd") +
                  ", ranks < " + std::to_string(m.sub_protect) + " exact, candidates top-" + std::to_string(m.sub_cand));
        }
        // Speculative reads stay shallow in the device queue so demand reads
        // are not stuck behind them.
        unsigned prefetch_threads = 3U;
        if (const char* v = std::getenv("STRATA_QWEN4EXP_PREFETCH_THREADS")) prefetch_threads = static_cast<unsigned>(std::atoi(v));
        m.prefetch_pool = std::make_unique<ThreadPool>(std::max(1U, prefetch_threads));
        m.staging_bytes = 64ULL << 20U;
        m.staging = static_cast<std::uint8_t*>(m.palloc(m.staging_bytes, "upload staging"));

        auto tok = ModelTokenizer::load(model_directory + "/tokenizer.json");
        if (!tok.ok()) fail("tokenizer: " + tok.errors.front());
        m.tokenizer = std::move(tok.value);

        m.index_checkpoint();
        m.load_weights();
        m.allocate_state_and_buffers();
        m.setup_expert_tiers();
        m.active_metrics = &m.scratch_metrics;
        m.reset();
    } catch (const std::exception& e) {
        result.errors.emplace_back(std::string("Qwen4-Exp: ") + e.what());
    }
    return result;
}

void Qwen4ExpRuntime::reset_sequence() { impl_->reset(); }

ParseResult<std::vector<std::uint32_t>> Qwen4ExpRuntime::tokenize(const std::string& text) const {
    return impl_->tokenizer.encode(text);
}

std::string Qwen4ExpRuntime::detokenize(std::span<const std::uint32_t> tokens) const {
    auto r = impl_->tokenizer.decode(tokens);
    return r.ok() ? r.value : std::string();
}

ParseResult<std::vector<float>> Qwen4ExpRuntime::forward_tokens(std::span<const std::uint32_t> tokens,
                                                                Qwen4ExpRunMetrics* metrics) {
    ParseResult<std::vector<float>> result;
    auto& m = *impl_;
    Qwen4ExpRunMetrics local;
    m.active_metrics = metrics != nullptr ? metrics : &local;
    try {
        if (tokens.empty()) fail("no tokens");
        m.forward_pass(tokens, true);
        result.value.assign(m.logits_h, m.logits_h + m.V);
    } catch (const std::exception& e) {
        result.errors.emplace_back(e.what());
        m.reset();
    }
    m.active_metrics = &m.scratch_metrics;
    return result;
}

Qwen4ExpGenerationResult Qwen4ExpRuntime::generate_chat_stream(
    std::span<const ChatMessage> messages, std::uint32_t maximum_new_tokens, const SamplingOptions& sampling,
    std::span<const std::string> stop, const std::string& reasoning_effort, const TokenStreamCallback& on_token) {
    Qwen4ExpGenerationResult result;
    auto& m = *impl_;
    m.active_metrics = &result.metrics;
    try {
        std::string message;
        if (!validate_chat_messages(messages, message)) fail(message);
        if (!validate_sampling_options(sampling, message)) fail(message);
        const auto prompt_text = render_qwen4exp_chat_prompt(messages, reasoning_effort, true);
        auto encoded = m.tokenizer.encode(prompt_text);
        if (!encoded.ok()) fail("tokenizer: " + encoded.errors.front());
        result.prompt_token_ids = encoded.value;
        const auto& prompt = result.prompt_token_ids;
        result.metrics.prompt_tokens = prompt.size();
        // Exact-state continuation: the recurrent layers cannot roll back, so
        // reuse is all-or-nothing over the previously fed sequence.
        std::size_t reuse = 0;
        if (m.cfg.incremental_continuation && !m.seq.empty() && m.seq.size() < prompt.size() &&
            std::equal(m.seq.begin(), m.seq.end(), prompt.begin()))
            reuse = m.seq.size();
        if (reuse == 0) m.reset();
        result.metrics.reused_prompt_tokens = reuse;
        if (prompt.size() + 1 > m.max_ctx) fail("prompt exceeds the context limit");
        const auto t0 = Clock::now();
        m.forward_pass(std::span<const std::uint32_t>(prompt).subspan(reuse), true);
        result.metrics.prefill_tokens = prompt.size() - reuse;
        result.metrics.prefill_seconds = seconds_since(t0);

        const auto im_end = m.tokenizer.token_id("<|im_end|>");
        const auto eot = m.tokenizer.token_id("<|endoftext|>");
        const auto is_stop = [&](std::uint32_t t) {
            return (im_end >= 0 && t == static_cast<std::uint32_t>(im_end)) ||
                   (eot >= 0 && t == static_cast<std::uint32_t>(eot));
        };
        std::vector<std::uint32_t> counts(static_cast<std::size_t>(m.V), 0U);
        std::vector<std::uint32_t> history;
        std::string text;
        const auto t1 = Clock::now();
        std::mt19937_64 generator(sampling.seed);
        for (std::uint32_t produced = 0; produced < maximum_new_tokens; ++produced) {
            const SamplingHistory hist{counts, history};
            const auto sampled = sample_logits(std::span<const float>(m.logits_h, static_cast<std::size_t>(m.V)),
                                               sampling, hist, generator);
            if (!sampled.ok()) fail(sampled.errors.front());
            const auto token = sampled.token;
            result.logprobs.push_back(sampled);
            if (token < counts.size()) ++counts[token];
            history.push_back(token);
            if (is_stop(token)) {
                result.stopped = true;
                break;
            }
            result.generated_token_ids.push_back(token);
            const auto piece = m.tokenizer.decode_token(token);
            if (piece.ok()) {
                text += piece.value;
                if (on_token && !on_token(token, piece.value)) break;
            }
            bool hit = false;
            for (const auto& s : stop) {
                if (!s.empty() && text.ends_with(s)) {
                    text.erase(text.size() - s.size());
                    hit = true;
                    break;
                }
            }
            if (hit) {
                result.stopped = true;
                break;
            }
            if (produced + 1U == maximum_new_tokens) break;
            if (m.seq.size() + 1 >= m.max_ctx) break;
            const std::uint32_t next[1] = {token};
            m.forward_pass(next, true);
            ++result.metrics.decode_tokens;
        }
        result.metrics.decode_seconds = seconds_since(t1);
        result.text = std::move(text);
    } catch (const std::exception& e) {
        result.errors.emplace_back(std::string("Qwen4-Exp: ") + e.what());
        try { m.reset(); } catch (...) {}
    }
    m.active_metrics = &m.scratch_metrics;
    if (m.cfg.verbose) {
        const auto& x = result.metrics;
        std::fprintf(stderr,
                     "[qwen4exp] prompt %llu (reused %llu) prefill %.2fs (%.1f tok/s) | decode %llu in %.2fs (%.2f tok/s)"
                     " | experts %llu req: vram %llu ram %llu ssd %llu (%.2f GiB, %.2fs)\n",
                     static_cast<unsigned long long>(x.prompt_tokens),
                     static_cast<unsigned long long>(x.reused_prompt_tokens), x.prefill_seconds,
                     x.prefill_seconds > 0 ? static_cast<double>(x.prefill_tokens) / x.prefill_seconds : 0.0,
                     static_cast<unsigned long long>(x.decode_tokens), x.decode_seconds,
                     x.decode_seconds > 0 ? static_cast<double>(x.decode_tokens) / x.decode_seconds : 0.0,
                     static_cast<unsigned long long>(x.expert_requests), static_cast<unsigned long long>(x.vram_hits),
                     static_cast<unsigned long long>(x.ram_hits), static_cast<unsigned long long>(x.ssd_reads),
                     static_cast<double>(x.ssd_bytes) / static_cast<double>(1ULL << 30U), x.ssd_seconds);
    }
    return result;
}

// Reproduces chat_template.jinja for text-only messages without tools.
std::string render_qwen4exp_chat_prompt(std::span<const ChatMessage> messages,
                                        const std::string& reasoning_effort, bool enable_thinking) {
    const auto trim = [](std::string_view s) {
        const auto ws = [](char ch) { return ch == ' ' || ch == '\n' || ch == '\t' || ch == '\r'; };
        while (!s.empty() && ws(s.front())) s.remove_prefix(1);
        while (!s.empty() && ws(s.back())) s.remove_suffix(1);
        return std::string(s);
    };
    std::string instructions;
    if (enable_thinking) {
        const std::string effort = reasoning_effort.empty() ? "xhigh" : reasoning_effort;
        if (effort == "xhigh")
            instructions = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
                           "assumptions, consider plausible alternatives, and prioritize correctness, consistency, "
                           "and clarity in the final answer.";
        else if (effort == "low")
            instructions = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to "
                           "the conclusion without unnecessary elaboration.";
        else if (effort != "medium")
            throw std::runtime_error("Unexpected reasoning effort " + effort +
                                     ". Supported types are xhigh (default), medium, and low.");
    }
    std::string out;
    std::size_t first = 0;
    if (!messages.empty() && messages[0].role == ChatRole::System) {
        const auto content = trim(messages[0].content);
        if (!content.empty())
            out += "<|im_start|>system\n" + (instructions.empty() ? std::string() : instructions + "\n\n") + content +
                   "<|im_end|>\n";
        else if (!instructions.empty())
            out += "<|im_start|>system\n" + instructions + "<|im_end|>\n";
        first = 1;
    } else if (!instructions.empty()) {
        out += "<|im_start|>system\n" + instructions + "<|im_end|>\n";
    }
    for (std::size_t i = first; i < messages.size(); ++i) {
        const auto& msg = messages[i];
        const auto content = trim(msg.content);
        switch (msg.role) {
        case ChatRole::System:
            throw std::runtime_error("System message must be at the beginning.");
        case ChatRole::User:
            out += "<|im_start|>user\n" + content + "<|im_end|>\n";
            break;
        case ChatRole::Assistant: {
            // Strata carries reasoning inline; split it back out so the
            // template's <think> block is rebuilt exactly.
            std::string reasoning, answer = content;
            const auto close = content.find("</think>");
            if (close != std::string::npos) {
                auto open = content.find("<think>");
                const auto rs = open == std::string::npos ? 0 : open + 7;
                reasoning = trim(std::string_view(content).substr(rs, close - rs));
                answer = trim(std::string_view(content).substr(close + 8));
            }
            out += "<|im_start|>assistant\n<think>\n" + reasoning + "\n</think>\n\n" + answer + "<|im_end|>\n";
            break;
        }
        case ChatRole::Tool: {
            const bool prev_tool = i > first && messages[i - 1].role == ChatRole::Tool;
            if (!prev_tool) out += "<|im_start|>user";
            out += "\n<tool_response>\n" + content + "\n</tool_response>";
            const bool next_tool = i + 1 < messages.size() && messages[i + 1].role == ChatRole::Tool;
            if (!next_tool) out += "<|im_end|>\n";
            break;
        }
        }
    }
    out += "<|im_start|>assistant\n";
    out += enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
    return out;
}

}  // namespace strata
