#pragma once

#include "strata/models/inkling2/inkling2_attention.hpp"
#include "strata/models/inkling2/inkling2_moe.hpp"
#include "strata/engine/expert_frequency.hpp"
#include "strata/models/inkling2/inkling2_runtime.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace strata::inkling2 {

// Decode handshake between the GPU and the CPU expert workers, in mapped
// pinned memory. Per MoE visit the GPU writes the routes it did not find in
// VRAM, the normed input and finally `request` (a fresh sequence number); the
// workers compute those routes' down projections into `out` (in list order)
// and release `reply` = request. The GPU waits for the reply before combining.
struct alignas(64) CpuMailbox {
    std::uint32_t request;
    std::uint32_t layer;
    std::uint32_t count;
    std::uint32_t reserved;
    std::int32_t rank[kMoeTop];
    std::int32_t expert[kMoeTop];
    alignas(64) float x[kMoeHidden];
    alignas(64) std::uint32_t reply;
    alignas(64) float out[kMoeTop][kMoeHidden];
};

struct ControllerWeights {
    const float* down{};
    const float* gain{};
    const float* forget{};
};

struct LayerWeights {
    AttentionWeights attention;
    MoeRouterWeights router;
    MoeExpertAccess experts;
    std::size_t gate_up_bytes{};  // one expert's matrix, original layout
    std::size_t down_bytes{};
    std::array<ControllerWeights, 4> control;  // Q, K, V, FFN
    const float* attn_query{};
    const float* ffn_query{};
    const float* ffn_norm{};
    const float* ffn_conv{};
    bool sliding{};
};

struct RuntimeWeights {
    const void* embedding{};
    const void* output{};
    const float* embedding_norm{};
    const float* output_norm{};
    const float* output_query{};
    const float* loop_query{};
    const float* loop_kv_query{};
    std::array<LayerWeights, 24> layer;
    std::array<int, kAttentionVisits> physical;
    int core_begin{};
    int core_end{};
    int core_loops{};
    int residual_block_size{};
    int vocab{};
    float eps{};
    float softcap{};
    float beta{};
    float linear_beta{};
};

class RuntimeDevice {
public:
    RuntimeDevice();
    ~RuntimeDevice();
    RuntimeDevice(const RuntimeDevice&) = delete;
    RuntimeDevice& operator=(const RuntimeDevice&) = delete;

    [[nodiscard]] static int count() noexcept;
    [[nodiscard]] bool initialize(RuntimeOptions& options, std::uint64_t spine_bytes, std::string& error);
    // Weight bytes stay in their original GGUF representation. S5 reads the
    // host allocations through CUDA's mapped addresses, not a staging tier.
    [[nodiscard]] void* save_weight(const void* source, std::size_t bytes, bool mapped,
                                    std::string& error, bool expert = true);
    // After every weight is saved: size and allocate the VRAM expert cache
    // (record class 0 = NVFP4 blocks, 1 = Q5_K/Q8_0 blocks) and point every
    // expert at its mapped pinned copy. `slots` receives the slot counts.
    [[nodiscard]] bool configure_experts(const RuntimeWeights& w, const RuntimeOptions& options,
                                         std::array<std::size_t, 2>& slots, std::string& error);
    // idle: no promotion copy is in flight (finished copies are activated).
    [[nodiscard]] bool promotions_idle(bool& idle, std::string& error);
    // Between forwards, with promotions_idle(): victims stop being read from
    // the next forward on; promoted experts are copied on a side stream and
    // used once their copy has completed.
    [[nodiscard]] bool promote(const RuntimeWeights& w, std::span<const ExpertPromotion> promotions,
                               std::string& error);
    // Hybrid decode: one-token forwards hand non-resident routes to the CPU
    // workers through mailbox(). mapped_experts() are the pinned records.
    [[nodiscard]] CpuMailbox* mailbox() noexcept;
    [[nodiscard]] std::span<const MoeExpert> mapped_experts() const noexcept;
    void set_hybrid(bool enabled) noexcept;
    // Blocks until the promotion copies in flight have completed.
    [[nodiscard]] bool wait_promotions(std::string& error);
    // Whether (layer, expert) is currently read from VRAM.
    [[nodiscard]] bool vram_resident(int layer, int expert) const noexcept;
    [[nodiscard]] bool reset(std::string& error);
    // Host copy of everything this sequence carries between tokens: the
    // attention rings and short-conv histories and the FFN post-conv history.
    // Reinstating it puts the sequence back exactly at the position it had when
    // it was saved, which is what lets the executor restart from the end of an
    // earlier request's prompt instead of prefilling it again.
    // The size depends on the position: the full-attention visits contribute
    // only their consumed rows, so sequence_state_bytes() for the runtime's
    // current position is what save_sequence() writes.
    [[nodiscard]] std::size_t sequence_state_bytes() const noexcept;
    [[nodiscard]] std::size_t sequence_state_bytes(int position) const noexcept;
    [[nodiscard]] bool save_sequence(std::span<std::byte> out, std::string& error);
    [[nodiscard]] bool restore_sequence(std::span<const std::byte> in, int position,
                                        std::string& error);
    [[nodiscard]] bool forward(const RuntimeWeights& w, int position,
                               std::span<const std::uint32_t> tokens, std::span<float> logits,
                               const ResidualTrace& trace, std::string& error);
    // Visit-major page: every visit runs over all `tokens` (<= the configured
    // prefill span, a whole number of chunks) before the next visit starts, so
    // the grouped expert projection reads one record per visit per page. The
    // attention, loop-message and controller work is still issued per chunk.
    // Bit-identical to `forward` over the same page split into chunks.
    [[nodiscard]] bool forward_span(const RuntimeWeights& w, int position,
                                    std::span<const std::uint32_t> tokens, std::span<float> logits,
                                    const ResidualTrace& trace, std::string& error);
    [[nodiscard]] RuntimeProfile profile() const noexcept;
    void clear_timings() noexcept;
    [[nodiscard]] std::span<const std::int32_t> last_routes(int& tokens) const noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace strata::inkling2
