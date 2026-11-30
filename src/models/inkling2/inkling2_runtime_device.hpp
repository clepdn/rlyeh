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
    // One entry per route the CPU computes. `route` is the flat token * kMoeTop
    // + rank row of moe.down, `token` names the row of `x` the route's input
    // comes from, so one request serves a whole batched decode step.
    std::int32_t route[kMoeMaxRoutes];
    std::int32_t expert[kMoeMaxRoutes];
    std::int32_t token[kMoeMaxRoutes];
    alignas(64) float x[kAttentionDecodeRows][kMoeHidden];
    alignas(64) std::uint32_t reply;
    alignas(64) float out[kMoeMaxRoutes][kMoeHidden];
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
    // `spine_bytes` are the native non-expert weights, `expert_bytes` every
    // routed expert record. Both come from the validated checkpoint before
    // anything is uploaded, which is what lets the admission loop decide whether
    // the whole expert set fits in VRAM (RuntimeOptions::vram_experts).
    [[nodiscard]] bool initialize(RuntimeOptions& options, std::uint64_t spine_bytes,
                                  std::uint64_t expert_bytes, std::string& error);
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
    // Arena slots per record class that a prefill page can borrow as its staging
    // ring (RuntimeOptions::staging_gib). Zero when staging is off. They are the
    // highest-indexed slots of each class, so the caller hands them to and takes
    // them back from ExpertFrequencyCache::reserve_slots/release_slots.
    [[nodiscard]] std::array<std::size_t, 2> staged_slots() const noexcept;
    // Start a prefill page that owns the ring: from here until end_staging() the
    // borrowed slots hold this page's staged records and must stay out of the
    // cache. `drop_slots` first, with what reserve_slots() reported.
    [[nodiscard]] bool begin_staging(std::string& error);
    void end_staging() noexcept;
    // Stop reading these experts from VRAM; their slots are the ring's now.
    [[nodiscard]] bool drop_slots(std::span<const ExpertSlotRelease> released, std::string& error);
    // Whether (layer, expert) is currently read from VRAM.
    [[nodiscard]] bool vram_resident(int layer, int expert) const noexcept;
    // Whether the whole expert record set lives in VRAM (all-VRAM mode), in
    // which case every expert is resident, there are no slots to promote into
    // and the CPU workers must stay off.
    [[nodiscard]] bool vram_experts() const noexcept;
    [[nodiscard]] bool reset(std::string& error);
    // Reset one sequence of a multi-sequence device (RuntimeOptions::sequences),
    // leaving every other sequence's KV rings, short-conv histories and position
    // untouched. The stream is drained first, so a hybrid CPU-expert request of
    // another sequence has already been collected.
    [[nodiscard]] bool reset(int sequence, std::string& error);
    // Report the sequence capacity this device was initialized with.
    [[nodiscard]] int sequences() const noexcept;
    // Report the next position of one sequence (the tokens it has consumed).
    [[nodiscard]] int position(int sequence) const noexcept;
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
    [[nodiscard]] std::size_t sequence_state_bytes(int sequence, int position) const noexcept;
    [[nodiscard]] bool save_sequence(std::span<std::byte> out, std::string& error);
    [[nodiscard]] bool save_sequence(std::span<std::byte> out, int sequence, std::string& error);
    [[nodiscard]] bool restore_sequence(std::span<const std::byte> in, int position,
                                        std::string& error);
    [[nodiscard]] bool restore_sequence(std::span<const std::byte> in, int position, int sequence,
                                        std::string& error);
    // --- KV cartridges (docs/models/inkling2-cartridges.md) -----------------
    // The same state as save_sequence/restore_sequence, but written in the
    // cartridge layout of inkling2_cartridge.hpp (a span's full-attention rows,
    // its sliding window ordered by age, and the two conv histories) so it can
    // be pasted at a position other than the one it was built at.
    [[nodiscard]] bool kv4() const noexcept;
    [[nodiscard]] std::size_t cartridge_bytes(int tokens, bool rings) const noexcept;
    [[nodiscard]] bool save_cartridge(std::span<std::byte> out, int sequence, int prefix, int tokens,
                                      bool rings, std::string& error);
    [[nodiscard]] bool mount_cartridge(std::span<const std::byte> in, int sequence, int tokens, int at,
                                       bool rings, std::string& error);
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
    // One decode step for a batch of independent sequences: row i is token
    // ids[i], belonging to sequence sequences[i] at positions[i], which must be
    // that sequence's next position on this device. Rows name distinct
    // sequences, there are at most kAttentionDecodeRows of them and no more than
    // the prefill chunk, and logits holds one vocabulary row per row (row i at
    // logits[i * vocab]). Every row is projected, attended and combined with the
    // arithmetic a one-token forward of that sequence uses -- per-row positions
    // and per-sequence FFN conv histories are addressing, not arithmetic -- so a
    // row is bit-identical to the same token appended to that sequence alone.
    // The MoE routes of all rows are grouped by expert, so each expert is read
    // once per visit for the whole batch. One row for sequence 0 is forward(),
    // unchanged, and trace outputs are not available for a batch.
    // As forward(), for any one sequence of a multi-sequence device: the
    // contiguous tokens start at that sequence's next position and advance only
    // it. Sequence 0 is forward() unchanged.
    [[nodiscard]] bool forward_sequence(const RuntimeWeights& w, int sequence, int position,
                                        std::span<const std::uint32_t> tokens, std::span<float> logits,
                                        const ResidualTrace& trace, std::string& error);
    // The speculative verify step: one contiguous chunk of one sequence with the
    // target's logits at every row (`tokens * vocabulary` floats, row t at
    // logits[t * vocabulary]). Otherwise identical to forward_sequence, whose
    // path it runs, so a row keeps the bits it has in a one-token forward.
    [[nodiscard]] bool forward_verify(const RuntimeWeights& w, int sequence, int position,
                                      std::span<const std::uint32_t> tokens, std::span<float> logits,
                                      std::string& error);
    // Move one sequence's position counters back to wherever a verify's accepted
    // prefix ended. Everything else it carries is position-addressed (inkling2
    // attention rings, KV and the conv-history rings), so the rows past
    // `position` are never read and the next forward overwrites them.
    [[nodiscard]] bool rewind(int sequence, int position, std::string& error);
    [[nodiscard]] bool forward_batch(const RuntimeWeights& w, std::span<const int> positions,
                                     std::span<const int> sequences,
                                     std::span<const std::uint32_t> ids, std::span<float> logits,
                                     std::string& error);    [[nodiscard]] RuntimeProfile profile() const noexcept;
    void clear_timings() noexcept;
    [[nodiscard]] std::span<const std::int32_t> last_routes(int& tokens) const noexcept;
    // The stream every forward uses. A speculative drafter shares it so its
    // kernels are ordered with the target's without extra synchronisation.
    [[nodiscard]] void* stream() const noexcept;
    // Speculation taps (RuntimeOptions::speculation): device BF16
    // [5][rows][hidden], slot 0..2 the stream entering visits 5, 23 and 41, slot
    // 3 the final normalized hidden, slot 4 the embedding stage. Every forward
    // writes the rows it consumed, so the DSpark drafter can project them into
    // its context K/V and its Markov context. Null when speculation is off.
    [[nodiscard]] const std::uint16_t* taps() const noexcept;
    // The target's embedding stage for one token (BF16 [hidden]), which is the
    // anchor row a draft block starts from: the token has not been consumed yet,
    // so no forward has produced it.
    [[nodiscard]] bool embed_token(const RuntimeWeights& w, std::uint32_t token, std::uint16_t* out,
                                   std::string& error);
    // LoopCD (RuntimeOptions::loopcd): the reference logits z1 of the last
    // forward, one unpadded-vocabulary row per row of that forward in row order,
    // asserted against the guided weight the device applied to each row. `rows`
    // is the row count of that forward (1 for the chunked path). Both spans are
    // empty when the guidance is off, and are host staging copies valid until
    // the next forward. They exist so a test can check the capture, the head
    // pass and the combine against the CPU oracle without a second sampling path.
    [[nodiscard]] std::span<const float> first_loop_logits(int rows) const noexcept;
    [[nodiscard]] std::span<const float> loopcd_weights(int rows) const noexcept;

private:
    // The one forward implementation. Batch = false is the contiguous
    // single-sequence prefill/decode path forward() has always run; Batch = true
    // takes one row per (sequence, position) and runs the attention row form
    // with the per-sequence FFN histories.
    // `all_rows` publishes one vocabulary row per token instead of only the
    // last row: the speculative verify reads the target's choice at every
    // candidate position.
    template <bool Batch>
    [[nodiscard]] bool run_rows(const RuntimeWeights& w, int sequence, int position,
                                std::span<const std::uint32_t> ids, const int* sequences,
                                const int* row_positions, std::span<float> logits,
                                const ResidualTrace& trace, std::string& error, bool all_rows = false);

    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace strata::inkling2
