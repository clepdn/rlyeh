#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace strata::inkling2 {

inline constexpr int kAttentionVisits = 48;
inline constexpr int kAttentionEmbedding = 2304;
inline constexpr int kAttentionHeads = 24;
inline constexpr int kAttentionKvHeads = 8;
inline constexpr int kAttentionHeadSize = 128;
inline constexpr int kAttentionRelative = 16;
inline constexpr int kAttentionExtent = 1024;

// Device pointers to native GGUF payloads of ONE physical block. Norm weights
// are shared (same pointer) across Q/K/V on SWA layers. Dynamic taps are null
// on SWA layers and required on full layers. No allocation or upload of weights
// is done here: loop visits can reuse the same weight views.
struct AttentionWeights {
    const float* q_norm{};
    const float* k_norm{};
    const float* v_norm{};
    const void* q{};      // Q8_0 [3072, 2304]
    const void* k{};      // Q8_0 [1024, 2304]
    const void* v{};      // Q8_0 [1024, 2304]
    const void* rel{};    // Q8_0 [384, 2304]
    const void* gate{};   // Q8_0 [3072, 2304]
    const void* output{}; // Q8_0 [2304, 3072]
    const std::uint16_t* sink{};  // BF16 [24, 2304]
    const std::uint16_t* k_dynamic{}; // BF16 [32, 2304]
    const std::uint16_t* v_dynamic{};
    const float* k_conv{};    // [1024, 4], oldest tap first
    const float* v_conv{};
    const float* post_conv{}; // [2304, 4]
    const float* q_clip{};    // [24, 128]
    const float* rel_clip{};  // [24, 16]
    const float* rel_bias{};  // [1024, 16]
};

struct AttentionInputs {
    const float* q{};
    const float* k{};
    const float* v{};
};

// Optional borrowed device views for equivalence tests. Read these on the same
// stream before the next forward call. All contiguous and token-major.
struct AttentionTrace {
    const float* q{};    // [tokens, 24, 128], Qcur after tau
    const float* k{};    // [tokens, 8, 128], Kcur before FP16 rounding
    const float* v{};    // [tokens, 8, 128], Vcur before FP16 rounding
    const float* rel{};  // [tokens, 24, 16], Rcur after tau
    // kq_b at distance d is bias[t,h,min(d,1024)] (negative d -> 1024).
    const float* bias{}; // [tokens, 24, 1025], includes negative sink logit
    const float* value_mix{}; // [tokens, 24, 128], before the gate
    // Physical FP16 slots for this visit, [cache_slots, 8, 128]. Unwritten
    // slots are undefined. Token p maps to slot p % cache_slots.
    const std::uint16_t* keys{};
    const std::uint16_t* values{};
    int cache_slots{};
    // This visit's FP32 short-conv history after the call, [2*1024 + 2304, 3].
    const float* history{};
};

// One-token forwards use fused decode kernels (Optimized) or the original
// launch sequence (Reference, kept for bit-exact equivalence tests). Both
// produce bit-identical outputs, traces, KV and history.
enum class AttentionDecodePath { Optimized, Reference };

// Mini, one sequence, one device/stream. Owns FP16 KV and FP32 short-conv
// history per logical visit, plus a workspace shared by the 48 visits. It does
// not own the caller's stream; keep it alive through destruction. Not thread
// safe. Select the device before initialize, forward, reset and destruction.
class Inkling2Attention {
public:
    explicit Inkling2Attention(AttentionDecodePath decode = AttentionDecodePath::Optimized) : decode_(decode) {}
    ~Inkling2Attention();
    Inkling2Attention(const Inkling2Attention&) = delete;
    Inkling2Attention& operator=(const Inkling2Attention&) = delete;

    [[nodiscard]] static bool cuda_available() noexcept;
    // Context capacity in tokens; max_chunk bounds prefill scratch footprint.
    // stream is a cudaStream_t, or nullptr for the default stream.
    [[nodiscard]] bool initialize(int context, int max_chunk, void* stream, std::string& error);
    [[nodiscard]] bool reset(std::string& error);

    // Inputs are post-residual-mix and post-loop-control, but before norms.
    // Each is a device FP32 [tokens, 2304]; identical inputs may alias each
    // other. output (attn_out, before residual addition) is device FP32
    // [tokens, 2304] and must not alias the inputs or weights. Positions for
    // each visit must start at 0 after initialize/reset and be contiguous;
    // visit = 0..47 in execution order, NOT physical block index.
    // Async: keep buffers alive and synchronize the stream to check completion.
    // If a launch fails after enqueueing work, reset before reusing the state.
    [[nodiscard]] bool forward(int visit, int position, int tokens,
                               const AttentionWeights& weights, AttentionInputs inputs,
                               float* output, std::string& error, AttentionTrace* trace = nullptr);

    // Host copy of everything this object carries across tokens: the FP16 K/V
    // of every visit, the short-conv history of every visit, and the position
    // counters. Used by the runtime's prompt-boundary snapshots, which let a
    // later request restart from the end of an earlier prompt instead of
    // prefilling it again.
    //
    // The size depends on how many positions the sequence has consumed. A
    // full-attention visit never wraps, so only its consumed rows are worth
    // copying: at a 128k context a whole ring is 4 GiB and 50k tokens are
    // 1.6 GiB. A sliding-window visit is a ring whose live slots are the whole
    // ring, so those are copied whole. state_bytes(position) is the exact size
    // for a sequence at `position`, and save/restore require that size.
    [[nodiscard]] std::size_t state_bytes(int position) const noexcept;
    [[nodiscard]] bool save_state(std::span<std::byte> out, int position, std::string& error) const;
    [[nodiscard]] bool restore_state(std::span<const std::byte> in, int position,
                                     std::string& error);

private:
    struct State;
    State* state_{};
    AttentionDecodePath decode_;
};

}  // namespace strata::inkling2
