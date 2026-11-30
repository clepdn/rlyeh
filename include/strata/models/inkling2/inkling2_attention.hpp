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
// Largest sequence capacity initialize accepts. KV memory is 4 KiB per token
// per visit per sequence, so this is a validation bound, not a target.
inline constexpr int kAttentionMaxSequences = 64;
// Largest row count forward_decode accepts. One row is one token of one
// sequence, and the Q8_0 projections keep the decode accumulating order only
// up to eight rows (the batched matvec specializations).
inline constexpr int kAttentionDecodeRows = 8;
// Short-conv history slots per channel, a ring indexed by the absolute position
// (docs/models/inkling2-mtp.md, "State rollback"). Wider than a verify's row
// count plus the three positions a convolution reads back, so the rows a
// speculative rewind rejects cannot displace the taps the next forward reads;
// a power of two keeps the index a mask.
inline constexpr int kAttentionHistorySlots = 16;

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
    // slots are undefined. Token p maps to slot p % cache_slots. Null when the
    // visit uses the compressed cache, which reports keys4/values4 instead.
    const std::uint16_t* keys{};
    const std::uint16_t* values{};
    // Four-bit rotated rows for this visit, [cache_slots, 8, 72] bytes, same
    // slot mapping. See inkling2_kv4.hpp for the format; null unless the visit
    // is compressed.
    const std::uint8_t* keys4{};
    const std::uint8_t* values4{};
    int cache_slots{};
    // This visit's FP32 short-conv history after the call, [2*1024 + 2304, 3].
    const float* history{};
    // Sparse paging: the pages this call attended, ascending, as device
    // int[kAttentionDecodeRows x kKvHeads x kSparseMaxTopPages]; null when the
    // visit ran dense. page_count is how many of each KV head's entries are set,
    // and the pages are kSparsePageTokens (64) tokens each.
    const int* pages{};
    int page_count{};
};

// One-token forwards use fused decode kernels (Optimized) or the original
// launch sequence (Reference, kept for bit-exact equivalence tests). Both
// produce bit-identical outputs, traces, KV and history.
enum class AttentionDecodePath { Optimized, Reference };

// Opt-in sparse paging of the eight full-attention visits at decode
// (docs/models/inkling2-sparse.md): a decode token attends the pages of each
// full visit whose sketch matches its query (plus a sink page and a recent
// window) instead of the whole context, while the 40 sliding visits, prompt
// prefill and the Reference path stay exact. Default off: with it off nothing
// below allocates or runs.
struct AttentionSparseConfig {
    bool enabled{false};
    // Selected pages per decode row and KV head, the always-on sink and recent
    // pages included. 0 selects kSparseTopPages (125); the limit is
    // kSparseMaxTopPages (256), the most one page merge carries.
    int top_pages{};
};

// Mini, one device/stream, holding a fixed number of independent sequences.
// Owns KV (exact FP16, or four-bit for the full visits when asked) and FP32
// short-conv history per (sequence, logical visit), plus a workspace shared by
// the 48 visits and every sequence. It does not own the
// caller's stream; keep it alive through destruction. Not thread safe, but
// calls are serialized on the stream, so one object can advance several
// sequences interleaved. Select the device before initialize, forward, reset
// and destruction.
class Inkling2Attention {
public:
    explicit Inkling2Attention(AttentionDecodePath decode = AttentionDecodePath::Optimized) : decode_(decode) {}
    ~Inkling2Attention();
    Inkling2Attention(const Inkling2Attention&) = delete;
    Inkling2Attention& operator=(const Inkling2Attention&) = delete;

    [[nodiscard]] static bool cuda_available() noexcept;
    // Context capacity in tokens; max_chunk bounds prefill scratch footprint.
    // stream is a cudaStream_t, or nullptr for the default stream. This
    // overload holds one sequence. With kv4 the eight full-attention visits
    // keep their ring as four-bit rotated groups (inkling2_kv4.hpp) instead of
    // FP16; the default keeps every visit exact. `sparse` (default off) pages
    // the eight full-attention visits at decode.
    [[nodiscard]] bool initialize(int context, int max_chunk, void* stream, std::string& error,
                                  bool kv4 = false, const AttentionSparseConfig& sparse = {});
    // As above, with room for `sequences` independent sequences (1 to
    // kAttentionMaxSequences). Each sequence owns its KV rings, short-conv
    // histories and position counters, so KV memory and the cost of reset()
    // scale with this number. Sequence 0 stores exactly what the one-sequence
    // overload stores. The kv4 flag applies to every sequence, and `sparse`
    // pages the eight full-attention visits at decode (see
    // AttentionSparseConfig); it is refused, not ignored, for a context whose
    // page count exceeds the selection kernel's limit.
    [[nodiscard]] bool initialize(int context, int max_chunk, int sequences, void* stream, std::string& error,
                                  bool kv4 = false, const AttentionSparseConfig& sparse = {});
    // Reset the positions and short-conv histories of every sequence.
    [[nodiscard]] bool reset(std::string& error);
    // Reset one sequence, leaving every other sequence's state untouched.
    [[nodiscard]] bool reset(int sequence, std::string& error);

    // Inputs are post-residual-mix and post-loop-control, but before norms.
    // Each is a device FP32 [tokens, 2304]; identical inputs may alias each
    // other. output (attn_out, before residual addition) is device FP32
    // [tokens, 2304] and must not alias the inputs or weights. Positions for
    // each (sequence, visit) must start at 0 after initialize/reset and be
    // contiguous; visit = 0..47 in execution order, NOT physical block index.
    // sequence selects whose KV, history and position counter advance. Calls
    // for other sequences may interleave freely and sit at unrelated
    // positions; nothing carries over between them except the shared scratch,
    // which each call overwrites. trace views are valid for one call of one
    // sequence and point into that sequence's own KV ring and history.
    // Async: keep buffers alive and synchronize the stream to check completion.
    // If a launch fails after enqueueing work, reset before reusing the state.
    // `exact_rows` makes a multi-token call partition its keys the way a
    // one-token call at each row's own position would (the split shape of
    // `position + tokens - 1` with one query) and never take the tensor-core
    // tile, so every row keeps the bits a one-token forward of that row
    // produces. The speculative verify sets it; prefill does not, because its
    // rows are not compared against one-token forwards.
    [[nodiscard]] bool forward(int visit, int position, int tokens,
                               const AttentionWeights& weights, AttentionInputs inputs,
                               float* output, std::string& error, AttentionTrace* trace = nullptr,
                               int sequence = 0, bool exact_rows = false);

    // One visit, one token per sequence: row i is the next token of
    // sequences[i] at positions[i], which must equal that sequence's next
    // position for this visit. Rows must name distinct sequences, and there
    // are at most kAttentionDecodeRows of them. The inputs are device FP32
    // [rows, 2304] and row-major (row i starts at inputs.q + i*2304); every
    // row is projected and attended with the arithmetic a one-token forward
    // on that sequence uses, so a row is bit-identical to calling
    // forward(visit, positions[i], 1, ..., sequences[i]) on its own object.
    // output is device FP32 [rows, 2304] and must not alias the inputs or the
    // weights. trace, when given, receives one entry per row pointing into
    // that row's own KV ring and history; on an object built for the Reference
    // path the activation views are null instead, because every row reuses the
    // same workspace.
    [[nodiscard]] bool forward_decode(int visit, int rows, const int* sequences, const int* positions,
                                      const AttentionWeights& weights, AttentionInputs inputs,
                                      float* output, std::string& error, AttentionTrace* trace = nullptr);

    // Host copy of everything this object carries across tokens: the K/V of
    // every visit (FP16 rows, or four-bit rows on a compressed visit), the
    // short-conv history of every visit, and the position counters. Used by the
    // runtime's prompt-boundary snapshots, which let a later request restart
    // from the end of an earlier prompt instead of prefilling it again.
    //
    // A compressed visit stores kKv4VectorBytes per row instead of the FP16
    // row, and a snapshot carries exactly what the visit keeps.
    //
    // The size depends on how many positions the sequence has consumed. A
    // full-attention visit never wraps, so only its consumed rows are worth
    // copying: at a 128k context a whole ring is 4 GiB and 50k tokens are
    // 1.6 GiB. A sliding-window visit is a ring whose live slots are the whole
    // ring, so those are copied whole. state_bytes(position) is the exact size
    // for a sequence at `position`, and save/restore require that size.
    // Move one sequence's position counters back to `position`, which must be at
    // most where it stands. Everything else the object carries across tokens is
    // addressed by position (the KV rings and the short-conv ring slots), so the
    // rows past `position` are never read again and the next forward overwrites
    // them; nothing else has to be undone. This is what lets a speculative
    // verify that consumes more positions than it keeps rewind to its accepted
    // prefix. The counters are advanced by forward()/forward_decode() only.
    [[nodiscard]] bool rewind(int sequence, int position, std::string& error);

    [[nodiscard]] std::size_t state_bytes(int sequence, int position) const noexcept;
    [[nodiscard]] bool save_state(std::span<std::byte> out, int sequence, int position,
                                  std::string& error) const;
    [[nodiscard]] bool restore_state(std::span<const std::byte> in, int sequence, int position,
                                     std::string& error);

    // --- KV cartridges (docs/models/inkling2-cartridges.md) ----------------
    // A cartridge is the state of a span written in the cartridge layout of
    // inkling2_cartridge.hpp (full-visit rows for the span, the sliding visits'
    // last min(tokens, 1024) rows ordered oldest first, and the short-conv
    // history), and a mount writes it back at any position. The layout is
    // chunk-free on purpose: the device ring has min(context, 1024 + chunk - 1)
    // slots and the chunk is admitted per machine, so a slot-ordered window
    // would not be portable.
    [[nodiscard]] bool kv4() const noexcept;
    // Bytes of cartridge_state_bytes(tokens, {kv4, rings}) for this object.
    [[nodiscard]] std::size_t cartridge_bytes(int tokens, bool rings) const noexcept;
    // Writes the span that ends at this sequence's position: `prefix` tokens
    // were consumed before it, `tokens` are the span. Every visit must be at
    // prefix + tokens.
    [[nodiscard]] bool save_cartridge(std::span<std::byte> out, int sequence, int prefix, int tokens,
                                      bool rings, std::string& error) const;
    // Places a `tokens`-long cartridge span at position `at` (the sequence must
    // be there). Rows the cartridges does not carry -- a rows-only window -- are
    // left as the prefix left them, so the caller must prefill the window back.
    [[nodiscard]] bool mount_cartridge(std::span<const std::byte> in, int sequence, int tokens, int at,
                                       bool rings, std::string& error);

private:
    struct State;
    State* state_{};
    AttentionDecodePath decode_;
};

}  // namespace strata::inkling2
