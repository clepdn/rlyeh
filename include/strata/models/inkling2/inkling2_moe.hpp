#pragma once

#include <string>

namespace strata::inkling2 {

// This execution seam targets the validated Inkling 2 Mini storage profile.
inline constexpr int kMoeHidden = 2304;
inline constexpr int kMoeIntermediate = 1152;
inline constexpr int kMoeExperts = 128;
inline constexpr int kMoeTop = 8;
// A batched decode step is one token for up to kAttentionDecodeRows sequences
// (8), so the hybrid CPU-expert mailbox carries at most that many rows' routes.
inline constexpr int kMoeMaxRoutes = 8 * kMoeTop;
inline constexpr int kMoeConvTaps = 4;
// FFN post-conv history slots per channel: a ring indexed by the absolute
// position (docs/models/inkling2-mtp.md, "State rollback"). It must be wider
// than the largest number of positions a speculative verify consumes past the
// prefix it keeps (kAttentionDecodeRows = 8) plus the three positions a
// convolution reads back, or the rejected rows would overwrite the taps the next
// forward's convolution reads: 8 + 3 < 16, and a power of two keeps the index a
// mask.
inline constexpr int kMoeConvHistory = 16;
inline constexpr int kMoeMaxBatch = 65535;

enum class MoeExpertFormat { Nvfp4, Q5K_Q8_0 };

struct MoeRouterWeights {
    const float* gate{};            // ffn_gate_inp.weight [experts, hidden]
    const float* selection_bias{};  // exp_probs_b.bias [experts]
    float weights_scale{8.0F};
};

struct MoeExpert {
    const void* gate_up{}; // [2 * intermediate, hidden], contiguous gate half then up half
    const void* down{};    // [hidden, intermediate]
    float gate_up_scale{1.0F};
    float down_scale{1.0F};
};

struct MoeExpertAccess {
    MoeExpertFormat format{MoeExpertFormat::Nvfp4};
    // Resident path: original checkpoint layouts, one consecutive matrix per
    // expert. The scale arrays [experts] are required for NVFP4 only.
    const void* gate_up{};
    const void* down{};
    const float* gate_up_scales{};
    const float* down_scales{};
    // Alternatively: device array [tokens, top_k] in router rank order. S8b
    // can read back the IDs from moe_route, place them with the engine cache,
    // then call moe_project with these addresses into cache slots. For Q5_K /
    // Q8_0 the scales are ignored. All addressed records must stay alive until
    // this stream has consumed them. Pointers may address mapped pinned RAM.
    // A cache wave may set both pointers of an inactive route to null; that
    // route's projection buffers are left untouched. Project every route once
    // (in one call or disjoint waves) before combining. moe_forward requires
    // all routes to be available in one call.
    const MoeExpert* selected{};
};

struct MoeWorkspace {
    float* logits{};   // [tokens, experts]
    int* ids{};        // [tokens, top_k]
    float* weights{};  // [tokens, top_k], normalized and scaled
    float* situ{};     // [tokens, top_k, intermediate]
    float* down{};     // [tokens, top_k, hidden], after per-expert scale
};

// Optional device outputs for node-level verification; null means no store.
struct MoeTrace {
    float* probs{};          // [tokens, experts], unmodified sigmoid
    float* biased_probs{};   // [tokens, experts], only used for selection
    float* raw_weights{};    // [tokens, top_k], selected unbiased sigmoid values
    float* norm_weights{};   // [tokens, top_k], before weights_scale
    float* gate_up{};        // [tokens, top_k, 2 * intermediate], after scale
    float* weighted{};       // [tokens, top_k, hidden]
    float* sum{};            // [tokens, hidden], before post-conv
};

// All arrays are device-visible, non-overlapping, and caller-owned. The
// input is [tokens, hidden], after ffn_norm. Tokens are consecutive positions
// of ONE sequence; batch 1 is decode. Each operation is stream-ordered and
// allocates no memory. Returns launch status; synchronize to check execution.
// Matrix bases must be at least 4-byte aligned for NVFP4/Q5_K, 2-byte aligned
// for Q8_0, and x/situ at least 16-byte aligned. CUDA stream is opaque here.
[[nodiscard]] bool moe_cuda_available() noexcept;
[[nodiscard]] bool moe_route(const MoeRouterWeights& router, const float* x, int tokens,
                             const MoeWorkspace& workspace, const MoeTrace& trace,
                             void* stream, std::string& error);
[[nodiscard]] bool moe_project(const MoeExpertAccess& experts, const float* x, int tokens,
                               float beta, float linear_beta, const MoeWorkspace& workspace,
                               const MoeTrace& trace, void* stream, std::string& error);

// conv_weight [hidden, 4], oldest -> newest (tap 3 = current token).
// history [hidden, kMoeConvHistory], a ring indexed by the absolute position:
// position q's pre-conv input lives in slot q & (kMoeConvHistory - 1), slots are
// zero for a new sequence, and `position` is the position of the chunk's first
// token. Nothing shifts, so a caller that rewinds the position counter (a
// speculative verify that keeps fewer tokens than it consumed) leaves the state
// exactly where the kept prefix left it. Supply a DIFFERENT state per logical
// visit, even for visits sharing physical weights. This can be the FFN channel
// slice at offset kMoeConvHistory * (2*1024 + 2304) in a shared conv-state
// allocation. out [tokens, hidden] is AFTER convolution but BEFORE the caller's
// residual.
[[nodiscard]] bool moe_combine(const float* conv_weight, float* history, float* out, int tokens,
                               int position, const MoeWorkspace& workspace, const MoeTrace& trace,
                               void* stream, std::string& error);

// Batched decode across sequences: the same arithmetic as moe_combine, with
// per-sequence taps. Each row is one token of ITS OWN sequence (a continuous
// batch step), so `history` is a [sequences][hidden][kMoeConvHistory] table of
// ring-addressed pre-conv inputs and `row_sequence[row]` names the sequence that
// row belongs to; each sequence appears at most once per call. A row reads its
// sequence's position from `positions[sequence * position_stride]` and updates
// only its own sequence's slots, so it produces the same bits it would as the
// only row of a batch of one. `out` is [tokens, hidden], after convolution but before the caller's
// residual. No trace outputs: this path exists for batching, and node-level
// verification stays on moe_combine.
[[nodiscard]] bool moe_combine_rows(const float* conv_weight, float* history,
                                    const int* row_sequence, const int* positions,
                                    int position_stride, float* out, int tokens,
                                    const MoeWorkspace& workspace, void* stream,
                                    std::string& error);

[[nodiscard]] bool moe_forward(const MoeRouterWeights& router, const MoeExpertAccess& experts,
                               const float* x, const float* conv_weight, float* history, float* out,
                               int tokens, int position, float beta, float linear_beta,
                               const MoeWorkspace& workspace, const MoeTrace& trace,
                               void* stream, std::string& error);

struct MoeGroup {
    MoeExpert expert;
    int begin;  // first entry in route_list
    int count;
};

// Project only the listed routes into workspace.situ and workspace.down. Each
// expert may appear in at most one group per call. Device groups describe
// disjoint ranges of route_list, and each listed flat route index
// (token * kMoeTop + rank) must be unique and in bounds. max_count is an
// upper bound on group counts (e.g. tokens for distinct top-k IDs), or 0 if
// group_count is 0. Empty groups and groups with either matrix
// pointer null are skipped; the other records follow the alignment/lifetime
// requirements of moe_project.
// Unlisted routes are left untouched. No allocation or synchronization.
// `tensor_cores` picks the SM75 mma.sync variant of the two expert products
// (FP16 operands, FP32 accumulate) when the device has tensor cores; the
// default and every device without them take the CUDA-core kernels, which stay
// the reference. Routing, group bookkeeping and the combine order are identical
// either way; only the arithmetic inside one expert's products differs
// (docs/models/inkling2-moe-tensor-core.md).
[[nodiscard]] bool moe_project_grouped(MoeExpertFormat format, const MoeGroup* groups,
                                       int group_count, int max_count, const int* route_list,
                                       const float* x, int tokens, float beta, float linear_beta,
                                       const MoeWorkspace& workspace, void* stream,
                                       std::string& error, bool tensor_cores = false);

// Stable expert-major partition of the router's flat IDs. Device table and
// groups both have kMoeExperts entries; ids and route_list have tokens*kMoeTop
// entries. IDs must be in [0, kMoeExperts). Writes every group in expert order,
// including empty groups, and its route indices in ascending order. Arrays must
// not overlap. No allocation or synchronization.
[[nodiscard]] bool moe_build_groups(const MoeExpert* table, const int* ids, int tokens,
                                    MoeGroup* groups, int* route_list, void* stream,
                                    std::string& error);

}  // namespace strata::inkling2
