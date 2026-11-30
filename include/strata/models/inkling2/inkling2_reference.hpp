#pragma once

// Exact CPU reference forward pass of Inkling 2 Mini (GGUF arch `inkling2`).
//
// This is the in-repository oracle the CUDA paths are tested against. It is
// written for exactness and readability, not speed: every weight is decoded
// to F32 straight from the mapped checkpoint when it is used, activations are
// F32, and every reduction (dot products, norms, softmax sums) is accumulated
// in double and rounded once to F32. The math is the op-level specification
// in rlyeh-ref/OPS.md (PR #32695's `inkling2` graph plus the per-expert NVFP4
// `.scale` tensors), one token at a time.
//
// Captured intermediates use the llama.cpp graph names of the S0 golden dumps
// (`Qcur-17`, `ffn_moe_topk-44`, `l_out-47`, `result_output`, ...), suffixed
// with the LOGICAL visit index 0..47. Each capture holds one F32 vector per
// processed token, in the golden's numpy order with the token axis removed.

#include "strata/models/inkling2/inkling2_checkpoint.hpp"
#include "strata/models/inkling2/inkling2_loopcd.hpp"
#include "strata/platform/result.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strata::inkling2 {

enum class Inkling2Numerics {
    // The exact model math: decoded weights times F32 activations.
    Fp32,
    // Additionally reproduce the roundings of llama.cpp's CPU backend (the
    // S0 golden oracle), to compare against its dumps at ~1e-6 instead of the
    // ~0.5% that separates plain F32 from them. Before each matmul with a
    // quantized weight the activation goes through the format ggml converts
    // it to: Q8_0 blocks for Q8_0 and NVFP4 weights, Q8_K for Q5_K, BF16 for
    // BF16, binary16 for F16; and cached K/V are binary16 (the default F16
    // KV cache). q and the softmax probabilities stay F32 in q.k and p.V.
    LlamaCppCpu,
};

struct Inkling2ReferenceOptions {
    // Host threads for the matrix-vector products; 0 picks min(hardware, 8).
    std::size_t threads = 0;
    Inkling2Numerics numerics = Inkling2Numerics::Fp32;
    // Round cached K/V to binary16 (an F16 KV cache) in Fp32 mode too.
    // LlamaCppCpu always does.
    bool round_kv_to_f16 = false;
    // LoopCD, exactly as the CUDA runtime applies it
    // (docs/models/inkling2-loopcd.md): decode() and prefill() then return the
    // guided logits z3 + w (z3 - z1) instead of z3, where z1 is this reference's
    // own output interface applied to the state the first core pass leaves.
    LoopcdSpec loopcd{};
};

// Named intermediates, one flat F32 vector per processed token (in order).
//
// Attention score captures (`kq`, `kq_b`, `kq_mask_rel_pos`, `kq_soft_max`)
// are [24, n_keys] over the key positions this visit can see for the token
// (positions max(0, pos - 1023)..pos on sliding-window visits, 0..pos on full
// ones), oldest first. `kq` is the raw q.k product (not scaled by 1/sqrt(128));
// `kq_b` is the relative bias minus the sink logit. Integer results
// (`ffn_moe_argsort`, `ffn_moe_topk`) are stored as F32 expert ids.
//
// Names that only this reference records (no golden node by that name):
//   embd_rms, output_rms        pre-weight rms of the embedding / output mix
//                               (the golden's two unsuffixed `norm` nodes)
//   attn_rms_q|k|v-v, ffn_rms-v pre-weight rms of each attention input and of
//                               the MoE input (the golden's `norm-v` nodes;
//                               SWA visits without messages share one input,
//                               recorded as attn_rms_q only)
//   loop_k_inp-v, loop_v_inp-v  controller outputs for K and V (loop passes)
//   ffn_moe_gate_up-v           also recorded on NVFP4 visits (== _scaled)
//   attn_out-v                  also recorded on block-start visits
struct Inkling2Capture {
    std::map<std::string, std::vector<std::vector<float>>, std::less<>> nodes;

    // Optional teacher forcing of the residual stream. Called after the
    // reference records each `ffn_inp-v` and `l_out-v` value (token = index of
    // that recording); it may overwrite `value`, and the forward pass then
    // continues from the replacement. Anchoring both to an oracle's dumps
    // makes every visit start from the oracle's inputs, so per-op agreement
    // can be checked without the chaotic growth of rounding differences.
    std::function<void(std::string_view name, std::size_t token, std::vector<float>& value)> anchor;

    // nullptr when the node or token index was not recorded.
    [[nodiscard]] const std::vector<float>* find(std::string_view name,
                                                 std::size_t token) const;
    void clear() noexcept { nodes.clear(); }  // keeps the anchor
};

class Inkling2Reference {
public:
    // Opens and validates the checkpoint (S1 views) and maps it read-only.
    [[nodiscard]] static ParseResult<std::unique_ptr<Inkling2Reference>> open(
        const std::string& gguf_path, Inkling2ReferenceOptions options = {});

    ~Inkling2Reference();
    Inkling2Reference(const Inkling2Reference&) = delete;
    Inkling2Reference& operator=(const Inkling2Reference&) = delete;

    [[nodiscard]] const Inkling2Config& config() const noexcept;
    // Number of tokens consumed in the current sequence (= next position).
    [[nodiscard]] std::uint32_t position() const noexcept;
    // Forgets the sequence: every visit's KV cache and conv state.
    void reset();

    // Consumes `token` at position() and returns the logits for the next
    // token over the unpadded vocabulary (after the softcap). With a capture,
    // appends this token's intermediates.
    [[nodiscard]] ParseResult<std::vector<float>> decode(std::uint32_t token,
                                                         Inkling2Capture* capture = nullptr);
    // Consumes the tokens in order (one decode each; mathematically the same
    // as a batched causal prefill) and returns the logits after the last one.
    [[nodiscard]] ParseResult<std::vector<float>> prefill(std::span<const std::uint32_t> tokens,
                                                          Inkling2Capture* capture = nullptr);

    // LoopCD: the reference logits z1 of the last decode and the guidance weight
    // that was applied. Empty / 0 when the option is Off.
    [[nodiscard]] std::span<const float> first_loop_logits() const noexcept;
    [[nodiscard]] double loopcd_weight() const noexcept;

    // Stateless per-block pieces, for testing a device path in isolation.
    // `input` is the RMS-normalised MoE input (after ffn_norm) of physical
    // block `block`; returns MoE(f) before the FFN post-conv. `visit` only
    // names the captured nodes.
    [[nodiscard]] ParseResult<std::vector<float>> moe(std::uint32_t block,
                                                      std::span<const float> input,
                                                      Inkling2Capture* capture = nullptr,
                                                      std::uint32_t visit = 0);

    struct Impl;

private:
    explicit Inkling2Reference(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// Exact element decode for the storage types the Mini uses (GGML type ids:
// 0 F32, 1 F16, 8 Q8_0, 13 Q5_K, 30 BF16, 40 NVFP4). `row` holds `count`
// values of one tensor row (count a multiple of the type's block size).
[[nodiscard]] ValidationResult inkling2_decode_row(std::uint32_t ggml_type, const void* row,
                                                   std::size_t count, float* out);
// Bytes of one row of `count` values; 0 for an unsupported type.
[[nodiscard]] std::uint64_t inkling2_row_bytes(std::uint32_t ggml_type, std::uint64_t count);
// The F32 values ggml's CPU backend actually multiplies when `activation`
// meets a weight of `weight_type` (see Inkling2Numerics::LlamaCppCpu): a
// Q8_0 / Q8_K / BF16 / F16 round trip, or a copy for F32 weights.
[[nodiscard]] std::vector<float> inkling2_llamacpp_activation(std::uint32_t weight_type,
                                                              std::span<const float> activation);

}  // namespace strata::inkling2
