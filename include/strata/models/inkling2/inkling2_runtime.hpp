#pragma once

#include "strata/platform/result.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>

namespace strata::inkling2 {

struct RuntimeOptions {
    int device{0};
    std::uint32_t context{2048};
    std::uint32_t chunk{32};
    bool profile{};
    // Keep the routed expert ids of the last forward chunk (last_routes()).
    bool record_routes{};
};

struct RuntimeProfile {
    double total_ms{};
    double attention_ms{};
    double moe_ms{};          // includes mapped expert reads over PCIe
    double projection_ms{};   // subset of MoE; includes mapped expert reads
    std::uint64_t vram_bytes{};
    std::uint64_t pinned_expert_bytes{};
};

// Optional, synchronous host checkpoint of [chunk_tokens, hidden]. Visit is
// -1 for embedding and final norm. Data is borrowed only during the callback.
enum class ResidualStage { Embedding, Attention, Ffn, OutputNorm };
using ResidualTrace = std::function<void(ResidualStage, int visit, int position,
                                         std::span<const float>)>;

// One sequence on one GPU. Not thread safe; calls may move between threads
// once the previous call completes. The runtime does not own a tokenizer.
class Inkling2Runtime {
public:
    Inkling2Runtime();
    ~Inkling2Runtime();
    Inkling2Runtime(const Inkling2Runtime&) = delete;
    Inkling2Runtime& operator=(const Inkling2Runtime&) = delete;

    [[nodiscard]] static int device_count() noexcept;
    [[nodiscard]] ValidationResult initialize(const std::string& gguf, const RuntimeOptions& options);
    [[nodiscard]] ValidationResult reset();
    // Append prompt chunks or individual decode tokens. Computes logits only
    // at the final position, over the unpadded vocabulary. `logits()` is valid
    // until the next mutation. CUDA execution errors require reset; input
    // validation does not advance the sequence or invalidate previous logits.
    [[nodiscard]] ValidationResult append(std::span<const std::uint32_t> tokens,
                                          const ResidualTrace& trace = {});
    [[nodiscard]] std::span<const float> logits() const noexcept;
    [[nodiscard]] std::uint32_t position() const noexcept;
    [[nodiscard]] RuntimeProfile profile() const noexcept;
    void clear_timings() noexcept;
    // With RuntimeOptions::record_routes: the expert ids chosen by the last
    // forward chunk, [visit][token][rank] for 48 visits, `tokens` per visit.
    [[nodiscard]] std::span<const std::int32_t> last_routes(int& tokens) const noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace strata::inkling2
