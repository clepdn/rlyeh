#pragma once

#include "strata/models/inkling2/inkling2_attention.hpp"
#include "strata/models/inkling2/inkling2_moe.hpp"
#include "strata/models/inkling2/inkling2_runtime.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace strata::inkling2 {

struct ControllerWeights {
    const float* down{};
    const float* gain{};
    const float* forget{};
};

struct LayerWeights {
    AttentionWeights attention;
    MoeRouterWeights router;
    MoeExpertAccess experts;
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
    [[nodiscard]] bool initialize(const RuntimeOptions& options, std::string& error);
    // Weight bytes stay in their original GGUF representation. S5 reads the
    // host allocations through CUDA's mapped addresses, not a staging tier.
    [[nodiscard]] void* save_weight(const void* source, std::size_t bytes, bool mapped,
                                    std::string& error);
    [[nodiscard]] bool reset(std::string& error);
    [[nodiscard]] bool forward(const RuntimeWeights& w, int position,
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
