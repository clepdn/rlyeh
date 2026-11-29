#pragma once

#include "strata/models/inkling2/inkling2_moe.hpp"

namespace strata::inkling2 {

struct CpuExpertRecord {
    MoeExpertFormat format{MoeExpertFormat::Nvfp4};
    const void* gate_up{};
    const void* down{};
    float gate_up_scale{1.0F};  // NVFP4 only
    float down_scale{1.0F};     // NVFP4 only
};

// Explicit backends are for equivalence tests and benchmarks. Avx512 falls
// back to Scalar if the required CPU features are not available.
enum class CpuExpertBackend { Auto, Scalar, Avx512 };
[[nodiscard]] bool cpu_expert_avx512_available() noexcept;

// Allocation-free with disjoint row ranges safe to run concurrently. Input
// and output don't alias; gate/up must finish before down consumes SiTU.
// x: [m, hidden], situ: [m, intermediate], out: [m, hidden], 1 <= m <= 16.
// Requires the default IEEE rounding mode (nearest/even, no flush-to-zero).
void cpu_expert_gate_up(const CpuExpertRecord& expert, const float* x, int m,
                        float beta, float linear_beta, float* situ, int row_begin, int row_end,
                        CpuExpertBackend backend = CpuExpertBackend::Auto);
void cpu_expert_down(const CpuExpertRecord& expert, const float* situ, int m, float* out,
                     int row_begin, int row_end, CpuExpertBackend backend = CpuExpertBackend::Auto);

}  // namespace strata::inkling2
