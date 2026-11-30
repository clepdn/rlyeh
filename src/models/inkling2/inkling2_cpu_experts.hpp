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

// Explicit backends are for equivalence tests and benchmarks. Avx512 and
// Avx2 fall back to the next best available backend when their CPU features
// are not available.
enum class CpuExpertBackend { Auto, Scalar, Avx2, Avx512 };
[[nodiscard]] bool cpu_expert_avx512_available() noexcept;
[[nodiscard]] bool cpu_expert_avx2_available() noexcept;
// Parses STRATA_INKLING2_CPU_BACKEND (auto|scalar|avx2|avx512); anything else
// or unset yields Auto. Auto picks Avx512, then Avx2, then Scalar at dispatch.
[[nodiscard]] CpuExpertBackend cpu_expert_backend_from_env() noexcept;
// Resolves a requested backend against the CPU features and the environment
// override: Auto prefers Avx512 over Avx2 over Scalar; an explicit backend
// that the CPU lacks falls back to the next best available one.
[[nodiscard]] CpuExpertBackend cpu_expert_resolve_backend(CpuExpertBackend requested) noexcept;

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
