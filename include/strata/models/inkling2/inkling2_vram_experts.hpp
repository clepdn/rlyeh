#pragma once

#include <cstdint>
#include <string_view>

namespace strata::inkling2 {

// Where the routed expert records live between forwards.
//
// The default keeps a mapped pinned host copy of every record (13.8 GiB for the
// Mini) so the GPU can read any expert over PCIe, and spends whatever VRAM is
// left on a cache of the hot ones. When the whole record set fits the card
// beside the spine, the workspace and the reserve, the records can live in VRAM
// instead: the load streams them from the mmapped checkpoint in bounded chunks,
// no pinned copy is kept, every record is resident from the first forward and
// nothing is ever promoted. That is what lets several replicas on several GPUs
// pin nothing at all (docs/models/inkling2.md).
enum class VramExpertMode {
    Auto,  // on when every record fits beside the reserve
    On,    // required: the load fails when they do not fit
    Off,   // the mapped pinned copy and the VRAM arena, as before
};

// No single upload stages more than this: the record set is streamed from the
// mmapped checkpoint in bounded chunks rather than one 13.8 GiB copy.
inline constexpr std::uint64_t kExpertUploadChunkBytes = 64ULL << 20;

struct VramExpertBudget {
    VramExpertMode mode{VramExpertMode::Auto};
    std::uint64_t free_vram_bytes{};  // free after attention's own allocation
    std::uint64_t spine_bytes{};      // native non-expert device weights
    std::uint64_t workspace_bytes{};  // activations, sequence metadata, mailbox
    std::uint64_t reserve_bytes{};    // RuntimeOptions::vram_headroom_gib
    std::uint64_t expert_bytes{};     // every routed expert record
};

struct VramExpertPlan {
    bool enabled{};
    bool base_fits{};    // the spine, the workspace and the reserve fit at all
    bool records_fit{};  // ... and every record fits beside them
    std::uint64_t bytes{};         // records this plan keeps in VRAM
    std::uint64_t pinned_bytes{};  // records this plan no longer pins
    // The CPU workers read record addresses on the host, which a VRAM record is
    // not: they must stay off whenever the records live in VRAM.
    bool cpu_workers_allowed{true};
    std::string_view reason{};  // why it is off, for the load report
};

// Pure decision over the numbers above, so it is testable without a GPU.
[[nodiscard]] VramExpertPlan plan_vram_experts(const VramExpertBudget& budget) noexcept;

// "auto" (default), "on"/"1", "off"/"0"; case-insensitive, and empty means auto.
[[nodiscard]] bool parse_vram_expert_mode(std::string_view text, VramExpertMode& mode) noexcept;
[[nodiscard]] std::string_view vram_expert_mode_name(VramExpertMode mode) noexcept;

}  // namespace strata::inkling2
