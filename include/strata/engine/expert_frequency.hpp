#pragma once

// Model-neutral, frequency-scored VRAM residency for routed-expert records.
//
// ExpertTierCache (expert_tiers.hpp) admits every routed miss synchronously,
// which is right when the miss must be uploaded before it can be computed.
// When the runtime can compute a miss where it already lives (a GPU reading
// mapped pinned RAM, or a CPU worker), an upload only pays off for an expert
// that will be reused, and every upload competes for the same PCIe link. This
// cache therefore keeps a decayed use count per (layer, expert) and promotes
// asynchronously under a per-call budget:
//
//   * observe() records one routed use. A looped layer is observed once per
//     pass, so its experts weigh as many times as they are read.
//   * end_tokens(n) multiplies every score by decay^n.
//   * plan(budget) fills empty slots with the best-scored non-residents, then
//     swaps a non-resident for the weakest resident of its record class while
//     the candidate beats it by `ratio` and `margin`. The bookkeeping changes
//     at once; the caller stops reading each victim before overwriting its slot
//     and starts reading a promoted expert only once its copy has completed.
//
// Nothing here touches a device. Residency never changes routing: a
// non-resident expert is still computed exactly, just elsewhere.

#include "strata/engine/expert_record.hpp"
#include "strata/platform/result.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace strata {

struct ExpertFrequencyPolicy {
    // Score multiplier per token.
    double decay{0.99};
    // A swap needs candidate > ratio * victim + margin (in uses).
    double ratio{1.0};
    double margin{0.5};
};

struct ExpertPromotion {
    int layer{-1};
    std::uint32_t expert{};
    std::uint32_t record_class{};
    // Slot index in the class's arena.
    std::size_t slot{};
    // Evicted resident, or layer -1 when the slot was empty.
    int victim_layer{-1};
    std::uint32_t victim_expert{};
};

// A slot the caller is taking back: the resident that was there stops being
// read from VRAM, and the caller is free to reuse the slot's memory.
struct ExpertSlotRelease {
    int layer{-1};
    std::uint32_t expert{};
    std::uint32_t record_class{};
    std::size_t slot{};
};

struct ExpertFrequencyStats {
    std::uint64_t observed{};
    std::uint64_t resident_uses{};
    std::uint64_t promotions{};
    std::uint64_t evictions{};
};

class ExpertFrequencyCache {
public:
    // `class_slots[c]` VRAM slots for record class c.
    [[nodiscard]] ValidationResult configure(std::span<const ExpertLayerSpec> layers,
                                             std::span<const std::size_t> class_slots,
                                             ExpertFrequencyPolicy policy = {});

    // Forgets residency, scores and statistics.
    void reset();
    void clear_stats() noexcept { stats_ = {}; }

    void observe(int layer, std::uint32_t expert, double weight = 1.0);
    void end_tokens(std::uint32_t tokens = 1);

    // Appends at most `budget` promotions to `out` (not cleared) and returns
    // how many were planned, best candidates first.
    std::size_t plan(std::size_t budget, std::vector<ExpertPromotion>& out);

    // Hands the highest-indexed slots of each class back to the caller for its
    // own use (a prefill page borrowing VRAM from the arena). Residents there
    // are reported in `released` and the caller must stop reading them; plan()
    // stops placing new experts in the released slots until release_slots().
    // Scores and the other classes' residency are untouched, so the arena comes
    // back warm. The counts are clamped to the slots currently held.
    std::size_t reserve_slots(std::span<const std::size_t> counts,
                              std::vector<ExpertSlotRelease>& released);
    // Returns every released slot to plan(); they come back empty.
    void release_slots() noexcept;

    [[nodiscard]] int slot_of(int layer, std::uint32_t expert) const noexcept;
    [[nodiscard]] double score(int layer, std::uint32_t expert) const noexcept;
    // Slots of a class, and how many of them plan() may use right now.
    [[nodiscard]] std::size_t slots(std::uint32_t record_class) const noexcept;
    [[nodiscard]] std::size_t usable_slots(std::uint32_t record_class) const noexcept;
    [[nodiscard]] std::size_t resident(std::uint32_t record_class) const noexcept;
    [[nodiscard]] const ExpertFrequencyStats& stats() const noexcept { return stats_; }
    [[nodiscard]] ExpertKeySpace keys() const noexcept { return keys_; }

private:
    [[nodiscard]] bool valid(int layer, std::uint32_t expert) const noexcept;

    std::vector<ExpertLayerSpec> layers_;
    ExpertKeySpace keys_;
    ExpertFrequencyPolicy policy_;
    std::vector<double> score_;          // by key
    std::vector<int> slot_;              // by key, -1 when not resident
    std::vector<std::vector<std::int64_t>> owner_;  // [class][slot] -> key or -1
    std::vector<std::size_t> usable_;   // [class] slots plan() may fill
    ExpertFrequencyStats stats_;
    std::vector<std::int64_t> candidates_;
    std::vector<std::vector<std::int64_t>> weakest_;
};

}  // namespace strata
