#pragma once

// Partitioned VRAM expert cache and the exclusive VRAM/RAM tier policy for
// Flint routed experts.
//
// A single global LRU over every routed-expert slot cycles when one token's
// working set (`moe_layers * top_k` records) is larger than the cache: by the
// time the next token returns to the first layer, that layer's experts are the
// least recently used entries. On the 8 GiB card this shows up as
// vram_hits == 0 for every token even though 195 slots hold almost five
// layers' worth of experts.
//
// The VRAM cache is therefore split into two boring regions:
//
//   * a fixed resident quota of `resident_per_layer` slots for every MoE
//     layer. The quota's LRU only sees that layer, so its stable top experts
//     survive across tokens. The quota is NOT capped at top-k: on a large
//     arena it grows to as many experts per layer as the arena holds (at most
//     256), so a layer's whole selected set can be resident and protected
//     until it has been consumed;
//   * a global streaming LRU for the selected ranks that do not fit the
//     quota. At least `top_k` slots are reserved for it, so one layer's
//     streamed experts cannot evict each other.
//
// Admission is rank-aware: only ranks below the quota are admitted to the
// layer's resident set; lower ranks always stream. Selected resident slots are
// protected for the duration of their layer, so admitting a miss never evicts
// another expert selected in the same layer. The cache stores no weights; a
// slot is an index into the caller's arena.
//
// FlintExpertTiers adds the pinned-RAM tier and keeps the two tiers
// exclusive: an expert resident in the quota is not also mapped in RAM
// (promotion releases the RAM slot once the upload has been enqueued, and a
// runtime that may write that slot from the host first synchronizes the
// stream), and evicting a quota resident demotes it to RAM with a D2H copy so
// VRAM + RAM capacities add up. Streaming slots are transient: they are
// deliberately allowed to mirror the RAM copy, because the next layer's stream
// admission would overwrite them and the RAM copy is what makes that cheap.
// Streaming slots are therefore not "residency" for the exclusive tiers; the
// invariant is quota ∩ RAM = ∅.

#include "strata/models/flint/flint_routing.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <unordered_map>
#include <vector>

namespace strata::flint {

// Expert ids are at most 256, so a global streaming key is layer * 256 + id.
inline constexpr std::int64_t kFlintCacheStreamStride = 256;

// Global LRU over integer keys and local slot indices. Used for the streaming
// region and, unchanged, for the pinned host cache.
class ExpertSlotLru {
public:
    struct Acquiry {
        int slot{-1};
        // Key that previously lived in `slot`, or -1 when the slot was free.
        std::int64_t victim{-1};
    };

    void reset(std::size_t slots) {
        key_.assign(slots, -1);
        previous_.assign(slots, -1);
        next_.assign(slots, -1);
        index_.clear();
        index_.reserve(slots * 2U);
        head_ = tail_ = -1;
        for (std::size_t slot = 0; slot < slots; ++slot)
            push_front(static_cast<int>(slot));
    }

    [[nodiscard]] std::size_t capacity() const noexcept { return key_.size(); }
    [[nodiscard]] std::size_t size() const noexcept { return index_.size(); }

    [[nodiscard]] int find(std::int64_t key) const {
        const auto found = index_.find(key);
        return found == index_.end() ? -1 : found->second;
    }

    void touch(int slot) {
        unlink(slot);
        push_front(slot);
    }

    // Evicts the least recently used slot whose key is not in `protected_keys`
    // and assigns it to `key`. A key that is already mapped is touched and
    // returned without eviction. Returns {-1, -1} when every slot is protected.
    Acquiry acquire(std::int64_t key, std::span<const std::int64_t> protected_keys = {}) {
        if (key_.empty()) return {};
        if (const int existing = find(key); existing >= 0) {
            touch(existing);
            return {existing, -1};
        }
        int slot = tail_;
        while (slot >= 0) {
            const std::int64_t current = key_[static_cast<std::size_t>(slot)];
            bool protected_key = false;
            for (const auto candidate : protected_keys) {
                if (candidate == current) {
                    protected_key = true;
                    break;
                }
            }
            if (!protected_key) break;
            slot = previous_[static_cast<std::size_t>(slot)];
        }
        if (slot < 0) return {};
        auto& old = key_[static_cast<std::size_t>(slot)];
        const std::int64_t victim = old;
        if (old >= 0) index_.erase(old);
        old = key;
        index_[key] = slot;
        touch(slot);
        return {slot, victim};
    }

    // Drops a mapping without reusing its contents. The slot becomes the next
    // eviction candidate.
    bool erase(std::int64_t key) {
        const auto found = index_.find(key);
        if (found == index_.end()) return false;
        const int slot = found->second;
        index_.erase(found);
        key_[static_cast<std::size_t>(slot)] = -1;
        unlink(slot);
        push_back(slot);
        return true;
    }

    [[nodiscard]] std::int64_t key_of(int slot) const {
        return key_[static_cast<std::size_t>(slot)];
    }

private:
    void unlink(int slot) {
        const auto index = static_cast<std::size_t>(slot);
        if (previous_[index] >= 0) next_[static_cast<std::size_t>(previous_[index])] = next_[index];
        else head_ = next_[index];
        if (next_[index] >= 0) previous_[static_cast<std::size_t>(next_[index])] = previous_[index];
        else tail_ = previous_[index];
        previous_[index] = next_[index] = -1;
    }

    void push_front(int slot) {
        const auto index = static_cast<std::size_t>(slot);
        previous_[index] = -1;
        next_[index] = head_;
        if (head_ >= 0) previous_[static_cast<std::size_t>(head_)] = slot;
        head_ = slot;
        if (tail_ < 0) tail_ = slot;
    }

    void push_back(int slot) {
        const auto index = static_cast<std::size_t>(slot);
        next_[index] = -1;
        previous_[index] = tail_;
        if (tail_ >= 0) next_[static_cast<std::size_t>(tail_)] = slot;
        tail_ = slot;
        if (head_ < 0) head_ = slot;
    }

    std::vector<std::int64_t> key_;
    std::vector<int> previous_;
    std::vector<int> next_;
    std::unordered_map<std::int64_t, int> index_;
    int head_{-1};
    int tail_{-1};
};

// One MoE layer's resident slots. Capacity can be up to 256 now, so find stays
// a linear scan (one layer runs once per token; 256 int64 comparisons are
// noise) and the protected set is still an explicit flag.
class LayerResidentQuota {
public:
    struct Admission {
        int local{-1};
        // Key that previously lived in the slot, or -1 when it was free.
        std::int64_t victim{-1};
    };

    void reset(std::size_t capacity, int base_slot) {
        entries_.assign(capacity, Entry{});
        clock_ = 0;
        base_slot_ = base_slot;
    }

    [[nodiscard]] std::size_t capacity() const noexcept { return entries_.size(); }
    [[nodiscard]] int base_slot() const noexcept { return base_slot_; }

    [[nodiscard]] int find(std::int64_t key) const {
        for (std::size_t index = 0; index < entries_.size(); ++index)
            if (entries_[index].key == key) return static_cast<int>(index);
        return -1;
    }

    void touch(int local) {
        if (local < 0 || static_cast<std::size_t>(local) >= entries_.size()) return;
        entries_[static_cast<std::size_t>(local)].use = ++clock_;
    }

    void protect(int local) {
        if (local < 0 || static_cast<std::size_t>(local) >= entries_.size()) return;
        entries_[static_cast<std::size_t>(local)].protected_ = true;
    }

    void unprotect_all() {
        for (auto& entry : entries_) entry.protected_ = false;
    }

    // Assigns `key` to the least recently used unprotected slot and protects
    // it. Returns {-1, -1} when every slot is protected (the caller streams
    // instead). A slot that was never filled reports victim -1.
    Admission admit(std::int64_t key) {
        if (entries_.empty()) return {};
        if (const int existing = find(key); existing >= 0) {
            touch(existing);
            protect(existing);
            return {existing, -1};
        }
        int victim = -1;
        std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
        for (std::size_t index = 0; index < entries_.size(); ++index) {
            if (entries_[index].protected_) continue;
            if (entries_[index].key < 0) {
                victim = static_cast<int>(index);
                break;
            }
            if (entries_[index].use < oldest) {
                oldest = entries_[index].use;
                victim = static_cast<int>(index);
            }
        }
        if (victim < 0) return {};
        auto& entry = entries_[static_cast<std::size_t>(victim)];
        const std::int64_t evicted = entry.key;
        entry.key = key;
        entry.use = ++clock_;
        entry.protected_ = true;
        return {victim, evicted};
    }

    [[nodiscard]] std::int64_t key_of(int local) const {
        return entries_[static_cast<std::size_t>(local)].key;
    }

    [[nodiscard]] int slot(int local) const noexcept { return base_slot_ + local; }

private:
    struct Entry {
        std::int64_t key{-1};
        std::uint64_t use{};
        bool protected_{};
    };
    std::vector<Entry> entries_;
    std::uint64_t clock_{};
    int base_slot_{};
};

// The whole VRAM expert cache: per-layer resident quotas followed by one
// global streaming LRU.
class FlintExpertCache {
public:
    struct Layout {
        std::size_t resident_per_layer{};
        std::size_t stream_slots{};
        std::size_t total_slots{};
    };

    struct Hit {
        int slot{-1};
        bool quota{false};
    };

    struct Admission {
        int slot{-1};
        // Global expert key (layer * kFlintCacheStreamStride + expert) evicted
        // from that slot, or -1 when the slot was free. The quota stores bare
        // expert ids internally; admit() widens them so every caller sees the
        // same key space as the streaming LRU and the RAM tier.
        std::int64_t victim{-1};
        // The new expert went to the layer's resident quota.
        bool quota{false};
        // The victim was a resident-quota expert (and must be demoted to RAM).
        bool victim_quota{false};
    };

    // Reserves at least `top_k` streaming slots, then splits the rest evenly
    // across MoE layers, capped only by the 256 expert ids of one layer. The
    // quota is deliberately not capped at top-k: with ~2,400 slots that is 50
    // residents per layer, enough to hold every rank a token selects.
    [[nodiscard]] static Layout plan(std::size_t vram_slots, std::size_t moe_layers,
                                     std::size_t top_k) {
        Layout layout;
        layout.total_slots = vram_slots;
        const std::size_t minimum_stream = std::max<std::size_t>(1U, top_k);
        std::size_t resident = 0;
        if (moe_layers > 0U && vram_slots > minimum_stream)
            resident = (vram_slots - minimum_stream) / moe_layers;
        resident = std::min<std::size_t>(resident, kFlintExpertLimit);
        layout.resident_per_layer = resident;
        layout.stream_slots = vram_slots - resident * moe_layers;
        return layout;
    }

    void configure(const Layout& layout, std::size_t layers,
                   const std::vector<int>& moe_layer_indices) {
        layout_ = layout;
        quotas_.assign(layers, LayerResidentQuota{});
        std::size_t base = 0;
        for (const int layer : moe_layer_indices) {
            if (layer < 0 || static_cast<std::size_t>(layer) >= layers) continue;
            quotas_[static_cast<std::size_t>(layer)].reset(layout.resident_per_layer,
                                                           static_cast<int>(base));
            base += layout.resident_per_layer;
        }
        stream_base_ = base;
        stream_.reset(layout.stream_slots);
    }

    // Forgets every resident expert but keeps the layout.
    void reset() {
        for (auto& quota : quotas_) quota.reset(quota.capacity(), quota.base_slot());
        stream_.reset(layout_.stream_slots);
    }

    [[nodiscard]] const Layout& layout() const noexcept { return layout_; }

    // Clears the protected flags of the layer about to run. The quota keeps
    // its experts across tokens.
    void begin_layer(int layer) {
        if (layer < 0 || static_cast<std::size_t>(layer) >= quotas_.size()) return;
        quotas_[static_cast<std::size_t>(layer)].unprotect_all();
    }

    // Resident hit: touches and protects a quota slot, or touches a streaming
    // slot. A quota hit also drops any stale stream mapping of the same key.
    [[nodiscard]] Hit find_hit(int layer, std::uint32_t expert) {
        if (layer < 0 || static_cast<std::size_t>(layer) >= quotas_.size()) return {};
        auto& quota = quotas_[static_cast<std::size_t>(layer)];
        const int local = quota.find(static_cast<std::int64_t>(expert));
        if (local >= 0) {
            quota.touch(local);
            quota.protect(local);
            stream_.erase(stream_key(layer, expert));
            return {quota.slot(local), true};
        }
        const int stream_slot = stream_.find(stream_key(layer, expert));
        if (stream_slot >= 0) {
            stream_.touch(stream_slot);
            return {static_cast<int>(stream_base_) + stream_slot, false};
        }
        return {};
    }

    // Assigns a slot to a selected expert that was not a hit. Ranks below the
    // resident quota try the layer's quota first; all others stream. The
    // returned slot is protected when it came from the quota. `victim` is
    // widened to the global key space (see Admission) so the tier policy can
    // demote it into the same RAM LRU the runtime looks up.
    Admission admit(int layer, std::uint32_t expert, std::uint32_t rank) {
        if (layer < 0 || static_cast<std::size_t>(layer) >= quotas_.size()) return {};
        auto& quota = quotas_[static_cast<std::size_t>(layer)];
        if (rank < layout_.resident_per_layer) {
            const auto local = quota.admit(static_cast<std::int64_t>(expert));
            if (local.local >= 0) {
                stream_.erase(stream_key(layer, expert));
                const std::int64_t victim =
                    local.victim >= 0
                        ? static_cast<std::int64_t>(layer) * kFlintCacheStreamStride +
                              local.victim
                        : -1;
                return {quota.slot(local.local), victim, true, local.victim >= 0};
            }
        }
        const auto acquired = stream_.acquire(stream_key(layer, expert));
        if (acquired.slot < 0) return {};
        return {static_cast<int>(stream_base_) + acquired.slot, acquired.victim, false, false};
    }

    // Presence check for substitution. Does not touch LRU state. Includes the
    // transient streaming region: it is present in VRAM right now, and the
    // substitution snapshot is taken before this layer admits anything.
    [[nodiscard]] bool resident(int layer, std::uint32_t expert) const {
        if (layer < 0 || static_cast<std::size_t>(layer) >= quotas_.size()) return false;
        return quotas_[static_cast<std::size_t>(layer)].find(static_cast<std::int64_t>(expert)) >= 0 ||
               stream_.find(stream_key(layer, expert)) >= 0;
    }

    // True only for the layer's resident quota (the exclusive tier).
    [[nodiscard]] bool quota_resident(int layer, std::uint32_t expert) const {
        if (layer < 0 || static_cast<std::size_t>(layer) >= quotas_.size()) return false;
        return quotas_[static_cast<std::size_t>(layer)].find(static_cast<std::int64_t>(expert)) >= 0;
    }

    [[nodiscard]] int slot_of(int layer, std::uint32_t expert) const {
        if (layer < 0 || static_cast<std::size_t>(layer) >= quotas_.size()) return -1;
        const auto& quota = quotas_[static_cast<std::size_t>(layer)];
        const int local = quota.find(static_cast<std::int64_t>(expert));
        if (local >= 0) return quota.slot(local);
        const int stream_slot = stream_.find(stream_key(layer, expert));
        return stream_slot >= 0 ? static_cast<int>(stream_base_) + stream_slot : -1;
    }

private:
    [[nodiscard]] static std::int64_t stream_key(int layer, std::uint32_t expert) {
        return static_cast<std::int64_t>(layer) * kFlintCacheStreamStride +
               static_cast<std::int64_t>(expert);
    }

    Layout layout_;
    std::vector<LayerResidentQuota> quotas_;
    ExpertSlotLru stream_;
    std::size_t stream_base_{};
};

// One prefill wave of a layer's misses: a contiguous slice of the
// mass-descending miss list that one placement can map at once. Waves follow
// the same rule as a token's ranks: the first wave may use the resident quota
// and the streaming region; every later wave only streams, so its admissions
// can never displace an expert a later wave will need.
struct PrefillWave {
    std::size_t begin{};
    std::size_t count{};
    std::size_t first_rank{};
};

// Splits `misses` into waves sized by the arena. `out` is cleared first.
inline void plan_prefill_waves(std::size_t misses, std::size_t quota, std::size_t stream,
                               std::vector<PrefillWave>& out) {
    out.clear();
    const auto limit = static_cast<std::size_t>(kFlintExpertLimit);
    const std::size_t first = std::min(quota + stream, limit);
    std::size_t begin = 0;
    if (misses > 0U && first > 0U) {
        const std::size_t count = std::min(misses, first);
        out.push_back(PrefillWave{begin, count, begin});
        begin += count;
    }
    const std::size_t stride = std::min(std::max<std::size_t>(1U, stream), limit);
    while (begin < misses) {
        const std::size_t count = std::min(misses - begin, stride);
        out.push_back(PrefillWave{begin, count, begin});
        begin += count;
    }
}

// Exclusive two-tier placement policy: VRAM resident quotas on top of a pinned
// host LRU. The class owns only LRU bookkeeping; the caller owns the bytes and
// the single compute stream, and performs the copies the plan asks for.
//
// One layer's flow (all on the compute stream, in this order):
//   1. place() classifies the selected experts and reserves slots. Demotions
//      name a VRAM slot to copy D2H into a RAM slot; SSD reads name RAM slots
//      the host may write (the caller must synchronize first when that slot is
//      still the source of an enqueued H2D).
//   2. The caller copies, reads and uploads.
//   3. uploaded() drops the RAM mapping of a promoted resident: from then on
//      the expert lives only in VRAM. The caller keeps the slot marked as
//      copy-pending until the stream is synchronized, so a later host write to
//      that slot cannot race the in-flight upload.
class FlintExpertTiers {
public:
    struct RankPlan {
        int vram_slot{-1};
        int ram_slot{-1};
        bool vram_hit{};
        // Read the record from NVMe into ram_slot before uploading.
        bool ssd{};
        // Resident-quota upload: release the RAM mapping with uploaded().
        bool promote{};
    };

    struct Demotion {
        int from_vram{-1};
        int to_ram{-1};
    };

    struct Placement {
        RankPlan ranks[kFlintTopK];
        Demotion demotions[kFlintTopK];
        std::size_t demotion_count{};
        std::size_t count{};
    };

    void configure(std::size_t vram_slots, std::size_t ram_slots, std::size_t layers,
                   std::size_t top_k, const std::vector<int>& moe_layer_indices) {
        top_k_ = std::max<std::size_t>(1U, top_k);
        ram_.reset(ram_slots);
        vram_.configure(FlintExpertCache::plan(vram_slots, moe_layer_indices.size(), top_k_),
                        layers, moe_layer_indices);
    }

    // Forgets every mapping but keeps the layout. The caller must have
    // synchronized the stream before calling this.
    void reset() {
        vram_.reset();
        ram_.reset(ram_.capacity());
    }

    [[nodiscard]] const FlintExpertCache::Layout& layout() const noexcept {
        return vram_.layout();
    }
    [[nodiscard]] std::size_t ram_capacity() const noexcept { return ram_.capacity(); }
    [[nodiscard]] std::size_t ram_resident_count() const noexcept { return ram_.size(); }

    // Classifies `selected` (rank order) for one MoE layer and reserves every
    // slot needed to run it. Returns false only when a RAM slot cannot be
    // claimed (the caller's RAM budget is below the selected working set).
    // Nothing outside `selected` is admitted.
    bool place(int layer, std::span<const std::uint32_t> selected, Placement& out) {
        out = Placement{};
        const std::size_t count = std::min(selected.size(), static_cast<std::size_t>(kFlintTopK));
        out.count = count;
        vram_.begin_layer(layer);

        std::int64_t protected_keys[kFlintTopK];
        std::size_t protected_count = 0;
        int misses[kFlintTopK];
        std::size_t miss_count = 0;
        for (std::size_t rank = 0; rank < count; ++rank) {
            const std::uint32_t expert = selected[rank];
            const std::int64_t key = key_for(layer, expert);
            const auto hit = vram_.find_hit(layer, expert);
            if (hit.slot >= 0) {
                out.ranks[rank].vram_slot = hit.slot;
                out.ranks[rank].vram_hit = true;
                // A transient stream slot may still mirror a RAM copy; keep
                // that copy for the rest of the layer.
                if (ram_.find(key) >= 0 && protected_count < static_cast<std::size_t>(kFlintTopK))
                    protected_keys[protected_count++] = key;
                continue;
            }
            const int ram_slot = ram_.find(key);
            if (ram_slot >= 0) {
                ram_.touch(ram_slot);
                out.ranks[rank].ram_slot = ram_slot;
                protected_keys[protected_count++] = key;
            } else {
                out.ranks[rank].ssd = true;
            }
            misses[miss_count++] = static_cast<int>(rank);
        }
        const std::span<const std::int64_t> protected_span(protected_keys, protected_count);

        // VRAM admission first: each quota eviction demotes its victim to RAM,
        // which must not displace a selected expert that is still waiting for
        // its upload (protected above).
        for (std::size_t index = 0; index < miss_count; ++index) {
            const auto rank = static_cast<std::size_t>(misses[index]);
            const std::uint32_t expert = selected[rank];
            const auto admission = vram_.admit(layer, expert, static_cast<std::uint32_t>(rank));
            if (admission.slot < 0) return false;
            out.ranks[rank].vram_slot = admission.slot;
            out.ranks[rank].promote = admission.quota;
            if (admission.victim_quota && out.demotion_count < static_cast<std::size_t>(kFlintTopK)) {
                // `victim` is already a global key (admit() widens the quota's
                // bare expert id), so it lands in the same RAM LRU that
                // classification and uploaded() address.
                const auto destination = ram_.acquire(admission.victim, protected_span);
                if (destination.slot >= 0) {
                    out.demotions[out.demotion_count++] = Demotion{admission.slot,
                                                                   destination.slot};
                }
            }
        }
        // Then stage the NVMe misses. The stream may already map the same key
        // (duplicate routing ids); acquire then reuses that slot.
        for (std::size_t index = 0; index < miss_count; ++index) {
            const auto rank = static_cast<std::size_t>(misses[index]);
            if (!out.ranks[rank].ssd) continue;
            const auto destination =
                ram_.acquire(key_for(layer, selected[rank]), protected_span);
            if (destination.slot < 0) return false;
            out.ranks[rank].ram_slot = destination.slot;
        }
        return true;
    }

    // After the caller enqueued the upload of a promoted rank. The RAM slot is
    // free from here; the caller keeps it copy-pending so a later host write
    // synchronizes the stream first.
    void uploaded(int layer, std::uint32_t expert, int ram_slot) {
        if (ram_slot < 0) return;
        const std::int64_t key = key_for(layer, expert);
        if (ram_.find(key) == ram_slot) ram_.erase(key);
    }

    // --------------------------------------------------------- prefill waves --
    // A prefill chunk needs a whole layer's distinct experts, not one token's
    // top-k, so the arena cannot hold them all at once. A wave is the subset
    // one placement can map; the runtime computes it before admitting the next
    // one, so a slot is never overwritten while its rows are still queued.
    struct WaveEntry {
        int vram_slot{-1};
        int ram_slot{-1};
        bool vram_hit{};
        bool ssd{};
        bool promote{};
    };

    struct WavePlacement {
        WaveEntry entries[kFlintExpertLimit];
        Demotion demotions[kFlintExpertLimit];
        std::size_t demotion_count{};
        std::size_t count{};
    };

    // Touches the LRUs for one candidate and protects a resident-quota hit.
    [[nodiscard]] FlintExpertCache::Hit touch(int layer, std::uint32_t expert) {
        return vram_.find_hit(layer, expert);
    }

    // Clears the layer's protection flags. Called at the start of a layer and
    // before each miss wave: everything protected so far has been computed.
    void begin_layer(int layer) { vram_.begin_layer(layer); }

    [[nodiscard]] int slot_of(int layer, std::uint32_t expert) const {
        return vram_.slot_of(layer, expert);
    }

    // Classifies and admits `experts` (one prefill wave, distinct ids) and
    // names every demotion the admissions cause. `first_rank` is the first
    // expert's position in the layer's weight-descending order; only ranks
    // below the resident quota claim a quota slot, everything else streams.
    // Hits are reported but not admitted, so the caller must place the layer's
    // residents and compute them before asking for the first miss wave: a hit
    // can be evicted by a later wave, never by its own.
    //
    // `extra_protected` names RAM keys this wave's admissions must not
    // recycle: the runtime uses it for the experts the CPU is computing from
    // their pinned records while the GPU runs the waves. The keys are only
    // protected from eviction; they are not touched or classified.
    bool place_wave(int layer, std::span<const std::uint32_t> experts, std::size_t first_rank,
                    WavePlacement& out, std::span<const std::int64_t> extra_protected = {}) {
        out = WavePlacement{};
        const std::size_t count = std::min(experts.size(), static_cast<std::size_t>(kFlintExpertLimit));
        out.count = count;
        constexpr std::size_t kProtectedCapacity = 2U * static_cast<std::size_t>(kFlintExpertLimit);
        std::int64_t protected_keys[kProtectedCapacity];
        std::size_t protected_count = 0;
        for (const std::int64_t key : extra_protected) {
            if (protected_count >= kProtectedCapacity) break;
            protected_keys[protected_count++] = key;
        }
        int misses[kFlintExpertLimit];
        std::size_t miss_count = 0;
        for (std::size_t index = 0; index < count; ++index) {
            const std::uint32_t expert = experts[index];
            const std::int64_t key = key_for(layer, expert);
            const auto hit = vram_.find_hit(layer, expert);
            if (hit.slot >= 0) {
                out.entries[index].vram_slot = hit.slot;
                out.entries[index].vram_hit = true;
                if (ram_.find(key) >= 0 && protected_count < kProtectedCapacity)
                    protected_keys[protected_count++] = key;
                continue;
            }
            const int ram_slot = ram_.find(key);
            if (ram_slot >= 0) {
                ram_.touch(ram_slot);
                out.entries[index].ram_slot = ram_slot;
                if (protected_count < kProtectedCapacity)
                    protected_keys[protected_count++] = key;
            } else {
                out.entries[index].ssd = true;
            }
            misses[miss_count++] = static_cast<int>(index);
        }
        const std::span<const std::int64_t> protected_span(protected_keys, protected_count);
        for (std::size_t index = 0; index < miss_count; ++index) {
            const auto position = static_cast<std::size_t>(misses[index]);
            const std::uint32_t expert = experts[position];
            const auto rank = static_cast<std::uint32_t>(
                std::min<std::size_t>(first_rank + position, std::numeric_limits<std::uint32_t>::max()));
            const auto admission = vram_.admit(layer, expert, rank);
            if (admission.slot < 0) return false;
            out.entries[position].vram_slot = admission.slot;
            out.entries[position].promote = admission.quota;
            if (admission.victim_quota &&
                out.demotion_count < static_cast<std::size_t>(kFlintExpertLimit)) {
                const auto destination = ram_.acquire(admission.victim, protected_span);
                if (destination.slot >= 0)
                    out.demotions[out.demotion_count++] =
                        Demotion{admission.slot, destination.slot};
            }
        }
        for (std::size_t index = 0; index < miss_count; ++index) {
            const auto position = static_cast<std::size_t>(misses[index]);
            if (!out.entries[position].ssd) continue;
            const auto destination =
                ram_.acquire(key_for(layer, experts[position]), protected_span);
            if (destination.slot < 0) return false;
            out.entries[position].ram_slot = destination.slot;
        }
        return true;
    }

    struct PreloadSlot {
        int vram_slot{-1};
        int ram_slot{-1};
    };

    // Maps one layer's whole expert set for a startup preload: the first
    // `resident_per_layer` experts fill the resident quota, the rest the RAM
    // LRU. The caller reads each record into the named slot. Returns false
    // when the tiers cannot hold the set.
    bool preload_layer(int layer, std::span<const std::uint32_t> experts,
                       std::vector<PreloadSlot>& out) {
        out.clear();
        out.reserve(experts.size());
        vram_.begin_layer(layer);
        const std::size_t quota = vram_.layout().resident_per_layer;
        for (std::size_t index = 0; index < experts.size(); ++index) {
            PreloadSlot slot;
            if (index < quota) {
                const auto admission =
                    vram_.admit(layer, experts[index], static_cast<std::uint32_t>(index));
                // Preload runs against empty tiers, so no admission may evict.
                if (admission.slot < 0 || admission.victim_quota) return false;
                slot.vram_slot = admission.slot;
            } else {
                const auto destination = ram_.acquire(key_for(layer, experts[index]));
                if (destination.slot < 0) return false;
                slot.ram_slot = destination.slot;
            }
            out.push_back(slot);
        }
        return true;
    }

    [[nodiscard]] bool vram_resident(int layer, std::uint32_t expert) const {
        return vram_.resident(layer, expert);
    }

    [[nodiscard]] bool quota_resident(int layer, std::uint32_t expert) const {
        return vram_.quota_resident(layer, expert);
    }

    [[nodiscard]] bool ram_resident(int layer, std::uint32_t expert) const {
        return ram_.find(key_for(layer, expert)) >= 0;
    }

    // Index of the pinned-RAM slot holding `expert`, or -1. The runtime needs
    // it to build a device-visible record pointer for zero-copy reads.
    [[nodiscard]] int ram_slot_of(int layer, std::uint32_t expert) const {
        return ram_.find(key_for(layer, expert));
    }

    // Exclusive-tier view: VRAM (quota or transient stream) first, then RAM.
    [[nodiscard]] ResidencyTier tier(int layer, std::uint32_t expert) const {
        if (vram_.resident(layer, expert)) return ResidencyTier::Vram;
        if (ram_.find(key_for(layer, expert)) >= 0) return ResidencyTier::Ram;
        return ResidencyTier::None;
    }

private:
    [[nodiscard]] static std::int64_t key_for(int layer, std::uint32_t expert) {
        return static_cast<std::int64_t>(layer) * kFlintCacheStreamStride +
               static_cast<std::int64_t>(expert);
    }

    FlintExpertCache vram_;
    ExpertSlotLru ram_;
    std::size_t top_k_{kFlintTopK};
};

}  // namespace strata::flint
