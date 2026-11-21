#pragma once

// Model-neutral tiered residency policy for routed-expert records: a
// partitioned VRAM cache over an exclusive pinned-RAM tier over NVMe reads.
// The classes own only bookkeeping (which key lives in which slot); the
// caller owns the bytes, the copy engine and the compute stream, and performs
// every copy a placement names. Nothing here touches a device.
//
// VRAM partition. A single global LRU over every slot cycles when one token's
// working set (routed layers * top-k records) is larger than the cache: by the
// time the next token returns to the first layer, that layer's experts are the
// least recently used entries. Each record class's VRAM arena is therefore
// split into
//
//   * a resident quota per routed layer. The quota's LRU only sees its own
//     layer, so the layer's stable top experts survive across tokens. The
//     default plan splits the arena in proportion to each layer's passes per
//     token (a looped layer is read that many times) and caps a quota at the
//     layer's expert count, not at top-k;
//   * one streaming LRU, shared by the class's layers, for selected ranks that
//     do not get a quota slot. At least `selected` slots are reserved for it,
//     so one pass's streamed experts cannot evict each other.
//
// Admission is rank-aware: only ranks below the layer's admission limit are
// admitted to its quota; lower ranks stream. Everything a pass touched is
// in flight until the next begin_pass(): a quota slot is protected and a
// stream slot is stamped, so admitting a miss never evicts another expert the
// same pass (or prefill wave) still needs.
//
// Exclusive RAM tier. An expert in a VRAM quota is not also mapped in RAM:
// promotion releases the RAM slot once the upload has been enqueued
// (uploaded()), and evicting a quota resident demotes it to RAM with a D2H
// copy, so VRAM and RAM capacities add up. Streaming slots are transient and
// may mirror their RAM copy; the invariant is quota ∩ RAM = ∅.
//
// Looped layers. A layer with passes_per_token > 1 runs several times per
// token with the same records. Under ExpertLoopRetention::WithinToken an
// expert a looped layer used earlier in the current token is retained until
// that layer's last pass of the token has begun: quota and stream victims are
// chosen among non-retained entries first. Retention is a preference, never a
// reason to fail: when only retained entries are left, the least recently
// used one is evicted and counted in ExpertTierStats::retention_overrides.
// The runtime marks token boundaries with begin_token() (a prefill chunk is
// one boundary) and passes the pass index to begin_pass().
//
// Exactness. A placement either maps every requested expert or reports
// failure; the policy never drops or replaces a route. Approximate routing
// (expert substitution) is a separate, opt-in decision made by the model from
// tier() before placement (see expert_substitution.hpp).

#include "strata/engine/expert_record.hpp"
#include "strata/platform/result.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <unordered_map>
#include <vector>

namespace strata {

enum class ExpertResidencyTier : std::uint8_t {
    None,
    Ram,
    Vram,
};

// Victim filter verdicts for ExpertSlotLru::acquire().
enum class SlotVerdict : std::uint8_t {
    Evictable,
    // Evict only when no Evictable slot is left.
    Retained,
    // Never evict.
    Pinned,
};

// Global LRU over integer keys and local slot indices. Used for the streaming
// region of a VRAM partition and, unchanged, for the pinned host tier.
class ExpertSlotLru {
public:
    struct Acquiry {
        int slot{-1};
        // Key that previously lived in `slot`, or -1 when the slot was free.
        std::int64_t victim{-1};
        // The victim was Retained by the filter (no Evictable slot was left).
        bool retention_override{};
    };

    struct EvictAny {
        [[nodiscard]] SlotVerdict operator()(int /*slot*/) const noexcept {
            return SlotVerdict::Evictable;
        }
    };

    void reset(std::size_t slots) {
        key_.assign(slots, -1);
        previous_.assign(slots, -1);
        next_.assign(slots, -1);
        index_.clear();
        index_.reserve(slots * 2U);
        head_ = tail_ = -1;
        for (std::size_t slot = 0; slot < slots; ++slot) push_front(static_cast<int>(slot));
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

    // Evicts the least recently used slot whose key is not in
    // `protected_keys` and that `filter(slot)` does not pin, preferring
    // Evictable slots over Retained ones, and assigns it to `key`. A key that
    // is already mapped is touched and returned without eviction. Returns
    // {-1, -1} when every slot is protected or pinned.
    template <typename Filter>
    Acquiry acquire(std::int64_t key, std::span<const std::int64_t> protected_keys,
                    const Filter& filter) {
        if (key_.empty()) return {};
        if (const int existing = find(key); existing >= 0) {
            touch(existing);
            return {existing, -1, false};
        }
        int slot = tail_;
        int retained = -1;
        while (slot >= 0) {
            const std::int64_t current = key_[static_cast<std::size_t>(slot)];
            bool protected_key = false;
            for (const auto candidate : protected_keys) {
                if (candidate == current) {
                    protected_key = true;
                    break;
                }
            }
            if (!protected_key) {
                const SlotVerdict verdict = filter(slot);
                if (verdict == SlotVerdict::Evictable) break;
                if (verdict == SlotVerdict::Retained && retained < 0) retained = slot;
            }
            slot = previous_[static_cast<std::size_t>(slot)];
        }
        const bool override_retention = slot < 0 && retained >= 0;
        if (override_retention) slot = retained;
        if (slot < 0) return {};
        auto& old = key_[static_cast<std::size_t>(slot)];
        const std::int64_t victim = old;
        if (old >= 0) index_.erase(old);
        old = key;
        index_[key] = slot;
        touch(slot);
        return {slot, victim, override_retention};
    }

    Acquiry acquire(std::int64_t key, std::span<const std::int64_t> protected_keys = {}) {
        return acquire(key, protected_keys, EvictAny{});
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

    [[nodiscard]] std::int64_t key_of(int slot) const { return key_[static_cast<std::size_t>(slot)]; }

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

// One layer's resident slots. A quota holds at most one layer's experts, so
// find stays a linear scan and the in-flight set is an explicit flag. Each
// entry remembers the token epoch of its last use for loop retention.
class LayerResidentQuota {
public:
    struct Admission {
        int local{-1};
        // Key that previously lived in the slot, or -1 when it was free.
        std::int64_t victim{-1};
        // The victim was used earlier in the current token by a layer that
        // still has passes left (see the file comment).
        bool retention_override{};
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

    void touch(int local, std::uint64_t epoch = 0) {
        if (local < 0 || static_cast<std::size_t>(local) >= entries_.size()) return;
        auto& entry = entries_[static_cast<std::size_t>(local)];
        entry.use = ++clock_;
        entry.epoch = epoch;
    }

    void protect(int local) {
        if (local < 0 || static_cast<std::size_t>(local) >= entries_.size()) return;
        entries_[static_cast<std::size_t>(local)].protected_ = true;
    }

    void unprotect_all() {
        for (auto& entry : entries_) entry.protected_ = false;
    }

    // Assigns `key` to the least recently used unprotected slot and protects
    // it. With `retain`, slots last used in `epoch` are taken only when no
    // other unprotected slot is left. Returns {-1, -1} when every slot is
    // protected (the caller streams instead). A slot that was never filled
    // reports victim -1.
    Admission admit(std::int64_t key, std::uint64_t epoch = 0, bool retain = false) {
        if (entries_.empty()) return {};
        if (const int existing = find(key); existing >= 0) {
            touch(existing, epoch);
            protect(existing);
            return {existing, -1, false};
        }
        int victim = pick(epoch, retain);
        bool override_retention = false;
        if (victim < 0 && retain) {
            victim = pick(epoch, false);
            override_retention = victim >= 0;
        }
        if (victim < 0) return {};
        auto& entry = entries_[static_cast<std::size_t>(victim)];
        const std::int64_t evicted = entry.key;
        entry.key = key;
        entry.use = ++clock_;
        entry.epoch = epoch;
        entry.protected_ = true;
        return {victim, evicted, override_retention};
    }

    [[nodiscard]] std::int64_t key_of(int local) const {
        return entries_[static_cast<std::size_t>(local)].key;
    }

    [[nodiscard]] int slot(int local) const noexcept { return base_slot_ + local; }

private:
    [[nodiscard]] int pick(std::uint64_t epoch, bool retain) const {
        int victim = -1;
        std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
        for (std::size_t index = 0; index < entries_.size(); ++index) {
            const auto& entry = entries_[index];
            if (entry.protected_) continue;
            if (entry.key < 0) return static_cast<int>(index);
            if (retain && entry.epoch == epoch) continue;
            if (entry.use < oldest) {
                oldest = entry.use;
                victim = static_cast<int>(index);
            }
        }
        return victim;
    }

    struct Entry {
        std::int64_t key{-1};
        std::uint64_t use{};
        std::uint64_t epoch{};
        bool protected_{};
    };
    std::vector<Entry> entries_;
    std::uint64_t clock_{};
    int base_slot_{};
};

// How one record class's VRAM arena is split. Vectors are indexed by physical
// layer; layers outside the class have a zero quota.
struct ExpertTierLayout {
    // Resident slots per layer.
    std::vector<std::uint32_t> quota;
    // Ranks below this may claim a quota slot; others stream. Defaults to the
    // quota. A tuner may lower it (fewer, more stable residents).
    std::vector<std::uint32_t> admit_ranks;
    std::size_t stream_slots{};
    std::size_t total_slots{};

    [[nodiscard]] std::uint32_t quota_of(int layer) const noexcept {
        return layer >= 0 && static_cast<std::size_t>(layer) < quota.size()
                   ? quota[static_cast<std::size_t>(layer)]
                   : 0U;
    }
    [[nodiscard]] std::uint32_t admit_ranks_of(int layer) const noexcept {
        return layer >= 0 && static_cast<std::size_t>(layer) < admit_ranks.size()
                   ? admit_ranks[static_cast<std::size_t>(layer)]
                   : 0U;
    }
    // Quota slots one placement may claim: min(quota, admit_ranks). Prefill
    // waves are sized by this plus the stream slots.
    [[nodiscard]] std::uint32_t resident_admissions(int layer) const noexcept {
        const auto quota_slots = quota_of(layer);
        const auto admit = admit_ranks_of(layer);
        return quota_slots < admit ? quota_slots : admit;
    }
    [[nodiscard]] std::size_t resident_total() const noexcept;
    [[nodiscard]] std::uint32_t max_quota() const noexcept;
};

// Default split of `vram_slots` for the layers of `record_class`: reserve
// max(1, largest `selected`) streaming slots, then give each routed layer of
// the class floor(rest * weight / total weight) resident slots, capped at its
// expert count; whatever is left streams. `weights` (one per physical layer)
// default to passes_per_token, so with equal weights every layer gets
// floor(rest / layers).
[[nodiscard]] ExpertTierLayout plan_expert_tier_layout(
    std::size_t vram_slots, std::span<const ExpertLayerSpec> layers, std::uint32_t record_class,
    std::span<const std::uint32_t> weights = {});

// Checks that `layout` covers exactly `vram_slots` for `record_class`, gives
// no layer outside the class a quota, caps each quota at its expert count and
// leaves at least `selected` streaming slots.
[[nodiscard]] ValidationResult validate_expert_tier_layout(const ExpertTierLayout& layout,
                                                           std::size_t vram_slots,
                                                           std::span<const ExpertLayerSpec> layers,
                                                           std::uint32_t record_class);

enum class ExpertLoopRetention : std::uint8_t {
    // Plain LRU: an expert used by an earlier pass may be evicted before the
    // next pass of the same token.
    Off,
    // Prefer not to evict an expert a looped layer used earlier in this token
    // while that layer still has passes left.
    WithinToken,
};

struct ExpertTierPolicy {
    ExpertLoopRetention loop_retention{ExpertLoopRetention::WithinToken};
};

// One record class's VRAM arena: per-layer quotas followed by one streaming
// LRU. Slots are indices into the class's arena.
class ExpertVramPartition {
public:
    struct Hit {
        int slot{-1};
        bool quota{false};
    };

    struct Admission {
        int slot{-1};
        // Global key (ExpertKeySpace) evicted from that slot, or -1 when it
        // was free. The quota stores bare expert ids internally; admit()
        // widens them so callers see the key space of the RAM tier.
        std::int64_t victim{-1};
        // The new expert went to the layer's resident quota.
        bool quota{false};
        // The victim was a quota resident (and must be demoted to RAM).
        bool victim_quota{false};
        bool retention_override{false};
    };

    void configure(const ExpertTierLayout& layout, std::span<const ExpertLayerSpec> layers,
                   ExpertKeySpace keys, ExpertTierPolicy policy = {});

    // Forgets every resident expert but keeps the layout.
    void reset();

    [[nodiscard]] const ExpertTierLayout& layout() const noexcept { return layout_; }

    void begin_token() noexcept;
    // Releases the in-flight set (everything touched since the previous
    // begin_pass) and records which pass of `layer` is about to run.
    void begin_pass(int layer, std::uint32_t pass = 0);

    // Resident hit: touches and protects a quota slot, or touches and stamps a
    // streaming slot. A quota hit also drops any stale stream mapping.
    [[nodiscard]] Hit find_hit(int layer, std::uint32_t expert);

    // Assigns a slot to a selected expert that was not a hit. Ranks below the
    // layer's admission limit try its quota first (`force_quota` ignores the
    // limit); all others stream.
    Admission admit(int layer, std::uint32_t expert, std::uint32_t rank, bool force_quota = false);

    // Presence checks; they do not touch LRU state. resident() includes the
    // transient streaming region.
    [[nodiscard]] bool resident(int layer, std::uint32_t expert) const;
    [[nodiscard]] bool quota_resident(int layer, std::uint32_t expert) const;
    [[nodiscard]] int slot_of(int layer, std::uint32_t expert) const;

private:
    [[nodiscard]] bool layer_in_range(int layer) const noexcept {
        return layer >= 0 && static_cast<std::size_t>(layer) < quotas_.size();
    }
    [[nodiscard]] bool mid_loop(int layer) const noexcept;
    void mark_stream(int slot);

    ExpertTierLayout layout_;
    ExpertKeySpace keys_;
    ExpertTierPolicy policy_;
    std::vector<LayerResidentQuota> quotas_;
    ExpertSlotLru stream_;
    std::size_t stream_base_{};
    // Loop retention state, per physical layer and per stream slot.
    std::vector<std::uint32_t> passes_;
    std::vector<std::uint32_t> pass_;
    std::vector<std::uint64_t> pass_epoch_;
    std::vector<std::uint64_t> stream_epoch_;
    std::vector<std::uint64_t> stream_stamp_;
    std::uint64_t epoch_{1};
    std::uint64_t stamp_{1};
    bool looped_{};
};

// One prefill wave of a layer's misses: a contiguous slice of the
// mass-descending miss list that one placement can map at once. The first
// wave may use the resident quota and the streaming region; every later wave
// only streams, so its admissions never displace an expert a later wave will
// need.
struct ExpertWave {
    std::size_t begin{};
    std::size_t count{};
    std::size_t first_rank{};
};

// Splits `misses` into waves for a layer that may claim `resident` quota slots
// (ExpertTierLayout::resident_admissions) next to `stream` streaming slots;
// `limit` caps one wave (the layer's expert count). `out` is cleared first.
void plan_expert_waves(std::size_t misses, std::size_t resident, std::size_t stream,
                       std::size_t limit, std::vector<ExpertWave>& out);

struct ExpertTierStats {
    std::uint64_t quota_hits{};
    std::uint64_t stream_hits{};
    std::uint64_t ram_hits{};
    std::uint64_t nvme_reads{};
    std::uint64_t quota_admissions{};
    std::uint64_t stream_admissions{};
    std::uint64_t demotions{};
    std::uint64_t retention_overrides{};
};

// Capacities of one record class. An empty `layout.quota` asks for
// plan_expert_tier_layout(vram_slots, ...); otherwise the layout is used as
// given (after validation), which is the hook a tuner uses to size quotas.
struct ExpertTierClassConfig {
    std::size_t vram_slots{};
    std::size_t ram_slots{};
    ExpertTierLayout layout;
};

// Exclusive VRAM/RAM placement over every record class of a model.
//
// One pass's flow (all copies on the caller's compute stream, in order):
//   1. place() classifies the requested experts and reserves slots.
//      Demotions name a VRAM slot to copy D2H into a RAM slot; NVMe reads name
//      RAM slots the host may write (the caller must synchronize first when
//      that slot is still the source of an enqueued H2D).
//   2. The caller copies, reads and uploads.
//   3. uploaded() drops the RAM mapping of a promoted resident: from then on
//      the expert lives only in VRAM. The caller keeps the slot copy-pending
//      until the stream is synchronized, so a later host write to that slot
//      cannot race the in-flight upload.
class ExpertTierCache {
public:
    struct Entry {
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

    // Reused by the caller across placements; place() keeps its capacity.
    struct Placement {
        std::vector<Entry> entries;
        std::vector<Demotion> demotions;
        std::size_t count{};
        std::uint32_t record_class{};
    };

    struct PreloadSlot {
        int vram_slot{-1};
        int ram_slot{-1};
    };

    [[nodiscard]] ValidationResult configure(std::span<const ExpertLayerSpec> layers,
                                             std::span<const ExpertTierClassConfig> classes,
                                             ExpertTierPolicy policy = {});

    // Forgets every mapping and the statistics but keeps the layout. The
    // caller must have synchronized the stream first.
    void reset();

    [[nodiscard]] ExpertKeySpace keys() const noexcept { return keys_; }
    [[nodiscard]] std::size_t classes() const noexcept { return classes_.size(); }
    // Record class of `layer`, or -1 for a layer without routed experts.
    [[nodiscard]] int record_class(int layer) const noexcept;
    [[nodiscard]] const ExpertTierLayout& layout(std::uint32_t record_class = 0) const;
    [[nodiscard]] std::size_t ram_capacity(std::uint32_t record_class = 0) const;
    [[nodiscard]] std::size_t ram_resident_count(std::uint32_t record_class = 0) const;
    [[nodiscard]] const ExpertTierStats& stats() const noexcept { return stats_; }

    // Token and pass boundaries (see the file comment).
    void begin_token() noexcept;
    void begin_pass(int layer, std::uint32_t pass = 0);

    // Touches the LRUs for one candidate and protects a resident hit, as
    // place() does; returns the VRAM slot or -1. Used to classify a prefill
    // layer's residents before any wave is placed.
    [[nodiscard]] ExpertVramPartition::Hit touch(int layer, std::uint32_t expert);

    // Classifies and admits `experts` for `layer` and names every demotion
    // the admissions cause. `first_rank` is the first expert's rank (its
    // position in the layer's weight-descending order); only ranks below the
    // layer's admission limit claim a quota slot. The caller begins the pass;
    // a prefill layer places its hits, computes them, begins a new pass and
    // then places one miss wave per pass. Duplicate ids share one slot.
    //
    // `extra_protected` names RAM keys these admissions must not recycle (for
    // example records the CPU is computing from); they are only protected,
    // not touched or classified. Returns false when a slot cannot be claimed.
    bool place(int layer, std::span<const std::uint32_t> experts, std::size_t first_rank,
               Placement& out, std::span<const std::int64_t> extra_protected = {});

    // One decode pass: begin_pass(layer, pass), then place() of the
    // rank-ordered selected set.
    bool place_selected(int layer, std::span<const std::uint32_t> selected, Placement& out,
                        std::uint32_t pass = 0);

    // After the caller enqueued the upload of a promoted entry.
    void uploaded(int layer, std::uint32_t expert, int ram_slot);

    // Maps one layer's whole expert set for a startup preload: the first
    // quota_of(layer) experts fill the resident quota, the rest the RAM LRU.
    // Returns false when the tiers cannot hold the set.
    bool preload_layer(int layer, std::span<const std::uint32_t> experts,
                       std::vector<PreloadSlot>& out);

    [[nodiscard]] bool vram_resident(int layer, std::uint32_t expert) const;
    [[nodiscard]] bool quota_resident(int layer, std::uint32_t expert) const;
    [[nodiscard]] bool ram_resident(int layer, std::uint32_t expert) const;
    // VRAM slot (quota or stream) of `expert`, or -1.
    [[nodiscard]] int slot_of(int layer, std::uint32_t expert) const;
    // Pinned-RAM slot of `expert`, or -1.
    [[nodiscard]] int ram_slot_of(int layer, std::uint32_t expert) const;
    // Exclusive-tier view: VRAM (quota or transient stream) first, then RAM.
    [[nodiscard]] ExpertResidencyTier tier(int layer, std::uint32_t expert) const;

private:
    struct ClassState {
        ExpertVramPartition vram;
        ExpertSlotLru ram;
    };

    [[nodiscard]] ClassState* state(int layer) noexcept;
    [[nodiscard]] const ClassState* state(int layer) const noexcept;

    std::vector<ClassState> classes_;
    std::vector<int> class_of_;
    ExpertKeySpace keys_;
    ExpertTierStats stats_;
    std::vector<std::int64_t> protected_keys_;
    std::vector<std::size_t> misses_;
};

}  // namespace strata
