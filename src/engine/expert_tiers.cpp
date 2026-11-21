#include "strata/engine/expert_tiers.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace strata {

namespace {

[[nodiscard]] bool in_class(const ExpertLayerSpec& layer, std::uint32_t record_class) noexcept {
    return layer.routed() && layer.record_class == record_class;
}

}  // namespace

// ------------------------------------------------------------------ layout --

std::size_t ExpertTierLayout::resident_total() const noexcept {
    std::size_t total = 0;
    for (const auto slots : quota) total += slots;
    return total;
}

std::uint32_t ExpertTierLayout::max_quota() const noexcept {
    std::uint32_t widest = 0;
    for (const auto slots : quota) widest = std::max(widest, slots);
    return widest;
}

ExpertTierLayout plan_expert_tier_layout(std::size_t vram_slots,
                                         std::span<const ExpertLayerSpec> layers,
                                         std::uint32_t record_class,
                                         std::span<const std::uint32_t> weights) {
    ExpertTierLayout layout;
    layout.quota.assign(layers.size(), 0U);
    layout.admit_ranks.assign(layers.size(), 0U);
    layout.total_slots = vram_slots;
    std::size_t minimum_stream = 1U;
    std::uint64_t total_weight = 0;
    const auto weight_of = [&](std::size_t index) -> std::uint64_t {
        if (!weights.empty()) return index < weights.size() ? weights[index] : 0U;
        return layers[index].passes_per_token;
    };
    for (std::size_t index = 0; index < layers.size(); ++index) {
        if (!in_class(layers[index], record_class)) continue;
        minimum_stream = std::max<std::size_t>(minimum_stream, layers[index].selected);
        total_weight += weight_of(index);
    }
    const std::uint64_t available =
        vram_slots > minimum_stream ? static_cast<std::uint64_t>(vram_slots - minimum_stream) : 0U;
    std::size_t resident = 0;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        if (!in_class(layers[index], record_class) || total_weight == 0U) continue;
        const std::uint64_t share = available * weight_of(index) / total_weight;
        const auto slots = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(share, layers[index].experts));
        layout.quota[index] = slots;
        layout.admit_ranks[index] = slots;
        resident += slots;
    }
    layout.stream_slots = vram_slots - resident;
    return layout;
}

ValidationResult validate_expert_tier_layout(const ExpertTierLayout& layout, std::size_t vram_slots,
                                             std::span<const ExpertLayerSpec> layers,
                                             std::uint32_t record_class) {
    ValidationResult result;
    const std::string where = "expert tier layout of record class " + std::to_string(record_class);
    if (layout.quota.size() != layers.size() || layout.admit_ranks.size() != layers.size()) {
        result.errors.push_back(where + " does not have one quota and admission limit per layer");
        return result;
    }
    std::size_t minimum_stream = 1U;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        const auto quota = layout.quota[index];
        if (!in_class(layers[index], record_class)) {
            if (quota != 0U)
                result.errors.push_back(where + " gives layer " + std::to_string(index) +
                                        " a quota outside the class");
            continue;
        }
        minimum_stream = std::max<std::size_t>(minimum_stream, layers[index].selected);
        if (quota > layers[index].experts)
            result.errors.push_back(where + " gives layer " + std::to_string(index) + " " +
                                    std::to_string(quota) + " resident slots for " +
                                    std::to_string(layers[index].experts) + " experts");
    }
    if (layout.total_slots != vram_slots || layout.resident_total() + layout.stream_slots != vram_slots)
        result.errors.push_back(where + " does not cover its " + std::to_string(vram_slots) +
                                " VRAM slots");
    if (layout.stream_slots < minimum_stream)
        result.errors.push_back(where + " has " + std::to_string(layout.stream_slots) +
                                " streaming slots, fewer than one pass selects (" +
                                std::to_string(minimum_stream) + ")");
    return result;
}

void plan_expert_waves(std::size_t misses, std::size_t resident, std::size_t stream,
                       std::size_t limit, std::vector<ExpertWave>& out) {
    out.clear();
    const std::size_t first = std::min(resident + stream, limit);
    std::size_t begin = 0;
    if (misses > 0U && first > 0U) {
        const std::size_t count = std::min(misses, first);
        out.push_back(ExpertWave{begin, count, begin});
        begin += count;
    }
    const std::size_t stride = std::min(std::max<std::size_t>(1U, stream), std::max<std::size_t>(1U, limit));
    while (begin < misses) {
        const std::size_t count = std::min(misses - begin, stride);
        out.push_back(ExpertWave{begin, count, begin});
        begin += count;
    }
}

// --------------------------------------------------------- VRAM partition --

void ExpertVramPartition::configure(const ExpertTierLayout& layout,
                                    std::span<const ExpertLayerSpec> layers, ExpertKeySpace keys,
                                    ExpertTierPolicy policy) {
    layout_ = layout;
    keys_ = keys;
    policy_ = policy;
    quotas_.assign(layers.size(), LayerResidentQuota{});
    passes_.assign(layers.size(), 1U);
    looped_ = false;
    std::size_t base = 0;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        passes_[index] = std::max<std::uint32_t>(1U, layers[index].passes_per_token);
        if (layers[index].routed() && passes_[index] > 1U) looped_ = true;
        const auto quota = layout.quota_of(static_cast<int>(index));
        if (quota == 0U) continue;
        quotas_[index].reset(quota, static_cast<int>(base));
        base += quota;
    }
    looped_ = looped_ && policy.loop_retention == ExpertLoopRetention::WithinToken;
    stream_base_ = base;
    reset();
}

void ExpertVramPartition::reset() {
    for (auto& quota : quotas_) quota.reset(quota.capacity(), quota.base_slot());
    stream_.reset(layout_.stream_slots);
    pass_.assign(quotas_.size(), 0U);
    pass_epoch_.assign(quotas_.size(), 0U);
    stream_epoch_.assign(layout_.stream_slots, 0U);
    stream_stamp_.assign(layout_.stream_slots, 0U);
    epoch_ = 1;
    stamp_ = 1;
}

void ExpertVramPartition::begin_token() noexcept { ++epoch_; }

void ExpertVramPartition::begin_pass(int layer, std::uint32_t pass) {
    ++stamp_;
    if (!layer_in_range(layer)) return;
    const auto index = static_cast<std::size_t>(layer);
    quotas_[index].unprotect_all();
    pass_[index] = pass;
    pass_epoch_[index] = epoch_;
}

bool ExpertVramPartition::mid_loop(int layer) const noexcept {
    if (!looped_ || !layer_in_range(layer)) return false;
    const auto index = static_cast<std::size_t>(layer);
    return passes_[index] > 1U && pass_epoch_[index] == epoch_ && pass_[index] + 1U < passes_[index];
}

void ExpertVramPartition::mark_stream(int slot) {
    const auto index = static_cast<std::size_t>(slot);
    stream_stamp_[index] = stamp_;
    stream_epoch_[index] = epoch_;
}

ExpertVramPartition::Hit ExpertVramPartition::find_hit(int layer, std::uint32_t expert) {
    if (!layer_in_range(layer)) return {};
    auto& quota = quotas_[static_cast<std::size_t>(layer)];
    const std::int64_t key = keys_.key(layer, expert);
    const int local = quota.find(static_cast<std::int64_t>(expert));
    if (local >= 0) {
        quota.touch(local, epoch_);
        quota.protect(local);
        stream_.erase(key);
        return {quota.slot(local), true};
    }
    const int stream_slot = stream_.find(key);
    if (stream_slot >= 0) {
        stream_.touch(stream_slot);
        mark_stream(stream_slot);
        return {static_cast<int>(stream_base_) + stream_slot, false};
    }
    return {};
}

ExpertVramPartition::Admission ExpertVramPartition::admit(int layer, std::uint32_t expert,
                                                          std::uint32_t rank, bool force_quota) {
    if (!layer_in_range(layer)) return {};
    auto& quota = quotas_[static_cast<std::size_t>(layer)];
    const std::int64_t key = keys_.key(layer, expert);
    if (force_quota || rank < layout_.admit_ranks_of(layer)) {
        const auto local = quota.admit(static_cast<std::int64_t>(expert), epoch_, mid_loop(layer));
        if (local.local >= 0) {
            stream_.erase(key);
            const std::int64_t victim =
                local.victim >= 0 ? keys_.key(layer, static_cast<std::uint32_t>(local.victim)) : -1;
            return {quota.slot(local.local), victim, true, local.victim >= 0,
                    local.retention_override};
        }
    }
    // A stream slot touched in the current pass is in flight; a slot holding
    // an expert of a looped layer that still has passes left this token is
    // retained (evicted only when nothing else is left).
    const auto filter = [this](int slot) {
        const auto index = static_cast<std::size_t>(slot);
        if (stream_stamp_[index] == stamp_) return SlotVerdict::Pinned;
        if (looped_ && stream_epoch_[index] == epoch_) {
            const std::int64_t current = stream_.key_of(slot);
            if (current >= 0 && mid_loop(keys_.layer_of(current))) return SlotVerdict::Retained;
        }
        return SlotVerdict::Evictable;
    };
    const auto acquired = stream_.acquire(key, {}, filter);
    if (acquired.slot < 0) return {};
    mark_stream(acquired.slot);
    return {static_cast<int>(stream_base_) + acquired.slot, acquired.victim, false, false,
            acquired.retention_override};
}

bool ExpertVramPartition::resident(int layer, std::uint32_t expert) const {
    if (!layer_in_range(layer)) return false;
    return quotas_[static_cast<std::size_t>(layer)].find(static_cast<std::int64_t>(expert)) >= 0 ||
           stream_.find(keys_.key(layer, expert)) >= 0;
}

bool ExpertVramPartition::quota_resident(int layer, std::uint32_t expert) const {
    if (!layer_in_range(layer)) return false;
    return quotas_[static_cast<std::size_t>(layer)].find(static_cast<std::int64_t>(expert)) >= 0;
}

int ExpertVramPartition::slot_of(int layer, std::uint32_t expert) const {
    if (!layer_in_range(layer)) return -1;
    const auto& quota = quotas_[static_cast<std::size_t>(layer)];
    const int local = quota.find(static_cast<std::int64_t>(expert));
    if (local >= 0) return quota.slot(local);
    const int stream_slot = stream_.find(keys_.key(layer, expert));
    return stream_slot >= 0 ? static_cast<int>(stream_base_) + stream_slot : -1;
}

// ------------------------------------------------------------- tier cache --

ValidationResult ExpertTierCache::configure(std::span<const ExpertLayerSpec> layers,
                                            std::span<const ExpertTierClassConfig> classes,
                                            ExpertTierPolicy policy) {
    auto result = validate_expert_layers(layers, classes.size());
    if (!result.ok()) return result;
    keys_ = expert_key_space(layers);
    class_of_.assign(layers.size(), -1);
    for (std::size_t index = 0; index < layers.size(); ++index)
        if (layers[index].routed()) class_of_[index] = static_cast<int>(layers[index].record_class);
    classes_.assign(classes.size(), ClassState{});
    for (std::size_t index = 0; index < classes.size(); ++index) {
        const auto record_class = static_cast<std::uint32_t>(index);
        ExpertTierLayout layout =
            classes[index].layout.quota.empty()
                ? plan_expert_tier_layout(classes[index].vram_slots, layers, record_class)
                : classes[index].layout;
        if (layout.admit_ranks.empty()) layout.admit_ranks = layout.quota;
        auto checked = validate_expert_tier_layout(layout, classes[index].vram_slots, layers,
                                                   record_class);
        for (auto& error : checked.errors) result.errors.push_back(std::move(error));
        classes_[index].vram.configure(layout, layers, keys_, policy);
        classes_[index].ram.reset(classes[index].ram_slots);
    }
    stats_ = {};
    return result;
}

void ExpertTierCache::reset() {
    for (auto& entry : classes_) {
        entry.vram.reset();
        entry.ram.reset(entry.ram.capacity());
    }
    stats_ = {};
}

int ExpertTierCache::record_class(int layer) const noexcept {
    if (layer < 0 || static_cast<std::size_t>(layer) >= class_of_.size()) return -1;
    return class_of_[static_cast<std::size_t>(layer)];
}

ExpertTierCache::ClassState* ExpertTierCache::state(int layer) noexcept {
    const int index = record_class(layer);
    return index < 0 ? nullptr : &classes_[static_cast<std::size_t>(index)];
}

const ExpertTierCache::ClassState* ExpertTierCache::state(int layer) const noexcept {
    const int index = record_class(layer);
    return index < 0 ? nullptr : &classes_[static_cast<std::size_t>(index)];
}

const ExpertTierLayout& ExpertTierCache::layout(std::uint32_t record_class) const {
    return classes_.at(record_class).vram.layout();
}

std::size_t ExpertTierCache::ram_capacity(std::uint32_t record_class) const {
    return classes_.at(record_class).ram.capacity();
}

std::size_t ExpertTierCache::ram_resident_count(std::uint32_t record_class) const {
    return classes_.at(record_class).ram.size();
}

void ExpertTierCache::begin_token() noexcept {
    for (auto& entry : classes_) entry.vram.begin_token();
}

void ExpertTierCache::begin_pass(int layer, std::uint32_t pass) {
    if (auto* entry = state(layer)) entry->vram.begin_pass(layer, pass);
}

ExpertVramPartition::Hit ExpertTierCache::touch(int layer, std::uint32_t expert) {
    auto* entry = state(layer);
    if (entry == nullptr) return {};
    const auto hit = entry->vram.find_hit(layer, expert);
    if (hit.slot >= 0) ++(hit.quota ? stats_.quota_hits : stats_.stream_hits);
    return hit;
}

bool ExpertTierCache::place(int layer, std::span<const std::uint32_t> experts,
                            std::size_t first_rank, Placement& out,
                            std::span<const std::int64_t> extra_protected) {
    const std::size_t count = experts.size();
    out.entries.assign(count, Entry{});
    out.demotions.clear();
    out.count = count;
    auto* entry = state(layer);
    if (entry == nullptr) return false;
    out.record_class = static_cast<std::uint32_t>(record_class(layer));
    auto& vram = entry->vram;
    auto& ram = entry->ram;

    protected_keys_.assign(extra_protected.begin(), extra_protected.end());
    misses_.clear();
    for (std::size_t index = 0; index < count; ++index) {
        const std::uint32_t expert = experts[index];
        const std::int64_t key = keys_.key(layer, expert);
        const auto hit = vram.find_hit(layer, expert);
        if (hit.slot >= 0) {
            out.entries[index].vram_slot = hit.slot;
            out.entries[index].vram_hit = true;
            ++(hit.quota ? stats_.quota_hits : stats_.stream_hits);
            // A transient stream slot may still mirror a RAM copy; keep that
            // copy for the rest of the pass.
            if (ram.find(key) >= 0) protected_keys_.push_back(key);
            continue;
        }
        const int ram_slot = ram.find(key);
        if (ram_slot >= 0) {
            ram.touch(ram_slot);
            out.entries[index].ram_slot = ram_slot;
            protected_keys_.push_back(key);
            ++stats_.ram_hits;
        } else {
            out.entries[index].ssd = true;
            ++stats_.nvme_reads;
        }
        misses_.push_back(index);
    }
    const std::span<const std::int64_t> protected_span(protected_keys_);

    // VRAM admission first: each quota eviction demotes its victim to RAM,
    // which must not displace a requested expert that is still waiting for
    // its upload (protected above).
    for (const std::size_t index : misses_) {
        const auto rank = static_cast<std::uint32_t>(
            std::min<std::size_t>(first_rank + index, std::numeric_limits<std::uint32_t>::max()));
        const auto admission = vram.admit(layer, experts[index], rank);
        if (admission.slot < 0) return false;
        out.entries[index].vram_slot = admission.slot;
        out.entries[index].promote = admission.quota;
        ++(admission.quota ? stats_.quota_admissions : stats_.stream_admissions);
        if (admission.retention_override) ++stats_.retention_overrides;
        if (admission.victim_quota) {
            // `victim` is already a global key, so it lands in the same RAM
            // LRU that classification and uploaded() address.
            const auto destination = ram.acquire(admission.victim, protected_span);
            if (destination.slot >= 0) {
                out.demotions.push_back(Demotion{admission.slot, destination.slot});
                ++stats_.demotions;
            }
        }
    }
    // Then stage the NVMe misses. The RAM tier may already map the same key
    // (duplicate ids); acquire then reuses that slot.
    for (const std::size_t index : misses_) {
        if (!out.entries[index].ssd) continue;
        const auto destination = ram.acquire(keys_.key(layer, experts[index]), protected_span);
        if (destination.slot < 0) return false;
        out.entries[index].ram_slot = destination.slot;
    }
    return true;
}

bool ExpertTierCache::place_selected(int layer, std::span<const std::uint32_t> selected,
                                     Placement& out, std::uint32_t pass) {
    begin_pass(layer, pass);
    return place(layer, selected, 0U, out);
}

void ExpertTierCache::uploaded(int layer, std::uint32_t expert, int ram_slot) {
    if (ram_slot < 0) return;
    auto* entry = state(layer);
    if (entry == nullptr) return;
    const std::int64_t key = keys_.key(layer, expert);
    if (entry->ram.find(key) == ram_slot) entry->ram.erase(key);
}

bool ExpertTierCache::preload_layer(int layer, std::span<const std::uint32_t> experts,
                                    std::vector<PreloadSlot>& out) {
    out.clear();
    auto* entry = state(layer);
    if (entry == nullptr) return false;
    out.reserve(experts.size());
    entry->vram.begin_pass(layer, 0U);
    const std::size_t quota = entry->vram.layout().quota_of(layer);
    for (std::size_t index = 0; index < experts.size(); ++index) {
        PreloadSlot slot;
        if (index < quota) {
            const auto admission = entry->vram.admit(layer, experts[index],
                                                     static_cast<std::uint32_t>(index), true);
            // Preload runs against empty tiers, so no admission may evict.
            if (admission.slot < 0 || admission.victim_quota) return false;
            slot.vram_slot = admission.slot;
        } else {
            const auto destination = entry->ram.acquire(keys_.key(layer, experts[index]));
            if (destination.slot < 0) return false;
            slot.ram_slot = destination.slot;
        }
        out.push_back(slot);
    }
    return true;
}

bool ExpertTierCache::vram_resident(int layer, std::uint32_t expert) const {
    const auto* entry = state(layer);
    return entry != nullptr && entry->vram.resident(layer, expert);
}

bool ExpertTierCache::quota_resident(int layer, std::uint32_t expert) const {
    const auto* entry = state(layer);
    return entry != nullptr && entry->vram.quota_resident(layer, expert);
}

bool ExpertTierCache::ram_resident(int layer, std::uint32_t expert) const {
    const auto* entry = state(layer);
    return entry != nullptr && entry->ram.find(keys_.key(layer, expert)) >= 0;
}

int ExpertTierCache::slot_of(int layer, std::uint32_t expert) const {
    const auto* entry = state(layer);
    return entry == nullptr ? -1 : entry->vram.slot_of(layer, expert);
}

int ExpertTierCache::ram_slot_of(int layer, std::uint32_t expert) const {
    const auto* entry = state(layer);
    return entry == nullptr ? -1 : entry->ram.find(keys_.key(layer, expert));
}

ExpertResidencyTier ExpertTierCache::tier(int layer, std::uint32_t expert) const {
    const auto* entry = state(layer);
    if (entry == nullptr) return ExpertResidencyTier::None;
    if (entry->vram.resident(layer, expert)) return ExpertResidencyTier::Vram;
    if (entry->ram.find(keys_.key(layer, expert)) >= 0) return ExpertResidencyTier::Ram;
    return ExpertResidencyTier::None;
}

}  // namespace strata
