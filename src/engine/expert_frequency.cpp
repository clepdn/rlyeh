#include "strata/engine/expert_frequency.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace strata {

ValidationResult ExpertFrequencyCache::configure(std::span<const ExpertLayerSpec> layers,
                                                 std::span<const std::size_t> class_slots,
                                                 ExpertFrequencyPolicy policy) {
    ValidationResult result = validate_expert_layers(layers, class_slots.size());
    if (!(policy.decay > 0.0 && policy.decay <= 1.0) || !(policy.ratio >= 1.0) || !(policy.margin >= 0.0)) {
        result.errors.push_back("expert frequency policy needs 0 < decay <= 1, ratio >= 1, margin >= 0");
    }
    if (!result.ok()) return result;
    layers_.assign(layers.begin(), layers.end());
    keys_ = expert_key_space(layers);
    policy_ = policy;
    owner_.assign(class_slots.size(), {});
    for (std::size_t c = 0; c < class_slots.size(); ++c) owner_[c].assign(class_slots[c], -1);
    weakest_.assign(class_slots.size(), {});
    reset();
    return result;
}

void ExpertFrequencyCache::reset() {
    const auto keys = static_cast<std::size_t>(keys_.stride()) * layers_.size();
    score_.assign(keys, 0.0);
    slot_.assign(keys, -1);
    for (auto& slots : owner_) std::fill(slots.begin(), slots.end(), -1);
    usable_.resize(owner_.size());
    for (std::size_t c = 0; c < owner_.size(); ++c) usable_[c] = owner_[c].size();
    stats_ = {};
}

std::size_t ExpertFrequencyCache::reserve_slots(std::span<const std::size_t> counts,
                                                std::vector<ExpertSlotRelease>& released) {
    std::size_t total = 0;
    for (std::size_t c = 0; c < owner_.size() && c < counts.size(); ++c) {
        const auto n = std::min(counts[c], usable_[c]);
        for (std::size_t s = usable_[c] - n; s < usable_[c]; ++s) {
            const auto key = owner_[c][s];
            if (key < 0) continue;
            // The resident stops being read from VRAM; the slot's memory is
            // about to hold the caller's own buffers.
            slot_[static_cast<std::size_t>(key)] = -1;
            owner_[c][s] = -1;
            released.push_back({keys_.layer_of(key), keys_.expert_of(key), static_cast<std::uint32_t>(c), s});
        }
        usable_[c] -= n;
        total += n;
    }
    return total;
}

void ExpertFrequencyCache::release_slots() noexcept {
    for (std::size_t c = 0; c < owner_.size(); ++c) usable_[c] = owner_[c].size();
}

bool ExpertFrequencyCache::valid(int layer, std::uint32_t expert) const noexcept {
    return layer >= 0 && static_cast<std::size_t>(layer) < layers_.size() &&
           expert < layers_[static_cast<std::size_t>(layer)].experts;
}

void ExpertFrequencyCache::observe(int layer, std::uint32_t expert, double weight) {
    if (!valid(layer, expert)) return;
    const auto key = static_cast<std::size_t>(keys_.key(layer, expert));
    score_[key] += weight;
    ++stats_.observed;
    if (slot_[key] >= 0) ++stats_.resident_uses;
}

void ExpertFrequencyCache::end_tokens(std::uint32_t tokens) {
    if (tokens == 0 || policy_.decay == 1.0) return;
    const double factor = std::pow(policy_.decay, static_cast<double>(tokens));
    for (auto& s : score_) s *= factor;
}

std::size_t ExpertFrequencyCache::plan(std::size_t budget, std::vector<ExpertPromotion>& out) {
    if (budget == 0) return 0;
    // Non-resident candidates with a positive score, best first.
    candidates_.clear();
    for (std::size_t layer = 0; layer < layers_.size(); ++layer) {
        if (!layers_[layer].routed()) continue;
        for (std::uint32_t e = 0; e < layers_[layer].experts; ++e) {
            const auto key = keys_.key(static_cast<int>(layer), e);
            if (slot_[static_cast<std::size_t>(key)] < 0 && score_[static_cast<std::size_t>(key)] > 0.0) {
                candidates_.push_back(key);
            }
        }
    }
    std::sort(candidates_.begin(), candidates_.end(), [&](std::int64_t a, std::int64_t b) {
        const double sa = score_[static_cast<std::size_t>(a)], sb = score_[static_cast<std::size_t>(b)];
        return sa != sb ? sa > sb : a < b;
    });
    // Per class: free slots first (as slot indices encoded -1 - slot), then
    // residents weakest first. Consumed from the back.
    for (std::size_t c = 0; c < owner_.size(); ++c) {
        auto& weak = weakest_[c];
        weak.clear();
        for (std::size_t s = 0; s < usable_[c]; ++s) {
            if (owner_[c][s] >= 0) weak.push_back(owner_[c][s]);
        }
        std::sort(weak.begin(), weak.end(), [&](std::int64_t a, std::int64_t b) {
            const double sa = score_[static_cast<std::size_t>(a)], sb = score_[static_cast<std::size_t>(b)];
            return sa != sb ? sa > sb : a > b;
        });
        for (std::size_t s = usable_[c]; s-- > 0;) {
            if (owner_[c][s] < 0) weak.push_back(-1 - static_cast<std::int64_t>(s));
        }
    }
    std::size_t planned = 0;
    for (const auto key : candidates_) {
        if (planned == budget) break;
        const int layer = keys_.layer_of(key);
        const auto c = layers_[static_cast<std::size_t>(layer)].record_class;
        auto& weak = weakest_[c];
        if (weak.empty()) continue;
        const auto victim = weak.back();
        ExpertPromotion p;
        p.layer = layer;
        p.expert = keys_.expert_of(key);
        p.record_class = c;
        if (victim < 0) {
            p.slot = static_cast<std::size_t>(-1 - victim);
        } else {
            const double vs = score_[static_cast<std::size_t>(victim)];
            if (!(score_[static_cast<std::size_t>(key)] > policy_.ratio * vs + policy_.margin)) continue;
            p.slot = static_cast<std::size_t>(slot_[static_cast<std::size_t>(victim)]);
            p.victim_layer = keys_.layer_of(victim);
            p.victim_expert = keys_.expert_of(victim);
            slot_[static_cast<std::size_t>(victim)] = -1;
            ++stats_.evictions;
        }
        weak.pop_back();
        owner_[c][p.slot] = key;
        slot_[static_cast<std::size_t>(key)] = static_cast<int>(p.slot);
        out.push_back(p);
        ++stats_.promotions;
        ++planned;
    }
    return planned;
}

int ExpertFrequencyCache::slot_of(int layer, std::uint32_t expert) const noexcept {
    return valid(layer, expert) ? slot_[static_cast<std::size_t>(keys_.key(layer, expert))] : -1;
}

double ExpertFrequencyCache::score(int layer, std::uint32_t expert) const noexcept {
    return valid(layer, expert) ? score_[static_cast<std::size_t>(keys_.key(layer, expert))] : 0.0;
}

std::size_t ExpertFrequencyCache::slots(std::uint32_t record_class) const noexcept {
    return record_class < owner_.size() ? owner_[record_class].size() : 0;
}

std::size_t ExpertFrequencyCache::usable_slots(std::uint32_t record_class) const noexcept {
    return record_class < usable_.size() ? usable_[record_class] : 0;
}

std::size_t ExpertFrequencyCache::resident(std::uint32_t record_class) const noexcept {
    if (record_class >= owner_.size()) return 0;
    return static_cast<std::size_t>(std::count_if(owner_[record_class].begin(), owner_[record_class].end(),
                                                  [](std::int64_t k) { return k >= 0; }));
}

}  // namespace strata
