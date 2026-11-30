#include "strata/models/inkling2/inkling2_loopcd.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>

namespace strata::inkling2 {
namespace {

std::string_view trim(std::string_view text) {
    constexpr std::string_view whitespace = " \t\r\n\f\v";
    const auto first = text.find_first_not_of(whitespace);
    if (first == std::string_view::npos) return {};
    return text.substr(first, text.find_last_not_of(whitespace) - first + 1);
}

}  // namespace

ParseResult<LoopcdSpec> parse_loopcd_spec(const std::string_view text) {
    ParseResult<LoopcdSpec> result;
    const auto value = trim(text);
    if (value.empty() || value == "0" || value == "off") {
        result.value = LoopcdSpec{};
        return result;
    }
    if (value == "adaptive") {
        result.value = LoopcdSpec{LoopcdMode::Adaptive, 0.5};
        return result;
    }
    constexpr std::string_view prefix = "fixed:";
    if (value.starts_with(prefix)) {
        const auto digits = value.substr(prefix.size());
        double strength = 0.0;
        const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), strength,
                                            std::chars_format::general);
        if (digits.empty() || parsed.ec != std::errc{} || parsed.ptr != digits.data() + digits.size() ||
            !(strength >= 0.0 && strength <= 1.0)) {
            result.errors.emplace_back("LoopCD fixed strength must be a number in [0, 1]: " +
                                       std::string(value));
            return result;
        }
        result.value = LoopcdSpec{LoopcdMode::Fixed, strength};
        return result;
    }
    result.errors.emplace_back(
        "LoopCD takes 0, off, adaptive or fixed:<w> (0 <= w <= 1), not: " + std::string(value));
    return result;
}

std::string loopcd_spec_name(const LoopcdSpec& spec) {
    switch (spec.mode) {
        case LoopcdMode::Off:
            return "off";
        case LoopcdMode::Adaptive:
            return "adaptive";
        case LoopcdMode::Fixed:
            break;
    }
    std::array<char, 32> buffer{};
    const auto written = std::to_chars(buffer.data(), buffer.data() + buffer.size(), spec.strength,
                                       std::chars_format::general);
    return "fixed:" + std::string(buffer.data(), written.ptr);
}

double loopcd_weight(const LoopcdSpec& spec, const std::span<const float> logits) {
    if (!spec.enabled() || logits.empty()) return 0.0;
    if (spec.mode == LoopcdMode::Fixed) return spec.strength;
    // The paper's Eq. (4): w = w_max (1 - (p(1) - p(2))) over softmax(z3). The
    // margin is a ratio of exponentials, so the normaliser cancels and only the
    // two leading logits and the sum of exp(logit - max) are needed.
    float top1 = -INFINITY;
    float top2 = -INFINITY;
    for (const float value : logits) {
        if (value > top1) {
            top2 = top1;
            top1 = value;
        } else if (value > top2) {
            top2 = value;
        }
    }
    double total = 0.0;
    for (const float value : logits) total += std::exp(static_cast<double>(value) - top1);
    if (!(total > 0.0)) return 0.0;
    const double p1 = 1.0 / total;
    const double p2 = std::exp(static_cast<double>(top2) - top1) / total;
    const double weight = spec.strength * (1.0 - (p1 - p2));
    return std::clamp(weight, 0.0, spec.strength);
}

void loopcd_combine(const std::span<float> logits, const std::span<const float> reference,
                    const double weight) {
    if (!(weight != 0.0) || reference.size() != logits.size()) return;
    const auto w = static_cast<float>(weight);
    for (std::size_t i = 0; i < logits.size(); ++i) {
        logits[i] = logits[i] + w * (logits[i] - reference[i]);
    }
}

}  // namespace strata::inkling2
