#pragma once

// LoopCD (loop-wise contrastive decoding) for Inkling 2 Mini: the next-token
// distribution is extrapolated away from the logits of the first pass through
// the looped core. Docs: docs/models/inkling2-loopcd.md.
//
// This header holds the parts that do not touch a device: the option string,
// the adaptive guidance weight of the paper's Eq. (4), and the logit combine.
// The CUDA runtime mirrors the weight in a kernel (fp32, a block per row) and
// the CPU reference calls these functions, so a device/CPU comparison isolates
// what the arithmetic order costs and nothing else. The spec types are shared by
// RuntimeOptions, the CPU reference options and the CLI parsers.

#include "strata/platform/result.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace strata::inkling2 {

enum class LoopcdMode : std::uint8_t {
    Off,       // exactly the path every earlier build ran
    // w = w_max * (1 - (p1 - p2)) from softmax(z3), the paper's Eq. (4).
    Adaptive,
    // w = strength, unchanged for every token.
    Fixed,
};

struct LoopcdSpec {
    LoopcdMode mode{LoopcdMode::Off};
    // `w_max` for Adaptive, the constant for Fixed. Ignored when Off. The
    // paper's generation sweeps degrade sharply past 0.6, so 0.5 is the default.
    double strength{0.5};

    [[nodiscard]] bool enabled() const noexcept { return mode != LoopcdMode::Off; }
    friend bool operator==(const LoopcdSpec&, const LoopcdSpec&) = default;
};

// "0"/"off"/"" -> Off, "adaptive" -> Adaptive with strength 0.5,
// "fixed:<w>" -> Fixed with that constant (0 <= w <= 1).
[[nodiscard]] ParseResult<LoopcdSpec> parse_loopcd_spec(std::string_view text);

// "off", "adaptive" or "fixed:<w>"; the canonical spelling of a spec.
[[nodiscard]] std::string loopcd_spec_name(const LoopcdSpec& spec);

// softmax the (already softcapped, unpadded-vocabulary) logits and return the
// paper's guidance weight for them: 0 when the spec is Off.
[[nodiscard]] double loopcd_weight(const LoopcdSpec& spec, std::span<const float> logits);

// logits[i] += w * (logits[i] - reference[i]). With w == 0 every entry keeps its
// exact bits, which is the plumbing's bit-identity gate.
void loopcd_combine(std::span<float> logits, std::span<const float> reference, double w);

}  // namespace strata::inkling2
