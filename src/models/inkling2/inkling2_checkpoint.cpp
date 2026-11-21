#include "strata/models/inkling2/inkling2_checkpoint.hpp"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::inkling2 {

Inkling2Config parse_inkling2_config(const GgufMetadata& metadata) {
    (void)metadata;
    return {};
}

std::vector<Inkling2TensorSpec> expected_tensors(const Inkling2Config& config) {
    std::vector<Inkling2TensorSpec> expected;
    (void)config;
    return expected;
}

const Inkling2TensorView* Inkling2Checkpoint::find(std::string_view name) const noexcept {
    for (const auto& view : tensors) {
        if (view.name == name) return &view;
    }
    return nullptr;
}

}  // namespace strata::inkling2
