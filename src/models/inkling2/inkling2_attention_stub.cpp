#include "strata/models/inkling2/inkling2_attention.hpp"

namespace strata::inkling2 {

Inkling2Attention::~Inkling2Attention() = default;
bool Inkling2Attention::cuda_available() noexcept { return false; }
bool Inkling2Attention::initialize(int, int, void*, std::string& error, bool) {
    error = "Inkling 2 attention requires a CUDA build with SM75 support";
    return false;
}
bool Inkling2Attention::initialize(int, int, int, void*, std::string& error, bool) {
    error = "Inkling 2 attention requires a CUDA build with SM75 support";
    return false;
}
bool Inkling2Attention::reset(std::string& error) {
    return initialize(0, 0, nullptr, error);
}
bool Inkling2Attention::reset(int, std::string& error) {
    return initialize(0, 0, nullptr, error);
}
bool Inkling2Attention::kv4() const noexcept { return false; }
std::size_t Inkling2Attention::cartridge_bytes(int, bool) const noexcept { return 0U; }
bool Inkling2Attention::save_cartridge(std::span<std::byte>, int, int, int, bool, std::string& error) const {
    error = "Inkling 2 attention requires a CUDA build with SM75 support";
    return false;
}
bool Inkling2Attention::mount_cartridge(std::span<const std::byte>, int, int, int, bool, std::string& error) {
    return initialize(0, 0, nullptr, error);
}
bool Inkling2Attention::forward(int, int, int, const AttentionWeights&, AttentionInputs,
                                float*, std::string& error, AttentionTrace*, int) {
    return initialize(0, 0, nullptr, error);
}
bool Inkling2Attention::forward_decode(int, int, const int*, const int*, const AttentionWeights&, AttentionInputs,
                                       float*, std::string& error, AttentionTrace*) {
    return initialize(0, 0, nullptr, error);
}

}  // namespace strata::inkling2
