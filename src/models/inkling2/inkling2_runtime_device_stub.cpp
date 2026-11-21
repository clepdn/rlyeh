#include "inkling2_runtime_device.hpp"

namespace strata::inkling2 {

struct RuntimeDevice::State {};
RuntimeDevice::RuntimeDevice() = default;
RuntimeDevice::~RuntimeDevice() = default;
int RuntimeDevice::count() noexcept { return 0; }
namespace {
bool unavailable(std::string& error) {
    error = "Inkling 2 was built without CUDA support";
    return false;
}
}  // namespace
bool RuntimeDevice::initialize(const RuntimeOptions&, std::string& error) { return unavailable(error); }
void* RuntimeDevice::save_weight(const void*, std::size_t, bool, std::string& error) {
    unavailable(error);
    return nullptr;
}
bool RuntimeDevice::reset(std::string& error) { return unavailable(error); }
bool RuntimeDevice::forward(const RuntimeWeights&, int, std::span<const std::uint32_t>,
                            std::span<float>, const ResidualTrace&, std::string& error) {
    return unavailable(error);
}
RuntimeProfile RuntimeDevice::profile() const noexcept { return {}; }
void RuntimeDevice::clear_timings() noexcept {}
std::span<const std::int32_t> RuntimeDevice::last_routes(int& tokens) const noexcept {
    tokens = 0;
    return {};
}

}  // namespace strata::inkling2
