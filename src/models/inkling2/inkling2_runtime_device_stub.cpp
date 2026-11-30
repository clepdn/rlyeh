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
bool RuntimeDevice::initialize(RuntimeOptions&, std::uint64_t, std::uint64_t, std::string& error) {
    return unavailable(error);
}
void* RuntimeDevice::save_weight(const void*, std::size_t, bool, std::string& error, bool) {
    unavailable(error);
    return nullptr;
}
bool RuntimeDevice::configure_experts(const RuntimeWeights&, const RuntimeOptions&, std::array<std::size_t, 2>&,
                                     std::string& error) {
    return unavailable(error);
}
bool RuntimeDevice::promotions_idle(bool& idle, std::string& error) {
    idle = false;
    return unavailable(error);
}
bool RuntimeDevice::promote(const RuntimeWeights&, std::span<const ExpertPromotion>, std::string& error) {
    return unavailable(error);
}
bool RuntimeDevice::vram_experts() const noexcept { return false; }
bool RuntimeDevice::vram_resident(int, int) const noexcept { return false; }
bool RuntimeDevice::wait_promotions(std::string& error) { return unavailable(error); }
std::array<std::size_t, 2> RuntimeDevice::staged_slots() const noexcept { return {0U, 0U}; }
bool RuntimeDevice::begin_staging(std::string& error) { return unavailable(error); }
void RuntimeDevice::end_staging() noexcept {}
bool RuntimeDevice::drop_slots(std::span<const ExpertSlotRelease>, std::string& error) {
    return unavailable(error);
}
CpuMailbox* RuntimeDevice::mailbox() noexcept { return nullptr; }
std::span<const MoeExpert> RuntimeDevice::mapped_experts() const noexcept { return {}; }
void RuntimeDevice::set_hybrid(bool) noexcept {}
bool RuntimeDevice::reset(std::string& error) { return unavailable(error); }
bool RuntimeDevice::reset(int, std::string& error) { return unavailable(error); }
int RuntimeDevice::sequences() const noexcept { return 0; }
int RuntimeDevice::position(int) const noexcept { return -1; }
// A build without CUDA has no sequence to snapshot: reporting zero bytes makes
// the executor skip prompt snapshots instead of allocating for them.
std::size_t RuntimeDevice::sequence_state_bytes() const noexcept { return 0U; }
std::size_t RuntimeDevice::sequence_state_bytes(int) const noexcept { return 0U; }
std::size_t RuntimeDevice::sequence_state_bytes(int, int) const noexcept { return 0U; }
bool RuntimeDevice::save_sequence(std::span<std::byte>, std::string& error) {
    return unavailable(error);
}
bool RuntimeDevice::save_sequence(std::span<std::byte>, int, std::string& error) {
    return unavailable(error);
}
bool RuntimeDevice::restore_sequence(std::span<const std::byte>, int, std::string& error) {
    return unavailable(error);
}
bool RuntimeDevice::restore_sequence(std::span<const std::byte>, int, int, std::string& error) {
    return unavailable(error);
}
// No CUDA means no state to write or mount; reporting zero bytes keeps a
// cartridge directory from being planned against a runtime that cannot use it.
bool RuntimeDevice::kv4() const noexcept { return false; }
std::size_t RuntimeDevice::cartridge_bytes(int, bool) const noexcept { return 0U; }
bool RuntimeDevice::save_cartridge(std::span<std::byte>, int, int, int, bool, std::string& error) {
    return unavailable(error);
}
bool RuntimeDevice::mount_cartridge(std::span<const std::byte>, int, int, int, bool, std::string& error) {
    return unavailable(error);
}
bool RuntimeDevice::forward(const RuntimeWeights&, int, std::span<const std::uint32_t>,
                            std::span<float>, const ResidualTrace&, std::string& error) {
    return unavailable(error);
}
bool RuntimeDevice::forward_sequence(const RuntimeWeights&, int, int, std::span<const std::uint32_t>,
                                     std::span<float>, const ResidualTrace&, std::string& error) {
    return unavailable(error);
}
bool RuntimeDevice::forward_batch(const RuntimeWeights&, std::span<const int>, std::span<const int>,
                                  std::span<const std::uint32_t>, std::span<float>, std::string& error) {
    return unavailable(error);
}
bool RuntimeDevice::forward_span(const RuntimeWeights&, int, std::span<const std::uint32_t>,
                                 std::span<float>, const ResidualTrace&, std::string& error) {
    return unavailable(error);
}
RuntimeProfile RuntimeDevice::profile() const noexcept { return {}; }
void RuntimeDevice::clear_timings() noexcept {}
std::span<const std::int32_t> RuntimeDevice::last_routes(int& tokens) const noexcept {
    tokens = 0;
    return {};
}
std::span<const float> RuntimeDevice::first_loop_logits(int) const noexcept { return {}; }
std::span<const float> RuntimeDevice::loopcd_weights(int) const noexcept { return {}; }

}  // namespace strata::inkling2
