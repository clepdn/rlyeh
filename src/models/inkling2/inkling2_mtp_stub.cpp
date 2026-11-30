#include "strata/models/inkling2/inkling2_mtp.hpp"

namespace strata::inkling2 {
namespace {
bool unavailable(std::string& error) {
    error = "Inkling 2 drafter CUDA kernels were not built";
    return false;
}
}  // namespace

struct MtpDevice::State {};

int MtpDevice::count() noexcept { return 0; }
MtpDevice::MtpDevice() = default;
MtpDevice::~MtpDevice() = default;
bool MtpDevice::initialize(const MtpCheckpoint&, const void*, int, int, void*, std::string& error) {
    return unavailable(error);
}
bool MtpDevice::reset(std::string& error) { return unavailable(error); }
bool MtpDevice::write_context(int, int, const std::uint16_t*, std::size_t, std::string& error) {
    return unavailable(error);
}
bool MtpDevice::draft_block(int, std::uint32_t, const std::uint16_t*, const float*, int, std::uint32_t*, float*,
                            std::string& error) { return unavailable(error); }
bool MtpDevice::compute_f_rnn(const std::uint16_t*, std::size_t, float*, std::string& error) {
    return unavailable(error);
}
bool MtpDevice::read_hidden(std::uint16_t*, std::size_t, std::string& error) { return unavailable(error); }
bool MtpDevice::read_fold(std::uint16_t*, std::size_t, std::string& error) { return unavailable(error); }
std::size_t MtpDevice::vram_bytes() const noexcept { return 0; }

}  // namespace strata::inkling2
