#include "strata/kernels/ggml_quant_device.hpp"

namespace strata {
namespace {
bool unavailable(std::string& error) {
    error = "GGML quant CUDA kernels are not available in this build";
    return false;
}
}  // namespace

int ggml_quant_device_count() noexcept { return 0; }

bool ggml_quant_device_initialize(int, int&, int&, std::string& error) {
    return unavailable(error);
}

bool ggml_quant_device_check(std::string& error) { return unavailable(error); }

bool ggml_q8_0_dequantize_rows_f32_device(const void*, int, int, float*, void*, std::string& error) {
    return unavailable(error);
}
bool ggml_q8_0_dequantize_rows_f16_device(const void*, int, int, std::uint16_t*, void*,
                                         std::string& error) {
    return unavailable(error);
}
bool ggml_q5_k_dequantize_rows_f32_device(const void*, int, int, float*, void*, std::string& error) {
    return unavailable(error);
}
bool ggml_q5_k_dequantize_rows_f16_device(const void*, int, int, std::uint16_t*, void*,
                                         std::string& error) {
    return unavailable(error);
}
bool ggml_q8_0_matvec_device(const void*, int, int, const float*, int, float*, void*,
                            std::string& error) {
    return unavailable(error);
}
bool ggml_q5_k_matvec_device(const void*, int, int, const float*, int, float*, void*,
                            std::string& error) {
    return unavailable(error);
}

}  // namespace strata
