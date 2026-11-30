#include "strata/kernels/ggml_quant_device.hpp"

#include "strata/kernels/ggml_q5_k.hpp"
#include "strata/kernels/ggml_q8_0.hpp"

#include "detail/ggml_quant_row.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

namespace strata {

#include "detail/ggml_quant_dequant.inc.cuh"
#include "detail/ggml_quant_matvec.inc.cuh"

namespace {

constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;

// On success this leaves `error` alone: it is the caller's string, and clearing it
// here meant a later failure that forgot to set one surfaced as an empty message
// (which is how the Inkling 2 runtime goldens failed for two rounds).
bool check(cudaError_t code, const char* operation, std::string& error) {
    if (code == cudaSuccess) return true;
    error = std::string(operation) + ": " + cudaGetErrorString(code);
    return false;
}

bool aligned(const void* p, std::size_t a) {
    return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % a == 0;
}

template <typename Block, typename Output>
bool launch_dequant(const void* w, int rows, int k, Output* y, void* stream, std::string& error) {
    constexpr bool q8 = std::is_same_v<Block, GgmlBlockQ8_0>;
    constexpr int block_width = q8 ? kGgmlQ8_0BlockValues : kQK_K;
    if (rows <= 0 || k <= 0 || k % block_width != 0 ||
        !aligned(w, alignof(Block)) || !aligned(y, alignof(Output))) {
        error = "GGML CUDA dequant: invalid shape, null or misaligned buffer";
        return false;
    }
    const auto blocks = static_cast<std::size_t>(rows) * (k / block_width);
    const auto grid = (blocks + kWarps - 1) / kWarps;
    if (grid > std::numeric_limits<int>::max()) {
        error = "GGML CUDA dequant: too many weight blocks";
        return false;
    }
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if constexpr (q8) {
        q8_dequant<<<static_cast<unsigned>(grid), kThreads, 0, cuda_stream>>>(
            static_cast<const Block*>(w), blocks, y);
    } else {
        q5_dequant<<<static_cast<unsigned>(grid), kThreads, 0, cuda_stream>>>(
            static_cast<const Block*>(w), blocks, y);
    }
    return check(cudaGetLastError(), "GGML CUDA dequant launch", error);
}

template <int M, typename Block>
void launch_matvec_batch(const Block* w, int rows, int k, const float* x, int m,
                         float* y, cudaStream_t stream) {
    // Host-only dispatch, one specialization per supported decode batch.
    if (m == M) {
        const unsigned grid = (static_cast<unsigned>(rows) + kWarps - 1) / kWarps;
        if constexpr (std::is_same_v<Block, GgmlBlockQ8_0>) {
            q8_matvec<M><<<grid, kThreads, 0, stream>>>(w, x, y, rows, k);
        } else {
            q5_matvec<M><<<grid, kThreads, 0, stream>>>(w, x, y, rows, k);
        }
    } else if constexpr (M < 8) {
        launch_matvec_batch<M + 1>(w, rows, k, x, m, y, stream);
    }
}

template <typename Block>
bool launch_matvec(const void* w, int rows, int k, const float* x, int m, float* y,
                   void* stream, std::string& error) {
    constexpr bool q8 = std::is_same_v<Block, GgmlBlockQ8_0>;
    constexpr int block_width = q8 ? kGgmlQ8_0BlockValues : kQK_K;
    if (rows <= 0 || k <= 0 || k % block_width != 0 || m < 1 || m > 8 ||
        !aligned(w, q8 ? alignof(Block) : 4) || !aligned(x, alignof(float4)) ||
        !aligned(y, alignof(float))) {
        error = "GGML CUDA matvec: invalid shape, null or misaligned buffer";
        return false;
    }
    launch_matvec_batch<1>(static_cast<const Block*>(w), rows, k, x, m, y,
                           static_cast<cudaStream_t>(stream));
    return check(cudaGetLastError(), "GGML CUDA matvec launch", error);
}

}  // namespace

int ggml_quant_device_count() noexcept {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}

bool ggml_quant_device_initialize(int device, int& sm_major, int& sm_minor, std::string& error) {
    cudaDeviceProp prop{};
    if (!check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties", error)) return false;
#if defined(STRATA_CUDA_ALLOW_PRE_SM75)
    // Validation-only build (STRATA_CUDA_ALLOW_PRE_SM75): every kernel here
    // compiles for sm_61, so a Pascal box can run them instead of refusing.
    if (prop.major < 6) {
        error = "GGML quant CUDA kernels require SM60 or newer";
        return false;
    }
#else
    if (prop.major < 7 || (prop.major == 7 && prop.minor < 5)) {
        error = "GGML quant CUDA kernels require SM75 or newer";
        return false;
    }
#endif
    if (!check(cudaSetDevice(device), "cudaSetDevice", error)) return false;
    sm_major = prop.major;
    sm_minor = prop.minor;
    return true;
}

bool ggml_quant_device_check(std::string& error) {
    return check(cudaGetLastError(), "GGML CUDA", error);
}

bool ggml_q8_0_dequantize_rows_f32_device(const void* w, int rows, int k, float* y,
                                         void* stream, std::string& error) {
    return launch_dequant<GgmlBlockQ8_0>(w, rows, k, y, stream, error);
}
bool ggml_q8_0_dequantize_rows_f16_device(const void* w, int rows, int k, std::uint16_t* y,
                                         void* stream, std::string& error) {
    return launch_dequant<GgmlBlockQ8_0>(w, rows, k, y, stream, error);
}
bool ggml_q5_k_dequantize_rows_f32_device(const void* w, int rows, int k, float* y,
                                         void* stream, std::string& error) {
    return launch_dequant<GgmlBlockQ5_K>(w, rows, k, y, stream, error);
}
bool ggml_q5_k_dequantize_rows_f16_device(const void* w, int rows, int k, std::uint16_t* y,
                                         void* stream, std::string& error) {
    return launch_dequant<GgmlBlockQ5_K>(w, rows, k, y, stream, error);
}
bool ggml_q8_0_matvec_device(const void* w, int rows, int k, const float* x, int m, float* y,
                            void* stream, std::string& error) {
    return launch_matvec<GgmlBlockQ8_0>(w, rows, k, x, m, y, stream, error);
}
bool ggml_q5_k_matvec_device(const void* w, int rows, int k, const float* x, int m, float* y,
                            void* stream, std::string& error) {
    return launch_matvec<GgmlBlockQ5_K>(w, rows, k, x, m, y, stream, error);
}

}  // namespace strata
