#pragma once

// Device (CUDA) seam for the ggml Q8_0 and Q5_K kernels (see ggml_q8_0.hpp /
// ggml_q5_k.hpp for the block formats). These are the decode-side kernels the
// Flint-style expert offload path needs for checkpoints that ship these two
// standard GGML formats:
//
//   * dequantize_rows_*_f32: rows -> f32, bit-identical to the CPU reference;
//   * dequantize_rows_*_f16: rows -> fp16 (round-to-nearest-even of the f32
//     dequantized value), the staging step of the prefill path -- feed the fp16
//     rows [rows, k] to the GEMM the runtime already owns (e.g. cuBLAS Hgemm);
//   * matvec_*_device: y[r][n] = sum_k W[n][k] x[r][k] for m = 1..8 activation
//     rows, the decode path; weights are streamed once and decoded in
//     registers, FP32 accumulation.
//
// Launches enqueue into the caller's cudaStream_t (opaque void*, nullptr
// for the default stream), allocate no intermediate storage, and return
// launch status, not completion status. Synchronize the stream to observe
// asynchronous execution errors. Buffers must not alias and must remain
// live through stream completion. Weight addresses must be 2-byte aligned
// (4 for Q5_K matvec); matvec x must be 16-byte aligned, as cudaMalloc gives.
// No resident widened weights are created. FP32 bit-exactness is for finite
// GGML scales; NaN payload propagation is not portable across host and CUDA.

#ifndef STRATA_KERNELS_GGML_QUANT_DEVICE_HPP
#define STRATA_KERNELS_GGML_QUANT_DEVICE_HPP

#include <cstdint>
#include <string>

namespace strata {

// Number of visible CUDA devices (0 without CUDA support in this binary).
[[nodiscard]] int ggml_quant_device_count() noexcept;

// Selects `device` and verifies it can execute these kernels (SM75 or newer;
// the translation unit is compiled for SM75 and newer devices JIT the PTX).
// On success reports the device's compute capability in sm_major/sm_minor.
[[nodiscard]] bool ggml_quant_device_initialize(int device, int& sm_major, int& sm_minor,
                                                std::string& error);

// Reports and clears one pending CUDA error from a previous call on this
// thread (launched kernels report asynchronously). True when nothing pends.
[[nodiscard]] bool ggml_quant_device_check(std::string& error);

[[nodiscard]] bool ggml_q8_0_dequantize_rows_f32_device(const void* weights, int rows, int k,
                                                        float* out, void* stream,
                                                        std::string& error);
[[nodiscard]] bool ggml_q8_0_dequantize_rows_f16_device(const void* weights, int rows, int k,
                                                        std::uint16_t* out, void* stream,
                                                        std::string& error);
// y[r][n] = sum_k W[n][k] x[r][k]; x is [m, k] f32 device memory, y is [m, rows]
// f32. 1 <= m <= 8 (the decode batch of an expert layer); larger batches are a
// caller error, use the prefill path.
[[nodiscard]] bool ggml_q8_0_matvec_device(const void* weights, int rows, int k, const float* x,
                                           int m, float* y, void* stream, std::string& error);

[[nodiscard]] bool ggml_q5_k_dequantize_rows_f32_device(const void* weights, int rows, int k,
                                                        float* out, void* stream,
                                                        std::string& error);
[[nodiscard]] bool ggml_q5_k_dequantize_rows_f16_device(const void* weights, int rows, int k,
                                                        std::uint16_t* out, void* stream,
                                                        std::string& error);
[[nodiscard]] bool ggml_q5_k_matvec_device(const void* weights, int rows, int k, const float* x,
                                           int m, float* y, void* stream, std::string& error);

}  // namespace strata

#endif  // STRATA_KERNELS_GGML_QUANT_DEVICE_HPP
