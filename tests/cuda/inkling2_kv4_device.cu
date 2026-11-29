// Standalone device check for the opt-in four-bit KV cache: it stores a
// synthetic ring with the same device helpers the attention kernels use, reads
// it back through the packed element loads, and compares both against the host
// oracle in inkling2_kv4.hpp. Nothing here needs tensor cores, so it also runs
// on the SM61 fallback build.
//
// Build target: strata-inkling2-kv4-device (see CMakeLists.txt); it is a CTest
// entry, and running it directly prints the measured errors.

#include "strata/models/inkling2/inkling2_kv4.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace strata::inkling2;

constexpr int kDim = kAttentionHeadSize;
constexpr int kKvHeads = kAttentionKvHeads;
constexpr int kKvWidth = kKvHeads * kDim;
constexpr int kHeads = kAttentionHeads;
constexpr int kTable = kAttentionExtent + 1;
constexpr int kMaxKeys = 512;
constexpr int kThreads = kDim;

#include "../../kernels/cuda/detail/inkling2_attn_kv4.inc.cuh"

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "FAIL %s: %s\n", what, cudaGetErrorString(status));
        std::exit(1);
    }
}

struct Noise {
    std::uint64_t state{0x243f6a8885a308d3ULL};

    std::uint32_t next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(state >> 33);
    }
    // Sum of six uniforms, roughly standardized.
    float normal() {
        float sum = 0.0F;
        for (int i = 0; i < 6; ++i) sum += static_cast<float>(next() % 1000003) / 1000003.0F;
        return (sum - 3.0F) * 1.41421356F;
    }
};

// One block per head vector: rotate and quantize it into the ring.
__global__ void store_ring(const float* source, std::uint8_t* ring, int vectors) {
    __shared__ float wht[kDim];
    const int vector = blockIdx.x;
    if (vector >= vectors) return;
    const auto at = static_cast<std::size_t>(vector) * kKv4VectorBytes;
    kv4_store_vector(source[static_cast<std::size_t>(vector) * kDim + threadIdx.x], ring + at, wht);
}

__device__ float block_total(float x, float* scratch) {
    const int lane = threadIdx.x % 32;
    for (int step = 16; step > 0; step /= 2) x += __shfl_down_sync(0xffffffffU, x, step);
    if (lane == 0) scratch[threadIdx.x / 32] = x;
    __syncthreads();
    const float total = (scratch[0] + scratch[1]) + (scratch[2] + scratch[3]);
    __syncthreads();
    return total;
}

// One query head and its KV head (one block, thread = coordinate):
// scores from the packed keys, zero-sink softmax over the visible ring,
// weighted values from the packed rows, then the mix rotated back.
__global__ void mix_from_ring(const float* q, const float* bias, const std::uint8_t* keys,
                              const std::uint8_t* values, int first, int query, int slots, int q_head,
                              float* mix) {
    __shared__ float wht[kDim];
    __shared__ float scratch[4];
    __shared__ float weights[kMaxKeys];
    __shared__ float largest[1];
    __shared__ float denominator[1];
    const int kv_head = q_head / (kHeads / kKvHeads);  // GQA group of this query head
    const int d = threadIdx.x;
    const int count = query - first + 1;
    if (d == 0) largest[0] = 0.0F;  // the virtual sink logit takes part
    __syncthreads();
    // Rotate this query head into the packed domain.
    const float head = kv4_wht(q[static_cast<std::size_t>(q_head) * kDim + d], wht);
    for (int i = 0; i < count; ++i) {
        const int position = first + i;
        const float dot = block_total(kv4_element(keys + kv4_row(position % slots, kv_head), d) * head, scratch);
        if (d == 0) {
            const int distance = min(query - position, kAttentionExtent);
            weights[i] = dot * 0.08838834764831845F + bias[static_cast<std::size_t>(q_head) * kTable + distance];
            largest[0] = fmaxf(largest[0], weights[i]);
        }
        __syncthreads();
    }
    if (d == 0) {
        float sum = expf(-largest[0]);
        for (int i = 0; i < count; ++i) {
            weights[i] = expf(weights[i] - largest[0]);
            sum += weights[i];
        }
        denominator[0] = sum;
    }
    __syncthreads();
    float acc = 0.0F;
    for (int i = 0; i < count; ++i) {
        acc = fmaf(weights[i], kv4_element(values + kv4_row((first + i) % slots, kv_head), d), acc);
    }
    mix[static_cast<std::size_t>(q_head) * kDim + d] = kv4_wht(acc / denominator[0], wht);
}


__device__ float warp_total(float x) {
    for (int step = 16; step > 0; step /= 2) x += __shfl_down_sync(0xffffffffU, x, step);
    return x;
}

// The same query as mix_from_ring, but scored through the pair loads and lane
// mapping the production split kernel uses: each warp owns every fourth key,
// and lane l covers coordinates 2l, 2l+1, 64+2l, 65+2l.
__global__ void mix_from_ring_pairs(const float* q, const float* bias, const std::uint8_t* keys,
                                    const std::uint8_t* values, int first, int query, int slots, int q_head,
                                    float* mix) {
    __shared__ float wht[kDim];
    __shared__ float rotated[kDim];
    __shared__ float weights[kMaxKeys];
    __shared__ float largest[1];
    __shared__ float denominator[1];
    const int kv_head = q_head / (kHeads / kKvHeads);
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    const int count = query - first + 1;
    if (d == 0) largest[0] = 0.0F;
    __syncthreads();
    const float head = kv4_wht(q[static_cast<std::size_t>(q_head) * kDim + d], wht);
    __syncthreads();
    rotated[d] = head;
    __syncthreads();
    const float c0 = rotated[2 * lane], c1 = rotated[2 * lane + 1];
    const float c2 = rotated[64 + 2 * lane], c3 = rotated[64 + 2 * lane + 1];
    for (int i = warp; i < count; i += 4) {
        const int position = first + i;
        const std::uint8_t* row = keys + kv4_row(position % slots, kv_head);
        const float2 a = kv4_pair(row, lane);
        const float2 b = kv4_pair(row, 32 + lane);
        float dot = fmaf(c0, a.x, fmaf(c1, a.y, fmaf(c2, b.x, c3 * b.y)));
        dot = warp_total(dot);
        if (lane == 0) {
            weights[i] = dot * 0.08838834764831845F +
                         bias[static_cast<std::size_t>(q_head) * kTable + min(query - position, kAttentionExtent)];
        }
    }
    __syncthreads();
    if (d == 0) {
        for (int i = 0; i < count; ++i) largest[0] = fmaxf(largest[0], weights[i]);
        float sum = expf(-largest[0]);
        for (int i = 0; i < count; ++i) {
            weights[i] = expf(weights[i] - largest[0]);
            sum += weights[i];
        }
        denominator[0] = sum;
    }
    __syncthreads();
    float acc = 0.0F;
    for (int i = 0; i < count; ++i) {
        acc = fmaf(weights[i], kv4_element(values + kv4_row((first + i) % slots, kv_head), d), acc);
    }
    mix[static_cast<std::size_t>(q_head) * kDim + d] = kv4_wht(acc / denominator[0], wht);
}

double nrms(const std::vector<float>& actual, const std::vector<float>& reference) {
    double noise = 0.0, signal = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double delta = static_cast<double>(actual[i]) - reference[i];
        noise += delta * delta;
        signal += static_cast<double>(reference[i]) * reference[i];
    }
    return std::sqrt(noise / std::max(signal, 1e-30));
}

std::vector<float> row_of(const std::vector<float>& tensor, int head) {
    return std::vector<float>(tensor.begin() + static_cast<std::ptrdiff_t>(head) * kDim,
                              tensor.begin() + static_cast<std::ptrdiff_t>(head + 1) * kDim);
}

}  // namespace

int main() {
    constexpr int slots = 64;
    constexpr int vectors = slots * kKvHeads;
    int devices = 0;
    check(cudaGetDeviceCount(&devices), "count devices");
    if (devices == 0) {
        std::printf("SKIP strata-inkling2-kv4-device: no CUDA device\n");
        return 77;
    }
    check(cudaSetDevice(0), "select device");
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, 0), "read device properties");

    Noise noise;
    std::vector<float> host_keys(static_cast<std::size_t>(vectors) * kDim);
    std::vector<float> host_values(host_keys.size());
    for (std::size_t i = 0; i < host_keys.size(); ++i) {
        // FP16-rounded, as the exact ring would hold them.
        host_keys[i] = __half2float(__float2half_rn(0.7F * noise.normal()));
        host_values[i] = __half2float(__float2half_rn(0.7F * noise.normal()));
    }

    std::uint8_t* device_keys = nullptr;
    std::uint8_t* device_values = nullptr;
    float* device_source = nullptr;
    check(cudaMalloc(&device_keys, static_cast<std::size_t>(vectors) * kKv4VectorBytes), "alloc keys");
    check(cudaMalloc(&device_values, static_cast<std::size_t>(vectors) * kKv4VectorBytes), "alloc values");
    check(cudaMalloc(&device_source, static_cast<std::size_t>(vectors) * kDim * sizeof(float)), "alloc source");
    check(cudaMemcpy(device_source, host_keys.data(), host_keys.size() * sizeof(float), cudaMemcpyHostToDevice),
          "upload keys");
    store_ring<<<vectors, kThreads>>>(device_source, device_keys, vectors);
    check(cudaMemcpy(device_source, host_values.data(), host_values.size() * sizeof(float), cudaMemcpyHostToDevice),
          "upload values");
    store_ring<<<vectors, kThreads>>>(device_source, device_values, vectors);
    check(cudaDeviceSynchronize(), "store ring");

    std::vector<std::uint8_t> key_ring(static_cast<std::size_t>(vectors) * kKv4VectorBytes);
    std::vector<std::uint8_t> value_ring(key_ring.size());
    check(cudaMemcpy(key_ring.data(), device_keys, key_ring.size(), cudaMemcpyDeviceToHost), "download keys");
    check(cudaMemcpy(value_ring.data(), device_values, value_ring.size(), cudaMemcpyDeviceToHost), "download values");

    // 1. The stored bytes match the host packer and decode to the input.
    double worst = 0.0;
    std::size_t differing = 0;
    for (int vector = 0; vector < vectors; ++vector) {
        const auto at = static_cast<std::size_t>(vector) * kKv4VectorBytes;
        std::vector<std::uint8_t> host_packed(kKv4VectorBytes);
        kv4_store(host_keys.data() + static_cast<std::size_t>(vector) * kDim, host_packed.data());
        for (int g = 0; g < kKv4Groups; ++g) {
            if (kv4_group_scale(key_ring.data() + at, g) != kv4_group_scale(host_packed.data(), g)) {
                std::fprintf(stderr, "FAIL vector %d group %d: device scale %g, host %g\n", vector, g,
                             static_cast<double>(kv4_group_scale(key_ring.data() + at, g)),
                             static_cast<double>(kv4_group_scale(host_packed.data(), g)));
                return 1;
            }
        }
        for (int i = 0; i < kKv4VectorBytes; ++i) {
            differing += key_ring[at + i] != host_packed[static_cast<std::size_t>(i)] ? 1 : 0;
        }
        std::vector<float> decoded(kDim);
        kv4_load(key_ring.data() + at, decoded.data());
        const std::vector<float> source(host_keys.begin() + static_cast<std::ptrdiff_t>(vector) * kDim,
                                        host_keys.begin() + static_cast<std::ptrdiff_t>(vector + 1) * kDim);
        worst = std::max(worst, nrms(decoded, source));
    }
    std::printf("device ring on %s: %zu of %zu bytes differ from the host packer, worst round-trip nrms %.5f\n",
                props.name, differing, key_ring.size(), worst);
    // Four-bit uniform quantization of a Gaussian vector is ~12% RMS; the
    // bound only catches a broken transform or packer.
    if (differing != 0 || worst > 0.15) {
        std::fprintf(stderr, "FAIL stored ring\n");
        return 1;
    }

    // 2. Attention from the packed ring matches the host oracle on the same
    // bytes.
    constexpr int query = 200;
    std::vector<float> host_q(static_cast<std::size_t>(kHeads) * kDim);
    std::vector<float> host_bias(static_cast<std::size_t>(kHeads) * kTable);
    for (auto& x : host_q) x = 1.2F * noise.normal();
    for (auto& x : host_bias) x = 0.4F * noise.normal();
    float* device_q = nullptr;
    float* device_bias = nullptr;
    float* device_mix = nullptr;
    check(cudaMalloc(&device_q, host_q.size() * sizeof(float)), "alloc q");
    check(cudaMalloc(&device_bias, host_bias.size() * sizeof(float)), "alloc bias");
    check(cudaMalloc(&device_mix, static_cast<std::size_t>(kHeads) * kDim * sizeof(float)), "alloc mix");
    check(cudaMemcpy(device_q, host_q.data(), host_q.size() * sizeof(float), cudaMemcpyHostToDevice), "upload q");
    check(cudaMemcpy(device_bias, host_bias.data(), host_bias.size() * sizeof(float), cudaMemcpyHostToDevice),
          "upload bias");
    const int first = std::max(0, query - 1023);
    for (int g = 0; g < kKvHeads; ++g) {
        mix_from_ring<<<1, kThreads>>>(device_q, device_bias, device_keys, device_values, first, query, slots, 3 * g,
                                       device_mix);
    }
    check(cudaDeviceSynchronize(), "mix from ring");

    std::vector<float> device_result(static_cast<std::size_t>(kHeads) * kDim);
    check(cudaMemcpy(device_result.data(), device_mix, device_result.size() * sizeof(float), cudaMemcpyDeviceToHost),
          "download mix");

    std::vector<float> rotated_keys(static_cast<std::size_t>(slots) * kKvWidth);
    std::vector<float> rotated_values(rotated_keys.size());
    for (int vector = 0; vector < vectors; ++vector) {
        const auto at = static_cast<std::size_t>(vector) * kKv4VectorBytes;
        kv4_dequantize(key_ring.data() + at, rotated_keys.data() + static_cast<std::size_t>(vector) * kDim);
        kv4_dequantize(value_ring.data() + at, rotated_values.data() + static_cast<std::size_t>(vector) * kDim);
    }
    std::vector<float> host_mix(static_cast<std::size_t>(kHeads) * kDim);
    kv4_attention_mix(host_q.data(), host_bias.data(), rotated_keys.data(), rotated_values.data(), first, query,
                      slots, true, host_mix.data());
    double worst_head = 0.0;
    for (int g = 0; g < kKvHeads; ++g) {
        worst_head = std::max(worst_head, nrms(row_of(device_result, 3 * g), row_of(host_mix, 3 * g)));
    }
    std::printf("device mix vs host oracle: worst head nrms %.6f\n", worst_head);
    if (!(worst_head < 2e-4)) {
        std::fprintf(stderr, "FAIL compressed attention\n");
        return 1;
    }

    // The production lane mapping and pair loads must agree with the same
    // oracle.
    std::vector<float> device_pair(device_result.size());
    for (int g = 0; g < kKvHeads; ++g) {
        mix_from_ring_pairs<<<1, kThreads>>>(device_q, device_bias, device_keys, device_values, first, query, slots,
                                             3 * g, device_mix);
    }
    check(cudaDeviceSynchronize(), "pair mix from ring");
    check(cudaMemcpy(device_pair.data(), device_mix, device_pair.size() * sizeof(float), cudaMemcpyDeviceToHost),
          "download pair mix");
    double worst_pair = 0.0;
    for (int g = 0; g < kKvHeads; ++g) {
        worst_pair = std::max(worst_pair, nrms(row_of(device_pair, 3 * g), row_of(host_mix, 3 * g)));
    }
    std::printf("device pair-load mix vs host oracle: worst head nrms %.6f\n", worst_pair);
    if (!(worst_pair < 2e-4)) {
        std::fprintf(stderr, "FAIL compressed attention through pair loads\n");
        return 1;
    }

    cudaFree(device_mix);
    cudaFree(device_bias);
    cudaFree(device_q);
    cudaFree(device_source);
    cudaFree(device_values);
    cudaFree(device_keys);
    std::printf("PASS strata-inkling2-kv4-device\n");
    return 0;
}
