// Four-bit WHT-rotated KV cache: one-vector storage, packing, and packed
// loads. Included by the Inkling 2 attention translation unit and by the
// standalone device test, both inside a private namespace.
//
// Preconditions: the kKv4* constants and the format documentation from
// strata/models/inkling2/inkling2_kv4.hpp are visible, kDim == kKv4VectorWidth,
// and a caller of kv4_wht/kv4_pack runs one thread per vector coordinate
// (threadIdx.x is the coordinate, blockDim.x >= kKv4VectorWidth). The vector
// lives at kv4_row(slot, head) inside a cache laid out [slots][kKvHeads].

// Binary16 scale of `group` in a stored vector.
__device__ __forceinline__ float kv4_packed_scale(const std::uint8_t* row, int group) {
    const std::uint8_t* at = row + kKv4PayloadBytes + 2 * group;
    const auto bits = static_cast<std::uint16_t>(static_cast<std::uint16_t>(at[0]) |
                                                 static_cast<std::uint16_t>(static_cast<std::uint16_t>(at[1]) << 8));
    return __half2float(__ushort_as_half(bits));
}

// Byte offset of one head vector inside a [slots][kKvHeads] cache.
__device__ __forceinline__ std::size_t kv4_row(int slot, int head) {
    return (static_cast<std::size_t>(slot) * kKvHeads + head) * kKv4VectorBytes;
}

// Coordinates 2*byte and 2*byte+1 of a stored vector, dequantized. Both
// coordinates are in the same group, so one scale load covers the pair.
__device__ __forceinline__ float2 kv4_pair(const std::uint8_t* row, int byte) {
    const float scale = kv4_packed_scale(row, byte >> 4);
    const unsigned code = row[byte];
    return make_float2(static_cast<float>(static_cast<int>(code & 15U) - 8) * scale,
                       static_cast<float>(static_cast<int>(code >> 4) - 8) * scale);
}

// Coordinate `d` of a stored vector, dequantized.
__device__ __forceinline__ float kv4_element(const std::uint8_t* row, int d) {
    const float scale = kv4_packed_scale(row, d >> 5);
    const unsigned code = row[d >> 1];
    const int level = static_cast<int>((d & 1) != 0 ? (code >> 4) : (code & 15U)) - 8;
    return static_cast<float>(level) * scale;
}

// Normalized WHT-128 through one register value per thread. Stages 1..16 are
// warp shuffles; stages 32 and 64 are the symmetric 4x4 Hadamard over the four
// warps' values of the same lane, read from `sh` ([kKv4VectorWidth] floats the
// caller owns and reuses). `sh` is free of this vector on return.
__device__ __forceinline__ float kv4_wht(float value, float* sh) {
    const int tid = threadIdx.x;
    float x = value;
#pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffU, x, stride);
        x = (tid & stride) != 0 ? other - x : x + other;
    }
    __syncthreads();  // no thread still reads the previous vector from sh
    sh[tid] = x;
    __syncthreads();
    const int lane = tid & 31;
    const float a0 = sh[lane], a1 = sh[32 + lane], a2 = sh[64 + lane], a3 = sh[96 + lane];
    const float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
    const int part = tid >> 5;
    const float r = part == 0 ? b0 + b2 : part == 1 ? b1 + b3 : part == 2 ? b0 - b2 : b1 - b3;
    __syncthreads();  // the next vector may write sh
    return r * 0.08838834764831845F;  // 1 / sqrt(128)
}

// Quantize this thread's rotated coordinate into its vector: one scale per
// warp (== group) and two levels per byte, written by the even threads.
__device__ __forceinline__ void kv4_pack(float rotated, std::uint8_t* row) {
    const int tid = threadIdx.x;
    float largest = fabsf(rotated);
#pragma unroll
    for (int step = 16; step > 0; step /= 2) {
        largest = fmaxf(largest, __shfl_xor_sync(0xffffffffU, largest, step));
    }
    // Quantize against the binary16 scale the decoder reads back, so a decoded
    // level differs from its input by at most half a step.
    const __half encoded = __float2half_rn(fmaxf(largest / static_cast<float>(kKv4Levels), 1.0e-7F));
    const float scale = __half2float(encoded);
    const int level = max(-kKv4Levels, min(kKv4Levels, static_cast<int>(rintf(rotated / scale))));
    const unsigned code = static_cast<unsigned>(level + 8);
    const unsigned high = __shfl_xor_sync(0xffffffffU, code, 1);
    if ((tid & 1) == 0) row[tid >> 1] = static_cast<std::uint8_t>(code | (high << 4));
    if ((tid & 31) == 0) {
        const std::uint16_t bits = __half_as_ushort(encoded);
        std::uint8_t* at = row + kKv4PayloadBytes + 2 * (tid >> 5);
        at[0] = static_cast<std::uint8_t>(bits & 0xFFU);
        at[1] = static_cast<std::uint8_t>(bits >> 8);
    }
}

// Store one head vector: rotate the FP16-rounded input, then quantize it.
// `sh` is the shared WHT scratch; every thread of the block must call this.
__device__ __forceinline__ void kv4_store_vector(float value, std::uint8_t* row, float* sh) {
    kv4_pack(kv4_wht(value, sh), row);
}
