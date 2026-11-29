// Native FP16 KV loads, separate from score/softmax arithmetic. Offsets are
// element offsets in [token, kv_head, coordinate] order (head size kDim).
// A storage-format specialization can replace these loads without rewriting
// the attention reduction. No persistent dequantized copy is held.
__device__ __forceinline__ __half2 load_kv_packed(const __half* cache, std::size_t offset) {
    return *reinterpret_cast<const __half2*>(cache + offset);
}

__device__ __forceinline__ float2 load_kv_pair(const __half* cache, std::size_t offset) {
    return __half22float2(load_kv_packed(cache, offset));
}

__device__ __forceinline__ float load_kv_element(const __half* cache, std::size_t offset) {
    return __half2float(cache[offset]);
}
