// Opt-in sparse paging of the eight full-attention visits' KV
// (docs/models/inkling2-sparse.md). Included by inkling2_attention.cu inside
// its private namespace, after the KV, prepare, projection, score and four-bit
// includes, so it reuses their loads (load_kv_element, kv4_row, kv4_element),
// their reductions (warp_sum, block_sum_128, warp_max), the four-bit WHT
// (kv4_wht) and the dense split attention body (attention_split_fast).
//
// Preconditions: the kSparse* constants and SparseSubSketch come from
// strata/models/inkling2/inkling2_sparse.hpp, and kSparsePageTokens equals the
// attention key tile so that one selected page is exactly one split tile.
static_assert(kSparsePageTokens == kTileKeys, "a page must be one attention key tile");
static_assert(kSparseTopPages <= kMaxSplits, "a row's selected pages must fit its partials");
static_assert(kSparseSubs * kSparseSubTokens == kSparsePageTokens);

// Threads of the page-selection kernel: it reduces over every page of a row
// with a block wide enough to keep the scan short.
constexpr int kSparseSelectThreads = 256;
static_assert(kSparseSelectThreads >= 32);

// --- Page sketch ----------------------------------------------------------

// Full-width block reduction (blockDim.x == kDim): the maximum in every thread.
__device__ __forceinline__ float sparse_block_max(float x) {
    __shared__ float warps[kDim / 32];
    __syncthreads();
    x = warp_max(x);
    if (threadIdx.x % 32 == 0) warps[threadIdx.x / 32] = x;
    __syncthreads();
    return fmaxf(fmaxf(warps[0], warps[1]), fmaxf(warps[2], warps[3]));
}

// One block per (page, KV head), thread = coordinate. Writes kSparseSubs
// records: the two-bit rotated sketch of each sub-block's mean key, read back
// from the ring exactly as the attention kernels store it.
__global__ void sparse_sketch_pages(const __half* keys, const std::uint8_t* keys4,
                                    SparseSubSketch* sketch, int first_page, int last_page,
                                    std::size_t page_stride, int slots) {
    const int page = first_page + static_cast<int>(blockIdx.y);
    if (page >= last_page) return;
    const int head = blockIdx.x;
    const int d = threadIdx.x;
    __shared__ float wht[kDim];
    __shared__ float rotated[kDim];
    __shared__ unsigned char digits[kDim];
    SparseSubSketch* base = sketch + static_cast<std::size_t>(page) * page_stride + head * kSparseSubs;
    for (int sub = 0; sub < kSparseSubs; ++sub) {
        const int first = page * kSparsePageTokens + sub * kSparseSubTokens;
        float sum = 0.0F;
        for (int i = 0; i < kSparseSubTokens; ++i) {
            const int slot = (first + i) % slots;
            sum += keys4 ? kv4_element(keys4 + kv4_row(slot, head), d)
                         : load_kv_element(keys, static_cast<std::size_t>(slot) * kKv + head * kDim + d);
        }
        const float mean = sum * (1.0F / kSparseSubTokens);
        // A compressed visit stores its rows already rotated, and the transform
        // is linear, so the mean of the stored rows is the rotation of the mean
        // key: no transform here. Both branches are uniform across the block.
        rotated[d] = keys4 ? mean : kv4_wht(mean, wht);
        __syncthreads();
        const float magnitude = sparse_block_max(fabsf(rotated[d]));
        const float scale = magnitude / static_cast<float>(kSparseLevels);
        unsigned digit = 1U;
        if (scale > 0.0F) {
            const float t = rotated[d] / scale;
            const int m = (fabsf(t) <= 2.0F ? 1 : 3) * (t < 0.0F ? -1 : 1);
            digit = static_cast<unsigned>((m + 3) / 2);
        }
        digits[d] = static_cast<unsigned char>(digit);
        __syncthreads();
        if (d < kSparseCodes) {
            unsigned word = 0U;
            for (int i = 0; i < 16; ++i) {
                word |= static_cast<unsigned>(digits[d * 16 + i]) << (2 * i);
            }
            base[sub].code[d] = word;
        }
        if (d == 0) base[sub].scale = scale;
        __syncthreads();
    }
}

// --- Page scoring and selection -------------------------------------------

// Monotone image of a score so unsigned comparison ranks larger scores first.
__device__ __forceinline__ unsigned sparse_key(float value) {
    const unsigned bits = __float_as_uint(value);
    return (bits & 0x80000000U) != 0U ? ~bits : (bits | 0x80000000U);
}

// One page's score for one KV head: the best sub-block and Q head of the
// two-bit dot product in the rotated domain. `q` holds this KV head's three
// query heads (kGroup x kDim) in shared memory.
__device__ __forceinline__ float sparse_page_score(const float* q, const SparseSubSketch* page) {
    float best = -INFINITY;
    for (int sub = 0; sub < kSparseSubs; ++sub) {
        const SparseSubSketch& part = page[sub];
        for (int g = 0; g < kGroup; ++g) {
            const float* row = q + g * kDim;
            float dot = 0.0F;
            for (int w = 0; w < kSparseCodes; ++w) {
                const unsigned word = part.code[w];
                for (int i = 0; i < 16; ++i) {
                    const unsigned digit = (word >> (2 * i)) & 3U;
                    dot = fmaf(row[w * 16 + i], 2.0F * static_cast<float>(digit) - 3.0F, dot);
                }
            }
            best = fmaxf(best, dot * part.scale);
        }
    }
    return best;
}

// Exclusive prefix sum of one value per thread over a whole block, plus the
// block total. `warps` needs at least 32 entries.
__device__ __forceinline__ unsigned sparse_block_scan(unsigned value, unsigned* warps, unsigned& total) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int warps_count = blockDim.x / 32;
    __syncthreads();
    unsigned inclusive = value;
    for (int step = 1; step < 32; step <<= 1) {
        const unsigned other = __shfl_up_sync(0xffffffffU, inclusive, step);
        if (lane >= step) inclusive += other;
    }
    if (lane == 31) warps[warp] = inclusive;
    __syncthreads();
    if (warp == 0) {
        unsigned w = threadIdx.x < static_cast<unsigned>(warps_count) ? warps[threadIdx.x] : 0U;
        for (int step = 1; step < 32; step <<= 1) {
            const unsigned other = __shfl_up_sync(0xffffffffU, w, step);
            if (lane >= step) w += other;
        }
        warps[threadIdx.x] = w;
    }
    __syncthreads();
    const unsigned offset = warp == 0 ? 0U : warps[warp - 1];
    total = warps[warps_count - 1];
    inclusive += offset;
    __syncthreads();  // the caller may reuse `warps` immediately
    return inclusive - value;
}

// In-place inclusive prefix sum over `values[0..count)` with thread-contiguous
// chunks. Returns the total; `warps` is scratch (>= 32 entries).
__device__ __forceinline__ unsigned sparse_prefix(unsigned* values, int count, unsigned* warps) {
    const int chunk = (count + blockDim.x - 1) / blockDim.x;
    const int begin = threadIdx.x * chunk;
    const int end = min(count, begin + chunk);
    unsigned local = 0U;
    for (int i = begin; i < end; ++i) local += values[i];
    unsigned total = 0U;
    const unsigned before = sparse_block_scan(local, warps, total);
    if (chunk > 0) {
        unsigned running = before;
        for (int i = begin; i < end; ++i) {
            running += values[i];
            values[i] = running;
        }
    }
    __syncthreads();
    return total;
}

// Selection of one (row, KV head): scores every page of the row's full visit,
// ranks them by the top eight bits of the monotone key, and writes the
// selected pages ascending. Grid (kKvHeads, rows); shared memory is
// (2 * pages + 288) words as the launcher computes.
__global__ void sparse_select_pages(const float* q_rotated, const SparseSubSketch* sketch,
                                    const int* positions, int* lists, std::size_t sequence_stride,
                                    std::size_t page_stride, DecodeRows rows, int position_stride,
                                    unsigned* debug_keys = nullptr) {
    // debug_keys, when the caller passes it, is [kKvHeads][pages] and receives
    // the monotone page keys this block scored, for the device test only.
    const int row = blockIdx.y;
    const int head = blockIdx.x;
    const int sequence = rows.ids[row];
    const int position = positions[sequence * position_stride];
    const int complete = position / kSparsePageTokens;  // pages 0..complete-1 carry a sketch
    const int pages = complete + 1;                     // the query's own page included
    const int need = min(kSparseTopPages, pages);
    const int recent = max(0, complete - (kSparseRecentPages - 1));

    extern __shared__ unsigned shared[];
    unsigned* keys = shared;
    unsigned* marks = shared + pages;
    unsigned* histogram = shared + 2 * pages;
    unsigned* warps = histogram + 256;
    __shared__ float query[kGroup * kDim];

    for (int i = threadIdx.x; i < kGroup * kDim; i += blockDim.x) {
        query[i] = q_rotated[static_cast<std::size_t>(row) * kQ + head * kGroup * kDim + i];
    }
    __syncthreads();

    const SparseSubSketch* base = sketch + sequence * sequence_stride +
                                  static_cast<std::size_t>(head) * kSparseSubs;
    for (int page = threadIdx.x; page < pages; page += blockDim.x) {
        float score = 0.0F;
        if (page == 0 || (page >= recent && page <= complete)) {
            score = INFINITY;  // sink page, recent window and the query's own page
        } else {
            score = sparse_page_score(query, base + static_cast<std::size_t>(page) * page_stride);
        }
        keys[page] = sparse_key(score);
        if (debug_keys != nullptr) debug_keys[static_cast<std::size_t>(head) * pages + page] = keys[page];
    }
    __syncthreads();

    // Radix select on the monotone key, eight bits a stage: each stage keeps
    // the pages whose key still matches the bits settled so far and finds the
    // digit the `count`-th best falls in. After the last stage `threshold` is
    // the exact key of that page, so only true ties are left to break, in page
    // order, which is the rule the host oracle applies.
    __shared__ unsigned digit;
    __shared__ unsigned above;
    // The loop state is identical in every thread; only the chosen digit and
    // the count above it come back through shared memory.
    unsigned threshold = 0U;
    unsigned remaining = static_cast<unsigned>(need);
    unsigned settled = 0U;  // bits of the key already fixed, as a mask
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) histogram[i] = 0U;
        __syncthreads();
        for (int page = threadIdx.x; page < pages; page += blockDim.x) {
            if ((keys[page] & settled) != threshold) continue;
            atomicAdd(&histogram[(keys[page] >> shift) & 0xFFU], 1U);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned cumulative = 0U;
            for (int bucket = 255; bucket >= 0; --bucket) {
                cumulative += histogram[bucket];
                if (cumulative >= remaining) {
                    digit = static_cast<unsigned>(bucket);
                    above = cumulative - histogram[bucket];
                    break;
                }
            }
        }
        __syncthreads();
        remaining -= above;
        const unsigned mask = 0xFFU << shift;
        threshold = (threshold & ~mask) | (digit << shift);
        settled |= mask;
        __syncthreads();
    }

    if (debug_keys != nullptr) {
        unsigned* extra = debug_keys + static_cast<std::size_t>(kKvHeads) * pages;
        if (threadIdx.x == 0) *warps = 0U;  // reuse the scan scratch as a counter
        __syncthreads();
        for (int page = threadIdx.x; page < pages; page += blockDim.x) {
            if (keys[page] > threshold) atomicAdd(warps, 1U);
        }
        __syncthreads();
        const unsigned counted = *warps;
        if (threadIdx.x == 0) {
            extra[static_cast<std::size_t>(head) * 4 + 0] = threshold;
            extra[static_cast<std::size_t>(head) * 4 + 1] = remaining;
            extra[static_cast<std::size_t>(head) * 4 + 2] = counted;
            extra[static_cast<std::size_t>(head) * 4 + 3] = static_cast<unsigned>(pages);
        }
    }
    // Pages strictly above the threshold, then the first `remaining` of the
    // pages equal to it, both emitted in page order.
    for (int page = threadIdx.x; page < pages; page += blockDim.x) {
        marks[page] = keys[page] == threshold ? 1U : 0U;
    }
    __syncthreads();
    sparse_prefix(marks, pages, warps);
    for (int page = threadIdx.x; page < pages; page += blockDim.x) {
        const bool tied = keys[page] == threshold;
        const unsigned rank = marks[page] - 1U;  // equal pages before this one
        marks[page] = (keys[page] > threshold || (tied && rank < remaining)) ? 1U : 0U;
    }
    __syncthreads();
    // The prefix sums run in `keys` (the page keys are settled by now) so that
    // `marks` keeps the 0/1 selection: after a prefix every page past the first
    // selected one has a nonzero running sum, so reading the flags back out of
    // the summed array would have every page claim a slot.
    for (int page = threadIdx.x; page < pages; page += blockDim.x) keys[page] = marks[page];
    __syncthreads();
    sparse_prefix(keys, pages, warps);
    int* list = lists + (static_cast<std::size_t>(row) * kKvHeads + head) * kMaxSplits;
    for (int page = threadIdx.x; page < pages; page += blockDim.x) {
        if (marks[page] != 0U && keys[page] - 1U < static_cast<unsigned>(need)) {
            list[keys[page] - 1U] = page;
        }
    }
}

// --- Attention over the selected pages -------------------------------------

// Block (split, row, KV head) attends one selected page: one tile of at most
// kSparsePageTokens keys through the dense per-key body, with the page index
// standing in for the split index (keys_per_split == the page size and
// full == true make attention_split_fast's first key exactly page * 64).
__global__ void decode_attention_splits_pages(const float* q, const float* bias, const __half* keys,
                                              const __half* values, const std::uint8_t* keys4,
                                              const std::uint8_t* values4, float* partials,
                                              const int* lists, const int* positions, DecodeRows rows,
                                              std::size_t cache_stride, std::size_t kv4_stride,
                                              int slots, int sequence_stride, int* debug_splits = nullptr) {
    const auto row = static_cast<std::size_t>(blockIdx.y);
    const auto sequence = static_cast<std::size_t>(rows.ids[blockIdx.y]);
    const int start = positions[sequence * sequence_stride];
    const int count = min(kSparseTopPages, start / kSparsePageTokens + 1);
    if (static_cast<int>(blockIdx.x) >= count) return;
    const int page = lists[(row * kKvHeads + blockIdx.z) * kMaxSplits + blockIdx.x];
    if (debug_splits != nullptr && threadIdx.x == 0) {
        // [split][4]: start, count, page, length of the visible part of the page
        int* at = debug_splits + ((static_cast<std::size_t>(blockIdx.y) * kMaxSplits + blockIdx.x) * 4);
        at[0] = start;
        at[1] = count;
        at[2] = page;
        at[3] = min(kSparsePageTokens, start - page * kSparsePageTokens + 1);
    }
    const auto ring = sequence * cache_stride;
    const auto ring4 = sequence * kv4_stride;
    attention_split_fast(q + row * kQ, bias + row * kHeads * kTable, keys ? keys + ring : nullptr,
                         values ? values + ring : nullptr, keys4 ? keys4 + ring4 : nullptr,
                         values4 ? values4 + ring4 : nullptr,
                         partials + row * (kHeads * kMaxSplits * kSplitStride), start, slots, count,
                         kSparsePageTokens, true, page, 0, blockIdx.z, blockIdx.x);
}

// attention_merge_head's body with the split count given by the caller (the
// page count) instead of derived from the position. The arithmetic, the
// virtual zero sink and the optional rotation back are unchanged.
__device__ __forceinline__ void attention_merge_pages(const float* partials, const float* gate, float* mix,
                                                      float* gated, int count, bool unrotate, int head) {
    const int d = threadIdx.x;
    const auto head_row = static_cast<std::size_t>(head);
    // The split body lays its partials out with the split count as the head
    // stride, so the merge must use the same count (as the dense merge does).
    const float* partial = partials + head_row * count * kSplitStride;
    __shared__ float rescale[kMaxSplits];
    __shared__ float warp_maximum[4];
    __shared__ float wht[kDim];
    const float best = d < count ? fmaxf(0.0F, partial[d * kSplitStride + kDim]) : 0.0F;
    const float m = warp_max(best);
    if (d % 32 == 0) warp_maximum[d / 32] = m;
    __syncthreads();
    const float mx = fmaxf(fmaxf(warp_maximum[0], warp_maximum[1]), fmaxf(warp_maximum[2], warp_maximum[3]));
    float sum = 0.0F;
    if (d < count) {
        const auto* split = partial + d * kSplitStride;
        rescale[d] = expf(split[kDim] - mx);
        sum = split[kDim + 1] * rescale[d];
    }
    const float denom = block_sum_128(sum) + expf(-mx);
    float value = 0.0F;
    for (int s = 0; s < count; ++s) value = fmaf(partial[s * kSplitStride + d], rescale[s], value);
    const auto i = head_row * kDim + d;
    const float result = unrotate ? kv4_wht(value / denom, wht) : value / denom;
    mix[i] = result;
    gated[i] = result / (1.0F + expf(-gate[i]));
}

__global__ void decode_attention_merge_pages(const float* partials, const float* gate, float* mix, float* gated,
                                             const int* positions, DecodeRows rows, bool unrotate,
                                             int sequence_stride) {
    const auto row = static_cast<std::size_t>(blockIdx.y);
    const auto sequence = static_cast<std::size_t>(rows.ids[blockIdx.y]);
    const int start = positions[sequence * sequence_stride];
    const int count = min(kSparseTopPages, start / kSparsePageTokens + 1);
    attention_merge_pages(partials + row * (kHeads * kMaxSplits * kSplitStride), gate + row * kQ, mix + row * kQ,
                          gated + row * kQ, count, unrotate, blockIdx.x);
}

// Shared-memory words sparse_select_pages needs for a row at `position`.
__host__ inline int sparse_select_shared_words(int position) {
    return 2 * (position / kSparsePageTokens + 1) + 256 + 32;
}
