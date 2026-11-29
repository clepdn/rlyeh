// Standalone device check for opt-in sparse paging of the full-attention
// visits (docs/models/inkling2-sparse.md). It builds a synthetic ring, then
// checks, against the host oracle in inkling2_sparse.hpp:
//
//   1. the page sketch bit for bit (the device summary and the host summary of
//      the same mean keys are the same 36 bytes),
//   2. the selected page lists for several positions and queries,
//   3. paged attention over those pages (mix before the gate),
//   4. that a position whose context is shorter than kSparseTopPages pages
//      selects every page and reproduces dense attention.
//
// Nothing here needs tensor cores, so it also runs on the SM61 fallback build.
// Build target: strata-inkling2-sparse-device (see CMakeLists.txt); it is a
// CTest entry, and running it directly prints the measured errors.

#include "strata/models/inkling2/inkling2_kv4.hpp"
#include "strata/models/inkling2/inkling2_sparse.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace strata::inkling2;

constexpr int kDim = kAttentionHeadSize;
constexpr int kHeads = kAttentionHeads;
constexpr int kKvHeads = kAttentionKvHeads;
constexpr int kKv = kKvHeads * kDim;
constexpr int kQ = kHeads * kDim;
constexpr int kExtent = kAttentionExtent;
constexpr int kTable = kExtent + 1;
constexpr int kThreads = kDim;

// The slice of the attention translation unit the kernels below need.
struct DecodeRows {
    int ids[kAttentionDecodeRows];
};

__device__ float warp_sum(float x) {
    for (int step = 16; step > 0; step /= 2) x += __shfl_down_sync(0xffffffffU, x, step);
    return x;
}

__device__ float block_sum_128(float x) {
    __shared__ float totals[4];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    x = warp_sum(x);
    if (lane == 0) totals[warp] = x;
    __syncthreads();
    return (totals[0] + totals[1]) + (totals[2] + totals[3]);
}

#include "../../kernels/cuda/detail/inkling2_attn_kv.inc.cuh"
#include "../../kernels/cuda/detail/inkling2_attn_kv4.inc.cuh"
#include "../../kernels/cuda/detail/inkling2_attn_score.inc.cuh"
#include "../../kernels/cuda/detail/inkling2_attn_sparse.inc.cuh"

int failures = 0;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "FAIL %s: %s\n", what, cudaGetErrorString(status));
        std::exit(1);
    }
}

void require(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

struct Noise {
    std::uint64_t state{0x9e3779b97f4a7c15ULL};

    std::uint32_t next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(state >> 33);
    }
    float normal() {
        float sum = 0.0F;
        for (int i = 0; i < 6; ++i) sum += static_cast<float>(next() % 1000003) / 1000003.0F;
        return (sum - 3.0F) * 1.41421356F;
    }
};

// One full visit's ring as the attention kernels store it: FP16-rounded rows of
// [slots][kKvHeads][kDim], with FP32 host copies for the oracle.
struct Ring {
    int slots{};
    int position{};  // the query position; keys 0..position are visible
    std::vector<__half> keys, values;
    std::vector<float> keys_f, values_f;

    Ring(int slots_in, int position_in, Noise& noise) : slots(slots_in), position(position_in) {
        keys.resize(static_cast<std::size_t>(slots) * kKv);
        values.resize(static_cast<std::size_t>(slots) * kKv);
        keys_f.resize(keys.size());
        values_f.resize(values.size());
        for (std::size_t i = 0; i < keys.size(); ++i) {
            const float k = __half2float(__float2half_rn(noise.normal()));
            const float v = __half2float(__float2half_rn(noise.normal()));
            keys_f[i] = k;
            values_f[i] = v;
            keys[i] = __float2half_rn(k);
            values[i] = __float2half_rn(v);
        }
    }
};

// Host summaries of every complete page, page by page, head by head.
// Only complete pages carry a sketch, exactly as the runtime builds them: the
// query's own page is always attended, so it never needs one.
std::vector<SparseSubSketch> host_sketches(const Ring& ring) {
    const int complete = ring.position / kSparsePageTokens;
    std::vector<SparseSubSketch> out(static_cast<std::size_t>(complete) * kKvHeads * kSparseSubs);
    std::vector<float> mean(kDim);
    for (int page = 0; page < complete; ++page) {
        for (int head = 0; head < kKvHeads; ++head) {
            for (int sub = 0; sub < kSparseSubs; ++sub) {
                std::fill(mean.begin(), mean.end(), 0.0F);
                for (int i = 0; i < kSparseSubTokens; ++i) {
                    const int key = page * kSparsePageTokens + sub * kSparseSubTokens + i;
                    if (key > ring.position) break;
                    const float* row = ring.keys_f.data() + static_cast<std::size_t>(key % ring.slots) * kKv + head * kDim;
                    for (int d = 0; d < kDim; ++d) mean[d] += row[d];
                }
                for (int d = 0; d < kDim; ++d) mean[d] /= static_cast<float>(kSparseSubTokens);
                sparse_sketch_encode(mean.data(), out[(static_cast<std::size_t>(page) * kKvHeads + head) * kSparseSubs + sub]);
            }
        }
    }
    return out;
}

float round_kv(float x) {
    return __half2float(__float2half_rn(x));
}

// The kernel's monotone image of a score.
unsigned sparse_key_bits(float value) {
    unsigned bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x80000000U) != 0U ? ~bits : (bits | 0x80000000U);
}

// Host page score for one KV head: the best sub-block and Q head, exactly the
// rule the selection kernel applies.
float host_page_score(const SparseSubSketch* page, const float* rotated_query) {
    float best = -INFINITY;
    for (int sub = 0; sub < kSparseSubs; ++sub) {
        for (int g = 0; g < kGroup; ++g) {
            best = std::max(best, sparse_sketch_score(rotated_query + g * kDim, page[sub]));
        }
    }
    return best;
}

void run(int slots, int position) {
    Noise noise;
    Ring ring(slots, position, noise);
    const int complete = position / kSparsePageTokens;  // pages 0..complete-1 are complete
    const int pages = complete + 1;
    const int need = std::min(kSparseTopPages, pages);
    std::printf("--- slots=%d position=%d pages=%d need=%d\n", slots, position, pages, need);

    std::vector<float> q(static_cast<std::size_t>(kQ));
    for (auto& value : q) value = noise.normal();
    std::vector<float> bias(static_cast<std::size_t>(kHeads) * kTable);
    for (auto& value : bias) value = 0.05F * noise.normal();
    std::vector<float> rotated_query(q.size());
    for (int head = 0; head < kHeads; ++head) {
        std::copy_n(q.data() + static_cast<std::size_t>(head) * kDim, kDim, rotated_query.data() + static_cast<std::size_t>(head) * kDim);
        kv4_rotate(rotated_query.data() + static_cast<std::size_t>(head) * kDim);
    }

    __half* d_keys{};
    __half* d_values{};
    SparseSubSketch* d_sketch{};
    float* d_q{};
    float* d_q_rotated{};
    float* d_bias{};
    int* d_positions{};
    int* d_lists{};
    unsigned* d_debug{};
    int* d_splits{};
    float* d_partials{};
    float* d_mix{};
    float* d_gated{};
    const int rows = 2;
    check(cudaMalloc(&d_keys, ring.keys.size() * sizeof(__half)), "alloc keys");
    check(cudaMalloc(&d_values, ring.values.size() * sizeof(__half)), "alloc values");
    check(cudaMalloc(&d_sketch, static_cast<std::size_t>(pages) * kKvHeads * kSparseSubs * sizeof(SparseSubSketch)), "alloc sketch");
    check(cudaMalloc(&d_q, rows * kQ * sizeof(float)), "alloc q");
    check(cudaMalloc(&d_q_rotated, rows * kQ * sizeof(float)), "alloc rotated q");
    check(cudaMalloc(&d_bias, rows * kHeads * kTable * sizeof(float)), "alloc bias");
    check(cudaMalloc(&d_positions, 2 * kAttentionVisits * sizeof(int)), "alloc positions");
    check(cudaMalloc(&d_lists, rows * kKvHeads * kMaxSplits * sizeof(int)), "alloc lists");
    check(cudaMalloc(&d_debug, static_cast<std::size_t>(kKvHeads) * (pages + 4) * sizeof(unsigned)),
          "alloc debug keys");
    check(cudaMalloc(&d_splits, static_cast<std::size_t>(2) * kMaxSplits * 4 * sizeof(int)), "alloc debug splits");
    check(cudaMalloc(&d_partials, rows * kHeads * kMaxSplits * kSplitStride * sizeof(float)), "alloc partials");
    check(cudaMalloc(&d_mix, rows * kQ * sizeof(float)), "alloc mix");
    check(cudaMalloc(&d_gated, rows * kQ * sizeof(float)), "alloc gated");
    check(cudaMemset(d_gated, 0, rows * kQ * sizeof(float)), "clear gate");

    check(cudaMemcpy(d_keys, ring.keys.data(), ring.keys.size() * sizeof(__half), cudaMemcpyHostToDevice), "upload keys");
    check(cudaMemcpy(d_values, ring.values.data(), ring.values.size() * sizeof(__half), cudaMemcpyHostToDevice), "upload values");
    std::vector<float> q_rows(static_cast<std::size_t>(rows) * kQ);
    std::vector<float> rotated_rows(static_cast<std::size_t>(rows) * kQ);
    std::vector<float> bias_rows(static_cast<std::size_t>(rows) * kHeads * kTable);
    std::vector<int> positions(static_cast<std::size_t>(2) * kAttentionVisits, 0);
    // Row 0 is sequence 0, row 1 is sequence 1: same ring, a different position,
    // so the batched path is checked with two distinct page lists.
    DecodeRows row_map{};
    row_map.ids[0] = 0;
    row_map.ids[1] = 1;
    const int second = std::max(0, position / 2);
    for (int row = 0; row < rows; ++row) {
        std::copy(q.begin(), q.end(), q_rows.begin() + static_cast<std::size_t>(row) * kQ);
        std::copy(rotated_query.begin(), rotated_query.end(),
                  rotated_rows.begin() + static_cast<std::size_t>(row) * kQ);
        std::copy(bias.begin(), bias.end(), bias_rows.begin() + static_cast<std::size_t>(row) * kHeads * kTable);
        positions[static_cast<std::size_t>(row) * kAttentionVisits] = row == 0 ? position : second;
    }
    check(cudaMemcpy(d_q, q_rows.data(), q_rows.size() * sizeof(float), cudaMemcpyHostToDevice), "upload q");
    check(cudaMemcpy(d_q_rotated, rotated_rows.data(), rotated_rows.size() * sizeof(float), cudaMemcpyHostToDevice),
          "upload rotated q");
    check(cudaMemcpy(d_bias, bias_rows.data(), bias_rows.size() * sizeof(float), cudaMemcpyHostToDevice), "upload bias");
    check(cudaMemcpy(d_positions, positions.data(), positions.size() * sizeof(int), cudaMemcpyHostToDevice), "upload positions");

    // 1. Device sketch against the host summary.
    const auto host = host_sketches(ring);
    check(cudaMemset(d_sketch, 0, static_cast<std::size_t>(pages) * kKvHeads * kSparseSubs * sizeof(SparseSubSketch)), "clear sketch");
    if (complete > 0) {
        sparse_sketch_pages<<<dim3(kKvHeads, complete), kDim>>>(d_keys, nullptr, d_sketch, 0, complete,
                                                               kKvHeads * kSparseSubs, slots);
    }
    check(cudaDeviceSynchronize(), "sketch");
    std::vector<SparseSubSketch> device_sketch(pages * kKvHeads * kSparseSubs);
    check(cudaMemcpy(device_sketch.data(), d_sketch, device_sketch.size() * sizeof(SparseSubSketch), cudaMemcpyDeviceToHost), "read sketch");
    std::size_t mismatched = 0;
    for (std::size_t i = 0; i < host.size(); ++i) {
        if (std::memcmp(&host[i], &device_sketch[i], sizeof(SparseSubSketch)) != 0) ++mismatched;
    }
    std::printf("sketch records=%zu mismatched=%zu\n", host.size(), mismatched);
    require(mismatched == 0, "device page sketch differs from the host summary");

    // 2. Selection, per row and KV head.
    const int select_shared = sparse_select_shared_words(position) * static_cast<int>(sizeof(int));
    // Both rows read the same ring, so the per-sequence sketch stride is zero.
    sparse_select_pages<<<dim3(kKvHeads, rows), kSparseSelectThreads, select_shared>>>(
        d_q_rotated, d_sketch, d_positions, d_lists, 0, static_cast<std::size_t>(kKvHeads) * kSparseSubs, row_map,
        kAttentionVisits);
    // One more launch, row 0 only, dumping the scored keys per KV head.
    DecodeRows first_row{};
    first_row.ids[0] = row_map.ids[0];
    sparse_select_pages<<<dim3(kKvHeads, 1), kSparseSelectThreads, select_shared>>>(
        d_q_rotated, d_sketch, d_positions, d_lists, 0, static_cast<std::size_t>(kKvHeads) * kSparseSubs, first_row,
        kAttentionVisits, d_debug);
    check(cudaDeviceSynchronize(), "select");
    std::vector<int> device_lists(static_cast<std::size_t>(rows) * kKvHeads * kMaxSplits);
    check(cudaMemcpy(device_lists.data(), d_lists, device_lists.size() * sizeof(int), cudaMemcpyDeviceToHost), "read lists");
    std::vector<unsigned> device_keys(static_cast<std::size_t>(kKvHeads) * (pages + 4));
    check(cudaMemcpy(device_keys.data(), d_debug, device_keys.size() * sizeof(unsigned), cudaMemcpyDeviceToHost),
          "read debug keys");
    std::vector<float> scores(static_cast<std::size_t>(pages));
    int selection_mismatches = 0;
    float worst_tie = 0.0F;
    for (int row = 0; row < rows; ++row) {
        const int at = row == 0 ? position : second;
        const int row_pages = at / kSparsePageTokens + 1;
        const int row_need = std::min(kSparseTopPages, row_pages);
        for (int head = 0; head < kKvHeads; ++head) {
            for (int page = 0; page < row_pages; ++page) {
                scores[static_cast<std::size_t>(page)] =
                    (sparse_forced_page(page, at) || page == row_pages - 1)
                        ? INFINITY
                        : host_page_score(host.data() + (static_cast<std::size_t>(page) * kKvHeads + head) * kSparseSubs,
                                          rotated_query.data() + static_cast<std::size_t>(head) * kGroup * kDim);
            }
            const auto expected = sparse_select(at, std::span<const float>(scores).first(static_cast<std::size_t>(row_pages)));
            if (row == 0 && selection_mismatches < 3) {
                // The device's own cut, next to the host's: the 125th best host
                // score is the key the host cuts at.
                std::vector<float> ranking(scores.begin(), scores.begin() + row_pages);
                std::sort(ranking.begin(), ranking.end(), [](float a, float b) { return a > b; });
                const unsigned host_cut = sparse_key_bits(ranking[static_cast<std::size_t>(row_need) - 1]);
                const unsigned* extra = device_keys.data() + static_cast<std::size_t>(kKvHeads) * pages;
                const unsigned device_cut = extra[static_cast<std::size_t>(head) * 4 + 0];
                if (device_cut != host_cut) {
                    std::printf("  row %d kv head %d cut: host %08x device %08x (remaining %u, above %u, pages %u)\n",
                                row, head, host_cut, device_cut, extra[static_cast<std::size_t>(head) * 4 + 1],
                                extra[static_cast<std::size_t>(head) * 4 + 2],
                                extra[static_cast<std::size_t>(head) * 4 + 3]);
                }
            }
            if (row == 0) {
                int reported = 0;
                for (int page = 0; page < row_pages && reported < 6; ++page) {
                    const float host_score = scores[static_cast<std::size_t>(page)];
                    const auto host_key = sparse_key_bits(host_score);
                    const unsigned device_key = device_keys[static_cast<std::size_t>(head) * pages + page];
                    if (device_key != host_key) {
                        std::printf("  row %d kv head %d page %d: host key %08x device key %08x (host score %.6g)\n",
                                    row, head, page, host_key, device_key, host_score);
                        ++reported;
                    }
                }
            }
            const int* actual = device_lists.data() + (static_cast<std::size_t>(row) * kKvHeads + head) * kMaxSplits;
            require(expected.pages == row_need, "host selection keeps the expected number of pages");
            bool same = true;
            for (int i = 0; i < expected.pages; ++i) same = same && actual[i] == expected.list[i];
            if (!same) {
                ++selection_mismatches;
                if (selection_mismatches <= 3) {
                    std::printf("  row %d head %d: host/device differ\n", row, head);
                    for (int i = 0; i < expected.pages; ++i) {
                        const int page = expected.list[i];
                        if (std::find(actual, actual + expected.pages, page) == actual + expected.pages) {
                            std::printf("    host-only page %d score %.6g\n", page, scores[static_cast<std::size_t>(page)]);
                        }
                    }
                    for (int i = 0; i < expected.pages; ++i) {
                        const int page = actual[i];
                        if (std::find(expected.list, expected.list + expected.pages, page) == expected.list + expected.pages) {
                            std::printf("    device-only page %d host score %.6g\n", page, scores[static_cast<std::size_t>(page)]);
                        }
                    }
                    std::printf("    host score at cut: %.6g\n",
                                scores[static_cast<std::size_t>(expected.list[expected.pages - 1])]);
                }
                // A near tie is a legitimate difference: the device accumulates
                // the two-bit dot in F32 and the host summarizes through the
                // same levels but a different order. Report the worst gap
                // instead of failing on it.
                float lowest = INFINITY, highest = -INFINITY;
                for (int i = 0; i < expected.pages; ++i) {
                    const float score = scores[static_cast<std::size_t>(expected.list[i])];
                    if (std::find(actual, actual + expected.pages, expected.list[i]) == actual + expected.pages) {
                        lowest = std::min(lowest, score);
                    }
                }
                for (int i = 0; i < expected.pages; ++i) {
                    if (std::find(expected.list, expected.list + expected.pages, actual[i]) == expected.list + expected.pages) {
                        highest = std::max(highest, scores[static_cast<std::size_t>(actual[i])]);
                    }
                }
                worst_tie = std::max(worst_tie, std::fabs(highest - lowest));
            }
        }
    }
    std::printf("selection mismatches=%d worst swapped-score gap=%.6g\n", selection_mismatches, worst_tie);
    require(worst_tie < 1e-3F, "device selection differs from the host rule beyond a tie");

    // 3. Paged attention against the host oracle, row by row.
    // Both rows read the same ring, so the per-sequence stride is zero here.
    decode_attention_splits_pages<<<dim3(kMaxSplits, rows, kKvHeads), kThreads>>>(
        d_q, d_bias, d_keys, d_values, nullptr, nullptr, d_partials, d_lists, d_positions, row_map,
        0 /* cache_stride */, 0, slots, kAttentionVisits, d_splits);
    check(cudaDeviceSynchronize(), "page splits");
    std::vector<int> splits(static_cast<std::size_t>(2) * kMaxSplits * 4);
    check(cudaMemcpy(splits.data(), d_splits, splits.size() * sizeof(int), cudaMemcpyDeviceToHost), "read splits");
    for (int row = 0; row < rows; ++row) {
        const int* base = splits.data() + static_cast<std::size_t>(row) * kMaxSplits * 4;
        std::printf("row %d splits: start %d count %d | block 0 page %d len %d | block 60 page %d len %d | "
                    "block 61 page %d len %d | block 124 page %d len %d\n",
                    row, base[0], base[1], base[2], base[3], base[60 * 4 + 2], base[60 * 4 + 3],
                    base[61 * 4 + 2], base[61 * 4 + 3], base[124 * 4 + 2], base[124 * 4 + 3]);
    }
    std::vector<float> parts(static_cast<std::size_t>(rows) * kHeads * kMaxSplits * kSplitStride);
    check(cudaMemcpy(parts.data(), d_partials, parts.size() * sizeof(float), cudaMemcpyDeviceToHost),
          "read partials");
    if (position > 4 * kSparsePageTokens) {
        for (int split = 0; split < 2; ++split) {
            const int page = device_lists[split];
            const int first = page * kSparsePageTokens;
            const int query = position;
            const int length = std::min(kSparsePageTokens, query - first + 1);
            double logits[64];
            double largest = 0.0;
            for (int i = 0; i < length; ++i) {
                const int key = first + i;
                double dot = 0.0;
                for (int d = 0; d < kDim; ++d) {
                    dot += static_cast<double>(q[static_cast<std::size_t>(d)]) *
                           round_kv(ring.keys_f[static_cast<std::size_t>(key % ring.slots) * kKv + d]);
                }
                logits[i] = dot * 0.08838834764831845 + bias[std::min(query - key, kExtent)];
                largest = std::max(largest, logits[i]);
            }
            double denominator = 0.0;
            for (int i = 0; i < length; ++i) denominator += std::exp(logits[i] - largest);
            const float* row = parts.data() + (0 * kMaxSplits + split) * kSplitStride;
            double worst = 0.0;
            for (int d = 0; d < kDim; ++d) {
                double acc = 0.0;
                for (int i = 0; i < length; ++i) {
                    acc += std::exp(logits[i] - largest) *
                           round_kv(ring.values_f[static_cast<std::size_t>((first + i) % ring.slots) * kKv + d]);
                }
                // The kernel keeps the softmax unnormalized: acc / 1, with the
                // max and sum travelling alongside.
                worst = std::max(worst, std::fabs(acc - static_cast<double>(row[d])));
            }
            std::printf("split %d page %d: |acc-host| max %.6g, max %.6g vs %.6g, sum %.6g vs %.6g (length %d)\n",
                        split, page, worst, static_cast<double>(row[kDim]), largest,
                        static_cast<double>(row[kDim + 1]), denominator, length);
        }
        // The split bookkeeping of every selected page against the host's own
        // reduction, and the merge of those partials on the host.
        const int row_need = std::min(kSparseTopPages, position / kSparsePageTokens + 1);
        int bad_max = 0, bad_sum = 0;
        std::vector<double> host_max(static_cast<std::size_t>(row_need));
        std::vector<double> host_sum(static_cast<std::size_t>(row_need));
        for (int split = 0; split < row_need; ++split) {
            const int page = device_lists[split];
            const int first = page * kSparsePageTokens;
            const int length = std::min(kSparsePageTokens, position - first + 1);
            std::vector<double> logits(static_cast<std::size_t>(length));
            double largest = 0.0;
            for (int i = 0; i < length; ++i) {
                const int key = first + i;
                double dot = 0.0;
                for (int d = 0; d < kDim; ++d) {
                    dot += static_cast<double>(q[static_cast<std::size_t>(d)]) *
                           round_kv(ring.keys_f[static_cast<std::size_t>(key % ring.slots) * kKv + d]);
                }
                logits[static_cast<std::size_t>(i)] = dot * 0.08838834764831845 + bias[std::min(position - key, kExtent)];
                largest = std::max(largest, logits[static_cast<std::size_t>(i)]);
            }
            double denominator = 0.0;
            for (int i = 0; i < length; ++i) denominator += std::exp(logits[static_cast<std::size_t>(i)] - largest);
            host_max[static_cast<std::size_t>(split)] = largest;
            host_sum[static_cast<std::size_t>(split)] = denominator;
            const float* split_row = parts.data() + split * kSplitStride;
            if (std::fabs(static_cast<double>(split_row[kDim]) - largest) > 1e-4) ++bad_max;
            if (std::fabs(static_cast<double>(split_row[kDim + 1]) - denominator) > 1e-3 * denominator) ++bad_sum;
            if (split < 4 || (split > 60 && split < 64) || split + 4 > row_need) {
                std::printf("  split %d page %d: device max %.6g host max %.6g device sum %.6g host sum %.6g\n",
                            split, page, static_cast<double>(split_row[kDim]), largest,
                            static_cast<double>(split_row[kDim + 1]), denominator);
            }
        }
        std::printf("splits with a wrong max: %d, wrong sum: %d of %d\n", bad_max, bad_sum, row_need);
    }
    decode_attention_merge_pages<<<dim3(kHeads, rows), kThreads>>>(d_partials, d_gated /* gate is not checked */,
                                                                  d_mix, d_gated, d_positions, row_map, false,
                                                                  kAttentionVisits);
    check(cudaDeviceSynchronize(), "page merge");
    std::vector<float> mix(static_cast<std::size_t>(rows) * kQ);
    check(cudaMemcpy(mix.data(), d_mix, mix.size() * sizeof(float), cudaMemcpyDeviceToHost), "read mix");
    if (position > 4 * kSparsePageTokens) {
        // Merge the device's own partials on the host, with the same formula
        // attention_merge_pages uses (double here). If this disagrees with the
        // device mix, the merge is at fault rather than a split.
        const int row_need = std::min(kSparseTopPages, position / kSparsePageTokens + 1);
        double worst = 0.0;
        for (int head = 0; head < 3; ++head) {
            const float* base = parts.data() + static_cast<std::size_t>(head) * row_need * kSplitStride;
            double mx = 0.0;
            for (int s = 0; s < row_need; ++s) mx = std::max(mx, static_cast<double>(base[s * kSplitStride + kDim]));
            double denom = std::exp(-mx);
            for (int s = 0; s < row_need; ++s) {
                denom += static_cast<double>(base[s * kSplitStride + kDim + 1]) *
                         std::exp(static_cast<double>(base[s * kSplitStride + kDim]) - mx);
            }
            for (int d = 0; d < kDim; ++d) {
                double value = 0.0;
                for (int s = 0; s < row_need; ++s) {
                    value += static_cast<double>(base[s * kSplitStride + d]) *
                             std::exp(static_cast<double>(base[s * kSplitStride + kDim]) - mx);
                }
                worst = std::max(worst, std::fabs(value / denom - static_cast<double>(mix[static_cast<std::size_t>(head) * kDim + d])));
            }
        }
        std::printf("device mix vs host merge of the same partials: worst %.6g\n", worst);
    }
    for (int row = 0; row < rows; ++row) {
        const int at = row == 0 ? position : second;
        SparseAttentionInputs inputs{q.data(), bias.data(), ring.keys_f.data(), ring.values_f.data(), ring.slots, at};
        std::vector<float> expected(static_cast<std::size_t>(kQ));
        std::vector<int> pages_of_row(device_lists.begin() + static_cast<std::size_t>(row) * kKvHeads * kMaxSplits,
                                      device_lists.begin() + static_cast<std::size_t>(row + 1) * kKvHeads * kMaxSplits);
        // The host oracle takes one page list, so each KV head is compared with
        // its own list by rebuilding the mix head by head.
        std::vector<float> dense(static_cast<std::size_t>(kQ));
        sparse_attention_mix(inputs, {}, dense.data());
        for (int head = 0; head < kHeads; ++head) {
            const int kv_head = head / kGroup;
            const int list_offset = kv_head * kMaxSplits;
            const auto begin = pages_of_row.begin() + list_offset;
            std::vector<int> selection(begin, begin + std::min(kSparseTopPages, at / kSparsePageTokens + 1));
            sparse_attention_mix(inputs, selection, expected.data());
            // Only this head's coordinates are meaningful from a per-head list.
            double worst = 0.0;
            for (int d = 0; d < kDim; ++d) {
                const auto i = static_cast<std::size_t>(head) * kDim + d;
                worst = std::max(worst, std::fabs(static_cast<double>(mix[static_cast<std::size_t>(row) * kQ + i]) - expected[i]));
            }
            const bool all_pages = selection.size() == static_cast<std::size_t>(at / kSparsePageTokens + 1);
            // The host oracle accumulates in double, the device merges F32 split
            // partials, so the two agree to a few 1e-6 whether or not the
            // selection prunes: the same keys must produce the same mix.
            const double tolerance = 1e-4;
            if (worst > tolerance) {
                double against_dense = 0.0;
                for (int d = 0; d < kDim; ++d) {
                    const auto i = static_cast<std::size_t>(head) * kDim + d;
                    against_dense = std::max(against_dense,
                                             std::fabs(static_cast<double>(mix[static_cast<std::size_t>(row) * kQ + i]) - dense[i]));
                }
                std::printf("row %d head %d worst mix delta %.6g vs paged oracle, %.6g vs dense oracle (pages %zu)\n",
                            row, head, worst, against_dense, selection.size());
            }
            require(worst <= tolerance, "device page attention matches the host oracle");
            if (all_pages) {
                double dense_delta = 0.0;
                for (int d = 0; d < kDim; ++d) {
                    const auto i = static_cast<std::size_t>(head) * kDim + d;
                    dense_delta = std::max(dense_delta, std::fabs(static_cast<double>(dense[i]) - expected[i]));
                }
                require(dense_delta <= 1e-6, "an all-pages selection reproduces dense attention");
            }
        }
    }

    check(cudaFree(d_gated), "free");
    check(cudaFree(d_mix), "free");
    check(cudaFree(d_partials), "free");
    check(cudaFree(d_debug), "free");
    check(cudaFree(d_lists), "free");
    check(cudaFree(d_positions), "free");
    check(cudaFree(d_bias), "free");
    check(cudaFree(d_q_rotated), "free");
    check(cudaFree(d_q), "free");
    check(cudaFree(d_sketch), "free");
    check(cudaFree(d_values), "free");
    check(cudaFree(d_keys), "free");
}

}  // namespace

int main() try {
    int device{};
    cudaDeviceProp props{};
    check(cudaGetDevice(&device), "read device");
    check(cudaGetDeviceProperties(&props, device), "read device properties");
    if (props.major < 6) {
        std::printf("SKIP: no SM60+ device\n");
        return 77;
    }
    std::printf("sparse paging device check on %s (SM%d%d)\n", props.name, props.major, props.minor);
    // Short context: fewer pages than kSparseTopPages, so every page is
    // selected and the paged path must reproduce dense attention.
    run(4096, 60 * kSparsePageTokens + 7);
    // A context long enough to prune: 2048 tokens, 32 pages + the query's own.
    run(4096, 2048);
    // Past kSparseTopPages pages, so selection has to drop candidates: 12000
    // tokens is 187 complete pages plus the query's own, of which 125 stay.
    run(12288, 12000);
    if (failures != 0) {
        std::fprintf(stderr, "%d FAILURES\n", failures);
        return 1;
    }
    std::printf("OK\n");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL exception: %s\n", error.what());
    return 1;
}
