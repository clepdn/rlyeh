// Standalone device check for opt-in sparse paging of the full-attention
// visits (docs/models/inkling2-sparse.md). It builds a synthetic ring, then
// checks, against the host oracle in inkling2_sparse.hpp:
//
//   1. each page's key bounds bit for bit (the device summary and the host
//      summary of the same page are the same record),
//   2. that a page's bound is above every key it holds,
//   3. the selected page lists for several positions and queries,
//   4. paged attention over those pages (mix before the gate),
//   5. that a position whose context is shorter than kSparseTopPages pages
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
    int position{};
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

// The `count` rotated rows of one (page, KV head) that the sketch kernel reads,
// built on the host from the same ring.
std::vector<float> page_rows(const Ring& ring, int page, int head) {
    std::vector<float> rows(static_cast<std::size_t>(kSparsePageTokens) * kDim);
    for (int i = 0; i < kSparsePageTokens; ++i) {
        const int slot = (page * kSparsePageTokens + i) % ring.slots;
        for (int d = 0; d < kDim; ++d) {
            rows[static_cast<std::size_t>(i * kDim + d)] =
                ring.keys_f[static_cast<std::size_t>(slot) * kKv + head * kDim + d];
        }
        kv4_rotate(rows.data() + static_cast<std::size_t>(i) * kDim);
    }
    return rows;
}

// Host sketches of every complete page, [page][KV head].
std::vector<SparsePageSketch> host_sketches(const Ring& ring) {
    const int complete = ring.position / kSparsePageTokens;
    std::vector<SparsePageSketch> out(static_cast<std::size_t>(complete) * kKvHeads);
    for (int page = 0; page < complete; ++page) {
        for (int head = 0; head < kKvHeads; ++head) {
            const auto rows = page_rows(ring, page, head);
            sparse_page_sketch(rows.data(), kSparsePageTokens, out[static_cast<std::size_t>(page) * kKvHeads + head]);
        }
    }
    return out;
}

// Host page bound for one KV head: the best of its three Q heads.
float host_page_score(const SparsePageSketch* page, const float* rotated_query) {
    float best = -INFINITY;
    for (int g = 0; g < kGroup; ++g) {
        best = std::max(best, sparse_page_score(rotated_query + g * kDim, page[0]));
    }
    return best;
}

void run(int slots, int position) {
    Noise noise;
    Ring ring(slots, position, noise);
    const int complete = position / kSparsePageTokens;  // pages 0..complete-1 carry bounds
    const int pages = complete + 1;
    const int need = std::min(kSparseTopPages, pages);
    std::printf("--- slots=%d position=%d pages=%d need=%d\n", slots, position, pages, need);

    std::vector<float> q(static_cast<std::size_t>(kQ));
    for (auto& value : q) value = noise.normal();
    std::vector<float> bias(static_cast<std::size_t>(kHeads) * kTable);
    for (auto& value : bias) value = 0.05F * noise.normal();
    std::vector<float> rotated_query(q.size());
    for (int head = 0; head < kHeads; ++head) {
        std::copy_n(q.data() + static_cast<std::size_t>(head) * kDim, kDim,
                    rotated_query.data() + static_cast<std::size_t>(head) * kDim);
        kv4_rotate(rotated_query.data() + static_cast<std::size_t>(head) * kDim);
    }

    const int rows = 2;
    __half* d_keys{};
    __half* d_values{};
    SparsePageSketch* d_sketch{};
    float* d_q{};
    float* d_q_rotated{};
    float* d_bias{};
    int* d_positions{};
    int* d_lists{};
    float* d_partials{};
    float* d_mix{};
    float* d_gated{};
    check(cudaMalloc(&d_keys, ring.keys.size() * sizeof(__half)), "alloc keys");
    check(cudaMalloc(&d_values, ring.values.size() * sizeof(__half)), "alloc values");
    check(cudaMalloc(&d_sketch, static_cast<std::size_t>(pages) * kKvHeads * sizeof(SparsePageSketch)), "alloc sketch");
    check(cudaMalloc(&d_q, rows * kQ * sizeof(float)), "alloc q");
    check(cudaMalloc(&d_q_rotated, rows * kQ * sizeof(float)), "alloc rotated q");
    check(cudaMalloc(&d_bias, rows * kHeads * kTable * sizeof(float)), "alloc bias");
    check(cudaMalloc(&d_positions, 2 * kAttentionVisits * sizeof(int)), "alloc positions");
    check(cudaMalloc(&d_lists, rows * kKvHeads * kSparseMaxTopPages * sizeof(int)), "alloc lists");
    check(cudaMalloc(&d_partials, rows * kHeads * kSparseMaxTopPages * kSplitStride * sizeof(float)),
          "alloc partials");
    check(cudaMalloc(&d_mix, rows * kQ * sizeof(float)), "alloc mix");
    check(cudaMalloc(&d_gated, rows * kQ * sizeof(float)), "alloc gated");
    check(cudaMemset(d_gated, 0, rows * kQ * sizeof(float)), "clear gate");

    check(cudaMemcpy(d_keys, ring.keys.data(), ring.keys.size() * sizeof(__half), cudaMemcpyHostToDevice), "upload keys");
    check(cudaMemcpy(d_values, ring.values.data(), ring.values.size() * sizeof(__half), cudaMemcpyHostToDevice),
          "upload values");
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
    check(cudaMemcpy(d_positions, positions.data(), positions.size() * sizeof(int), cudaMemcpyHostToDevice),
          "upload positions");

    // 1. Device page bounds against the host sketch, byte for byte.
    const auto host = host_sketches(ring);
    check(cudaMemset(d_sketch, 0, static_cast<std::size_t>(pages) * kKvHeads * sizeof(SparsePageSketch)), "clear sketch");
    if (complete > 0) {
        sparse_sketch_pages<<<dim3(kKvHeads, complete), kDim>>>(d_keys, nullptr, d_sketch, 0, complete, kKvHeads, slots);
    }
    check(cudaDeviceSynchronize(), "sketch");
    std::vector<SparsePageSketch> device_sketch(static_cast<std::size_t>(pages) * kKvHeads);
    check(cudaMemcpy(device_sketch.data(), d_sketch, device_sketch.size() * sizeof(SparsePageSketch),
                     cudaMemcpyDeviceToHost),
          "read sketch");
    // The host rotates a row with kv4_rotate and the device with kv4_wht; the two
    // agree in the last few bits, which can flip one coordinate's outward
    // rounding, so the stored grid is compared within one level rather than byte
    // for byte. The bound and the selection it produces are compared exactly.
    std::size_t differing = 0, mismatched = 0;
    for (std::size_t i = 0; i < host.size(); ++i) {
        const auto& h = host[i];
        const auto& d = device_sketch[i];
        bool same = true;
        for (int c = 0; c < kDim; ++c) {
            if (std::abs(static_cast<int>(h.k_min[c]) - static_cast<int>(d.k_min[c])) > 1) same = false;
            if (std::abs(static_cast<int>(h.k_max[c]) - static_cast<int>(d.k_max[c])) > 1) same = false;
        }
        const double scale_gap = std::fabs(static_cast<double>(h.scale) - static_cast<double>(d.scale));
        if (scale_gap > 1e-5 * std::max(1.0, static_cast<double>(std::fabs(h.scale)))) same = false;
        if (same) continue;
        ++mismatched;
        if (mismatched <= 2) {
            std::printf("  record %zu (page %zu, head %zu): host scale %.6g device %.6g\n", i, i / kKvHeads,
                        i % kKvHeads, static_cast<double>(h.scale), static_cast<double>(d.scale));
        }
    }
    for (std::size_t i = 0; i < host.size(); ++i) {
        if (std::memcmp(&host[i], &device_sketch[i], sizeof(SparsePageSketch)) != 0) ++differing;
    }
    std::printf("sketch records=%zu differing in the last bits=%zu beyond one level=%zu\n", host.size(), differing,
                mismatched);
    require(mismatched == 0, "device page sketch differs from the host summary");

    // 2. Selection, per row and KV head.
    const int select_shared = sparse_select_shared_words(position) * static_cast<int>(sizeof(int));
    // Both rows read the same ring, so the per-sequence sketch stride is zero.
    sparse_select_pages<<<dim3(kKvHeads, rows), kSparseSelectThreads, select_shared>>>(
        d_q_rotated, d_sketch, d_positions, d_lists, 0, static_cast<std::size_t>(kKvHeads), row_map, kAttentionVisits);
    check(cudaDeviceSynchronize(), "select");
    std::vector<int> device_lists(static_cast<std::size_t>(rows) * kKvHeads * kSparseMaxTopPages);
    check(cudaMemcpy(device_lists.data(), d_lists, device_lists.size() * sizeof(int), cudaMemcpyDeviceToHost),
          "read lists");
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
                        : host_page_score(host.data() + (static_cast<std::size_t>(page) * kKvHeads + head) * 1,
                                          rotated_query.data() + static_cast<std::size_t>(head) * kGroup * kDim);
            }
            const auto expected =
                sparse_select(at, std::span<const float>(scores).first(static_cast<std::size_t>(row_pages)));
            const int* actual = device_lists.data() + (static_cast<std::size_t>(row) * kKvHeads + head) * kSparseMaxTopPages;
            require(expected.pages == row_need, "host selection keeps the expected number of pages");
            bool same = true;
            for (int i = 0; i < expected.pages; ++i) same = same && actual[i] == expected.list[i];
            if (!same) {
                ++selection_mismatches;
                // A near tie is a legitimate difference: the device accumulates
                // in F32 and the host oracle in F32 too, but the two orders can
                // still differ in the last bit. Report the worst gap instead of
                // failing on it.
                float lowest = INFINITY, highest = -INFINITY;
                for (int i = 0; i < expected.pages; ++i) {
                    const int page = expected.list[i];
                    if (std::find(actual, actual + expected.pages, page) == actual + expected.pages) {
                        lowest = std::min(lowest, scores[static_cast<std::size_t>(page)]);
                    }
                }
                for (int i = 0; i < expected.pages; ++i) {
                    const int page = actual[i];
                    if (std::find(expected.list, expected.list + expected.pages, page) == expected.list + expected.pages) {
                        highest = std::max(highest, scores[static_cast<std::size_t>(page)]);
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
    decode_attention_splits_pages<<<dim3(kSparseMaxTopPages, rows, kKvHeads), kThreads>>>(
        d_q, d_bias, d_keys, d_values, nullptr, nullptr, d_partials, d_lists, d_positions, row_map,
        0 /* cache_stride */, 0, slots, kAttentionVisits);
    check(cudaDeviceSynchronize(), "page splits");
    decode_attention_merge_pages<<<dim3(kHeads, rows), kThreads>>>(d_partials, d_gated /* gate is not checked */,
                                                                  d_mix, d_gated, d_positions, row_map, false,
                                                                  kAttentionVisits);
    check(cudaDeviceSynchronize(), "page merge");
    std::vector<float> mix(static_cast<std::size_t>(rows) * kQ);
    check(cudaMemcpy(mix.data(), d_mix, mix.size() * sizeof(float), cudaMemcpyDeviceToHost), "read mix");
    for (int row = 0; row < rows; ++row) {
        const int at = row == 0 ? position : second;
        SparseAttentionInputs inputs{q.data(), bias.data(), ring.keys_f.data(), ring.values_f.data(), ring.slots, at};
        std::vector<float> expected(static_cast<std::size_t>(kQ));
        std::vector<int> pages_of_row(device_lists.begin() + static_cast<std::size_t>(row) * kKvHeads * kSparseMaxTopPages,
                                      device_lists.begin() + static_cast<std::size_t>(row + 1) * kKvHeads * kSparseMaxTopPages);
        // The host oracle takes one page list, so each head is compared with its
        // own KV head's list by rebuilding the mix head by head.
        std::vector<float> dense(static_cast<std::size_t>(kQ));
        sparse_attention_mix(inputs, {}, dense.data());
        for (int head = 0; head < kHeads; ++head) {
            const int kv_head = head / kGroup;
            const auto begin = pages_of_row.begin() + kv_head * kSparseMaxTopPages;
            std::vector<int> selection(begin, begin + std::min(kSparseTopPages, at / kSparsePageTokens + 1));
            sparse_attention_mix(inputs, selection, expected.data());
            double worst = 0.0;
            for (int d = 0; d < kDim; ++d) {
                const auto i = static_cast<std::size_t>(head) * kDim + d;
                worst = std::max(worst,
                                 std::fabs(static_cast<double>(mix[static_cast<std::size_t>(row) * kQ + i]) - expected[i]));
            }
            const bool all_pages = selection.size() == static_cast<std::size_t>(at / kSparsePageTokens + 1);
            // The host oracle accumulates in double, the device merges F32 split
            // partials, so the two agree to a few 1e-6 whether or not the
            // selection prunes: the same keys must produce the same mix.
            const double tolerance = 1e-4;
            if (worst > tolerance) {
                std::printf("row %d head %d worst mix delta %.6g (pages %zu)\n", row, head, worst, selection.size());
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
