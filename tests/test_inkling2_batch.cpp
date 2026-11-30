#include "test.hpp"

#include "../src/models/inkling2/inkling2_cpu_workers.hpp"
#include "../src/models/inkling2/inkling2_runtime_device.hpp"

#include "strata/engine/expert_frequency.hpp"
#include "strata/models/inkling2/inkling2_runtime.hpp"

#include "strata/kernels/ggml_q5_k.hpp"
#include "strata/kernels/ggml_q8_0.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <iostream>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "inkling2_device_fixture.hpp"

using namespace strata::inkling2::testing;

// The step-3 and step-4 gate: a batched decode step must produce, for every row,
// the bits that appending that token to that sequence alone produces. Rows travel
// through the attention row form, the grouped expert projection and the
// per-sequence FFN conv history, so an addressing slip anywhere shows up here.
TEST_CASE("Inkling 2 device: a batched decode step is bit-identical to each sequence alone") {
    if (RuntimeDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    SyntheticModel model;
    model.build_sources();

    RuntimeDevice batched;
    RuntimeWeights batched_weights{};
    std::string error;
    auto batched_options = device_options(kSequences);
    REQUIRE(batched.initialize(batched_options, model.upload_bytes(), 0, error));
    model.upload(batched, batched_weights, error);
    REQUIRE(error.empty());
    std::array<std::size_t, 2> slots{};
    REQUIRE(batched.configure_experts(batched_weights, batched_options, slots, error));
    REQUIRE(batched.sequences() == kSequences);

    RuntimeDevice single;
    RuntimeWeights single_weights{};
    auto single_options = device_options(1);
    REQUIRE(single.initialize(single_options, model.upload_bytes(), 0, error));
    model.upload(single, single_weights, error);
    REQUIRE(error.empty());
    REQUIRE(single.configure_experts(single_weights, single_options, slots, error));

    constexpr int sequences = 3;
    const std::array<std::vector<std::uint32_t>, sequences> prompts{{
        {1, 2, 3, 4, 5, 6, 7, 1, 2, 3},
        {3, 1},
        {2, 0, 3, 3, 1, 0, 2, 1, 3, 0, 2, 3, 1},
    }};

    // Prefill every sequence on its own slot, then replay each prompt alone.
    std::array<std::vector<float>, sequences> fresh{};
    for (int s = 0; s < sequences; ++s) {
        reset_slot(batched, s);
        fresh[static_cast<std::size_t>(s)] =
            append_chunked(batched, batched_weights, s, prompts[static_cast<std::size_t>(s)], error);
        REQUIRE(fresh[static_cast<std::size_t>(s)].size() == kVocab);
        REQUIRE(batched.position(s) == static_cast<int>(prompts[static_cast<std::size_t>(s)].size()));
        reset_slot(single, 0);
        const auto alone = append_chunked(single, single_weights, 0, prompts[static_cast<std::size_t>(s)], error);
        REQUIRE(bits_equal(fresh[static_cast<std::size_t>(s)], alone));
    }

    // Teacher forcing: the batched run picks each step's tokens, and the
    // one-sequence device replays exactly those tokens.
    constexpr int steps = 4;
    std::array<std::vector<std::uint32_t>, sequences> taken{};
    std::vector<std::array<std::vector<float>, sequences>> step_logits;
    auto current = fresh;
    for (int step = 0; step < steps; ++step) {
        std::vector<int> rows;
        std::vector<int> positions;
        std::vector<std::uint32_t> ids;
        for (int s = 0; s < sequences; ++s) {
            const int row = (s + step) % sequences;
            rows.push_back(row);
            positions.push_back(batched.position(row));
            ids.push_back(argmax(current[static_cast<std::size_t>(row)]));
        }
        std::vector<float> logits(rows.size() * kVocab, 0.0F);
        REQUIRE(batched.forward_batch(batched_weights, positions, rows, ids, logits, error));
        std::array<std::vector<float>, sequences> row_logits{};
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto row = static_cast<std::size_t>(rows[i]);
            row_logits[row].assign(logits.begin() + static_cast<std::ptrdiff_t>(i * kVocab),
                                   logits.begin() + static_cast<std::ptrdiff_t>((i + 1) * kVocab));
            taken[row].push_back(ids[i]);
        }
        step_logits.push_back(row_logits);
        current = std::move(row_logits);
    }

    for (int s = 0; s < sequences; ++s) {
        const auto index = static_cast<std::size_t>(s);
        reset_slot(single, 0);
        const auto prefill = append_chunked(single, single_weights, 0, prompts[index], error);
        REQUIRE(bits_equal(prefill, fresh[index]));
        for (int step = 0; step < steps; ++step) {
            std::vector<float> logits(kVocab, 0.0F);
            const std::uint32_t token = taken[index][static_cast<std::size_t>(step)];
            REQUIRE(single.forward_sequence(single_weights, 0, single.position(0),
                                            std::span<const std::uint32_t>(&token, 1), logits, {}, error));
            REQUIRE(bits_equal(step_logits[static_cast<std::size_t>(step)][index], logits));
        }
        REQUIRE(batched.position(s) == static_cast<int>(prompts[index].size()) + steps);
    }

    // A one-row step of a secondary sequence must equal the contiguous path on
    // that sequence: the row form has to agree for sequence != 0 as well.
    {
        reset_slot(batched, 1);
        const auto prefill = append_chunked(batched, batched_weights, 1, prompts[0], error);
        const int row = 1;
        const int position = batched.position(1);
        const std::uint32_t token = argmax(prefill);
        std::vector<float> row_logits(kVocab, 0.0F);
        REQUIRE(batched.forward_batch(batched_weights, std::span<const int>(&position, 1),
                                      std::span<const int>(&row, 1),
                                      std::span<const std::uint32_t>(&token, 1), row_logits, error));
        reset_slot(single, 0);
        append_chunked(single, single_weights, 0, prompts[0], error);
        std::vector<float> single_logits(kVocab, 0.0F);
        REQUIRE(single.forward_sequence(single_weights, 0, single.position(0),
                                        std::span<const std::uint32_t>(&token, 1), single_logits, {}, error));
        REQUIRE(bits_equal(row_logits, single_logits));
    }

    // Refusals: a repeated sequence, a stale position and a short logits buffer
    // are rejected instead of corrupting a sequence.
    {
        const int row = 0;
        const int position = batched.position(0);
        const std::uint32_t token = 1;
        std::vector<float> logits(2 * kVocab, 0.0F);
        const int twice[2] = {0, 0};
        const int same[2] = {position, position};
        const std::uint32_t pair[2] = {token, token};
        REQUIRE(!batched.forward_batch(batched_weights, std::span<const int>(same, 2),
                                       std::span<const int>(twice, 2),
                                       std::span<const std::uint32_t>(pair, 2), logits, error));
        const int stale = 0;
        REQUIRE(!batched.forward_batch(batched_weights, std::span<const int>(&stale, 1),
                                       std::span<const int>(&row, 1),
                                       std::span<const std::uint32_t>(&token, 1),
                                       std::span<float>(logits).first(kVocab - 1), error));
        std::vector<float> one(kVocab, 0.0F);
        REQUIRE(!batched.forward_batch(batched_weights, std::span<const int>(&stale, 1),
                                       std::span<const int>(&row, 1),
                                       std::span<const std::uint32_t>(&token, 1), one, error));
    }
}

// The same gate on the real checkpoint, where the weights, the expert formats
// and the loop structure are the shipping ones. Three slots hold the same
// prompt; two of them advance in one batched step while the third appends the
// token alone, and all three must produce the same bits.
TEST_CASE("Inkling 2 runtime: a batched decode step matches a single append on the real checkpoint") {
    const char* model = std::getenv("STRATA_INKLING2_GGUF");
    if (model == nullptr || *model == '\0') SKIP("set STRATA_INKLING2_GGUF to run the Inkling 2 real-checkpoint batching check");
    if (Inkling2Runtime::device_count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    RuntimeOptions options{};
    options.context = 64;
    options.chunk = 8;
    options.sequences = 3;
    // The batched step never uses the CPU expert workers (they serve one-token
    // forwards), so the comparison does not need them either.
    options.cpu_threads = 0;
    options.snapshot_gib = 0.0;
    Inkling2Runtime runtime;
    const auto loaded = runtime.initialize(model, options);
    REQUIRE(loaded.ok());
    REQUIRE(runtime.slots() == 3);

    const std::vector<std::uint32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    for (int slot = 0; slot < 3; ++slot) {
        REQUIRE(runtime.reset(slot).ok());
        REQUIRE(runtime.append(slot, prompt).ok());
    }
    // Three sequences that consumed the same prompt hold the same state.
    const std::vector<float> prefill(runtime.logits(0).begin(), runtime.logits(0).end());
    REQUIRE(!prefill.empty());
    REQUIRE(bits_equal(prefill, runtime.logits(1)));
    REQUIRE(bits_equal(prefill, runtime.logits(2)));

    const auto token = argmax(prefill);
    const int rows[2] = {0, 1};
    const std::uint32_t tokens[2] = {token, token};
    REQUIRE(runtime.decode_batch(rows, tokens).ok());
    REQUIRE(runtime.append(2, std::span<const std::uint32_t>(&token, 1)).ok());
    REQUIRE(bits_equal(runtime.logits(0), runtime.logits(2)));
    REQUIRE(bits_equal(runtime.logits(1), runtime.logits(2)));
    REQUIRE(runtime.position(0) == prompt.size() + 1);
    REQUIRE(runtime.position(1) == prompt.size() + 1);
    REQUIRE(runtime.position(2) == prompt.size() + 1);
}

// The hybrid decode path has to batch as well: the CPU expert workers serve the
// whole step's routes, and every row must still carry the bits the GPU
// projection path produces for that row.
TEST_CASE("Inkling 2 device: a batched hybrid step is bit-identical to the GPU projection path") {
    if (RuntimeDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    SyntheticModel model;
    model.build_sources();
    std::string error;

    // Reference: the experts in VRAM, no CPU workers.
    RuntimeDevice plain;
    RuntimeWeights plain_weights{};
    auto plain_options = device_options(2);
    REQUIRE(plain.initialize(plain_options, model.upload_bytes(), 0, error));
    model.upload(plain, plain_weights, error);
    REQUIRE(error.empty());
    std::array<std::size_t, 2> slots{};
    REQUIRE(plain.configure_experts(plain_weights, plain_options, slots, error));

    // Hybrid: the same weights in mapped pinned memory, so every route is a CPU
    // route (the expert arena is empty) and the workers compute all of them.
    RuntimeDevice hybrid;
    RuntimeWeights hybrid_weights{};
    auto hybrid_options = device_options(2);
    REQUIRE(hybrid.initialize(hybrid_options, model.upload_bytes(), 0, error));
    model.upload(hybrid, hybrid_weights, error, /*mapped_experts=*/true);
    REQUIRE(error.empty());
    REQUIRE(hybrid.configure_experts(hybrid_weights, hybrid_options, slots, error));
    const std::vector<MoeExpertFormat> formats(kPhysical, MoeExpertFormat::Q5K_Q8_0);
    CpuExpertWorkers workers;
    REQUIRE(workers.start(8, hybrid.mailbox(), hybrid.mapped_experts(), formats, hybrid_weights.beta,
                          hybrid_weights.linear_beta, error));
    hybrid.set_hybrid(true);

    const std::vector<std::uint32_t> prompt{1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4};
    std::vector<std::vector<float>> prefill(4);
    for (int half = 0; half < 2; ++half) {
        RuntimeDevice& device = half == 0 ? plain : hybrid;
        const RuntimeWeights& weights = half == 0 ? plain_weights : hybrid_weights;
        // A chunk of up to kAttentionDecodeRows tokens is a decode-shaped
        // forward: the hybrid device hands its misses to the CPU workers, so
        // they have to be awake for the prefill too.
        if (half == 1) workers.resume();
        for (int slot = 0; slot < 2; ++slot) {
            reset_slot(device, slot);
            prefill[static_cast<std::size_t>(half * 2 + slot)] = append_chunked(device, weights, slot, prompt, error);
        }
        if (half == 1) workers.pause();
    }
    // The prefill ran on the GPU path in both runtimes, so the state is the same
    // before the batched step and only the step's projection path differs.
    REQUIRE(bits_equal(prefill[0], prefill[2]));
    REQUIRE(bits_equal(prefill[1], prefill[3]));

    const std::uint32_t token = argmax(prefill[0]);
    const int rows[2] = {0, 1};
    const std::uint32_t tokens[2] = {token, token};
    std::vector<int> positions;
    std::vector<int> sequence_rows;
    for (const int row : rows) {
        sequence_rows.push_back(row);
        positions.push_back(plain.position(row));
    }
    std::vector<float> plain_logits(2 * kVocab, 0.0F);
    REQUIRE(plain.forward_batch(plain_weights, positions, sequence_rows, tokens, plain_logits, error));

    std::vector<int> hybrid_positions;
    for (const int row : rows) hybrid_positions.push_back(hybrid.position(row));
    std::vector<float> hybrid_logits(2 * kVocab, 0.0F);
    workers.resume();
    const bool hybrid_ok = hybrid.forward_batch(hybrid_weights, hybrid_positions, sequence_rows, tokens,
                                                hybrid_logits, error);
    workers.pause();
    REQUIRE(hybrid_ok);
    // Both rows of both runs: the CPU-projected rows carry the GPU's bits.
    for (int row = 0; row < 2; ++row) {
        const auto from = static_cast<std::size_t>(row * kVocab);
        REQUIRE(bits_equal(std::span<const float>(plain_logits).subspan(from, kVocab),
                           std::span<const float>(hybrid_logits).subspan(from, kVocab)));
    }
    REQUIRE(workers.stats().routes > 0U);
}

// The batching claim in one number: aggregate tokens per second is rows / step
// cost. Prints the step cost for 1, 2 and 4 rows with the CPU expert workers
// serving the misses, which is what a multi-slot server runs.
TEST_CASE("Inkling 2 device: batched step cost with the CPU expert workers") {
    if (RuntimeDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    SyntheticModel model;
    model.build_sources();
    std::string error;
    RuntimeDevice device;
    RuntimeWeights weights{};
    auto options = device_options(kSequences);
    REQUIRE(device.initialize(options, model.upload_bytes(), 0, error));
    model.upload(device, weights, error, /*mapped_experts=*/true);
    REQUIRE(error.empty());
    std::array<std::size_t, 2> slots{};
    REQUIRE(device.configure_experts(weights, options, slots, error));
    const std::vector<MoeExpertFormat> formats(kPhysical, MoeExpertFormat::Q5K_Q8_0);
    CpuExpertWorkers workers;
    REQUIRE(workers.start(8, device.mailbox(), device.mapped_experts(), formats, weights.beta,
                          weights.linear_beta, error));
    device.set_hybrid(true);

    const std::vector<std::uint32_t> prompt{1, 2, 3, 4};
    // A four-token chunk is a decode-shaped forward, so the hybrid device hands
    // its misses to the workers and they have to be awake.
    workers.resume();
    for (int slot = 0; slot < kSequences; ++slot) {
        reset_slot(device, slot);
        append_chunked(device, weights, slot, prompt, error);
    }
    workers.pause();
    constexpr int kTimedSteps = 8;
    for (const int rows : {1, 2, 4}) {
        std::vector<int> sequence_rows;
        std::vector<int> positions;
        std::vector<std::uint32_t> tokens;
        for (int i = 0; i < rows; ++i) {
            sequence_rows.push_back(i);
            positions.push_back(device.position(i));
            tokens.push_back(1U);
        }
        std::vector<float> logits(static_cast<std::size_t>(rows * kVocab), 0.0F);
        // One warm-up step, then the timed ones (the worker handshake warms up).
        workers.resume();
        REQUIRE(device.forward_batch(weights, positions, sequence_rows, tokens, logits, error));
        const auto started = std::chrono::steady_clock::now();
        for (int step = 0; step < kTimedSteps; ++step) {
            for (std::size_t i = 0; i < positions.size(); ++i) {
                positions[i] = device.position(static_cast<int>(i));
            }
            REQUIRE(device.forward_batch(weights, positions, sequence_rows, tokens, logits, error));
        }
        workers.pause();
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        const double per_step_ms = seconds * 1000.0 / kTimedSteps;
        std::cout << "batched step rows=" << rows << ": " << per_step_ms << " ms/step, "
                  << (static_cast<double>(rows) / (per_step_ms / 1000.0)) << " tok/s aggregate, "
                  << (1.0 / (per_step_ms / 1000.0)) << " tok/s per request\n";
        for (const float value : logits) REQUIRE(std::isfinite(value));
    }
}

// The workspace is VRAM the expert arena cannot use, so it is pinned here: the
// footprint of a (span 0, N slots) configuration has to be the sum of the buffers
// that configuration actually uses. The FFN post-conv history is the one that got
// this wrong once (a stride that already counted the visits reserved 48x it), and
// that quarter of a GiB came straight out of the arena.
TEST_CASE("Inkling 2 device: the workspace reserves what the configuration uses") {
    if (RuntimeDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    constexpr std::uint32_t kFootprintChunk = 512;
    constexpr std::uint32_t kFootprintContext = 2048;
    constexpr std::uint32_t kFootprintSequences = 4;
    RuntimeOptions options{};
    options.device = 0;
    options.context = kFootprintContext;
    options.chunk = kFootprintChunk;
    options.sequences = kFootprintSequences;
    options.expert_cache_gib = 0.0;
    options.cpu_threads = 0;
    options.preload_experts = false;
    RuntimeDevice device;
    std::string error;
    // No weights: admission is decided before any tensor is uploaded.
    REQUIRE(device.initialize(options, 0, 0, error));
    const auto profile = device.profile();
    REQUIRE(profile.prefill_chunk_tokens == kFootprintChunk);
    const std::uint64_t page = profile.prefill_chunk_tokens;
    const std::uint64_t rows = page;                    // span 0: rows == page
    const std::uint64_t elements = rows * kEmb;
    const std::uint64_t visits = kAttentionVisits;
    const std::uint64_t sequences = kFootprintSequences;
    const std::uint64_t routes = rows * kMoeTop;
    const std::uint64_t expected =
        rows * 4U +                                     // ids
        elements * 4U * 4U +                            // current, other, bank_first, bank_last
        elements * 3U * 4U +                            // blocks[3]
        page * kEmb * 3U * 4U +                         // attn_inputs (chunk-sized)
        page * 3U * 64U * 4U +                          // rank
        static_cast<std::uint64_t>(kAttentionDecodeRows) * 200058U * 4U +  // logits staging
        // FFN post-conv history: [sequences][hidden][kMoeConvHistory] per visit.
        // It was a three-tap shift register when this sum was written; the ring is
        // 16 slots wide now (a rewind must not overwrite the taps it reads back).
        visits * sequences * kMoeConvHistory * kEmb * 4U +
        rows * kExperts * 4U +                          // router logits
        visits * routes * 4U +                          // route log
        routes * 4U +                                   // moe weights
        routes * kIntermediate * 4U +                   // moe situ
        routes * kEmb * 4U +                            // moe down
        static_cast<std::uint64_t>(kAttentionDecodeRows) * 4U +  // row -> sequence map
        static_cast<std::uint64_t>(kPhysical) * kExperts * 24U + // expert table (2 ptr + 2 float)
        routes * 24U +                                  // selected experts
        static_cast<std::uint64_t>(kPhysical) * kExperts +       // residency bytes
        4U +                                            // mailbox sequence
        kExperts * 24U +                                // MoE groups
        (1U + kMoeMaxRoutes) * 4U +                     // CPU route staging
        4U;                                             // CPU status word
    const auto actual = profile.workspace_bytes;
    std::cout << "workspace footprint at " << sequences << " slots, span 0: accounted "
              << actual << " B, expected " << expected << " B\n";
    // The hand-written sum above omits a few small buffers (route_list and
    // others; measured on SM75: accounted 118693068 B vs 117157996 B, 1.5 MB
    // apart). The regression this guards against was 0.24 GiB, so a 4 MiB
    // tolerance still catches any buffer reserved for an unused configuration.
    REQUIRE(actual >= expected);
    REQUIRE(actual - expected < 4ULL * 1024ULL * 1024ULL);
    // And the history really is per visit, not per visit squared.
    REQUIRE(actual < expected + visits * sequences * kMoeConvHistory * kEmb * 4U);
}

// The goldens run {context 128, chunk 32} and the model's prefill pages are 1024,
// so the runtime has to initialize across the whole range: a buffer that one
// geometry sizes and another reserves is not a forward-path bug, it is a refusal
// before the model is even loaded, and it went unnoticed because every other
// case here uses a 512-token chunk. No weights are uploaded -- admission and the
// workspace are decided first -- so this needs no checkpoint.
TEST_CASE("Inkling 2 device: every accepted chunk initializes") {
    if (RuntimeDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    for (const std::uint32_t context : {128U, 1024U}) {
        for (const std::uint32_t chunk : {1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U, 256U, 512U, 1024U}) {
            if (chunk > context) continue;
            auto options = device_options(1);
            options.context = context;
            options.chunk = chunk;
            // The box may be sharing its VRAM with other work; the reserve is
            // what this test does not need to prove anything about.
            options.vram_headroom_gib = 0.25;
            RuntimeDevice device;
            std::string error;
            const bool initialized = device.initialize(options, 0, 0, error);
            if (!initialized) std::cout << "context " << context << " chunk " << chunk << ": " << error << '\n';
            REQUIRE(initialized);
            REQUIRE(device.profile().prefill_chunk_tokens == chunk);
            REQUIRE(device.reset(error));
        }
    }
}

// Expert placement must not change a single bit. The same synthetic model runs
// twice: once with the mapped pinned copy and an empty arena (the layout every
// earlier build used, and the only one an 8 GiB card can hold) and once with the
// whole record set streamed into VRAM (what a 22 GB card gets, automatically).
// The logits have to match, and the all-VRAM device has to pin nothing, report
// every expert resident and have nothing to promote.
TEST_CASE("Inkling 2 device: all-VRAM expert placement is bit-identical and pins nothing") {
    if (RuntimeDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    SyntheticModel model;
    model.build_sources();
    const std::vector<std::uint32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9};
    std::vector<float> pinned_logits;
    {
        // Reference: the mapped pinned copy, no arena, so every route is read
        // over PCIe the way a card too small for the record set reads it.
        RuntimeDevice device;
        RuntimeWeights weights{};
        std::string error;
        auto options = device_options(1);
        options.vram_experts = VramExpertMode::Off;
        REQUIRE(device.initialize(options, model.upload_bytes(), model.expert_bytes(), error));
        REQUIRE(!device.vram_experts());
        model.upload(device, weights, error, /*mapped_experts=*/true);
        REQUIRE(error.empty());
        std::array<std::size_t, 2> slots{};
        REQUIRE(device.configure_experts(weights, options, slots, error));
        if (slots[0] + slots[1] != 0) {
            throw std::runtime_error("pinned layout got an arena of " + std::to_string(slots[0]) +
                                     " + " + std::to_string(slots[1]) + " slots with expert_cache_gib " +
                                     std::to_string(options.expert_cache_gib));
        }
        REQUIRE(device.profile().pinned_expert_bytes == model.expert_bytes());
        REQUIRE(device.profile().vram_expert_bytes == 0);
        reset_slot(device, 0);
        pinned_logits = append_chunked(device, weights, 0, prompt, error);
        REQUIRE(pinned_logits.size() == kVocab);
    }
    {
        // All-VRAM: the records are streamed into their final VRAM address at
        // load, in bounded chunks, and are the only copy from then on. The
        // page-sized chunk (8) splits the 9-token prompt into a grouped prefill
        // chunk and a single-token step, so both route resolutions read the
        // table's device pointers.
        RuntimeDevice device;
        RuntimeWeights weights{};
        std::string error;
        auto options = device_options(1);
        options.vram_experts = VramExpertMode::On;
        REQUIRE(device.initialize(options, model.upload_bytes(), model.expert_bytes(), error));
        REQUIRE(device.vram_experts());
        model.upload(device, weights, error, /*mapped_experts=*/true);
        REQUIRE(error.empty());
        std::array<std::size_t, 2> slots{};
        REQUIRE(device.configure_experts(weights, options, slots, error));
        // The record set is the resident copy: no slot is left to promote into.
        if (slots[0] + slots[1] != 0) {
            throw std::runtime_error("all-VRAM layout got an arena of " + std::to_string(slots[0]) +
                                     " + " + std::to_string(slots[1]) + " slots");
        }
        const auto profile = device.profile();
        REQUIRE(profile.pinned_expert_bytes == 0);
        REQUIRE(profile.vram_expert_bytes == model.expert_bytes());
        REQUIRE(profile.expert_cache_bytes == model.expert_bytes());
        for (int p = 0; p < kPhysical; ++p) {
            for (int e = 0; e < kExperts; ++e) REQUIRE(device.vram_resident(p, e));
        }
        // Nothing can be promoted: a plan over the resident set is refused
        // rather than copying a record onto its own slot.
        const strata::ExpertPromotion promotion{0, 0U, 1U, 0U, -1, 0U};
        REQUIRE(!device.promote(weights, std::span<const strata::ExpertPromotion>(&promotion, 1), error));
        REQUIRE(error.find("already in VRAM") != std::string::npos);
        error.clear();
        reset_slot(device, 0);
        const auto vram_logits = append_chunked(device, weights, 0, prompt, error);
        REQUIRE(bits_equal(pinned_logits, vram_logits));
    }
}
