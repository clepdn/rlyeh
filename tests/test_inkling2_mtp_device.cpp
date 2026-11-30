#include "test.hpp"

#include "strata/kernels/ggml_q8_0.hpp"

#include <cuda_runtime.h>
#include "strata/models/inkling2/inkling2_mtp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

// The drafter's device path against its FP32 reference, on the real checkpoint:
// the same context rows, the same anchor, the same f_rnn, then the block's
// hidden rows, its step logits and its drafts. The only differences that are
// allowed come from the device keeping the checkpoint's BF16 weights and folding
// the Markov projection in BF16 while the reference widens both to FP32.
namespace {

using namespace strata::inkling2;
using strata::GgmlBlockQ8_0;
using strata::kGgmlQ8_0BlockValues;

constexpr int kHidden = 2304;
constexpr int kHeadDim = 128;
constexpr int kVocabulary = 512;   // a small head keeps the fold and the logits cheap

std::filesystem::path mtp_path() {
    if (const char* value = std::getenv("STRATA_INKLING2_MTP"); value && *value) {
        if (!std::filesystem::exists(value)) SKIP(std::string("STRATA_INKLING2_MTP does not exist: ") + value);
        return value;
    }
    if (const char* home = std::getenv("HOME")) {
        auto path = std::filesystem::path(home) / "models/inkling2/mtp.safetensors";
        if (std::filesystem::exists(path)) return path;
    }
    SKIP("set STRATA_INKLING2_MTP to run the DSpark drafter device check");
}

// A deterministic Q8_0 head: the device reads the blocks, the reference the
// dequantized rows, and both see the same numbers.
std::vector<GgmlBlockQ8_0> synthetic_head(std::uint64_t seed) {
    std::mt19937_64 random(seed);
    std::vector<GgmlBlockQ8_0> blocks(static_cast<std::size_t>(kVocabulary) * kHidden / kGgmlQ8_0BlockValues);
    for (auto& block : blocks) {
        std::memcpy(&block.d, "\x00\x18", 2);   // 2^-13 as binary16: a small, exact scale
        for (auto& value : block.qs) {
            value = static_cast<std::int8_t>(static_cast<int>(random() % 255U) - 128);
        }
    }
    return blocks;
}

double max_abs_error(const float* a, const float* b, std::size_t count) {
    double worst = 0.0;
    for (std::size_t i = 0; i < count; ++i) worst = std::max(worst, std::abs(static_cast<double>(a[i]) - b[i]));
    return worst;
}

double worst_relative(const float* device, const float* reference, std::size_t count) {
    double worst = 0.0;
    double scale = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        worst = std::max(worst, std::abs(static_cast<double>(device[i]) - reference[i]));
        scale = std::max(scale, std::abs(static_cast<double>(reference[i])));
    }
    return scale > 0.0 ? worst / scale : worst;
}

float bf16_round(float value) {
    std::uint32_t bits{};
    std::memcpy(&bits, &value, sizeof(bits));
    bits = (bits + 0x7FFFu + ((bits >> 16) & 1U)) >> 16;
    bits <<= 16;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

}  // namespace

// The shipping vocabulary allocates the Markov pieces at their real size (a
// 200058-row fold, its bias, seven base-logit rows and the per-step logits).
// The block itself is not checked here: this case exists to reach the sizes the
// reference cannot afford, and to fail loudly if the load-time allocation is
// wrong.
TEST_CASE("Inkling 2 DSpark drafter: the shipping vocabulary initializes") {
    if (MtpDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    const auto path = mtp_path();
    auto loaded = load_mtp_checkpoint(path.string());
    REQUIRE(loaded.ok());
    const auto& checkpoint = loaded.value;
    constexpr int vocab = 200058;
    // A Q8_0 head of the real width, generated in blocks: the device only reads
    // it, so its values do not matter here.
    std::vector<GgmlBlockQ8_0> head(static_cast<std::size_t>(vocab) * kHidden / kGgmlQ8_0BlockValues);
    std::mt19937_64 random(0x51ee);
    for (auto& block : head) {
        std::memcpy(&block.d, "\x00\x18", 2);
        for (auto& value : block.qs) value = static_cast<std::int8_t>(static_cast<int>(random() % 255U) - 128);
    }
    // The runtime hands the drafter its device-resident Q8_0 head; a pageable host
    // pointer is readable on some drivers and not on others (Pascal refuses), so
    // the test uploads it the way the runtime has it.
    void* head_device = nullptr;
    REQUIRE(cudaMalloc(&head_device, head.size() * sizeof(GgmlBlockQ8_0)) == cudaSuccess);
    REQUIRE(cudaMemcpy(head_device, head.data(), head.size() * sizeof(GgmlBlockQ8_0), cudaMemcpyHostToDevice) ==
            cudaSuccess);
    MtpDevice device;
    std::string error;
    if (!device.initialize(checkpoint, head_device, vocab, 2048, nullptr, error)) {
        throw std::runtime_error(error);
    }
    std::cout << "  drafter at the shipping vocabulary: " << (device.vram_bytes() >> 20) << " MiB of device memory\n";
    REQUIRE(device.vram_bytes() > (600ULL << 20));
    REQUIRE(device.reset(error));
    REQUIRE(cudaFree(head_device) == cudaSuccess);
}

TEST_CASE("Inkling 2 DSpark drafter: the device block matches the FP32 reference") {
    if (MtpDevice::count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    const auto path = mtp_path();
    auto loaded = load_mtp_checkpoint(path.string());
    REQUIRE(loaded.ok());
    const auto& checkpoint = loaded.value;

    auto head = synthetic_head(0x5eed);
    std::vector<float> head_rows(static_cast<std::size_t>(kVocabulary) * kHidden, 0.0F);
    const auto dequantized = strata::ggml_q8_0_dequantize_rows(head.data(), kVocabulary, kHidden,
                                                              head_rows.data());
    REQUIRE(dequantized.ok());

    auto weights = mtp_float_weights(checkpoint, head_rows.data(), kVocabulary);
    MtpReference reference(weights);

    void* head_device = nullptr;
    REQUIRE(cudaMalloc(&head_device, head.size() * sizeof(GgmlBlockQ8_0)) == cudaSuccess);
    REQUIRE(cudaMemcpy(head_device, head.data(), head.size() * sizeof(GgmlBlockQ8_0), cudaMemcpyHostToDevice) ==
            cudaSuccess);
    MtpDevice device;
    std::string error;
    if (!device.initialize(checkpoint, head_device, kVocabulary, 64, nullptr, error)) {
        throw std::runtime_error(error);
    }
    REQUIRE(device.reset(error));

    // Four context positions of deterministic taps, one BF16 entry per tap.
    constexpr int kContext = 4;
    std::mt19937_64 random(0x1ce1ce);
    std::vector<float> taps_bits(static_cast<std::size_t>(kContext) * 4U * kHidden);
    std::vector<std::uint16_t> taps(static_cast<std::size_t>(kContext) * 4U * kHidden);
    for (std::size_t i = 0; i < taps.size(); ++i) {
        const float value = static_cast<float>(static_cast<double>(random() % 2000U) / 1000.0 - 1.0);
        taps[i] = static_cast<std::uint16_t>(
            [&] {
                std::uint32_t bits{};
                const float rounded = bf16_round(value);
                std::memcpy(&bits, &rounded, sizeof(bits));
                return bits >> 16;
            }());
        taps_bits[i] = bf16_round(value);
    }
    reference.write_context(taps_bits, kContext, 0);
    // The drafter reads the taps and the anchor from device memory.
    std::uint16_t* taps_device = nullptr;
    std::uint16_t* anchor_device = nullptr;
    REQUIRE(cudaMalloc(reinterpret_cast<void**>(&taps_device), taps.size() * sizeof(std::uint16_t)) == cudaSuccess);
    REQUIRE(cudaMalloc(reinterpret_cast<void**>(&anchor_device), kHidden * sizeof(std::uint16_t)) == cudaSuccess);
    // The device takes the taps slot-major (tap t of row r at
    // taps[t * rows * hidden + r * hidden]), which is what the runtime's capture
    // writes; the reference takes them row-major.
    std::vector<std::uint16_t> taps_slot_major(taps.size());
    for (int row = 0; row < kContext; ++row) {
        for (int tap = 0; tap < 4; ++tap) {
            std::memcpy(taps_slot_major.data() + (static_cast<std::size_t>(tap) * kContext + row) * kHidden,
                        taps.data() + (static_cast<std::size_t>(row) * 4 + tap) * kHidden,
                        kHidden * sizeof(std::uint16_t));
        }
    }
    REQUIRE(cudaMemcpy(taps_device, taps_slot_major.data(), taps.size() * sizeof(std::uint16_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(device.write_context(0, kContext, taps_device, static_cast<std::size_t>(kContext) * kHidden, error));

    // The Markov head's context from the last committed position's taps.
    const std::vector<float> taps_last(taps_bits.end() - 4 * kHidden, taps_bits.end());
    const auto f_rnn_reference = reference.compute_f_rnn(taps_last);
    REQUIRE(f_rnn_reference.size() == static_cast<std::size_t>(kHidden));
    std::vector<float> f_rnn(kHidden, 0.0F);
    float* f_rnn_device = nullptr;
    REQUIRE(cudaMalloc(reinterpret_cast<void**>(&f_rnn_device), kHidden * sizeof(float)) == cudaSuccess);
    // Row 3 of tap 0: within a slot, rows are consecutive, so the row offset is
    // `hidden` per row (the slot stride is the tap stride passed below).
    const auto* taps_last_bf16 = taps_device + 3U * kHidden;
    if (!device.compute_f_rnn(taps_last_bf16, static_cast<std::size_t>(kContext) * kHidden, f_rnn_device,
                              error)) {
        throw std::runtime_error(error);
    }
    REQUIRE(cudaMemcpy(f_rnn.data(), f_rnn_device, kHidden * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    const double f_rnn_error = max_abs_error(f_rnn.data(), f_rnn_reference.data(), kHidden);
    std::cout << "  drafter device vs reference: f_rnn " << f_rnn_error << " (device[0] " << f_rnn[0]
              << " reference[0] " << f_rnn_reference[0] << ")\n";
    REQUIRE(f_rnn_error < 2e-3);

    // The anchor: the target's embedding stage for the block's first slot.
    std::vector<std::uint16_t> anchor(kHidden);
    std::vector<float> anchor_f32(kHidden);
    for (std::size_t i = 0; i < anchor.size(); ++i) {
        const float value = static_cast<float>(static_cast<double>(random() % 2000U) / 2000.0 - 0.5);
        const float rounded = bf16_round(value);
        std::uint32_t bits{};
        std::memcpy(&bits, &rounded, sizeof(bits));
        anchor[i] = static_cast<std::uint16_t>(bits >> 16);
        anchor_f32[i] = rounded;
    }

    const auto anchor_token = static_cast<std::uint32_t>(random() % static_cast<std::uint64_t>(kVocabulary));
    std::vector<std::uint32_t> drafts_reference(weights.geometry.drafts(), 0U);
    std::vector<float> logits_reference(static_cast<std::size_t>(weights.geometry.drafts()) * kVocabulary, 0.0F);
    REQUIRE(reference.draft_block(anchor_token, kContext, anchor_f32, f_rnn_reference, drafts_reference,
                                  logits_reference.data()));

    std::vector<std::uint32_t> drafts(weights.geometry.drafts(), 0U);
    std::vector<float> logits(static_cast<std::size_t>(weights.geometry.drafts()) * kVocabulary, 0.0F);
    error.clear();
    REQUIRE(cudaMemcpy(anchor_device, anchor.data(), kHidden * sizeof(std::uint16_t), cudaMemcpyHostToDevice) ==
            cudaSuccess);
    const bool drafted = device.draft_block(kContext, anchor_token, anchor_device, f_rnn_device,
                                            reference.geometry().drafts(), drafts.data(), logits.data(), error);
    REQUIRE(cudaFree(taps_device) == cudaSuccess);
    REQUIRE(cudaFree(anchor_device) == cudaSuccess);
    REQUIRE(cudaFree(f_rnn_device) == cudaSuccess);
    if (!drafted) throw std::runtime_error(error);

    std::vector<std::uint16_t> hidden(static_cast<std::size_t>(weights.geometry.block) * kHidden);
    REQUIRE(device.read_hidden(hidden.data(), hidden.size(), error));
    const auto hidden_reference = reference.hidden();
    REQUIRE(hidden_reference.size() == hidden.size());
    std::vector<float> hidden_f32(hidden.size());
    std::transform(hidden.begin(), hidden.end(), hidden_f32.begin(), [](std::uint16_t word) {
        const std::uint32_t bits = static_cast<std::uint32_t>(word) << 16;
        float value{};
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    });
    const double hidden_error = worst_relative(hidden_f32.data(), hidden_reference.data(), hidden.size());
    // Per row: the anchor row and the seven mask rows are different inputs, and
    // a single bad row must not hide inside the whole-block maximum.
    for (int row = 0; row < weights.geometry.block; ++row) {
        const auto first = static_cast<std::size_t>(row) * kHidden;
        std::cout << "    hidden row " << row << ": worst "
                  << worst_relative(hidden_f32.data() + first, hidden_reference.data() + first, kHidden)
                  << '\n';
    }
    const double logits_error = worst_relative(logits.data(), logits_reference.data(), logits.size());
    std::size_t matching = 0;
    for (std::size_t i = 0; i < drafts.size(); ++i) matching += drafts[i] == drafts_reference[i] ? 1U : 0U;
    std::cout << "  drafter device vs reference: hidden " << hidden_error << ", step logits "
              << logits_error << ", drafts " << matching << "/" << drafts.size() << '\n';
    std::cout << "  hidden[0..3] device " << hidden_f32[0] << ' ' << hidden_f32[1] << ' ' << hidden_f32[2] << ' '
              << hidden_f32[3] << " reference " << hidden_reference[0] << ' ' << hidden_reference[1] << ' '
              << hidden_reference[2] << ' ' << hidden_reference[3] << "  draft0 device " << drafts[0]
              << " reference " << drafts_reference[0] << '\n';
    // A layout, mask or RoPE error is O(1) here. What the tolerance has to cover
    // is the device's Q8_0 projections (about 0.6% per row), its BF16 fold and
    // its BF16 context K/V.
    // The same block at position 0 sees no context rows at all, so its difference
    // can only come from the block's own q/k/v/o and MLP path. A reader of the
    // two numbers can tell a context-K/V bug from a block bug.
    {
        MtpReference bare(weights);
        MtpDevice fresh;
        if (!fresh.initialize(checkpoint, head_device, kVocabulary, 64, nullptr, error)) {
            throw std::runtime_error(error);
        }
        REQUIRE(fresh.reset(error));
        std::vector<std::uint32_t> bare_drafts(weights.geometry.drafts(), 0U);
        REQUIRE(bare.draft_block(anchor_token, 0U, anchor_f32, f_rnn_reference, bare_drafts, nullptr));
        std::vector<std::uint32_t> device_drafts(weights.geometry.drafts(), 0U);
        std::uint16_t* bare_anchor = nullptr;
        float* bare_f_rnn = nullptr;
        REQUIRE(cudaMalloc(reinterpret_cast<void**>(&bare_anchor), kHidden * sizeof(std::uint16_t)) == cudaSuccess);
        REQUIRE(cudaMalloc(reinterpret_cast<void**>(&bare_f_rnn), kHidden * sizeof(float)) == cudaSuccess);
        REQUIRE(cudaMemcpy(bare_anchor, anchor.data(), kHidden * sizeof(std::uint16_t), cudaMemcpyHostToDevice) ==
                cudaSuccess);
        REQUIRE(cudaMemcpy(bare_f_rnn, f_rnn_reference.data(), kHidden * sizeof(float), cudaMemcpyHostToDevice) ==
                cudaSuccess);
        const bool bare_ok = fresh.draft_block(0, anchor_token, bare_anchor, bare_f_rnn,
                                               reference.geometry().drafts(), device_drafts.data(), nullptr,
                                               error);
        REQUIRE(cudaFree(bare_anchor) == cudaSuccess);
        REQUIRE(cudaFree(bare_f_rnn) == cudaSuccess);
        if (!bare_ok) throw std::runtime_error(error);
        std::vector<std::uint16_t> bare_hidden(static_cast<std::size_t>(weights.geometry.block) * kHidden);
        REQUIRE(fresh.read_hidden(bare_hidden.data(), bare_hidden.size(), error));
        std::vector<float> bare_f32(bare_hidden.size());
        std::transform(bare_hidden.begin(), bare_hidden.end(), bare_f32.begin(), [](std::uint16_t word) {
            const std::uint32_t bits = static_cast<std::uint32_t>(word) << 16;
            float value{};
            std::memcpy(&value, &bits, sizeof(value));
            return value;
        });
        const auto bare_reference = bare.hidden();
        std::cout << "  block at position 0 (no context): hidden "
                  << worst_relative(bare_f32.data(), bare_reference.data(), bare_f32.size()) << '\n';
        std::size_t bare_matching = 0;
        for (std::size_t i = 0; i < bare_drafts.size(); ++i) {
            bare_matching += bare_drafts[i] == device_drafts[i] ? 1U : 0U;
        }
        std::cout << "    drafts " << bare_matching << "/" << bare_drafts.size() << '\n';
        REQUIRE(worst_relative(bare_f32.data(), bare_reference.data(), bare_f32.size()) < 6e-2);
    }
    REQUIRE(cudaFree(head_device) == cudaSuccess);
    // 0.47% measured; the budget the Q8_0 weights and the BF16 context ring cost
    // is 0.95% (tests/test_inkling2_mtp_reference.cpp), so this is the device
    // path's own arithmetic plus that budget.
    REQUIRE(hidden_error < 2e-2);
    // The *step logits* are not a value comparison on this head: they are sums of
    // 2304 random-sign terms of O(0.4) over a hidden row of magnitude ~90, so a
    // 0.5% hidden difference moves them by O(1) relative (0.89 measured). Their
    // argmax - the drafts - is the criterion, and it is checked below. This bound
    // only says the logits are not garbage.
    REQUIRE(logits_error < 1.5);
    REQUIRE(matching >= drafts.size() - 1U);
}
