#pragma once

// A full-Mini-topology Inkling 2 GGUF for tests that need a checkpoint the CUDA
// runtime accepts. supports_cuda_profile() pins every dimension of the Mini, so a
// shape-reduced fixture cannot reach the runtime at all, and the smallest valid
// file is dominated by the experts: 24 physical blocks x 128 experts of
// [2304, 2*1152] and [1152, 2304] (see expected_tensors()).
//
// Payloads are valid quantized blocks in the production UD-Q4_K_M layout the
// reader pins (the first 20 physical blocks NVFP4, the last four Q5_K/Q8_0) and
// are deterministic in (seed, tensor, chunk):
//   Q8_0   34 B: d = f16(1/127), pseudo-random int8 qs.
//   Q5_K  176 B: d = f16(0.0005), dmin = 0, all eight 6-bit scales and mins = 1,
//                pseudo-random qh/qs.
//   NVFP4  36 B: one ue4m3(0.0625) scale per 16-value sub-block, pseudo-random
//                E2M1 nibbles (|w| <= 0.75).
//   F32:         pseudo-random |x| <= 0.05; the per-expert `*.scale` tensors are
//                exactly 1.0 so the routed weights stay positive.
//   BF16:        0.0078 .. 0.0156 (the exponent field never reaches Inf or NaN).
//
// Costs, because a full Mini is not small:
//   synthetic_mini_gguf()           ~15.6 GB on disk; a CUDA runtime then maps
//       ~14.8 GB of experts into pinned host RAM (load_weights() uses
//       cudaHostAllocMapped for every expert byte) and ~1.3 GB of VRAM. That is
//       the real checkpoint's footprint, so the load case is opt-in (see the
//       STRATA_INKLING2_SYNTHETIC_CUDA gate in tests/test_inkling2_checkpoint.cpp).
//   synthetic_mini_gguf_metadata()  the same file length but only the header is
//       written: the checkpoint reader never touches payload bytes, so the
//       census case stays instant and the file uses ~4 KB of disk.
// A file whose length already matches is reused, so a repeated call only stats.

#include "strata/models/inkling2/inkling2_checkpoint.hpp"
#include "strata/platform/gguf.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>
#include <vector>

namespace strata::inkling2::testing {

struct SyntheticModel {
    std::filesystem::path path;
    std::uint32_t vocab{};   // unpadded vocabulary == logits width
    std::uint32_t context{}; // context_length written in the metadata
};

namespace synthetic_detail {

inline constexpr std::uint64_t kAlignment = 64;

inline constexpr std::uint32_t kTypeF32 = 0;
inline constexpr std::uint32_t kTypeQ8_0 = 8;
inline constexpr std::uint32_t kTypeQ5_K = 13;
inline constexpr std::uint32_t kTypeBf16 = 30;
inline constexpr std::uint32_t kTypeNvfp4 = 40;

// Mini topology; mirrors kAttention*/kMoe* in the runtime and the pinned census
// in tests/test_inkling2_checkpoint.cpp (real checkpoint).
inline constexpr std::uint32_t kLogicalBlocks = 48;
inline constexpr std::uint32_t kPhysicalBlocks = 24;
inline constexpr std::uint32_t kEmbedding = 2304;
inline constexpr std::uint32_t kExpertIntermediate = 1152;
inline constexpr std::uint32_t kExperts = 128;
inline constexpr std::uint32_t kExpertsUsed = 8;
inline constexpr std::uint32_t kHeads = 24;
inline constexpr std::uint32_t kKvHeads = 8;
inline constexpr std::uint32_t kHeadSize = 128;
inline constexpr std::uint32_t kConvTaps = 4;
inline constexpr std::uint32_t kSlidingWindow = 1024;
inline constexpr std::uint32_t kSlidingPeriod = 6;
inline constexpr std::uint32_t kLoops = 3;
inline constexpr std::uint32_t kLoopCoreStart = 6;
inline constexpr std::uint32_t kLoopCoreEnd = 18;
inline constexpr std::uint32_t kLoopGateRank = 64;
inline constexpr std::uint32_t kResidualBlockSize = 6;
inline constexpr std::uint32_t kRelativeLength = 16;
inline constexpr std::uint32_t kRelativeExtent = 1024;
inline constexpr std::uint32_t kLogScaleFloor = 8192;

inline constexpr std::uint32_t kDefaultContext = 8192;
inline constexpr std::uint32_t kDefaultVocab = 8;
inline constexpr std::uint64_t kDefaultSeed = 1234;

// f16 bit patterns of the fixed block scales the payload comment names.
inline constexpr std::uint16_t kQ8_0Scale = 0x2008U; // f16(1/127)
inline constexpr std::uint16_t kQ5_KScale = 0x1019U; // f16(0.0005)
inline constexpr std::uint8_t kNvfp4Scale = 0x20U;   // ue4m3 2^(4-8) = 0.0625

inline void append_le(std::string& out, std::uint64_t value, std::size_t bytes) {
    for (std::size_t i = 0; i < bytes; ++i) {
        out += static_cast<char>((value >> (8U * i)) & 0xffULL);
    }
}

inline void append_text(std::string& out, std::string_view value) {
    append_le(out, value.size(), 8);
    out.append(value);
}

struct PayloadSpan {
    std::uint64_t offset{};
    std::uint64_t bytes{};
    std::uint32_t type{};
    bool unit_scale{}; // F32 per-expert scales are 1.0, not random
};

struct Layout {
    std::string keys;
    std::uint64_t key_count{};
    std::string descriptors;
    std::uint64_t tensor_count{};
    std::uint64_t payload_bytes{};
    std::vector<PayloadSpan> spans; // descriptor order

    void key(std::string_view name, GgufValueType type) {
        append_text(keys, name);
        append_le(keys, static_cast<std::uint32_t>(type), 4);
        ++key_count;
    }

    void number(std::string_view name, std::uint32_t value) {
        key(name, GgufValueType::U32);
        append_le(keys, value, 4);
    }

    void real(std::string_view name, float value) {
        key(name, GgufValueType::F32);
        append_le(keys, std::bit_cast<std::uint32_t>(value), 4);
    }

    void string(std::string_view name, std::string_view value) {
        key(name, GgufValueType::String);
        append_text(keys, value);
    }

    void boolean(std::string_view name, bool value) {
        key(name, GgufValueType::Bool);
        append_le(keys, value ? 1U : 0U, 1);
    }

    // Starts an array; the elements follow with element_i32/element_bool/text.
    void array(std::string_view name, GgufValueType type, std::uint64_t count) {
        key(name, GgufValueType::Array);
        append_le(keys, static_cast<std::uint32_t>(type), 4);
        append_le(keys, count, 8);
    }

    void element_i32(std::int32_t value) { append_le(keys, static_cast<std::uint32_t>(value), 4); }
    void element_bool(bool value) { append_le(keys, value ? 1U : 0U, 1); }

    void add_tensor(const Inkling2TensorSpec& spec) {
        payload_bytes = (payload_bytes + kAlignment - 1U) / kAlignment * kAlignment;
        append_text(descriptors, spec.name);
        append_le(descriptors, spec.shape.size(), 4);
        for (const auto dimension : spec.shape) append_le(descriptors, dimension, 8);
        append_le(descriptors, spec.ggml_type, 4);
        append_le(descriptors, payload_bytes, 8);
        const auto bytes = gguf_tensor_bytes(spec.ggml_type, spec.shape);
        if (!bytes) {
            throw std::runtime_error("synthetic Inkling 2 GGUF: unsupported tensor " + spec.name);
        }
        spans.push_back({payload_bytes, *bytes, spec.ggml_type, spec.name.ends_with(".scale")});
        payload_bytes += *bytes;
        ++tensor_count;
    }

    [[nodiscard]] std::string header() const {
        std::string bytes = "GGUF";
        append_le(bytes, 3, 4); // GGUF v3
        append_le(bytes, tensor_count, 8);
        append_le(bytes, key_count, 8);
        bytes += keys;
        bytes += descriptors;
        bytes.resize((bytes.size() + kAlignment - 1U) / kAlignment * kAlignment);
        return bytes;
    }

    [[nodiscard]] std::uint64_t file_size() const { return header().size() + payload_bytes; }

    [[nodiscard]] ParseResult<GgufMetadata> parse() const {
        const auto bytes = header();
        return strata::parse_gguf_metadata(std::as_bytes(std::span(bytes)), bytes.size() + payload_bytes);
    }
};

[[nodiscard]] inline Layout mini_layout(std::uint32_t vocab, std::uint32_t context) {
    Layout layout;
    layout.string("general.architecture", "inkling2");
    layout.number("general.alignment", static_cast<std::uint32_t>(kAlignment));
    layout.number("inkling2.block_count", kLogicalBlocks);
    layout.number("inkling2.context_length", context);
    layout.number("inkling2.embedding_length", kEmbedding);
    layout.number("inkling2.feed_forward_length", kEmbedding);
    layout.number("inkling2.expert_feed_forward_length", kExpertIntermediate);
    layout.number("inkling2.expert_count", kExperts);
    layout.number("inkling2.expert_used_count", kExpertsUsed);
    layout.number("inkling2.vocab_size", vocab);
    layout.number("inkling2.vocab_size_unpadded", vocab);
    layout.number("inkling2.attention.key_length", kHeadSize);
    layout.number("inkling2.attention.value_length", kHeadSize);
    layout.number("inkling2.attention.key_length_swa", kHeadSize);
    layout.number("inkling2.attention.value_length_swa", kHeadSize);
    layout.number("inkling2.rope.dimension_count", 0);
    layout.number("inkling2.attention.sliding_window", kSlidingWindow);
    layout.number("inkling2.num_loops", kLoops);
    layout.number("inkling2.loop.core_start", kLoopCoreStart);
    layout.number("inkling2.loop.core_end", kLoopCoreEnd);
    layout.number("inkling2.loop.gate_rank", kLoopGateRank);
    layout.number("inkling2.shortconv.l_cache", kConvTaps);
    layout.number("inkling2.attn_res.block_size", kResidualBlockSize);
    layout.number("inkling2.attention.relative_length", kRelativeLength);
    layout.number("inkling2.attention.relative_extent", kRelativeExtent);
    layout.number("inkling2.attention.log_scale_floor", kLogScaleFloor);
    layout.real("inkling2.attention.layer_norm_rms_epsilon", 1.0e-6F);
    layout.real("inkling2.activation.situ_beta", 1.0F);
    layout.real("inkling2.activation.situ_linear_beta", 1.0F);
    layout.real("inkling2.expert_weights_scale", 1.0F);
    layout.real("inkling2.final_logit_softcapping", 30.0F);
    layout.real("inkling2.attention.qk_clip", 22.627416998F);
    layout.real("inkling2.attention.relative_clip", 8.0F);
    layout.real("inkling2.attention.log_scale_alpha", 0.1F);
    layout.array("inkling2.attention.head_count", GgufValueType::I32, kLogicalBlocks);
    for (std::uint32_t pass = 0; pass < kLogicalBlocks; ++pass) {
        layout.element_i32(static_cast<std::int32_t>(kHeads));
    }
    layout.array("inkling2.attention.head_count_kv", GgufValueType::I32, kLogicalBlocks);
    for (std::uint32_t pass = 0; pass < kLogicalBlocks; ++pass) {
        layout.element_i32(static_cast<std::int32_t>(kKvHeads));
    }
    layout.array("inkling2.attention.sliding_window_pattern", GgufValueType::Bool, kLogicalBlocks);
    for (std::uint32_t pass = 0; pass < kLogicalBlocks; ++pass) {
        layout.element_bool((pass + 1U) % kSlidingPeriod != 0U);
    }
    layout.string("tokenizer.ggml.model", "gpt2");
    layout.string("tokenizer.ggml.pre", "inkling2");
    layout.array("tokenizer.ggml.tokens", GgufValueType::String, vocab);
    for (std::uint32_t token = 0; token < vocab; ++token) {
        append_text(layout.keys, "t" + std::to_string(token));
    }
    layout.array("tokenizer.ggml.token_type", GgufValueType::I32, vocab);
    for (std::uint32_t token = 0; token < vocab; ++token) {
        layout.element_i32(token + 1U == vocab ? 3 : 1);
    }
    layout.array("tokenizer.ggml.merges", GgufValueType::String, 1);
    append_text(layout.keys, "t0 t1");
    layout.number("tokenizer.ggml.padding_token_id", 0);
    layout.number("tokenizer.ggml.eos_token_id", vocab - 1U);
    layout.number("tokenizer.ggml.eot_token_id", vocab - 1U);
    layout.boolean("tokenizer.ggml.add_bos_token", false);
    layout.boolean("tokenizer.ggml.add_eos_token", false);
    layout.boolean("tokenizer.ggml.clean_spaces", false);
    layout.string("tokenizer.chat_template", "{{ messages }}");

    const auto metadata = layout.parse();
    if (!metadata.ok()) {
        throw std::runtime_error("synthetic Inkling 2 GGUF metadata: " + metadata.errors.front());
    }
    const auto config = parse_inkling2_config(metadata.value);
    if (!config.ok()) throw std::runtime_error("synthetic Inkling 2 GGUF config: " + config.errors.front());
    for (const auto& spec : expected_tensors(config.value)) layout.add_tensor(spec);
    const auto complete = layout.parse();
    if (!complete.ok()) {
        throw std::runtime_error("synthetic Inkling 2 GGUF descriptors: " + complete.errors.front());
    }
    const auto validation = validate_inkling2_checkpoint(complete.value);
    if (!validation.ok()) {
        throw std::runtime_error("synthetic Inkling 2 GGUF census: " + validation.errors.front());
    }
    return layout;
}

[[nodiscard]] inline std::uint32_t block_bytes(std::uint32_t type) {
    switch (type) {
        case kTypeF32: return 4;
        case kTypeBf16: return 2;
        case kTypeQ8_0: return 34;
        case kTypeQ5_K: return 176;
        case kTypeNvfp4: return 36;
        default:
            throw std::runtime_error("synthetic Inkling 2 GGUF: unsupported GGML type " +
                                     std::to_string(type));
    }
}

inline std::uint64_t next_word(std::uint64_t& state) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return state * 0x2545F4914F6CDD1DULL;
}

[[nodiscard]] inline std::uint64_t stream_seed(std::uint64_t seed, std::size_t tensor,
                                               std::uint64_t chunk) {
    std::uint64_t z = seed ^ (0x9E3779B97F4A7C15ULL * (static_cast<std::uint64_t>(tensor) + 1U)) ^
                      (0xD1B54A32D192ED03ULL * (chunk + 1U));
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return (z ^ (z >> 31)) | 1U;
}

inline void fill_chunk(std::byte* out, std::uint64_t bytes, std::uint32_t type, bool unit_scale,
                       std::uint64_t& state) {
    std::uint64_t offset = 0;
    std::uint64_t word = 0;
    for (; offset + 8U <= bytes; offset += 8U) {
        word = next_word(state);
        std::memcpy(out + offset, &word, sizeof word);
    }
    if (offset < bytes) {
        word = next_word(state);
        std::memcpy(out + offset, &word, static_cast<std::size_t>(bytes - offset));
    }
    switch (type) {
        case kTypeQ8_0:
            for (std::uint64_t i = 0; i + 34U <= bytes; i += 34U) {
                out[i] = static_cast<std::byte>(kQ8_0Scale & 0xFFU);
                out[i + 1U] = static_cast<std::byte>(kQ8_0Scale >> 8U);
            }
            break;
        case kTypeQ5_K:
            for (std::uint64_t i = 0; i + 176U <= bytes; i += 176U) {
                out[i] = static_cast<std::byte>(kQ5_KScale & 0xFFU);
                out[i + 1U] = static_cast<std::byte>(kQ5_KScale >> 8U);
                out[i + 2U] = std::byte{0}; // dmin = 0
                out[i + 3U] = std::byte{0};
                // Eight 6-bit scales and eight 6-bit mins, all 1 (see
                // get_scale_min_k4: scales[0..3] = scale, [4..7] = min, and
                // [8..11] hold both low nibbles).
                for (std::uint32_t j = 0; j < 8U; ++j) out[i + 4U + j] = std::byte{1};
                for (std::uint32_t j = 8U; j < 12U; ++j) out[i + 4U + j] = static_cast<std::byte>(0x11);
            }
            break;
        case kTypeNvfp4:
            for (std::uint64_t i = 0; i + 36U <= bytes; i += 36U) {
                for (std::uint32_t j = 0; j < 4U; ++j) out[i + j] = static_cast<std::byte>(kNvfp4Scale);
            }
            break;
        case kTypeBf16:
            for (std::uint64_t i = 0; i + 2U <= bytes; i += 2U) {
                std::uint16_t raw = 0;
                std::memcpy(&raw, out + i, sizeof raw);
                // BF16 has 7 mantissa bits: keep 0x3C00's exponent and only
                // randomize the mantissa, so the value stays in [0.0078, 0.0156].
                const auto bits = static_cast<std::uint16_t>(0x3C00U | (raw & 0x007FU));
                std::memcpy(out + i, &bits, sizeof bits);
            }
            break;
        case kTypeF32:
            for (std::uint64_t i = 0; i + 4U <= bytes; i += 4U) {
                float value = 1.0F;
                if (!unit_scale) {
                    std::uint32_t raw = 0;
                    std::memcpy(&raw, out + i, sizeof raw);
                    const float unit = static_cast<float>(raw >> 8U) * (1.0F / 16777216.0F);
                    value = 0.05F * (2.0F * unit - 1.0F);
                }
                std::memcpy(out + i, &value, sizeof value);
            }
            break;
        default:
            throw std::runtime_error("synthetic Inkling 2 GGUF: unsupported GGML type " +
                                     std::to_string(type));
    }
}

// `payload = false` writes the header and sets the file length; the reader never
// looks at payload bytes, so the census case costs nothing.
inline void write_fixture(const std::filesystem::path& path, const Layout& layout,
                          const std::string& header, std::uint64_t seed, bool payload) {
    std::filesystem::path temporary = path;
    temporary += ".partial-" + std::to_string(static_cast<long long>(::getpid()));
    const std::uint64_t file_size = header.size() + layout.payload_bytes;
    std::error_code error;
    if (!payload) {
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            if (!out) {
                throw std::runtime_error("synthetic Inkling 2 GGUF: cannot create " +
                                         temporary.string());
            }
            out.write(header.data(), static_cast<std::streamsize>(header.size()));
            if (!out.good()) {
                std::filesystem::remove(temporary, error);
                throw std::runtime_error("synthetic Inkling 2 GGUF: writing " + path.string() +
                                         " failed");
            }
        }
        std::filesystem::resize_file(temporary, file_size, error);
        if (error) {
            std::filesystem::remove(temporary, error);
            throw std::runtime_error("synthetic Inkling 2 GGUF: cannot size " + path.string());
        }
        std::filesystem::rename(temporary, path, error);
        if (error) {
            std::filesystem::remove(temporary, error);
            throw std::runtime_error("synthetic Inkling 2 GGUF: cannot publish " + path.string());
        }
        return;
    }
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("synthetic Inkling 2 GGUF: cannot create " + temporary.string());
    }
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    constexpr std::uint64_t kMaxChunk = 1ULL << 20U;
    std::vector<std::byte> buffer(static_cast<std::size_t>(kMaxChunk));
    for (std::size_t index = 0; index < layout.spans.size() && out; ++index) {
        const auto& span = layout.spans[index];
        const std::uint64_t block = block_bytes(span.type);
        const std::uint64_t chunk = kMaxChunk / block * block;
        out.seekp(static_cast<std::streamoff>(header.size() + span.offset));
        std::uint64_t part = 0;
        for (std::uint64_t done = 0; done < span.bytes && out; done += chunk, ++part) {
            const std::uint64_t size = std::min(chunk, span.bytes - done);
            std::uint64_t state = stream_seed(seed, index, part);
            fill_chunk(buffer.data(), size, span.type, span.unit_scale, state);
            out.write(reinterpret_cast<const char*>(buffer.data()), static_cast<std::streamsize>(size));
        }
    }
    out.flush();
    const bool written = out.good();
    out.close();
    if (!written) {
        std::filesystem::remove(temporary, error);
        throw std::runtime_error("synthetic Inkling 2 GGUF: writing " + path.string() + " failed");
    }
    std::filesystem::rename(temporary, path, error);
    if (error) {
        std::filesystem::remove(temporary, error);
        throw std::runtime_error("synthetic Inkling 2 GGUF: cannot publish " + path.string());
    }
}

inline SyntheticModel build(const std::filesystem::path& directory, std::uint32_t vocab,
                            std::uint64_t seed, bool payload) {
    if (vocab == 0) throw std::runtime_error("synthetic Inkling 2 GGUF: vocabulary must be positive");
    std::filesystem::path folder = directory;
    if (folder.empty()) {
        folder = std::filesystem::temp_directory_path() /
                 ("strata-inkling2-synthetic-" + std::to_string(static_cast<long long>(::getuid())));
    }
    std::error_code error;
    std::filesystem::create_directories(folder, error);
    if (!std::filesystem::is_directory(folder)) {
        throw std::runtime_error("synthetic Inkling 2 GGUF: cannot create " + folder.string());
    }
    const auto layout = mini_layout(vocab, kDefaultContext);
    const auto header = layout.header();
    std::string name = "inkling2-mini-v" + std::to_string(vocab) + "-s" + std::to_string(seed);
    name += payload ? ".gguf" : "-metadata.gguf";
    const std::filesystem::path path = folder / name;
    const std::uint64_t file_size = layout.file_size();
    bool current = false;
    if (std::filesystem::is_regular_file(path, error) && !error) {
        const auto size = std::filesystem::file_size(path, error);
        current = !error && size == file_size;
    }
    if (!current) write_fixture(path, layout, header, seed, payload);
    return {path, vocab, kDefaultContext};
}

}  // namespace synthetic_detail

// Builds (or reuses) the full-Mini-topology GGUF with valid quantized payloads:
// ~15.6 GB on disk and ~14.8 GB of pinned host RAM once a CUDA runtime maps it.
// `directory` empty -> temp_directory_path() / "strata-inkling2-synthetic-<uid>".
// Deterministic payloads for a given seed and vocabulary. Safe to call
// repeatedly, including from several test cases: a file whose length already
// matches is reused, otherwise the new one is written under a temporary name and
// renamed into place.
[[nodiscard]] inline SyntheticModel synthetic_mini_gguf(const std::filesystem::path& directory = {},
                                                       std::uint32_t vocab = synthetic_detail::kDefaultVocab,
                                                       std::uint64_t seed = synthetic_detail::kDefaultSeed) {
    return synthetic_detail::build(directory, vocab, seed, true);
}

// The same metadata and tensor census with the payload left as a hole: the
// reader only parses the header, so this is instant and ~4 KB on disk. Use it for
// census assertions; only a device test needs the payload.
[[nodiscard]] inline SyntheticModel synthetic_mini_gguf_metadata(
    const std::filesystem::path& directory = {}, std::uint32_t vocab = synthetic_detail::kDefaultVocab,
    std::uint64_t seed = synthetic_detail::kDefaultSeed) {
    return synthetic_detail::build(directory, vocab, seed, false);
}

}  // namespace strata::inkling2::testing
