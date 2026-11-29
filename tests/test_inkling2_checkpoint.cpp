#include "test.hpp"

#include "inkling2_synthetic.hpp" // full Mini topology, device-loadable GGUF
#include "strata/models/inkling2/inkling2_checkpoint.hpp"
#include "strata/platform/gguf.hpp"
#if STRATA_HAS_INKLING2_CUDA
#include "strata/models/inkling2/inkling2_runtime.hpp"
#endif

#include <bit>
#include <cmath>
#include <chrono>
#include <cstring>
#include <iostream>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using strata::GgufMetadata;
using strata::GgufValue;
using strata::GgufValueType;
using namespace strata::inkling2;

// Mini topology with smaller tensor dimensions and vocabulary, encoded as
// GGUF v3 so the same reader and admission path run without any model files.
constexpr std::uint64_t kAlignment = 64;

void le(std::string& out, std::uint64_t value, std::size_t bytes) {
    for (std::size_t i = 0; i < bytes; ++i) out += static_cast<char>((value >> (8 * i)) & 0xffU);
}

void text(std::string& out, std::string_view value) {
    le(out, value.size(), 8);
    out.append(value);
}

struct Fixture {
    std::string kv;
    std::uint64_t keys{};
    std::string descriptors;
    std::uint64_t tensors{};
    std::uint64_t payload_bytes{};

    void key(std::string_view name, GgufValueType type) {
        text(kv, name);
        le(kv, static_cast<std::uint32_t>(type), 4);
        ++keys;
    }

    void number(std::string_view name, std::uint32_t value) {
        key(name, GgufValueType::U32);
        le(kv, value, 4);
    }

    void string(std::string_view name, std::string_view value) {
        key(name, GgufValueType::String);
        text(kv, value);
    }

    void boolean(std::string_view name, bool value) {
        key(name, GgufValueType::Bool);
        le(kv, value, 1);
    }

    void array(std::string_view name, GgufValueType type, std::uint64_t count) {
        key(name, GgufValueType::Array);
        le(kv, static_cast<std::uint32_t>(type), 4);
        le(kv, count, 8);
    }

    explicit Fixture(std::string_view arch = "inkling2", std::uint32_t embedding = 256) {
        string("general.architecture", arch);
        number("general.alignment", kAlignment);
        number("inkling2.block_count", 48);
        number("inkling2.context_length", 256);
        number("inkling2.embedding_length", embedding);
        number("inkling2.feed_forward_length", 64);
        number("inkling2.expert_feed_forward_length", 64);
        number("inkling2.expert_count", 2);
        number("inkling2.expert_used_count", 1);
        number("inkling2.vocab_size", 4);
        number("inkling2.vocab_size_unpadded", 3);
        number("inkling2.attention.key_length", 64);
        number("inkling2.attention.value_length", 64);
        number("inkling2.attention.key_length_swa", 32);
        number("inkling2.attention.value_length_swa", 32);
        number("inkling2.rope.dimension_count", 0);
        number("inkling2.attention.sliding_window", 32);
        number("inkling2.num_loops", 3);
        number("inkling2.loop.core_start", 6);
        number("inkling2.loop.core_end", 18);
        number("inkling2.loop.gate_rank", 8);
        number("inkling2.shortconv.l_cache", 4);
        number("inkling2.attn_res.block_size", 6);
        number("inkling2.attention.relative_length", 4);
        number("inkling2.attention.relative_extent", 128);
        number("inkling2.attention.log_scale_floor", 32);
        for (const std::string_view name : {
                 "inkling2.attention.layer_norm_rms_epsilon", "inkling2.activation.situ_beta",
                 "inkling2.activation.situ_linear_beta", "inkling2.expert_weights_scale",
                 "inkling2.final_logit_softcapping", "inkling2.attention.qk_clip",
                 "inkling2.attention.relative_clip", "inkling2.attention.log_scale_alpha"}) {
            key(name, GgufValueType::F32);
            le(kv, std::bit_cast<std::uint32_t>(0.5F), 4);
        }
        array("inkling2.attention.head_count", GgufValueType::I32, 48);
        for (unsigned i = 0; i < 48; ++i) le(kv, i == 42 ? 4 : 2, 4);
        array("inkling2.attention.head_count_kv", GgufValueType::I32, 48);
        for (unsigned i = 0; i < 48; ++i) le(kv, 1, 4);
        array("inkling2.attention.sliding_window_pattern", GgufValueType::Bool, 48);
        for (unsigned i = 0; i < 48; ++i) le(kv, i % 6 != 5 && i != 42, 1);
        string("tokenizer.ggml.model", "gpt2");
        string("tokenizer.ggml.pre", "inkling2");
        array("tokenizer.ggml.tokens", GgufValueType::String, 3);
        for (const std::string_view tok : {"a", "b", "ab"}) text(kv, tok);
        array("tokenizer.ggml.token_type", GgufValueType::I32, 3);
        for (const std::uint32_t type : {1, 1, 3}) le(kv, type, 4);
        array("tokenizer.ggml.merges", GgufValueType::String, 1);
        text(kv, "a b");
        number("tokenizer.ggml.padding_token_id", 0);
        number("tokenizer.ggml.eos_token_id", 2);
        number("tokenizer.ggml.eot_token_id", 2);
        boolean("tokenizer.ggml.add_bos_token", false);
        boolean("tokenizer.ggml.add_eos_token", false);
        boolean("tokenizer.ggml.clean_spaces", false);
        string("tokenizer.chat_template", "{{ raw }}");
    }

    void add_tensor(const Inkling2TensorSpec& tensor) {
        payload_bytes = (payload_bytes + kAlignment - 1) / kAlignment * kAlignment;
        text(descriptors, tensor.name);
        le(descriptors, tensor.shape.size(), 4);
        for (const auto dim : tensor.shape) le(descriptors, dim, 8);
        le(descriptors, tensor.ggml_type, 4);
        le(descriptors, payload_bytes, 8);
        const auto bytes = strata::gguf_tensor_bytes(tensor.ggml_type, tensor.shape);
        REQUIRE(bytes.has_value());
        payload_bytes += *bytes;
        ++tensors;
    }

    [[nodiscard]] std::string header() const {
        std::string bytes = "GGUF";
        le(bytes, 3, 4);
        le(bytes, tensors, 8);
        le(bytes, keys, 8);
        bytes += kv + descriptors;
        bytes.resize((bytes.size() + kAlignment - 1) / kAlignment * kAlignment);
        return bytes;
    }

    [[nodiscard]] strata::ParseResult<GgufMetadata> parse() const {
        const auto bytes = header();
        return strata::parse_gguf_metadata(std::as_bytes(std::span(bytes)), bytes.size() + payload_bytes);
    }
};

Fixture complete_fixture(std::uint32_t embedding = 256) {
    Fixture fixture("inkling2", embedding);
    const auto metadata = fixture.parse();
    REQUIRE(metadata.ok());
    const auto config = parse_inkling2_config(metadata.value);
    REQUIRE(config.ok());
    for (const auto& tensor : expected_tensors(config.value)) fixture.add_tensor(tensor);
    return fixture;
}

// A named sparse fixture exercises the real open(path) entry point.
struct TemporaryGguf {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("strata-inkling2-checkpoint-" + std::to_string(getpid()) + ".gguf");

    ~TemporaryGguf() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }

    void write(const Fixture& fixture) const {
        const auto bytes = fixture.header();
        std::ofstream out(path, std::ios::binary);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        out.seekp(static_cast<std::streamoff>(bytes.size() + fixture.payload_bytes - 1));
        out.put('\0');
        REQUIRE(out.good());
    }
};

const Inkling2TensorView& tensor(const Inkling2Checkpoint& checkpoint, std::string_view name) {
    const auto* view = checkpoint.find(name);
    REQUIRE(view != nullptr);
    return *view;
}

void require_error(const GgufMetadata& metadata, std::string_view diagnostic) {
    const auto validation = validate_inkling2_checkpoint(metadata);
    REQUIRE(!validation.ok());
    REQUIRE(validation.errors.front().find(diagnostic) != std::string::npos);
}

void require_open(const strata::ParseResult<Inkling2Checkpoint>& result) {
    if (!result.ok()) throw std::runtime_error(result.errors.front());
}

}  // namespace

TEST_CASE("Inkling2 opens a complete synthetic GGUF and exposes GGML tensor and tokenizer views") {
    const auto fixture = complete_fixture();
    TemporaryGguf file;
    file.write(fixture);
    const auto opened = open_inkling2_checkpoint(file.path.string());
    require_open(opened);
    const auto& checkpoint = opened.value;
    const auto& config = checkpoint.config;
    REQUIRE(config.logical_block_count == 48);
    REQUIRE(config.block_count == 24);
    REQUIRE(config.loop_core_start == 6);
    REQUIRE(config.loop_core_end == 18);
    REQUIRE(config.rms_norm_eps == 0.5);
    REQUIRE(config.rope_dimension_count == 0);
    REQUIRE(config.physical_block(0) == 0);
    REQUIRE(config.physical_block(17) == 17);
    REQUIRE(config.physical_block(18) == 6);
    REQUIRE(config.physical_block(30) == 6);
    REQUIRE(config.physical_block(41) == 17);
    REQUIRE(config.physical_block(42) == 18);
    REQUIRE(config.physical_block(47) == 23);
    REQUIRE(!config.physical_block(48));
    REQUIRE(config.first_logical_pass(18) == 42);
    REQUIRE(!config.first_logical_pass(24));

    const auto& first = tensor(checkpoint, "loop_kv_res_query.weight");
    REQUIRE(first.absolute_offset == checkpoint.data_offset);
    REQUIRE(checkpoint.data_offset == fixture.header().size());
    REQUIRE(checkpoint.data_offset % kAlignment == 0);
    REQUIRE(first.bytes == 256 * 24 * 4);
    REQUIRE(checkpoint.find("blk.0.attn_res_query.weight") == nullptr);
    REQUIRE(checkpoint.find("blk.5.loop_k_down.weight") == nullptr);
    REQUIRE(tensor(checkpoint, "blk.6.loop_k_down.weight").shape ==
            (std::vector<std::uint64_t>{512, 8}));
    REQUIRE(tensor(checkpoint, "blk.18.attn_q.weight").shape ==
            (std::vector<std::uint64_t>{256, 256}));
    REQUIRE(tensor(checkpoint, "blk.18.attn_rel_bias.weight").shape ==
            (std::vector<std::uint64_t>{4, 128}));
    REQUIRE(tensor(checkpoint, "blk.18.attn_res_query.weight").shape ==
            (std::vector<std::uint64_t>{256, 3}));
    REQUIRE(tensor(checkpoint, "blk.19.ffn_gate_up_exps.weight").ggml_type == 40);
    REQUIRE(tensor(checkpoint, "blk.19.ffn_down_exps.scale").ggml_type == 0);
    REQUIRE(tensor(checkpoint, "blk.20.ffn_gate_up_exps.weight").ggml_type == 13);
    REQUIRE(tensor(checkpoint, "blk.20.ffn_down_exps.weight").ggml_type == 8);
    REQUIRE(checkpoint.find("blk.20.ffn_down_exps.scale") == nullptr);

    const auto& tokenizer = checkpoint.tokenizer;
    REQUIRE(tokenizer.tokens == (std::vector<std::string>{"a", "b", "ab"}));
    REQUIRE(tokenizer.token_type == (std::vector<std::int32_t>{1, 1, 3}));
    REQUIRE(tokenizer.merges == std::vector<std::string>{"a b"});
    REQUIRE(tokenizer.eos_token_id == 2);
    REQUIRE(tokenizer.eot_token_id == 2);
    REQUIRE(tokenizer.padding_token_id == 0);
    REQUIRE(!tokenizer.bos_token_id);
    REQUIRE(tokenizer.chat_template == "{{ raw }}");
}

TEST_CASE("Inkling2 rejects inconsistent GGUF metadata and tensor descriptors") {
    const auto wrong_arch = Fixture("flint").parse();
    REQUIRE(wrong_arch.ok());
    require_error(wrong_arch.value, "general.architecture");
    // Gate/up has blocks of 256 in Q5_K. An even row count must not
    // disguise an input width of 128 which would cut storage blocks in half.
    const auto nonaligned = complete_fixture(128).parse();
    REQUIRE(nonaligned.ok());
    require_error(nonaligned.value, "blk.20.ffn_gate_up_exps.weight has a row not aligned");

    auto parsed = complete_fixture().parse();
    REQUIRE(parsed.ok());
    auto& metadata = parsed.value;
    REQUIRE(validate_inkling2_checkpoint(metadata).ok());
    const auto last = metadata.tensors.back();
    metadata.tensors.pop_back();
    require_error(metadata, "missing tensor " + last.name);
    metadata.tensors.push_back(last);
    metadata.tensors.back().shape = {64, 64};
    require_error(metadata, last.name + " has shape");
    metadata.tensors.back() = last;
    metadata.tensors.back().type = 30;
    require_error(metadata, last.name + " has GGML type");
    metadata.tensors.back() = last;
    metadata.tensors.back().absolute_offset = metadata.tensors.front().absolute_offset;
    metadata.tensors.back().offset = metadata.tensors.front().offset;
    require_error(metadata, "overlapping tensor payload");
    metadata.tensors.back() = last;
    metadata.tensors.push_back(last);
    metadata.tensors.back().name = "unexpected.weight";
    require_error(metadata, "unexpected tensor unexpected.weight");
    metadata.tensors.pop_back();

    for (auto& [key, value] : metadata.values) {
        if (key == "inkling2.attention.head_count") {
            const GgufValue saved = value.array[18];
            value.array[18].signed_value = 4;
            require_error(metadata, "logical passes 6 and 18");
            value.array[18] = saved;
            value.array.pop_back();
            require_error(metadata, key);
            break;
        }
    }
}

TEST_CASE("Inkling2 Mini real GGUF matches the pinned tensor census") {
    std::filesystem::path path;
    if (const char* override = std::getenv("STRATA_INKLING2_GGUF")) path = override;
    else if (const char* home = std::getenv("HOME")) {
        path = std::filesystem::path(home) / "models/inkling2/Inkling-2-Mini-UD-Q4_K_M.gguf";
    }
    if (!std::filesystem::is_regular_file(path)) {
        SKIP("Inkling-2-Mini-UD-Q4_K_M.gguf not found; set STRATA_INKLING2_GGUF (tried " +
             path.string() + ")");
    }
    const auto opened = open_inkling2_checkpoint(path.string());
    require_open(opened);
    const auto& checkpoint = opened.value;
    const auto& config = checkpoint.config;
    REQUIRE(config.logical_block_count == 48);
    REQUIRE(config.block_count == 24);
    REQUIRE(config.head_count.size() == 48);
    REQUIRE(config.head_count_kv.size() == 48);
    REQUIRE(config.sliding_window_pattern.size() == 48);
    REQUIRE(config.expert_quant.size() == 24);
    for (std::uint32_t i = 0; i < config.logical_block_count; ++i) {
        const auto phys = config.physical_block(i).value();
        const auto first = config.first_logical_pass(phys).value();
        REQUIRE(config.head_count[i] == 24);
        REQUIRE(config.head_count_kv[i] == 8);
        REQUIRE(config.head_count[i] == config.head_count[first]);
        REQUIRE(config.head_count_kv[i] == config.head_count_kv[first]);
        REQUIRE(config.sliding_window_pattern[i] == config.sliding_window_pattern[first]);
        REQUIRE(config.sliding_window_pattern[i] == (i % 6 != 5));
        REQUIRE(config.expert_quant[phys] ==
                (phys < 20 ? Inkling2ExpertQuant::Nvfp4 : Inkling2ExpertQuant::Q5K_Q8_0));
    }

    REQUIRE(checkpoint.data_offset == 11'978'464);
    REQUIRE(checkpoint.file_size == 16'610'543'328);
    REQUIRE(checkpoint.tensors.size() == 734);
    for (const auto& [name, relative_offset] :
         std::initializer_list<std::pair<std::string_view, std::uint64_t>>{
             {"loop_kv_res_query.weight", 0}, {"blk.5.attn_k_conv_proj.weight", 4'011'406'336},
             {"blk.19.ffn_down_exps.weight", 12'591'126'016},
             {"blk.20.ffn_gate_up_exps.weight", 13'556'615'168},
             {"blk.23.ffn_res_query.weight", 16'598'555'648}}) {
        REQUIRE(tensor(checkpoint, name).absolute_offset == checkpoint.data_offset + relative_offset);
    }
    const auto& last = tensor(checkpoint, "blk.23.ffn_res_query.weight");
    REQUIRE(last.absolute_offset + last.bytes == checkpoint.file_size);

    const auto& tokenizer = checkpoint.tokenizer;
    REQUIRE(config.vocab_size == 201024);
    REQUIRE(config.vocab_size_unpadded == 200058);
    REQUIRE(tokenizer.tokens.size() == config.vocab_size_unpadded);
    REQUIRE(tokenizer.token_type.size() == tokenizer.tokens.size());
    REQUIRE(tokenizer.merges.size() == 424413);
    REQUIRE(tokenizer.merges.front() == "i n");
    REQUIRE(tokenizer.eos_token_id == 200006);
    REQUIRE(tokenizer.eot_token_id == tokenizer.eos_token_id);
    REQUIRE(tokenizer.padding_token_id == 199999);
    REQUIRE(tokenizer.tokens[tokenizer.eos_token_id] == "<|content_model_end_sampling|>");
    REQUIRE(tokenizer.token_type[tokenizer.eos_token_id] == 3);
    REQUIRE(tokenizer.chat_template.size() == 6868);
}

// The full Mini topology can only be admitted by the CUDA runtime
// (supports_cuda_profile() rejects smaller fixtures), so the writer derives the
// census from expected_tensors() and the accent is on the profile values and on
// the stored layout rather than on hand-written shapes.
// The full Mini topology can only be admitted by the CUDA runtime
// (supports_cuda_profile() rejects smaller fixtures), so the writer derives the
// census from expected_tensors() and the accent is on the profile values and on
// the stored layout rather than on hand-written shapes. The fixture's payload is
// never read here, so only the header is written (a sparse ~4 KB file).
TEST_CASE("Inkling2 synthetic Mini GGUF opens with the full Mini profile and census") {
    const auto model = strata::inkling2::testing::synthetic_mini_gguf_metadata();
    const auto opened = open_inkling2_checkpoint(model.path.string());
    require_open(opened);
    const auto& checkpoint = opened.value;
    const auto& config = checkpoint.config;
    REQUIRE(model.vocab == 8);
    REQUIRE(config.context_length == model.context);
    REQUIRE(config.logical_block_count == 48);
    REQUIRE(config.block_count == 24);
    REQUIRE(config.embedding_length == 2304);
    REQUIRE(config.feed_forward_length == 2304);
    REQUIRE(config.expert_feed_forward_length == 1152);
    REQUIRE(config.expert_count == 128);
    REQUIRE(config.expert_used_count == 8);
    REQUIRE(config.key_length == 128);
    REQUIRE(config.value_length == 128);
    REQUIRE(config.key_length_swa == 128);
    REQUIRE(config.value_length_swa == 128);
    REQUIRE(config.rope_dimension_count == 0);
    REQUIRE(config.sliding_window == 1024);
    REQUIRE(config.num_loops == 3);
    REQUIRE(config.loop_core_start == 6);
    REQUIRE(config.loop_core_end == 18);
    REQUIRE(config.loop_gate_rank == 64);
    REQUIRE(config.shortconv_l_cache == 4);
    REQUIRE(config.attn_res_block_size == 6);
    REQUIRE(config.attention_relative_length == 16);
    REQUIRE(config.attention_relative_extent == 1024);
    REQUIRE(config.attention_log_scale_floor == 8192);
    REQUIRE(config.vocab_size == model.vocab);
    REQUIRE(config.vocab_size_unpadded == model.vocab);
    REQUIRE(static_cast<float>(config.rms_norm_eps) == 1.0e-6F);
    REQUIRE(static_cast<float>(config.attention_qk_clip) == 22.627416998F);
    REQUIRE(static_cast<float>(config.attention_relative_clip) == 8.0F);
    REQUIRE(static_cast<float>(config.attention_log_scale_alpha) == 0.1F);
    REQUIRE(config.final_logit_softcapping > 0.0);
    REQUIRE(config.head_count.size() == 48);
    REQUIRE(config.head_count_kv.size() == 48);
    REQUIRE(config.sliding_window_pattern.size() == 48);
    for (std::uint32_t pass = 0; pass < config.logical_block_count; ++pass) {
        REQUIRE(config.head_count[pass] == 24);
        REQUIRE(config.head_count_kv[pass] == 8);
        REQUIRE(config.sliding_window_pattern[pass] == ((pass + 1) % 6 != 0));
    }
    // The fixture follows the production UD-Q4_K_M expert mix the reader pins.
    REQUIRE(config.expert_quant.size() == 24);
    for (std::uint32_t block = 0; block < config.block_count; ++block) {
        REQUIRE(config.expert_quant[block] ==
                (block < 20 ? Inkling2ExpertQuant::Nvfp4 : Inkling2ExpertQuant::Q5K_Q8_0));
    }

    const auto expected = expected_tensors(config);
    REQUIRE(checkpoint.tensors.size() == expected.size());
    for (const auto& spec : expected) {
        const auto* view = checkpoint.find(spec.name);
        REQUIRE(view != nullptr);
        REQUIRE(view->ggml_type == spec.ggml_type);
        REQUIRE(view->shape == spec.shape);
        const auto bytes = strata::gguf_tensor_bytes(spec.ggml_type, spec.shape);
        REQUIRE(bytes.has_value());
        REQUIRE(view->bytes == *bytes);
        REQUIRE(view->absolute_offset % kAlignment == 0);
        REQUIRE(view->absolute_offset + view->bytes <= checkpoint.file_size);
    }
    // The header-only file still has the full length the descriptors address.
    REQUIRE(checkpoint.file_size == std::filesystem::file_size(model.path));
}

#if STRATA_HAS_INKLING2_CUDA
// Off by default: the payload is ~15.6 GB on disk and the load maps ~14.8 GB of
// experts into pinned host RAM (plus ~1.3 GB of VRAM) for the duration of the
// runtime, which is the real Mini's footprint and far too much for a normal test
// run on a 31 GB box. expert_cache_gib = 0 keeps the optional VRAM expert arena
// out of it; the fixture file itself is reused across runs.
TEST_CASE("Inkling2 synthetic Mini GGUF loads and decodes on CUDA") {
    if (Inkling2Runtime::device_count() == 0) SKIP("no Inkling 2 CUDA device or CUDA target");
    if (std::getenv("STRATA_INKLING2_SYNTHETIC_CUDA") == nullptr) {
        SKIP("synthetic full-Mini load pins ~15 GB of host RAM; set STRATA_INKLING2_SYNTHETIC_CUDA=1");
    }
    const auto model = strata::inkling2::testing::synthetic_mini_gguf();
    {
        Inkling2Runtime runtime;
        const auto start = std::chrono::steady_clock::now();
        const auto initialized = runtime.initialize(
            model.path.string(),
            {.context = 64, .chunk = 8, .expert_cache_gib = 0.0, .cpu_threads = 0, .snapshot_gib = 0.0});
        const double load_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
        if (!initialized.ok()) throw std::runtime_error(initialized.errors.front());
        const auto profile = runtime.profile();
        const std::uint32_t tokens[] = {0, model.vocab / 2};
        const auto appended = runtime.append(tokens);
        if (!appended.ok()) throw std::runtime_error(appended.errors.front());
        const auto logits = runtime.logits();
        std::cout << "Inkling 2 synthetic Mini: load " << load_seconds << " s, pinned "
                  << profile.pinned_expert_bytes / (1ULL << 20) << " MiB experts + "
                  << profile.pinned_other_bytes / (1ULL << 20) << " MiB other, vram "
                  << profile.vram_bytes / (1ULL << 20) << " MiB, prefill chunk "
                  << profile.prefill_chunk_tokens << ", logits " << logits.size() << '\n';
        REQUIRE(runtime.position() == 2);
        REQUIRE(logits.size() == static_cast<std::size_t>(model.vocab));
        for (const float value : logits) REQUIRE(std::isfinite(value));
    }
}
#endif
