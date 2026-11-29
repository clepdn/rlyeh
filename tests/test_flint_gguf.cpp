#include "test.hpp"

#include "strata/engine/expert_record.hpp"
#include "strata/models/common/tokenizer.hpp"
#include "strata/models/flint/flint_checkpoint.hpp"
#include "strata/platform/gguf.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

// The pinned RecursiveSI/flint-nvfp4-gguf file. The test skips while the
// download is incomplete instead of reporting a false failure.
constexpr std::uint64_t kGgufBytes = 22863084160ULL;
constexpr std::uint64_t kDataOffset = 5512960ULL;
constexpr std::uint64_t kExpertRecordBytes = 1769472ULL;
constexpr std::uint64_t kTotalExpertBytes = 21290287104ULL;

[[nodiscard]] std::string environment(const char* name) {
    const char* value = std::getenv(name);
    return value == nullptr ? std::string{} : std::string{value};
}

[[nodiscard]] bool regular_file(const std::string& path) {
    std::error_code error;
    return !path.empty() && std::filesystem::is_regular_file(path, error);
}

[[nodiscard]] bool complete_gguf(const std::string& path) {
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    return !error && size == kGgufBytes;
}

[[nodiscard]] float read_f32(const std::string& path, std::uint64_t offset) {
    std::ifstream stream(path, std::ios::binary);
    REQUIRE(stream.good());
    stream.seekg(static_cast<std::streamoff>(offset));
    std::uint32_t bits = 0;
    stream.read(reinterpret_cast<char*>(&bits), sizeof(bits));
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

void require_encode(const strata::ModelTokenizer& tokenizer, std::string_view text,
                    const std::vector<std::uint32_t>& expected) {
    const auto encoded = tokenizer.encode(text);
    REQUIRE(encoded.ok());
    REQUIRE(encoded.value == expected);
}

}  // namespace

TEST_CASE("Flint NVFP4 GGUF checkpoint matches the pinned export") {
    const auto path = environment("STRATA_FLINT_GGUF");
    if (!regular_file(path)) SKIP("STRATA_FLINT_GGUF is not set to an existing file");
    if (!complete_gguf(path)) {
        SKIP("STRATA_FLINT_GGUF is still downloading or has the wrong size");
    }

    const auto metadata = strata::load_gguf_metadata(path);
    REQUIRE(metadata.ok());
    REQUIRE(metadata.value.version == 3U);
    REQUIRE(metadata.value.tensors.size() == 1264U);
    REQUIRE(metadata.value.data_offset == kDataOffset);
    REQUIRE(metadata.value.alignment == 32U);
    const auto* output = metadata.value.find_tensor("output.weight");
    REQUIRE(output != nullptr);
    REQUIRE(output->type == 40U);
    REQUIRE(output->shape == std::vector<std::uint64_t>({2048U, 150144U}));
    REQUIRE(output->bytes == 172965888U);
    const auto* output_scale = metadata.value.find_tensor("output.scale");
    REQUIRE(output_scale != nullptr);
    REQUIRE(output_scale->absolute_offset == kDataOffset + 172965888U);
    REQUIRE(metadata.value.find_tensor("token_embd.weight")->type == 30U);
    REQUIRE(metadata.value.find_tensor("blk.48.attn_sinks.weight")->type == 0U);

    const auto loaded = strata::flint::load_flint_checkpoint(path);
    REQUIRE(loaded.ok());
    const auto& checkpoint = loaded.value;
    REQUIRE(checkpoint.format == strata::flint::FlintWeightFormat::Nvfp4Gguf);
    REQUIRE(checkpoint.shard_paths.size() == 1U);
    REQUIRE(checkpoint.shard_paths.front() == path);
    REQUIRE(checkpoint.dense_layers == 2);
    REQUIRE(checkpoint.moe_layers == 47);
    REQUIRE(checkpoint.expert_record_bytes == kExpertRecordBytes);
    REQUIRE(checkpoint.total_expert_bytes == kTotalExpertBytes);
    REQUIRE(checkpoint.tensors.size() == 638U);
    REQUIRE(checkpoint.config.num_hidden_layers == 49);
    REQUIRE(checkpoint.config.use_sliding_window);
    REQUIRE(checkpoint.config.vocab_size == 150144);
    REQUIRE(strata::flint::validate_flint_config(checkpoint.config).ok());

    const auto& embed = checkpoint.tensors.at("model.embed_tokens.weight");
    REQUIRE(embed.encoding == strata::flint::FlintTensorEncoding::Bf16);
    REQUIRE(embed.bytes == 2048ULL * 150144ULL * 2ULL);
    const auto& norm = checkpoint.tensors.at("model.norm.weight");
    REQUIRE(norm.encoding == strata::flint::FlintTensorEncoding::F32);
    REQUIRE(norm.bytes == 2048U * 4U);
    const auto& router = checkpoint.tensors.at("model.layers.2.mlp.gate.weight");
    REQUIRE(router.encoding == strata::flint::FlintTensorEncoding::Bf16);
    REQUIRE(router.bytes == 2048ULL * 256ULL * 2ULL);
    const auto& query = checkpoint.tensors.at("model.layers.0.self_attn.q_proj.weight");
    REQUIRE(query.encoding == strata::flint::FlintTensorEncoding::Nvfp4);
    REQUIRE(query.bytes == 4718592U);
    REQUIRE(std::isfinite(query.global_scale));
    const auto& lm_head = checkpoint.tensors.at("lm_head.weight");
    REQUIRE(lm_head.encoding == strata::flint::FlintTensorEncoding::Nvfp4);
    REQUIRE(lm_head.offset == output->absolute_offset);
    REQUIRE(lm_head.bytes == output->bytes);
    REQUIRE(lm_head.global_scale == read_f32(path, output_scale->absolute_offset));

    const auto* gate_scale = metadata.value.find_tensor("blk.2.ffn_gate_exps.scale");
    REQUIRE(gate_scale != nullptr);
    const auto& record = checkpoint.experts[2U * 256U + 5U];
    for (const auto& projection : record.projections) {
        REQUIRE(projection.shard == 0);
        REQUIRE(projection.bytes == 589824U);
        REQUIRE(projection.encoding == strata::flint::FlintTensorEncoding::Nvfp4);
        REQUIRE(std::isfinite(projection.global_scale));
    }
    REQUIRE(record.projections[0].global_scale ==
            read_f32(path, gate_scale->absolute_offset + 5U * 4U));
    const auto& next = checkpoint.experts[2U * 256U + 6U];
    REQUIRE(next.projections[0].offset == record.projections[0].offset + 589824U);

    // The record the expert tiers move: three back-to-back NVFP4 projections.
    const auto layout = strata::flint::flint_expert_record_layout(checkpoint);
    REQUIRE(layout.ok());
    REQUIRE(layout.value.bytes() == kExpertRecordBytes);
    REQUIRE(layout.value.parts().size() == 3U);
    REQUIRE(!layout.value.fused_gate_up());
    REQUIRE(layout.value.find(strata::ExpertTensorRole::Down)->offset == 2U * 589824U);
    REQUIRE(layout.value.parts()[0].format == strata::ExpertWeightFormat::Nvfp4);
}

TEST_CASE("Flint GGUF tokenizer matches tokenizer.json on varied text") {
    const auto path = environment("STRATA_FLINT_GGUF");
    const auto directory = environment("STRATA_FLINT_MODEL_DIR");
    if (!regular_file(path) || !complete_gguf(path)) {
        SKIP("STRATA_FLINT_GGUF is not set to the complete file");
    }
    if (!regular_file(directory + "/tokenizer.json")) {
        SKIP("STRATA_FLINT_MODEL_DIR is not set to the BF16 model directory");
    }
    const auto loaded = strata::flint::load_flint_checkpoint(path);
    REQUIRE(loaded.ok());
    const auto from_gguf = strata::flint::load_flint_tokenizer(loaded.value);
    REQUIRE(from_gguf.ok());
    const auto from_json = strata::ModelTokenizer::load(directory + "/tokenizer.json");
    REQUIRE(from_json.ok());
    REQUIRE(from_gguf.value.vocabulary_size() == from_json.value.vocabulary_size());
    REQUIRE(from_gguf.value.token_id("<|begin_of_text|>") == 150000);
    REQUIRE(from_gguf.value.token_id("<|end_of_text|>") == 150001);
    REQUIRE(from_gguf.value.token_id("<think>") == 150006);
    REQUIRE(from_gguf.value.token_id("</think>") == 150007);
    REQUIRE(from_gguf.value.token_id("<|developer|>") == 150018);
    REQUIRE(from_gguf.value.token_id("<|reserved_150143|>") == 150143);
    // The leading-space forms are base byte-level pieces, not added tokens:
    // tokenizer.json lists `<think>` (no space) as added token 150006, so
    // " thinking" is the ordinary piece 5458 that the GGUF stores as
    // `Ġthinking`.
    REQUIRE(from_gguf.value.token_id(" thinking") == from_json.value.token_id(" thinking"));
    REQUIRE(from_json.value.token_id(" thinking") == -1);
    REQUIRE(from_gguf.value.token_id("Ġthinking") == 5458);
    REQUIRE(from_json.value.token_id("Ġthinking") == 5458);

    // Reference ids produced by tokenizers 0.22.2 over the shipped
    // tokenizer.json. They pin the GGUF reconstruction independently of the
    // JSON loader in this repository.
    require_encode(from_gguf.value, "Hello, world!",
                   {9479, 11, 1571, 0});
    require_encode(from_gguf.value,
                   "The quick brown fox jumps over 1234567890 times.",
                   {630, 3030, 12810, 34325, 31949, 849, 220, 4051, 9470,
                    13465, 15, 2490, 13});
    require_encode(from_gguf.value, "def f(x):\n    return x * 2  # note\n",
                   {1182, 280, 1940, 1080, 279, 597, 782, 461, 220, 17, 220,
                    726, 5037, 198});
    require_encode(from_gguf.value, "héllo — 世界 🚀 café",
                   {71, 17828, 613, 2911, 220, 21367, 127593, 59029});
    require_encode(from_gguf.value, "  two   spaces\tand\nnewlines  ",
                   {220, 1045, 256, 8802, 38957, 198, 2212, 6651, 256});
    require_encode(from_gguf.value,
                   "<|begin_of_text|><|system|>You are Flint.<|end_of_text|>",
                   {150000, 150002, 2356, 422, 73089, 13, 150001});
    require_encode(from_gguf.value,
                   "<|user|>hi<|assistant|>hello<|observation|>",
                   {150003, 5921, 150004, 14347, 150005});
    require_encode(from_gguf.value, "<think>deep</think>",
                   {150006, 23436, 150007});
    require_encode(from_gguf.value, "Hello <|user|> world",
                   {9479, 220, 150003, 1571});
    require_encode(from_gguf.value, "a<|developer|>b", {64, 150018, 65});
    require_encode(from_gguf.value, " thinking", {5458});
    require_encode(from_gguf.value, "a thinking b", {64, 5458, 286});

    // Every added token (ids 150000..150143) must be identical in both
    // constructions and behave like the reference: it encodes to itself and
    // decodes back to its literal text.
    std::string every_added;
    for (std::uint32_t id = 150000U; id < 150144U; ++id) {
        const auto gguf_piece = from_gguf.value.decode_token(id);
        const auto json_piece = from_json.value.decode_token(id);
        REQUIRE(gguf_piece.ok());
        REQUIRE(json_piece.ok());
        REQUIRE(gguf_piece.value == json_piece.value);
        REQUIRE(from_gguf.value.token_id(gguf_piece.value) ==
                static_cast<std::int32_t>(id));
        REQUIRE(from_json.value.token_id(json_piece.value) ==
                static_cast<std::int32_t>(id));
        require_encode(from_gguf.value, gguf_piece.value, {id});
        require_encode(from_json.value, json_piece.value, {id});
        if (!every_added.empty()) every_added += ' ';
        every_added += gguf_piece.value;
    }
    std::vector<std::uint32_t> every_added_ids;
    for (std::uint32_t id = 150000U; id < 150144U; ++id) {
        every_added_ids.push_back(id);
        if (id + 1U < 150144U) every_added_ids.push_back(220);
    }
    require_encode(from_gguf.value, every_added, every_added_ids);

    const std::vector<std::string> texts{
        "Hello, world!",
        "The quick brown fox jumps over 1234567890 times.",
        "def f(x):\n    return x * 2  # note\n",
        "héllo — 世界 🚀 café",
        "  two   spaces\tand\nnewlines  ",
        "<|begin_of_text|><|system|>You are Flint.<|end_of_text|>",
        "<|user|>hi<|assistant|>hello<|observation|>",
        "<think>deep</think>",
        "Hello <|user|> world",
        "a<|developer|>b",
        " thinking",
        "a thinking b",
        "<|system|>\nYou are Flint.\n<|user|>hi<|assistant|>hello"
        "<|observation|>done<|end_of_text|>",
        every_added,
    };
    for (const auto& text : texts) {
        const auto from_gguf_ids = from_gguf.value.encode(text);
        const auto from_json_ids = from_json.value.encode(text);
        REQUIRE(from_gguf_ids.ok());
        REQUIRE(from_json_ids.ok());
        REQUIRE(from_gguf_ids.value == from_json_ids.value);
        const auto decoded = from_gguf.value.decode(from_gguf_ids.value);
        REQUIRE(decoded.ok());
        REQUIRE(decoded.value == text);
    }
}
