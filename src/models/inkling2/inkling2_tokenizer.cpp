#include "strata/models/inkling2/inkling2_tokenizer.hpp"

#include "strata/platform/gguf.hpp"

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata {

namespace {

[[nodiscard]] const GgufValue* require_key(const GgufMetadata& metadata,
                                           std::string_view key) {
    const auto* value = metadata.find(key);
    if (value == nullptr) {
        throw std::runtime_error("GGUF tokenizer is missing " + std::string(key));
    }
    return value;
}

[[nodiscard]] std::string require_string(const GgufMetadata& metadata,
                                         std::string_view key) {
    const auto* value = require_key(metadata, key);
    const auto* text = value->as_string();
    if (text == nullptr) {
        throw std::runtime_error("GGUF key " + std::string(key) +
                                 " is not a string");
    }
    return *text;
}

// Token ids travel as U32/I32/I64 depending on the writer; all fit uint32
// for this model, and anything wider or negative is a broken export.
[[nodiscard]] std::uint32_t require_id(const GgufMetadata& metadata,
                                       std::string_view key) {
    const auto* value = require_key(metadata, key);
    const auto number = value->as_int();
    if (!number.has_value() || *number < 0 ||
        *number > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("GGUF key " + std::string(key) +
                                 " is not a token id");
    }
    return static_cast<std::uint32_t>(*number);
}

}  // namespace

ParseResult<Inkling2Tokenizer> Inkling2Tokenizer::load_from_gguf(
    const GgufMetadata& metadata) {
    ParseResult<Inkling2Tokenizer> result;
    try {
        if (require_string(metadata, "tokenizer.ggml.model") != "gpt2") {
            throw std::runtime_error(
                "GGUF tokenizer model is not gpt2; Inkling 2 is byte-level BPE");
        }
        if (require_string(metadata, "tokenizer.ggml.pre") != "inkling2") {
            throw std::runtime_error(
                "GGUF tokenizer pre-tokenizer is not inkling2");
        }
        const Inkling2VocabularyShape expected;
        auto loaded = ModelTokenizer::load_gguf_bpe(
            metadata, TokenizerContract::Inkling2, "inkling2",
            expected.tokens, expected.merges);
        if (!loaded.ok()) {
            result.errors = std::move(loaded.errors);
            return result;
        }
        result.value.tokenizer_ = std::move(loaded.value);
        result.value.eos_ = require_id(metadata, "tokenizer.ggml.eos_token_id");
        result.value.eot_ = require_id(metadata, "tokenizer.ggml.eot_token_id");
        result.value.padding_ =
            require_id(metadata, "tokenizer.ggml.padding_token_id");
    } catch (const std::exception& exception) {
        result.errors.emplace_back(std::string("Inkling 2 tokenizer: ") +
                                   exception.what());
    }
    return result;
}

ParseResult<std::vector<std::uint32_t>> Inkling2Tokenizer::encode(
    const std::string_view text, const bool parse_special) const {
    return tokenizer_.encode(text, parse_special);
}

ParseResult<std::string> Inkling2Tokenizer::decode(
    const std::span<const std::uint32_t> tokens) const {
    return tokenizer_.decode(tokens);
}

ParseResult<std::string> Inkling2Tokenizer::decode_token(
    const std::uint32_t token) const {
    return tokenizer_.decode_token(token);
}

}  // namespace strata
