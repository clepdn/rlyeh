#include "strata/models/inkling2/inkling2_tokenizer.hpp"

#include "strata/platform/gguf.hpp"

#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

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

// Token IDs must refer to vocabulary entries, not padded output rows.
[[nodiscard]] std::uint32_t require_id(const GgufMetadata& metadata,
                                       std::string_view key,
                                       std::uint32_t vocabulary_size) {
    const auto* value = require_key(metadata, key);
    const auto number = value->as_int();
    if (!number.has_value() || *number < 0 || *number >= vocabulary_size) {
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
        const Inkling2VocabularyShape expected;
        auto loaded = ModelTokenizer::load_gguf_bpe(
            metadata, TokenizerContract::Inkling2, "inkling2",
            expected.tokens, expected.merges);
        if (!loaded.ok()) {
            result.errors = std::move(loaded.errors);
            return result;
        }
        const auto size = loaded.value.vocabulary_size();
        const auto eos = require_id(metadata, "tokenizer.ggml.eos_token_id", size);
        const auto eot = require_id(metadata, "tokenizer.ggml.eot_token_id", size);
        const auto padding = require_id(metadata, "tokenizer.ggml.padding_token_id", size);
        result.value.eos_ = eos;
        result.value.eot_ = eot;
        result.value.padding_ = padding;
        result.value.tokenizer_ = std::move(loaded.value);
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
