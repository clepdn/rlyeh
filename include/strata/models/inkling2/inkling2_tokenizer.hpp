#pragma once

// Inkling 2 Mini's tokenizer: the checkpoint's own `tokenizer.ggml.*` arrays
// driven through the shared byte-level BPE (`ModelTokenizer`) under the
// `inkling2` pre-tokenizer contract: the GPT-4o pattern (letter runs split on
// case, digit groups of at most three, ASCII CR/LF/slash punctuation tails)
// that llama.cpp maps pre type "inkling2" to.
//
// The wrapper pins that contract at load — a generic gpt2 GGUF must not pass
// as Inkling 2 — and carries the ids the chat template and the runtime need.

#include "strata/models/common/tokenizer.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strata {

// Byte-level gpt2 BPE declared by the Inkling 2 checkpoint: 199,998 base
// pieces plus 60 CONTROL tokens (ids 199,998-200,057) and 424,413 merges. More
// merges than vocabulary: several merges produce an already-existing piece,
// which the rank merge resolves by order like the reference does.
struct Inkling2VocabularyShape {
    std::uint64_t tokens{200058U};
    std::uint64_t merges{424413U};
};

class Inkling2Tokenizer {
public:
    // Reads `tokenizer.ggml.{tokens,token_type,merges,model,pre}` plus the
    // special-token ids straight out of the GGUF metadata; owns nothing in the
    // file beyond the metadata the caller already holds.
    [[nodiscard]] static ParseResult<Inkling2Tokenizer> load_from_gguf(
        const GgufMetadata& metadata);

    // `parse_special` mirrors llama.cpp's flag of the same name: when false,
    // CONTROL tokens in the input are drawn through the BPE as ordinary text
    // instead of being recognized. Neither mode automatically inserts BOS
    // or EOS (the conversion disables both).
    [[nodiscard]] ParseResult<std::vector<std::uint32_t>> encode(
        std::string_view text, bool parse_special = true) const;
    // Decodes pieces back to UTF-8; a special token decodes to its literal
    // text, so a parse_special round trip is byte-exact.
    [[nodiscard]] ParseResult<std::string> decode(
        std::span<const std::uint32_t> tokens) const;
    [[nodiscard]] ParseResult<std::string> decode_token(
        std::uint32_t token) const;

    [[nodiscard]] const ModelTokenizer& bpe() const noexcept { return tokenizer_; }
    [[nodiscard]] std::uint32_t vocabulary_size() const noexcept {
        return tokenizer_.vocabulary_size();
    }
    [[nodiscard]] std::int32_t token_id(std::string_view piece) const noexcept {
        return tokenizer_.token_id(piece);
    }

    // `tokenizer.ggml.{eos,eot,padding}_token_id`. The training end-of-turn
    // marker <|content_model_end_sampling|> is both eos and eot; the padding
    // id is the <|unused|> control token. The three keys are required.
    [[nodiscard]] std::optional<std::uint32_t> eos_token_id() const noexcept {
        return eos_;
    }
    [[nodiscard]] std::optional<std::uint32_t> eot_token_id() const noexcept {
        return eot_;
    }
    [[nodiscard]] std::optional<std::uint32_t> padding_token_id() const noexcept {
        return padding_;
    }

private:
    ModelTokenizer tokenizer_;
    std::optional<std::uint32_t> eos_{};
    std::optional<std::uint32_t> eot_{};
    std::optional<std::uint32_t> padding_{};
};

}  // namespace strata
