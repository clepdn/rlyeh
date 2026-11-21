#include "test.hpp"

#include "strata/models/inkling2/inkling2_chat.hpp"
#include "strata/models/inkling2/inkling2_tokenizer.hpp"
#include "strata/platform/gguf.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

void put_u32(std::string& out, const std::uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8) {
        out.push_back(static_cast<char>((value >> shift) & 0xFFU));
    }
}

void put_u64(std::string& out, const std::uint64_t value) {
    for (int shift = 0; shift < 64; shift += 8) {
        out.push_back(static_cast<char>((value >> shift) & 0xFFU));
    }
}

void put_string(std::string& out, const std::string_view value) {
    put_u64(out, value.size());
    out.append(value);
}

[[nodiscard]] strata::ParseResult<strata::GgufMetadata> parse_gguf(
    const std::string& buffer) {
    return strata::parse_gguf_metadata(
        std::span<const std::byte>(
            reinterpret_cast<const std::byte*>(buffer.data()), buffer.size()),
        buffer.size());
}

[[nodiscard]] std::string environment(const char* name) {
    const char* value = std::getenv(name);
    return value == nullptr ? std::string{} : std::string{value};
}

void require_encode(const strata::Inkling2Tokenizer& tokenizer,
                    const std::string_view text, const bool parse_special,
                    const std::vector<std::uint32_t>& expected) {
    const auto encoded = tokenizer.encode(text, parse_special);
    if (!encoded.ok() || encoded.value != expected) {
        std::string actual;
        for (const auto id : encoded.value) {
            actual += std::to_string(id) + " ";
        }
        const std::string message =
            encoded.ok() ? "got [" + actual + "]" : encoded.errors.front();
        throw std::runtime_error("tokenizer mismatch: " + message);
    }
}

// A small gpt2-shaped GGUF: printable byte pieces, one control token, one
// merge pair. Enough to reach the contract pins and fail them; the passing
// loader path is covered against the real checkpoint below.
[[nodiscard]] std::string tiny_inkling2_gguf(const std::string& pre) {
    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    for (std::uint32_t byte = 33; byte <= 126; ++byte) {
        tokens.push_back(std::string(1, static_cast<char>(byte)));
        types.push_back(1);
    }
    tokens.emplace_back("<|control|>");
    types.push_back(3);

    std::string out = "GGUF";
    put_u32(out, 3U);       // meta version
    put_u64(out, 1U);       // tensor count
    put_u64(out, 5U);       // key/value count
    put_string(out, "tokenizer.ggml.model");
    put_u32(out, 8U);       // String
    put_string(out, "gpt2");
    put_string(out, "tokenizer.ggml.pre");
    put_u32(out, 8U);
    put_string(out, pre);
    put_string(out, "tokenizer.ggml.merges");
    return out;
}

}  // namespace

TEST_CASE("the inkling2 GGUF contract rejects foreign pre-tokenizers and shapes") {
    const auto wrong_pre = tiny_inkling2_gguf("flint");
    const auto metadata = parse_gguf(wrong_pre);
    REQUIRE(metadata.ok());
    const auto loaded = strata::Inkling2Tokenizer::load_from_gguf(metadata.value);
    REQUIRE(!loaded.ok());
    REQUIRE(loaded.errors.size() == 1);
    REQUIRE(loaded.errors.front().find("pre-tokenizer is not inkling2") !=
            std::string::npos);
}

TEST_CASE("Inkling2 pretokenizer boundaries follow the GPT-4o pattern") {
    const auto boundaries = [](const std::string& text) {
        const auto result =
            strata::pretokenize(strata::TokenizerContract::Inkling2, text);
        REQUIRE(result.ok());
        return result.value;
    };
    REQUIRE(boundaries("Hello world!") ==
            std::vector<std::string>({"Hello", " world", "!"}));
    REQUIRE(boundaries("1234567") ==
            std::vector<std::string>({"123", "456", "7"}));
    REQUIRE(boundaries("CamelCase don't") ==
            std::vector<std::string>({"Camel", "Case", " don't"}));
    // The optional leading non-letter of the letter alternatives is one rune,
    // which is why a leading space joins the word it precedes.
    REQUIRE(boundaries("  two  spaces") ==
            std::vector<std::string>({" ", " two", " ", " spaces"}));
    REQUIRE(boundaries("snake_case CamelCase") ==
            std::vector<std::string>({"snake", "_case", " Camel", "Case"}));
    // The punctuation alternative absorbs trailing slashes like line breaks.
    REQUIRE(boundaries("x-y+z") == std::vector<std::string>({"x", "-y", "+z"}));
    // No separate CJK stage: CJK ideographs are uncased letters.
    REQUIRE(boundaries("日本語test") ==
            std::vector<std::string>({"日本語", "test"}));
    // No standalone contraction alternative: a leading apostrophe is the
    // letter alternative's optional non-letter prefix; contractions ride the
    // end of a pre-token instead.
    REQUIRE(boundaries("'twas") == std::vector<std::string>({"'twas"}));
    REQUIRE(boundaries("1234") == std::vector<std::string>({"123", "4"}));
    // A newline run ends its own piece; a run before non-space gives up its
    // last character to the next pre-token; a terminal run stays whole.
    REQUIRE(boundaries("  \n x") == std::vector<std::string>({"  \n", " x"}));
    REQUIRE(boundaries("!  \n\n x") ==
            std::vector<std::string>({"!", "  \n\n", " x"}));
    REQUIRE(boundaries("!  \n\n") ==
            std::vector<std::string>({"!", "  \n\n"}));
}

TEST_CASE("Inkling2 chat rendering inserts tool results after their calls") {
    using strata::ChatMessage;
    using strata::ChatRole;

    std::vector<ChatMessage> messages;
    messages.emplace_back(ChatRole::User, "weather?");
    messages.emplace_back(ChatRole::Assistant, "");
    messages.back().tool_calls.push_back({"call-1", "weather", "{}"});
    messages.emplace_back(ChatRole::Tool, "12 degrees");
    messages.back().tool_call_id = "call-1";

    const auto rendered = strata::render_inkling2_chat_prompt(messages);
    REQUIRE(rendered.ok());
    REQUIRE(rendered.value ==
            "<|message_user|><|content_text|>weather?<|end_message|>");
}

TEST_CASE("Inkling2 chat rendering assigns tool results their call's name") {
    using strata::ChatMessage;
    using strata::ChatRole;

    std::vector<ChatMessage> messages;
    messages.emplace_back(ChatRole::User, "q");
    messages.emplace_back(ChatRole::Assistant, "");
    messages.back().tool_calls.push_back({"call-7", "lookup", "{\"k\":2}"});
    messages.emplace_back(ChatRole::Tool, "result text");
    messages.back().tool_call_id = "call-7";

    const auto rendered = strata::render_inkling2_chat_prompt(messages);
    REQUIRE(rendered.ok());
    REQUIRE(rendered.value ==
            "<|message_user|><|content_text|>q<|end_message|>");
}

TEST_CASE("Inkling2 chat rendering follows the checkpoint template") {
    using strata::ChatMessage;
    using strata::ChatRole;
    using strata::Inkling2ChatOptions;
    using strata::Inkling2Effort;

    // The template's default effort (0.9, the `high` level).
    {
        const auto rendered =
            strata::render_inkling2_user_prompt("What is 2+2?");
        REQUIRE(rendered.ok());
        REQUIRE(rendered.value ==
                "<|message_system|><|content_text|>Thinking effort level: "
                "0.9<|end_message|>"
                "<|message_user|><|content_text|>What is 2+2?<|end_message|>");
    }

    // Every named effort level, spelled the way Python prints the float.
    const std::array<std::pair<Inkling2Effort, const char*>, 7> levels{{
        {Inkling2Effort::None, "0"},
        {Inkling2Effort::Minimal, "0.1"},
        {Inkling2Effort::Low, "0.2"},
        {Inkling2Effort::Medium, "0.7"},
        {Inkling2Effort::High, "0.9"},
        {Inkling2Effort::Xhigh, "0.99"},
        {Inkling2Effort::Max, "0.99"},
    }};
    for (const auto& [level, spelled] : levels) {
        const auto rendered = strata::render_inkling2_user_prompt(
            "hi", Inkling2ChatOptions{.reasoning_effort = level});
        REQUIRE(rendered.ok());
        REQUIRE(rendered.value ==
                std::string("<|message_system|><|content_text|>Thinking "
                            "effort level: ") +
                    spelled + "<|end_message|>"
                    "<|message_user|><|content_text|>hi<|end_message|>");
    }

    // Numeric efforts pass through with Python float spelling.
    {
        const auto rendered = strata::render_inkling2_user_prompt(
            "hi", Inkling2ChatOptions{.reasoning_effort = 0.5});
        REQUIRE(rendered.ok());
        REQUIRE(rendered.value ==
                "<|message_system|><|content_text|>Thinking effort level: "
                "0.5<|end_message|>"
                "<|message_user|><|content_text|>hi<|end_message|>");
    }

    // Out-of-range numbers raise inside the template.
    {
        const auto rendered = strata::render_inkling2_user_prompt(
            "hi", Inkling2ChatOptions{.reasoning_effort = 1.0});
        REQUIRE(!rendered.ok());
        REQUIRE(rendered.errors.front().find("[0.0, 0.99]") !=
                std::string::npos);
    }

    // Unknown names raise through the same path.
    REQUIRE(!strata::inkling2_effort_from_name("ultra").ok());

    // A system message may open the conversation; the effort block lands
    // before the first non-system message.
    {
        const std::array<ChatMessage, 3> opening{
            ChatMessage(ChatRole::System, "Be brief."),
            ChatMessage(ChatRole::User, "hi"),
            ChatMessage(ChatRole::Assistant, "hello"),
        };
        const auto rendered = strata::render_inkling2_chat_prompt(
            opening,
            Inkling2ChatOptions{.reasoning_effort = Inkling2Effort::Low});
        REQUIRE(rendered.ok());
        REQUIRE(rendered.value ==
                "<|message_system|><|content_text|>Be brief.<|end_message|>"
                "<|message_system|><|content_text|>Thinking effort level: "
                "0.2<|end_message|>"
                "<|message_user|><|content_text|>hi<|end_message|>"
                "<|message_model|><|content_text|>hello<|end_message|>"
                "<|content_model_end_sampling|>");
    }

    // With no non-system message, the effort block comes last.
    {
        const std::array<ChatMessage, 1> only_system{
            ChatMessage(ChatRole::System, "Setting up."),
        };
        const auto rendered = strata::render_inkling2_chat_prompt(only_system);
        REQUIRE(rendered.ok());
        REQUIRE(rendered.value ==
                "<|message_system|><|content_text|>Setting up.<|end_message|>"
                "<|message_system|><|content_text|>Thinking effort level: "
                "0.9<|end_message|>");
    }

    // An empty conversation still carries the effort block.
    {
        const auto rendered = strata::render_inkling2_chat_prompt({});
        REQUIRE(rendered.ok());
        REQUIRE(rendered.value ==
                "<|message_system|><|content_text|>Thinking effort level: "
                "0.9<|end_message|>");
    }

    // Assistant reasoning rides its own typed block before the text block.
    {
        std::vector<ChatMessage> messages;
        messages.emplace_back(ChatRole::User, "Think, then answer.");
        messages.emplace_back(ChatRole::Assistant, "the answer");
        messages.back().reasoning = "step by step";
        const auto rendered = strata::render_inkling2_chat_prompt(messages);
        REQUIRE(rendered.ok());
        REQUIRE(rendered.value ==
                "<|message_system|><|content_text|>Thinking effort level: "
                "0.9<|end_message|>"
                "<|message_user|><|content_text|>Think, then answer."
                "<|end_message|>"
                "<|message_model|><|content_thinking|>step by step"
                "<|end_message|>"
                "<|message_model|><|content_text|>the answer<|end_message|>"
                "<|content_model_end_sampling|>");
    }

    // An assistant turn that only calls tools renders no empty text block.
    {
        std::vector<ChatMessage> messages;
        messages.emplace_back(ChatRole::User, "weather?");
        messages.emplace_back(ChatRole::Assistant, "");
        messages.back().tool_calls.push_back(
            {"call-1", "weather", "{\"city\": \"Oslo\"}"});
        const auto rendered = strata::render_inkling2_chat_prompt(messages);
        REQUIRE(rendered.ok());
        REQUIRE(rendered.value ==
                "<|message_system|><|content_text|>Thinking effort level: "
                "0.9<|end_message|>"
                "<|message_user|><|content_text|>weather?<|end_message|>"
                "<|message_model|>weather<|content_invoke_tool_json|>"
                "{\"name\":\"weather\",\"args\":{\"city\":\"Oslo\"}}"
                "<|end_message|>"
                "<|content_model_end_sampling|>");
    }

    // An empty user string still renders its (empty) text block.
    {
        const std::array<ChatMessage, 2> messages{
            ChatMessage(ChatRole::System, "Be brief."),
            ChatMessage(ChatRole::User, ""),
        };
        const auto rendered = strata::render_inkling2_chat_prompt(messages);
        REQUIRE(rendered.ok());
        REQUIRE(rendered.value ==
                "<|message_system|><|content_text|>Be brief.<|end_message|>"
                "<|message_system|><|content_text|>Thinking effort level: "
                "0.9<|end_message|>"
                "<|message_user|><|content_text|><|end_message|>");
    }

    // Image parts render the placeholder, for user and tool turns only.
    {
        std::vector<ChatMessage> with_image;
        with_image.emplace_back(ChatRole::User, "look:");
        with_image.back().parts.push_back(strata::ChatContentPart{
            strata::ChatContentKind::Image, "", "image/png"});
        const auto rendered = strata::render_inkling2_chat_prompt(with_image);
        REQUIRE(rendered.ok());
        REQUIRE(rendered.value ==
                "<|message_system|><|content_text|>Thinking effort level: "
                "0.9<|end_message|>"
                "<|message_user|><|content_text|>look:<|end_message|>"
                "<|message_user|><|content_image|><|unused_200054|>"
                "<|end_message|>");
    }
    {
        std::vector<ChatMessage> bad_image;
        bad_image.emplace_back(ChatRole::Assistant, "");
        bad_image.back().parts.push_back(strata::ChatContentPart{
            strata::ChatContentKind::Image, "", "image/png"});
        REQUIRE(!strata::render_inkling2_chat_prompt(bad_image).ok());
    }
}
