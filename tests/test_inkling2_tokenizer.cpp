#include "test.hpp"

#include "strata/app/openai_protocol.hpp"
#include "strata/models/inkling2/inkling2_chat.hpp"
#include "strata/models/inkling2/inkling2_tokenizer.hpp"
#include "strata/platform/gguf.hpp"
#include "strata/platform/json_value.hpp"

#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

[[nodiscard]] std::string environment(const char* name) {
    const char* value = std::getenv(name);
    return value == nullptr ? std::string{} : std::string{value};
}

// A fixture variable that names a missing path is a skip, not a failure: a
// sanitized suite (tools/quiet points the model paths at /nonexistent) must
// report "no fixture" rather than an error.
void require_fixture_exists(const char* name, const std::filesystem::path& path, bool directory) {
    const bool present = directory ? std::filesystem::is_directory(path) : std::filesystem::is_regular_file(path);
    if (!present) SKIP(std::string(name) + " does not exist: " + path.string());
}

[[nodiscard]] std::string read_fixture(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("cannot open fixture " + path.string());
    return std::string(std::istreambuf_iterator<char>{stream}, {});
}

[[nodiscard]] strata::JsonValue fixture_json(const std::filesystem::path& path) {
    const auto text = read_fixture(path);
    strata::JsonValue json;
    std::string error;
    if (!strata::parse_json(text, json, error)) {
        throw std::runtime_error(path.string() + ": " + error);
    }
    return json;
}

void require_encode(const strata::Inkling2Tokenizer& tokenizer,
                    const std::string_view text, const bool parse_special,
                    const strata::JsonValue& ids) {
    REQUIRE(ids.kind == strata::JsonValue::Kind::Array);
    std::vector<std::uint32_t> expected;
    for (const auto& entry : ids.items) {
        REQUIRE(entry.kind == strata::JsonValue::Kind::Number);
        const auto& number = entry.text;
        std::uint32_t id{};
        const auto parsed = std::from_chars(number.data(), number.data() + number.size(), id);
        REQUIRE(parsed.ec == std::errc{} && parsed.ptr == number.data() + number.size());
        expected.push_back(id);
    }
    const auto encoded = tokenizer.encode(text, parse_special);
    if (!encoded.ok() || encoded.value != expected) {
        std::string actual_ids;
        for (const auto id : encoded.value) actual_ids += std::to_string(id) + " ";
        const std::string message =
            encoded.ok() ? "got [" + actual_ids + "]" : encoded.errors.front();
        throw std::runtime_error("tokenizer mismatch on '" + std::string(text) +
                                 "', parse_special=" + std::to_string(parse_special) +
                                 ", expected " + strata::dump_json(ids) + ": " + message);
    }
    const auto decoded = tokenizer.decode(encoded.value);
    REQUIRE(decoded.ok());
    REQUIRE(decoded.value == text);
}

[[nodiscard]] strata::Inkling2Tokenizer load_checkpoint() {
    const auto override = environment("STRATA_INKLING2_GGUF");
    const auto home = environment("HOME");
    const auto path = override.empty()
        ? std::filesystem::path(home) / "models/inkling2/Inkling-2-Mini-UD-Q4_K_M.gguf"
        : std::filesystem::path(override);
    if (override.empty() && (home.empty() || !std::filesystem::is_regular_file(path))) {
        SKIP("set STRATA_INKLING2_GGUF to the Inkling 2 Mini GGUF");
    }
    require_fixture_exists("STRATA_INKLING2_GGUF", path, false);
    const auto metadata = strata::load_gguf_metadata(path.string());
    if (!metadata.ok()) throw std::runtime_error(metadata.errors.front());
    auto tokenizer = strata::Inkling2Tokenizer::load_from_gguf(metadata.value);
    if (!tokenizer.ok()) throw std::runtime_error(tokenizer.errors.front());
    return std::move(tokenizer.value);
}

}  // namespace

TEST_CASE("the Inkling2 GGUF contract rejects foreign pre-tokenizers and shapes") {
    const auto str = [](std::string_view value) {
        strata::GgufValue result;
        result.type = strata::GgufValueType::String;
        result.string_value = value;
        return result;
    };
    strata::GgufMetadata metadata;
    metadata.values.emplace_back("tokenizer.ggml.model", str("gpt2"));
    metadata.values.emplace_back("tokenizer.ggml.pre", str("flint"));
    auto tokenizer = strata::Inkling2Tokenizer::load_from_gguf(metadata);
    REQUIRE(!tokenizer.ok());
    REQUIRE(tokenizer.errors.front().find("pre-tokenizer is not inkling2") != std::string::npos);

    metadata.values.back().second = str("inkling2");
    strata::GgufValue empty;
    empty.type = strata::GgufValueType::Array;
    for (const auto* key : {"tokens", "token_type", "merges"}) {
        metadata.values.emplace_back(std::string("tokenizer.ggml.") + key, empty);
    }
    tokenizer = strata::Inkling2Tokenizer::load_from_gguf(metadata);
    REQUIRE(!tokenizer.ok());
    REQUIRE(tokenizer.errors.front().find("does not match the pinned") != std::string::npos);
}

TEST_CASE("Inkling2 checkpoint tokenizer matches llama-tokenize for every bundled fixture") {
    const auto tokenizer = load_checkpoint();
    REQUIRE(tokenizer.vocabulary_size() == 200058);
    REQUIRE(tokenizer.eos_token_id() == 200006);
    REQUIRE(tokenizer.eot_token_id() == 200006);
    REQUIRE(tokenizer.padding_token_id() == 199999);
    REQUIRE(tokenizer.token_id("<|content_model_end_sampling|>") == 200006);
    REQUIRE(!tokenizer.decode_token(200058).ok());

    const auto json = fixture_json(std::filesystem::path(STRATA_SOURCE_DIR) /
                                  "tests/fixtures/inkling2/tokenizer-fixtures.json");
    const auto* cases = json.find("cases");
    REQUIRE(cases != nullptr && cases->kind == strata::JsonValue::Kind::Array);
    REQUIRE(!cases->items.empty());
    for (const auto& entry : cases->items) {
        const auto* text = entry.find("text");
        const auto* ids = entry.find("ids");
        const auto* special = entry.find("ids_special");
        REQUIRE(text != nullptr && text->kind == strata::JsonValue::Kind::String);
        REQUIRE(ids != nullptr && special != nullptr);
        require_encode(tokenizer, text->text, false, *ids);
        require_encode(tokenizer, text->text, true, *special);
    }
}

TEST_CASE("Inkling2 checkpoint tokenizer matches all S0 llama-tokenize fixtures") {
    const auto override = environment("STRATA_INKLING2_TOKENIZER_FIXTURES");
    const auto home = environment("HOME");
    const auto path = override.empty()
        ? std::filesystem::path(home) / "code/rlyeh-ref/tokenizer/fixtures.jsonl"
        : std::filesystem::path(override);
    if (override.empty() && (home.empty() || !std::filesystem::is_regular_file(path))) {
        SKIP("set STRATA_INKLING2_TOKENIZER_FIXTURES to S0's tokenizer/fixtures.jsonl");
    }
    require_fixture_exists("STRATA_INKLING2_TOKENIZER_FIXTURES", path, false);
    std::ifstream stream(path);
    REQUIRE(stream.is_open());
    const auto tokenizer = load_checkpoint();
    std::size_t count = 0;
    std::string line;
    while (std::getline(stream, line)) {
        strata::JsonValue entry;
        std::string error;
        REQUIRE(strata::parse_json(line, entry, error));
        const auto* text = entry.find("text");
        const auto* ids = entry.find("ids");
        const auto* special = entry.find("parse_special");
        REQUIRE(text != nullptr && text->kind == strata::JsonValue::Kind::String);
        REQUIRE(ids != nullptr);
        REQUIRE(special != nullptr && special->kind == strata::JsonValue::Kind::Bool);
        require_encode(tokenizer, text->text, special->boolean, *ids);
        ++count;
    }
    REQUIRE(stream.eof());
    REQUIRE(count > 0);
}

TEST_CASE("Inkling2 renders all S0 chat fixtures and matches their token IDs") {
    const auto override = environment("STRATA_INKLING2_CHAT_FIXTURES");
    const auto home = environment("HOME");
    const auto root = override.empty()
        ? std::filesystem::path(home) / "code/rlyeh-ref/chat"
        : std::filesystem::path(override);
    if (override.empty() && (home.empty() || !std::filesystem::is_directory(root))) {
        SKIP("set STRATA_INKLING2_CHAT_FIXTURES to S0's chat fixture directory");
    }
    require_fixture_exists("STRATA_INKLING2_CHAT_FIXTURES", root, true);
    const auto tokenizer = load_checkpoint();
    for (const auto* name : {"system-user", "multi-turn", "effort-minimal"}) {
        const auto folder = root / name;
        auto request_json = fixture_json(folder / "request.json");
        REQUIRE(request_json.kind == strata::JsonValue::Kind::Object);
        if (request_json.find("model") == nullptr) {
            // The llama.cpp server has one model and accepts an omitted name.
            strata::JsonValue model;
            model.kind = strata::JsonValue::Kind::String;
            model.text = "inkling2";
            request_json.members.emplace_back("model", std::move(model));
        }
        strata::OpenAiChatRequest request;
        std::string error;
        if (!strata::parse_openai_chat_request(strata::dump_json(request_json), request, error)) {
            throw std::runtime_error(folder.string() + ": " + error);
        }
        strata::Inkling2ChatOptions options{.tools = request.generation.tools};
        if (!request.generation.reasoning_effort.empty()) {
            const auto named = strata::inkling2_effort_from_name(request.generation.reasoning_effort);
            REQUIRE(named.ok());
            options.reasoning_effort = named.value;
        }
        const auto rendered = strata::render_inkling2_chat_prompt(request.messages, options);
        REQUIRE(rendered.ok());
        const auto expected = read_fixture(folder / "rendered.txt");
        if (rendered.value != expected) {
            throw std::runtime_error(std::string(name) + ": rendered a different chat prompt: " +
                                     rendered.value);
        }
        require_encode(tokenizer, rendered.value, true, fixture_json(folder / "ids.json"));
    }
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
    REQUIRE(boundaries("日本語test") == std::vector<std::string>({"日本語test"}));
    // Non-ASCII cased letters count as both upper and lower in llama.cpp.
    REQUIRE(boundaries("éÀ aÉCé ABCéXYZ") ==
            std::vector<std::string>({"éÀ", " aÉ", "Cé", " ABCé", "XYZ"}));
    // U+2EBF0 is the start of CJK Extension I (Unicode 15.1).
    REQUIRE(boundaries("x\U0002EBF0Y") ==
            std::vector<std::string>({"x\U0002EBF0", "Y"}));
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
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
            "<|message_user|><|content_text|>weather?<|end_message|>"
            "<|message_model|>weather<|content_invoke_tool_json|>{\"name\":\"weather\",\"args\":{}}"
            "<|end_message|><|content_model_end_sampling|>"
            "<|message_tool|>weather<|content_text|>12 degrees<|end_message|>");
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
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
            "<|message_user|><|content_text|>q<|end_message|>"
            "<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{\"k\":2}}"
            "<|end_message|><|content_model_end_sampling|>"
            "<|message_tool|>lookup<|content_text|>result text<|end_message|>");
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
    const auto trimmed = strata::inkling2_effort_from_name("   medium\t");
    REQUIRE(trimmed.ok());
    REQUIRE(trimmed.value == Inkling2Effort::Medium);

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
        with_image.emplace_back(ChatRole::User, "");
        with_image.back().parts.push_back(strata::ChatContentPart{
            strata::ChatContentKind::Text, "look:", ""});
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
