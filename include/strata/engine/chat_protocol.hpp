#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata {

inline constexpr std::size_t maximum_chat_request_bytes = 16U * 1024U * 1024U;

enum class ChatRole : std::uint8_t {
    System,
    User,
    Assistant,
    Tool,
};

enum class ChatContentKind : std::uint8_t {
    Text,
    Image,
};

struct ChatContentPart {
    ChatContentKind kind{ChatContentKind::Text};
    std::string data;
    std::string mime_type;
};

// One function call an assistant turn made, as the OpenAI API carries it.
struct ChatToolCall {
    std::string id;
    std::string name;
    // The arguments as JSON object text, as the client sent them.
    std::string arguments;
};

// A function a request offers the model. `parameters` is the JSON schema text
// as the client sent it, empty when the client sent none.
struct ChatTool {
    std::string name;
    std::optional<std::string> description;
    std::string parameters;
    bool strict{};
};

struct ChatMessage {
    ChatMessage() = default;
    ChatMessage(ChatRole message_role, std::string message_content,
                std::string message_name = {})
        : role(message_role), content(std::move(message_content)),
          name(std::move(message_name)) {}

    ChatRole role{ChatRole::User};
    std::string content;
    std::string name;
    std::vector<ChatContentPart> parts;
    // Assistant turns only: the reasoning the server returned separately
    // (`reasoning_content`) and the calls the turn made.
    std::string reasoning;
    std::vector<ChatToolCall> tool_calls;
    // Tool turns only: the call this result answers.
    std::string tool_call_id;
};

[[nodiscard]] bool validate_chat_messages(std::span<const ChatMessage> messages,
                                          std::string& error);

}  // namespace strata
