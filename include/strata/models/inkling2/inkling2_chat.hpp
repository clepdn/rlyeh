#pragma once

// Inkling 2 Mini chat prompt rendering: a native C++ reproduction of the
// checkpoint's own `tokenizer.chat_template` (no Jinja engine). The template
// wraps every message in <|message_<role>|> ... <|end_message|> blocks, emits
// a `Thinking effort level` system message before the first non-system
// message, declares tools in a tool_declare system block, spells assistant
// tool calls as `<|content_invoke_tool_json|>` lines, and marks the end of an
// assistant turn with <|content_model_end_sampling|>.
//
// Supported template features, by construction of this file:
// - the effort map names none/minimal/low/medium/high/xhigh/max onto
//   0.0/0.1/0.2/0.7/0.9/0.99/0.99, plus any number in [0.0, 0.99];
// - `<|content_thinking|>` blocks for assistant reasoning_content;
// - string and text-part content, image parts via the
//   <|content_image|><|unused_200054|> placeholder (user and tool roles only);
// - tool results headed by the tool name, resolved from the answering
//   assistant tool_call id when the message carries no name;
// - canonical JSON for tool declarations and call arguments: sorted keys,
//   compact separators, Python float spelling.
// The `{% generation %}` wrapper of the template is a decode-boundary marker
// with no text of its own and is not reproduced.
// Errors that the template raises (unknown effort name, out-of-range effort
// number, unknown content parts, mismatched tool call names) come back as
// ParseResult errors rather than aborting. Audio is not representable by the
// shared ChatContentPart interface; image placeholders are text only.

#include "strata/engine/chat_protocol.hpp"
#include "strata/platform/result.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <variant>

namespace strata {

// The named levels of the template's effort map, in map order.
enum class Inkling2Effort : std::uint8_t {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
};

[[nodiscard]] std::string_view inkling2_effort_name(Inkling2Effort effort) noexcept;
[[nodiscard]] double inkling2_effort_value(Inkling2Effort effort) noexcept;
// The `effort | trim | lookup` path: unknown names are a template error.
[[nodiscard]] ParseResult<Inkling2Effort> inkling2_effort_from_name(
    std::string_view name);

struct Inkling2ChatOptions {
    // The template's `reasoning_effort` variable: a named level or a raw
    // number in [0.0, 0.99]. Empty picks the template's own default, 0.9.
    std::variant<std::monostate, Inkling2Effort, double> reasoning_effort{};
    // OpenAI-style tool declarations rendered into the tool_declare block.
    std::span<const ChatTool> tools{};
};

[[nodiscard]] ParseResult<std::string> render_inkling2_chat_prompt(
    std::span<const ChatMessage> messages,
    const Inkling2ChatOptions& options = {});

[[nodiscard]] ParseResult<std::string> render_inkling2_user_prompt(
    std::string_view user_text, const Inkling2ChatOptions& options = {});

}  // namespace strata
