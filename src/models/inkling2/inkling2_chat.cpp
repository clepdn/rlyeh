#include "strata/models/inkling2/inkling2_chat.hpp"

#include "strata/platform/json_value.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata {

namespace {

// The template's `{%- set effort_map = ... -%}` table, in map order.
struct EffortEntry {
    std::string_view name;
    double value;
};
constexpr EffortEntry kEffortMap[] = {
    {"none", 0.0},  {"minimal", 0.1}, {"low", 0.2},  {"medium", 0.7},
    {"high", 0.9},  {"xhigh", 0.99},  {"max", 0.99},
};

[[nodiscard]] std::string_view role_token(const ChatRole role) noexcept {
    switch (role) {
        case ChatRole::User: return "<|message_user|>";
        case ChatRole::Assistant: return "<|message_model|>";
        case ChatRole::System: return "<|message_system|>";
        case ChatRole::Tool: return "<|message_tool|>";
    }
    return {};
}

void append_json_string(std::string& output, std::string_view text) {
    JsonValue value;
    value.kind = JsonValue::Kind::String;
    value.text = text;
    output += dump_json(value);
}

enum class KeyOrder { Original, SortTop, SortRecursive };

// The template uses compact separators; tool declarations sort all object
// keys, while dictsort for call arguments sorts only the outer object.
void append_template_json(const JsonValue& value, KeyOrder order,
                          std::string& output) {
    switch (value.kind) {
        case JsonValue::Kind::Array:
            output.push_back('[');
            for (std::size_t i = 0; i < value.items.size(); ++i) {
                if (i != 0U) output.push_back(',');
                append_template_json(value.items[i], order, output);
            }
            output.push_back(']');
            break;
        case JsonValue::Kind::Object: {
            const auto child_order = order == KeyOrder::SortRecursive ? order : KeyOrder::Original;
            output.push_back('{');
            bool first = true;
            const auto append_member = [&](const auto& member) {
                if (!first) output.push_back(',');
                first = false;
                append_json_string(output, member.first);
                output.push_back(':');
                append_template_json(member.second, child_order, output);
            };
            if (order == KeyOrder::Original) {
                for (const auto& member : value.members) append_member(member);
            } else {
                using Member = std::pair<std::string, JsonValue>;
                std::vector<const Member*> sorted;
                sorted.reserve(value.members.size());
                for (const auto& member : value.members) sorted.push_back(&member);
                std::sort(sorted.begin(), sorted.end(), [](const auto* a, const auto* b) {
                    return a->first < b->first;
                });
                for (const auto* member : sorted) append_member(*member);
            }
            output.push_back('}');
            break;
        }
        default:
            output += dump_json_python(value);
            break;
    }
}

// The template's tool-spec list, already in its `tojson(sort_keys=true,
// separators=(",", ":"))` shape: the fixed spec keys sort to description,
// name, parameters, type.
[[nodiscard]] std::string tool_declare_json(const std::span<const ChatTool> tools,
                                            ParseResult<std::string>& result) {
    std::string output = "[";
    for (std::size_t index = 0; index < tools.size(); ++index) {
        if (index != 0U) output += ",";
        const auto& tool = tools[index];
        output += "{\"description\":";
        append_json_string(output, tool.description.value_or(std::string()));
        output += ",\"name\":";
        append_json_string(output, tool.name);
        output += ",\"parameters\":";
        JsonValue parameters;
        if (tool.parameters.empty()) {
            parameters.kind = JsonValue::Kind::Object;
        } else {
            std::string error;
            if (!parse_json(tool.parameters, parameters, error)) {
                result.errors.emplace_back("tool parameters are not valid JSON: " +
                                           error);
                return {};
            }
        }
        append_template_json(parameters, KeyOrder::SortRecursive, output);
        output += ",\"type\":";
        append_json_string(output, "function");
        output += "}";
    }
    output += "]";
    return output;
}

// The `emit_thinking_effort` macro's fixed frame around the number.
[[nodiscard]] std::string effort_block(const double number) {
    std::string output =
        "<|message_system|><|content_text|>Thinking effort level: ";
    if (number == 0.0) {
        output += "0";
    } else {
        // Use the same Python-style float formatting as the other templates.
        std::array<char, 64> buffer{};
        const auto converted = std::to_chars(buffer.data(), buffer.data() + buffer.size(),
                                             number, std::chars_format::general);
        JsonValue effort;
        effort.kind = JsonValue::Kind::Number;
        effort.text.assign(buffer.data(), converted.ptr);
        output += dump_json_python(effort);
    }
    output += "<|end_message|>";
    return output;
}

void append_text_block(std::string& output, const std::string_view header,
                       const std::string_view content) {
    output += header;
    output += "<|content_text|>";
    output += content;
    output += "<|end_message|>";
}

}  // namespace

std::string_view inkling2_effort_name(const Inkling2Effort effort) noexcept {
    const auto index = static_cast<std::size_t>(effort);
    return index < std::size(kEffortMap) ? kEffortMap[index].name : std::string_view{};
}

double inkling2_effort_value(const Inkling2Effort effort) noexcept {
    const auto index = static_cast<std::size_t>(effort);
    return index < std::size(kEffortMap) ? kEffortMap[index].value : -1.0;
}

ParseResult<Inkling2Effort> inkling2_effort_from_name(
    std::string_view name) {
    constexpr std::string_view whitespace = " \t\r\n\f\v";
    const auto first = name.find_first_not_of(whitespace);
    name = first == std::string_view::npos ? std::string_view{} :
        name.substr(first, name.find_last_not_of(whitespace) - first + 1);
    ParseResult<Inkling2Effort> result;
    for (std::size_t index = 0; index < std::size(kEffortMap); ++index) {
        if (kEffortMap[index].name == name) {
            result.value = static_cast<Inkling2Effort>(index);
            return result;
        }
    }
    result.errors.emplace_back("Unknown reasoning effort: " + std::string(name));
    return result;
}

ParseResult<std::string> render_inkling2_chat_prompt(
    const std::span<const ChatMessage> messages,
    const Inkling2ChatOptions& options) {
    ParseResult<std::string> result;

    // The macro's `{%- set eff = reasoning_effort if ... else 0.9 -%}`:
    // absent -> 0.9, a named level through the map, a raw number range-checked.
    double effort = 0.9;
    if (const auto* named =
            std::get_if<Inkling2Effort>(&options.reasoning_effort)) {
        effort = inkling2_effort_value(*named);
    } else if (const auto* number =
                   std::get_if<double>(&options.reasoning_effort)) {
        effort = *number;
    }
    if (!(effort >= 0.0 && effort <= 0.99)) {
        result.errors.emplace_back("reasoning_effort must be in [0.0, 0.99]");
        return result;
    }

    std::string output;
    output.reserve(1024U);

    // The tool declaration comes before every message, so it also precedes
    // the effort system block.
    if (!options.tools.empty()) {
        output += "<|message_system|>tool_declare<|content_xml|>";
        output += tool_declare_json(options.tools, result);
        if (!result.ok()) return result;
        output += "<|end_message|>";
    }

    // The template searches the entire conversation, including later turns.
    // Keep names in message order; duplicate call IDs concatenate as in Jinja.
    std::unordered_map<std::string_view, std::string> names_by_call_id;
    for (const auto& message : messages) {
        if (message.role != ChatRole::Assistant) continue;
        for (const auto& call : message.tool_calls) {
            if (!call.id.empty()) names_by_call_id[call.id] += call.name;
        }
    }

    bool effort_emitted = false;
    for (const auto& message : messages) {
        if (!effort_emitted && message.role != ChatRole::System) {
            output += effort_block(effort);
            effort_emitted = true;
        }

        std::string header(role_token(message.role));
        if (header.empty()) {
            result.errors.emplace_back("Unknown Inkling 2 message role");
            return result;
        }
        if (message.role == ChatRole::Tool) {
            if (!message.name.empty()) {
                header += message.name;
            } else if (!message.tool_call_id.empty()) {
                const auto found = names_by_call_id.find(message.tool_call_id);
                if (found != names_by_call_id.end()) header += found->second;
            }
        } else if (message.role == ChatRole::Assistant &&
                   !message.name.empty()) {
            header += message.name;
        }

        if (message.role == ChatRole::Assistant && !message.reasoning.empty()) {
            output += header;
            output += "<|content_thinking|>";
            output += message.reasoning;
            output += "<|end_message|>";
        }

        // The template's `message.content is string` branch: string content
        // always renders, but an assistant turn that carries only its tool
        // calls or reasoning content skips the empty text block.
        const bool assistant_without_text =
            message.role == ChatRole::Assistant &&
            (!message.tool_calls.empty() || !message.reasoning.empty());
        if (message.parts.empty()) {
            if (!message.content.empty() || !assistant_without_text) {
                append_text_block(output, header, message.content);
            }
        } else {
            for (const auto& part : message.parts) {
                switch (part.kind) {
                    case ChatContentKind::Text:
                        append_text_block(output, header, part.data);
                        break;
                    case ChatContentKind::Image:
                        if (message.role != ChatRole::User &&
                            message.role != ChatRole::Tool) {
                            result.errors.emplace_back(
                                "Image content is only supported for user and "
                                "tool messages");
                            return result;
                        }
                        output += header;
                        output += "<|content_image|><|unused_200054|><|end_message|>";
                        break;
                    default:
                        result.errors.emplace_back("Unsupported Inkling 2 content part type");
                        return result;
                }
            }
        }

        if (message.role != ChatRole::Assistant) continue;

        for (const auto& call : message.tool_calls) {
            if (!message.name.empty() && message.name != call.name) {
                result.errors.emplace_back("assistant name " + message.name +
                                           " does not match its tool call " +
                                           call.name);
                return result;
            }
            output += "<|message_model|>";
            output += call.name;
            output += "<|content_invoke_tool_json|>{\"name\":";
            append_json_string(output, call.name);
            output += ",\"args\":";
            JsonValue arguments;
            if (!call.arguments.empty()) {
                std::string error;
                if (!parse_json(call.arguments, arguments, error)) {
                    result.errors.emplace_back(
                        "tool call arguments are not valid JSON: " + error);
                    return result;
                }
                if (arguments.kind != JsonValue::Kind::Object) {
                    result.errors.emplace_back(
                        "tool call arguments must be a JSON object");
                    return result;
                }
                append_template_json(arguments, KeyOrder::SortTop, output);
            } else {
                output += "{}";
            }
            // The template's trailing `}}` closes the args object and the
            // outer {"name":...,"args":...} wrapper around it.
            output += "}<|end_message|>";
        }
        output += "<|content_model_end_sampling|>";
    }

    if (!effort_emitted) {
        output += effort_block(effort);
    }

    result.value = std::move(output);
    return result;
}

ParseResult<std::string> render_inkling2_user_prompt(
    const std::string_view user_text, const Inkling2ChatOptions& options) {
    const std::array<ChatMessage, 1> messages{
        ChatMessage(ChatRole::User, std::string(user_text))};
    return render_inkling2_chat_prompt(messages, options);
}

}  // namespace strata
