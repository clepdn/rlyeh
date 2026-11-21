#include "strata/models/inkling2/inkling2_chat.hpp"

#include "strata/platform/json_value.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <string>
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
    return "<|message_user|>";
}

// Python's repr() for a double: the shortest round-trip digits from
// std::to_chars, in fixed notation while the decimal exponent is in [-4, 16)
// and scientific notation otherwise. The same algorithm json_value.cpp uses
// for Jinja's tojson, restated here because it lives in that file's private
// surface.
[[nodiscard]] std::string python_float(const double value) {
    if (std::isnan(value)) return "nan";
    if (std::isinf(value)) return std::signbit(value) ? "-inf" : "inf";
    if (value == 0.0) return std::signbit(value) ? "-0.0" : "0.0";

    std::array<char, 64> buffer{};
    const auto converted = std::to_chars(buffer.data(),
                                         buffer.data() + buffer.size(), value,
                                         std::chars_format::general);
    std::string_view shortest(buffer.data(),
                              static_cast<std::size_t>(converted.ptr - buffer.data()));

    std::string formatted;
    bool negative = false;
    if (!shortest.empty() && shortest.front() == '-') {
        negative = true;
        shortest.remove_prefix(1U);
    }
    const auto exponent_at = shortest.find_first_of("eE");
    const std::string_view mantissa = shortest.substr(0U, exponent_at);
    int exponent = 0;
    if (exponent_at != std::string_view::npos) {
        std::string_view exponent_text = shortest.substr(exponent_at + 1U);
        if (!exponent_text.empty() &&
            (exponent_text.front() == '-' || exponent_text.front() == '+')) {
            exponent_text.remove_prefix(1U);
        }
        int magnitude = 0;
        std::from_chars(exponent_text.data(), exponent_text.data() + exponent_text.size(),
                        magnitude);
        if (!exponent_text.empty() && shortest[exponent_at + 1U] == '-') {
            exponent = -magnitude;
        } else {
            exponent = magnitude;
        }
    }
    const auto point_at = mantissa.find('.');
    const std::size_t digits_before_point =
        point_at == std::string_view::npos ? mantissa.size() : point_at;
    std::string digits;
    digits.reserve(mantissa.size());
    for (const char digit : mantissa) {
        if (digit != '.') digits.push_back(digit);
    }
    exponent += static_cast<int>(digits_before_point) - 1;

    std::size_t first = 0U;
    while (first < digits.size() && digits[first] == '0') {
        ++first;
        --exponent;
    }
    while (digits.size() > first && digits.back() == '0') digits.pop_back();
    digits.erase(0U, first);

    if (negative) formatted.push_back('-');
    if (exponent >= -4 && exponent < 16) {
        if (exponent >= 0) {
            const auto integer_digits = static_cast<std::size_t>(exponent) + 1U;
            if (digits.size() <= integer_digits) {
                formatted += digits;
                formatted.append(integer_digits - digits.size(), '0');
                formatted += ".0";
            } else {
                formatted.append(digits, 0U, integer_digits);
                formatted.push_back('.');
                formatted.append(digits, integer_digits, std::string::npos);
            }
        } else {
            formatted += "0.";
            formatted.append(static_cast<std::size_t>(-exponent) - 1U, '0');
            formatted += digits;
        }
    } else {
        formatted.push_back(digits.front());
        if (digits.size() > 1U) {
            formatted.push_back('.');
            formatted.append(digits, 1U, std::string::npos);
        }
        formatted.push_back('e');
        const int magnitude = exponent < 0 ? -exponent : exponent;
        formatted.push_back(exponent < 0 ? '-' : '+');
        if (magnitude < 10) formatted.push_back('0');
        formatted += std::to_string(magnitude);
    }
    return formatted;
}

// `value | tojson` with no `ensure_ascii` argument: transformers and
// llama.cpp's Jinja both keep strings as raw UTF-8.
void append_json_string(std::string& output, const std::string_view text) {
    static constexpr char kHex[] = "0123456789abcdef";
    output.push_back('"');
    for (const char raw : text) {
        const auto value = static_cast<unsigned char>(raw);
        switch (value) {
            case '"': output += "\\\""; break;
            case '\\': output += "\\\\"; break;
            case '\b': output += "\\b"; break;
            case '\f': output += "\\f"; break;
            case '\n': output += "\\n"; break;
            case '\r': output += "\\r"; break;
            case '\t': output += "\\t"; break;
            default:
                if (value < 0x20U) {
                    output += "\\u00";
                    output.push_back(kHex[value >> 4U]);
                    output.push_back(kHex[value & 0x0FU]);
                } else {
                    output.push_back(raw);
                }
        }
    }
    output.push_back('"');
}

int compare_string_view(const std::string_view left,
                        const std::string_view right) noexcept {
    const auto common = std::min(left.size(), right.size());
    const auto order = left.compare(0U, common, right, 0U, common);
    if (order != 0) return order < 0 ? -1 : 1;
    if (left.size() == right.size()) return 0;
    return left.size() < right.size() ? -1 : 1;
}

// Canonical JSON of a parsed tree: keys sorted by code point (which UTF-8
// byte order preserves), compact separators, `sort_keys` applying at every
// level the way Python's json.dumps does. Numbers spell exactly how Python's
// json.dumps renders the value json.loads would produce, because the sorted
// spec text is compared by the model against its training conversations;
// json.dumps spells non-finite floats NaN/Infinity, unlike str().
void append_canonical_json(const JsonValue& value, const bool sort_keys,
                           std::string& output) {
    switch (value.kind) {
        case JsonValue::Kind::Null:
            output += "null";
            break;
        case JsonValue::Kind::Bool:
            output += value.boolean ? "true" : "false";
            break;
        case JsonValue::Kind::Number: {
            const auto& literal = value.text;
            if (literal.find_first_of(".eE") == std::string::npos) {
                output += value.text == "-0" ? "0" : value.text;
            } else {
                double number = 0.0;
                const auto parsed = std::from_chars(
                    literal.data(), literal.data() + literal.size(), number,
                    std::chars_format::general);
                if (parsed.ec == std::errc::result_out_of_range) {
                    // json.loads turns an out-of-range literal into an
                    // infinity; strtod distinguishes the signs.
                    number = std::strtod(std::string(literal).c_str(), nullptr);
                }
                if (std::isnan(number)) {
                    output += "NaN";
                } else if (std::isinf(number)) {
                    output += std::signbit(number) ? "-Infinity" : "Infinity";
                } else {
                    output += python_float(number);
                }
            }
            break;
        }
        case JsonValue::Kind::String:
            append_json_string(output, value.text);
            break;
        case JsonValue::Kind::Array:
            output.push_back('[');
            for (std::size_t index = 0; index < value.items.size(); ++index) {
                if (index != 0U) output.push_back(',');
                append_canonical_json(value.items[index], sort_keys, output);
            }
            output.push_back(']');
            break;
        case JsonValue::Kind::Object:
            output.push_back('{');
            {
                std::vector<const std::pair<std::string, JsonValue>*> members;
                members.reserve(value.members.size());
                for (const auto& member : value.members) {
                    members.push_back(&member);
                }
                if (sort_keys) {
                    std::sort(members.begin(), members.end(),
                              [](const auto* left, const auto* right) {
                                  return compare_string_view(left->first,
                                                             right->first) < 0;
                              });
                }
                for (std::size_t index = 0; index < members.size(); ++index) {
                    if (index != 0U) output.push_back(',');
                    append_json_string(output, members[index]->first);
                    output.push_back(':');
                    append_canonical_json(members[index]->second, sort_keys,
                                          output);
                }
            }
            output.push_back('}');
            break;
    }
}

// `dictsort(case_sensitive=true)` over an object's own members, deepest
// values untouched (Python sorts only the level the filter sees).
void append_sorted_object(const JsonValue& value, std::string& output) {
    std::vector<const std::pair<std::string, JsonValue>*> members;
    members.reserve(value.members.size());
    for (const auto& member : value.members) {
        members.push_back(&member);
    }
    std::sort(members.begin(), members.end(),
              [](const auto* left, const auto* right) {
                  return compare_string_view(left->first, right->first) < 0;
              });
    output.push_back('{');
    for (std::size_t index = 0; index < members.size(); ++index) {
        if (index != 0U) output.push_back(',');
        append_json_string(output, members[index]->first);
        output.push_back(':');
        append_canonical_json(members[index]->second, /*sort_keys=*/false,
                              output);
    }
    output.push_back('}');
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
        append_canonical_json(parameters, /*sort_keys=*/true, output);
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
        output += python_float(number);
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
    return kEffortMap[static_cast<std::size_t>(effort)].name;
}

double inkling2_effort_value(const Inkling2Effort effort) noexcept {
    return kEffortMap[static_cast<std::size_t>(effort)].value;
}

ParseResult<Inkling2Effort> inkling2_effort_from_name(
    const std::string_view name) {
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
        if (*number < 0.0 || *number > 0.99) {
            result.errors.emplace_back(
                "reasoning_effort must be in [0.0, 0.99]");
            return result;
        }
        effort = *number;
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

    bool effort_emitted = false;
    for (const auto& message : messages) {
        if (!effort_emitted && message.role != ChatRole::System) {
            output += effort_block(effort);
            effort_emitted = true;
        }

        std::string header(role_token(message.role));
        if (message.role == ChatRole::Tool) {
            if (!message.name.empty()) {
                header += message.name;
            } else if (!message.tool_call_id.empty()) {
                // The template scans every prior assistant turn for the call
                // this result answers, appending each matching name; a
                // repeated id appends twice, exactly as written.
                for (const auto& previous : messages) {
                    if (previous.role != ChatRole::Assistant) continue;
                    for (const auto& call : previous.tool_calls) {
                        if (call.id == message.tool_call_id &&
                            !call.name.empty()) {
                            header += call.name;
                        }
                    }
                }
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
                append_sorted_object(arguments, output);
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
