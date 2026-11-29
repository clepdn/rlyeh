#include "strata/app/openai_protocol.hpp"

#include "strata/app/cli.hpp"
#include "strata/platform/json_value.hpp"

#include "../platform/json_cursor.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <exception>
#include <limits>
#include <sstream>

namespace strata {
namespace {

bool decode_base64(std::string_view encoded, std::string& decoded) {
    static constexpr std::string_view alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (encoded.empty() || encoded.size() % 4U != 0U) return false;
    decoded.clear();
    decoded.reserve(encoded.size() / 4U * 3U);
    for (std::size_t offset = 0U; offset < encoded.size(); offset += 4U) {
        std::array<unsigned int, 4> values{};
        unsigned int padding = 0U;
        for (std::size_t index = 0U; index < 4U; ++index) {
            const char value = encoded[offset + index];
            if (value == '=') {
                if (index < 2U || offset + 4U != encoded.size()) return false;
                values[index] = 0U;
                ++padding;
            } else {
                const auto found = alphabet.find(value);
                if (found == std::string_view::npos || padding != 0U) return false;
                values[index] = static_cast<unsigned int>(found);
            }
        }
        if (padding > 2U) return false;
        const auto bits = (values[0] << 18U) | (values[1] << 12U) |
                          (values[2] << 6U) | values[3];
        decoded.push_back(static_cast<char>((bits >> 16U) & 0xffU));
        if (padding < 2U) decoded.push_back(static_cast<char>((bits >> 8U) & 0xffU));
        if (padding == 0U) decoded.push_back(static_cast<char>(bits & 0xffU));
    }
    return true;
}

bool parse_image_url(detail::JsonCursor& cursor, std::string& url) {
    if (cursor.peek() == '"') {
        url = cursor.parse_string();
        return true;
    }
    cursor.expect('{');
    while (!cursor.consume('}')) {
        const auto key = cursor.parse_string();
        cursor.expect(':');
        if (key == "url") url = cursor.parse_string();
        else cursor.skip_value();
        if (cursor.consume('}')) break;
        cursor.expect(',');
    }
    return !url.empty();
}

bool parse_content_part(detail::JsonCursor& cursor, ChatMessage& message,
                        std::string& error) {
    cursor.expect('{');
    std::string type;
    std::string text;
    std::string image_url;
    while (!cursor.consume('}')) {
        const auto key = cursor.parse_string();
        cursor.expect(':');
        if (key == "type") type = cursor.parse_string();
        else if (key == "text") text = cursor.parse_string();
        else if (key == "image_url") {
            if (!parse_image_url(cursor, image_url)) {
                error = "image_url requires a URL";
                return false;
            }
        }
        else cursor.skip_value();
        if (cursor.consume('}')) break;
        cursor.expect(',');
    }
    if (type == "text") {
        message.content += text;
        message.parts.push_back({ChatContentKind::Text, std::move(text), {}});
        return true;
    }
    if (type != "image_url") {
        error = "unsupported message content part";
        return false;
    }
    constexpr std::string_view prefix = "data:";
    const auto separator = image_url.find(";base64,");
    if (!image_url.starts_with(prefix) || separator == std::string::npos) {
        error = "image_url must be a base64 data URL";
        return false;
    }
    const auto mime = std::string_view(image_url).substr(
        prefix.size(), separator - prefix.size());
    if (mime != "image/png" && mime != "image/jpeg" && mime != "image/webp") {
        error = "image_url MIME type must be PNG, JPEG, or WebP";
        return false;
    }
    std::string decoded;
    if (!decode_base64(std::string_view(image_url).substr(separator + 8U), decoded)) {
        error = "image_url contains invalid base64";
        return false;
    }
    message.parts.push_back(
        {ChatContentKind::Image, std::move(decoded), std::string(mime)});
    return true;
}

// The exact bytes of the next value, captured before `skip_value` moves past
// it. Tool schemas travel to the model verbatim, so re-serializing them would
// change the prompt.
[[nodiscard]] std::string next_value_text(std::string_view json,
                                          detail::JsonCursor& cursor) {
    static_cast<void>(cursor.peek());
    const auto begin = cursor.offset();
    cursor.skip_value();
    return std::string(json.substr(begin, cursor.offset() - begin));
}

[[nodiscard]] bool parse_tool_function(std::string_view json,
                                       detail::JsonCursor& cursor,
                                       ChatTool& tool, std::string& error) {
    cursor.expect('{');
    bool has_name = false;
    while (!cursor.consume('}')) {
        const auto key = cursor.parse_string();
        cursor.expect(':');
        if (key == "name") {
            tool.name = cursor.parse_string();
            has_name = true;
        } else if (key == "description") {
            // OpenAI allows null for a function without a description.
            if (cursor.peek() == '"') tool.description = cursor.parse_string();
            else cursor.skip_value();
        } else if (key == "parameters") {
            if (cursor.peek() == 'n') {
                tool.parameters.clear();
                cursor.skip_value();
            } else {
                tool.parameters = next_value_text(json, cursor);
                JsonValue schema;
                std::string parse_error;
                if (!parse_json(tool.parameters, schema, parse_error)) {
                    error = "tool parameters are not valid JSON: " + parse_error;
                    return false;
                }
                if (schema.kind != JsonValue::Kind::Object) {
                    error = "tool parameters must be a JSON object";
                    return false;
                }
            }
        } else if (key == "strict") {
            if (cursor.peek() == 'n') cursor.skip_value();
            else tool.strict = cursor.parse_bool();
        } else {
            cursor.skip_value();
        }
        if (cursor.consume('}')) break;
        cursor.expect(',');
    }
    if (!has_name || tool.name.empty()) {
        error = "a tool function requires a non-empty name";
        return false;
    }
    return true;
}

[[nodiscard]] bool parse_tool(std::string_view json, detail::JsonCursor& cursor,
                              ChatTool& tool, std::string& error) {
    cursor.expect('{');
    std::string type;
    bool has_function = false;
    while (!cursor.consume('}')) {
        const auto key = cursor.parse_string();
        cursor.expect(':');
        if (key == "type") {
            type = cursor.parse_string();
        } else if (key == "function") {
            has_function = true;
            if (!parse_tool_function(json, cursor, tool, error)) return false;
        } else {
            cursor.skip_value();
        }
        if (cursor.consume('}')) break;
        cursor.expect(',');
    }
    if (!type.empty() && type != "function") {
        error = "tools[].type must be \"function\"";
        return false;
    }
    if (!has_function) {
        error = "a tool requires a function object";
        return false;
    }
    return true;
}

[[nodiscard]] bool parse_tool_choice(detail::JsonCursor& cursor,
                                     OpenAiChatRequest& request,
                                     std::string& error) {
    request.tool_choice = OpenAiToolChoice::Auto;
    request.chosen_tool.clear();
    if (cursor.peek() == 'n') {
        cursor.skip_value();
        return true;
    }
    if (cursor.peek() == '"') {
        const auto choice = cursor.parse_string();
        if (choice == "none") request.tool_choice = OpenAiToolChoice::None;
        else if (choice == "required") request.tool_choice = OpenAiToolChoice::Required;
        else if (choice != "auto") {
            error = "tool_choice must be auto, none, required, or a named function";
            return false;
        }
        return true;
    }
    cursor.expect('{');
    std::string type;
    while (!cursor.consume('}')) {
        const auto key = cursor.parse_string();
        cursor.expect(':');
        if (key == "type") {
            type = cursor.parse_string();
        } else if (key == "function") {
            cursor.expect('{');
            while (!cursor.consume('}')) {
                const auto field = cursor.parse_string();
                cursor.expect(':');
                if (field == "name") request.chosen_tool = cursor.parse_string();
                else cursor.skip_value();
                if (cursor.consume('}')) break;
                cursor.expect(',');
            }
        } else {
            cursor.skip_value();
        }
        if (cursor.consume('}')) break;
        cursor.expect(',');
    }
    if (type != "function" || request.chosen_tool.empty()) {
        error = "named tool_choice requires type=function and a function name";
        return false;
    }
    request.tool_choice = OpenAiToolChoice::Named;
    return true;
}

// Assistant calls echo back the arguments the model produced, which the chat
// template re-renders argument by argument. Accept both shapes an OpenAI
// client sends -- the JSON string the API returns, or an already-decoded
// object -- and keep the compact object text the model actually meant.
[[nodiscard]] bool parse_tool_call_function(std::string_view json,
                                            detail::JsonCursor& cursor,
                                            ChatToolCall& call,
                                            std::string& error) {
    cursor.expect('{');
    bool has_name = false;
    bool has_arguments = false;
    while (!cursor.consume('}')) {
        const auto key = cursor.parse_string();
        cursor.expect(':');
        if (key == "name") {
            call.name = cursor.parse_string();
            has_name = true;
        } else if (key == "arguments") {
            has_arguments = true;
            std::string text;
            if (cursor.peek() == '"') text = cursor.parse_string();
            else text = next_value_text(json, cursor);
            JsonValue parsed;
            std::string parse_error;
            if (!parse_json(text, parsed, parse_error) ||
                parsed.kind != JsonValue::Kind::Object) {
                error = "tool call arguments must be a JSON object";
                return false;
            }
            call.arguments = dump_json(parsed);
        } else {
            cursor.skip_value();
        }
        if (cursor.consume('}')) break;
        cursor.expect(',');
    }
    if (!has_name || call.name.empty()) {
        error = "a tool call requires a non-empty function name";
        return false;
    }
    if (!has_arguments) {
        error = "a tool call requires arguments";
        return false;
    }
    return true;
}

[[nodiscard]] bool parse_tool_call(std::string_view json,
                                   detail::JsonCursor& cursor,
                                   ChatToolCall& call, std::string& error) {
    cursor.expect('{');
    std::string type;
    bool has_function = false;
    while (!cursor.consume('}')) {
        const auto key = cursor.parse_string();
        cursor.expect(':');
        if (key == "id") {
            if (cursor.peek() == '"') call.id = cursor.parse_string();
            else cursor.skip_value();
        } else if (key == "type") {
            type = cursor.parse_string();
        } else if (key == "function") {
            has_function = true;
            if (!parse_tool_call_function(json, cursor, call, error)) return false;
        } else {
            cursor.skip_value();
        }
        if (cursor.consume('}')) break;
        cursor.expect(',');
    }
    if (!type.empty() && type != "function") {
        error = "tool_calls[].type must be \"function\"";
        return false;
    }
    if (!has_function) {
        error = "a tool call requires a function object";
        return false;
    }
    return true;
}

bool parse_message(std::string_view json, detail::JsonCursor& cursor,
                   ChatMessage& message, std::string& error) {
    cursor.expect('{');
    std::string role;
    bool has_role = false;
    bool has_content = false;
    bool has_tool_calls = false;
    while (!cursor.consume('}')) {
        const auto key = cursor.parse_string();
        cursor.expect(':');
        if (key == "role") {
            role = cursor.parse_string();
            has_role = true;
        } else if (key == "name") {
            message.name = cursor.parse_string();
        } else if (key == "content") {
            has_content = true;
            if (cursor.peek() == '"') {
                message.content = cursor.parse_string();
            } else if (cursor.peek() == '[') {
                cursor.expect('[');
                while (!cursor.consume(']')) {
                    if (!parse_content_part(cursor, message, error)) return false;
                    if (cursor.consume(']')) break;
                    cursor.expect(',');
                }
            } else {
                cursor.skip_value();
            }
        } else if (key == "reasoning_content") {
            if (cursor.peek() == '"') message.reasoning = cursor.parse_string();
            else cursor.skip_value();
        } else if (key == "tool_calls") {
            if (cursor.peek() == 'n') {
                cursor.skip_value();
            } else {
                cursor.expect('[');
                while (!cursor.consume(']')) {
                    ChatToolCall call;
                    if (!parse_tool_call(json, cursor, call, error)) return false;
                    message.tool_calls.push_back(std::move(call));
                    if (cursor.consume(']')) break;
                    cursor.expect(',');
                }
                has_tool_calls = !message.tool_calls.empty();
            }
        } else if (key == "tool_call_id") {
            if (cursor.peek() == '"') message.tool_call_id = cursor.parse_string();
            else cursor.skip_value();
        } else {
            cursor.skip_value();
        }
        if (cursor.consume('}')) break;
        cursor.expect(',');
    }
    if (!has_role) {
        error = "messages require a role";
        return false;
    }
    if (role == "system" || role == "developer") message.role = ChatRole::System;
    else if (role == "user") message.role = ChatRole::User;
    else if (role == "assistant") message.role = ChatRole::Assistant;
    else if (role == "tool") message.role = ChatRole::Tool;
    else {
        error = "unsupported message role";
        return false;
    }
    // An assistant turn that called a function has no text of its own; every
    // other role must say something, even if (for a tool result with no
    // output) that something is the empty string.
    if (!has_content &&
        !(message.role == ChatRole::Assistant && has_tool_calls)) {
        error = "messages require role and content";
        return false;
    }
    return true;
}

bool parse_stop(detail::JsonCursor& cursor, std::vector<std::string>& stop,
                std::string& error) {
    if (cursor.peek() == 'n') {
        cursor.skip_value();
        return true;
    }
    if (cursor.peek() == '"') {
        stop.push_back(cursor.parse_string());
    } else {
        cursor.expect('[');
        while (!cursor.consume(']')) {
            stop.push_back(cursor.parse_string());
            if (cursor.consume(']')) break;
            cursor.expect(',');
        }
    }
    if (stop.size() > 4U ||
        std::any_of(stop.begin(), stop.end(), [](const auto& value) {
            return value.empty();
        })) {
        error = "stop must contain one to four non-empty strings";
        return false;
    }
    return true;
}

// Sampler knobs beyond the OpenAI schema. Shared by the chat and completion
// parsers so a knob cannot reach one endpoint and not the other. `handled`
// reports whether the key belonged here at all.
bool parse_sampler_extension(std::string_view key, detail::JsonCursor& cursor,
                             SamplingOptions& sampling, bool& handled,
                             std::string& error) {
    handled = true;
    const auto bounded_u32 = [&cursor, &error](std::uint32_t& target,
                                               std::uint64_t limit,
                                               const char* name) {
        const auto value = cursor.parse_uint64();
        if (value > limit) {
            error = std::string(name) + " is out of range";
            return false;
        }
        target = static_cast<std::uint32_t>(value);
        return true;
    };
    if (key == "top_k") return bounded_u32(sampling.top_k, 1U << 20U, "top_k");
    if (key == "min_p") sampling.min_p = cursor.parse_number();
    else if (key == "typical_p") sampling.typical_p = cursor.parse_number();
    else if (key == "xtc_probability") sampling.xtc_probability = cursor.parse_number();
    else if (key == "xtc_threshold") sampling.xtc_threshold = cursor.parse_number();
    else if (key == "repetition_penalty") {
        sampling.repetition_penalty = cursor.parse_number();
    } else if (key == "penalty_window") {
        return bounded_u32(sampling.penalty_window, 1U << 24U, "penalty_window");
    } else if (key == "dry_multiplier") sampling.dry_multiplier = cursor.parse_number();
    else if (key == "dry_base") sampling.dry_base = cursor.parse_number();
    else if (key == "dry_allowed_length") {
        return bounded_u32(sampling.dry_allowed_length, 1U << 16U, "dry_allowed_length");
    } else if (key == "dry_window") {
        return bounded_u32(sampling.dry_window, 1U << 24U, "dry_window");
    } else if (key == "no_repeat_ngram") {
        return bounded_u32(sampling.no_repeat_ngram, 1U << 16U, "no_repeat_ngram");
    } else if (key == "future_entropy_candidates") {
        return bounded_u32(sampling.future_entropy_candidates, 64U,
                           "future_entropy_candidates");
    } else if (key == "future_entropy_top_n") {
        return bounded_u32(sampling.future_entropy_top_n, 1U << 20U,
                           "future_entropy_top_n");
    } else if (key == "alpha") sampling.future_entropy_alpha = cursor.parse_number();
    else if (key == "future_entropy_curve") {
        const auto curve = cursor.parse_string();
        if (curve == "article") {
            sampling.future_entropy_curve = FutureEntropyCurve::Article;
        } else if (curve == "crossfade") {
            sampling.future_entropy_curve = FutureEntropyCurve::Crossfade;
        } else {
            error = "future_entropy_curve is not a known curve";
            return false;
        }
    } else if (key == "alpha_wave_amplitude") {
        sampling.future_entropy_wave_amplitude = cursor.parse_number();
    } else if (key == "alpha_wave_period") {
        sampling.future_entropy_wave_period = cursor.parse_number();
    } else {
        handled = false;
    }
    return true;
}

// The HTTP surface caps temperature at the OpenAI-documented 2.0; every other
// range comes from the sampler's own validator.
bool validate_request_sampling(const SamplingOptions& sampling, std::string& error) {
    if (sampling.temperature > 2.0) {
        error = "invalid generation parameter range";
        return false;
    }
    std::string field;
    if (!validate_sampling_options(sampling, field)) {
        error = "invalid generation parameter range: " + field;
        return false;
    }
    return true;
}

bool parse_logit_bias(detail::JsonCursor& cursor, SamplingOptions& sampling,
                      std::string& error) {
    if (cursor.peek() == 'n') {
        cursor.skip_value();
        return true;
    }
    cursor.expect('{');
    while (!cursor.consume('}')) {
        const auto token_text = cursor.parse_string();
        cursor.expect(':');
        std::uint32_t token = 0U;
        const auto parsed = std::from_chars(
            token_text.data(), token_text.data() + token_text.size(), token);
        const double bias = cursor.parse_number();
        if (parsed.ec != std::errc{} ||
            parsed.ptr != token_text.data() + token_text.size() ||
            bias < -100.0 || bias > 100.0) {
            error = "logit_bias requires token-id keys and values within [-100, 100]";
            return false;
        }
        sampling.logit_bias.emplace_back(token, bias);
        if (cursor.consume('}')) break;
        cursor.expect(',');
    }
    return true;
}

// The template kwargs vLLM clients already send. Only the keys this server can
// honour are read; the rest are skipped rather than rejected, because a client
// that also talks to vLLM will send kwargs meant for other models and failing
// the request on an unknown one would break it for no gain.
[[nodiscard]] bool parse_chat_template_kwargs(detail::JsonCursor& cursor,
                                              OpenAiChatRequest& request) {
    if (cursor.peek() == 'n') {
        cursor.skip_value();
        return true;
    }
    cursor.expect('{');
    if (cursor.consume('}')) return true;
    for (;;) {
        const auto key = cursor.parse_string();
        cursor.expect(':');
        if (key == "reasoning_effort" && cursor.peek() == '"') {
            request.generation.reasoning_effort = cursor.parse_string();
        } else {
            cursor.skip_value();
        }
        if (cursor.consume('}')) return true;
        cursor.expect(',');
    }
}

bool parse_response_format(detail::JsonCursor& cursor, bool& json_object,
                           std::string& error) {
    cursor.expect('{');
    std::string type;
    while (!cursor.consume('}')) {
        const auto key = cursor.parse_string();
        cursor.expect(':');
        if (key == "type") type = cursor.parse_string();
        else cursor.skip_value();
        if (cursor.consume('}')) break;
        cursor.expect(',');
    }
    if (type != "text" && type != "json_object") {
        error = "response_format.type must be text or json_object";
        return false;
    }
    json_object = type == "json_object";
    return true;
}

}  // namespace

bool parse_openai_chat_request(
    std::string_view json, OpenAiChatRequest& request, std::string& error) {
    request = {};
    error.clear();
    if (json.size() > maximum_chat_request_bytes) {
        error = "request exceeds the 16 MiB limit";
        return false;
    }
    bool has_model = false;
    bool has_messages = false;
    try {
        detail::JsonCursor cursor(json);
        cursor.expect('{');
        while (!cursor.consume('}')) {
            const auto key = cursor.parse_string();
            cursor.expect(':');
            if (key == "model") {
                request.model = cursor.parse_string();
                has_model = true;
            } else if (key == "messages") {
                cursor.expect('[');
                while (!cursor.consume(']')) {
                    ChatMessage message;
                    if (!parse_message(json, cursor, message, error)) return false;
                    request.messages.push_back(std::move(message));
                    if (cursor.consume(']')) break;
                    cursor.expect(',');
                }
                has_messages = true;
            } else if (key == "temperature") {
                request.generation.sampling.temperature = cursor.parse_number();
                request.has_temperature = true;
            } else if (key == "top_p") {
                request.generation.sampling.top_p = cursor.parse_number();
                request.has_top_p = true;
            } else if (key == "n") {
                const auto value = cursor.parse_uint64();
                if (value > 16U) {
                    error = "n must be within [1, 16]";
                    return false;
                }
                request.n = static_cast<std::uint32_t>(value);
            } else if (key == "stream") {
                request.stream = cursor.parse_bool();
            } else if (key == "stop") {
                if (!parse_stop(cursor, request.generation.stop, error)) return false;
            } else if (key == "max_tokens" || key == "max_completion_tokens") {
                const auto value = cursor.parse_uint64();
                if (value > std::numeric_limits<std::uint32_t>::max()) {
                    error = "max_tokens is too large";
                    return false;
                }
                request.generation.maximum_new_tokens =
                    static_cast<std::uint32_t>(value);
                request.has_max_tokens = true;
            } else if (key == "presence_penalty") {
                request.generation.sampling.presence_penalty = cursor.parse_number();
            } else if (key == "frequency_penalty") {
                request.generation.sampling.frequency_penalty = cursor.parse_number();
            } else if (key == "logit_bias") {
                if (!parse_logit_bias(cursor, request.generation.sampling, error)) return false;
            } else if (key == "seed") {
                if (cursor.peek() == 'n') cursor.skip_value();
                else {
                    request.generation.sampling.seed = cursor.parse_uint64();
                    request.has_seed = true;
                }
            } else if (key == "reasoning_effort") {
                // OpenAI spells the budget at the top level; vLLM additionally
                // accepts it inside chat_template_kwargs. Both spellings land
                // here, and the model's runtime rejects a value its own
                // template would not honour.
                if (cursor.peek() == 'n') cursor.skip_value();
                else request.generation.reasoning_effort = cursor.parse_string();
            } else if (key == "chat_template_kwargs") {
                if (!parse_chat_template_kwargs(cursor, request)) return false;
            } else if (key == "include_reasoning") {
                request.include_reasoning = cursor.parse_bool();
            } else if (key == "user") {
                if (cursor.peek() == 'n') cursor.skip_value();
                else request.user = cursor.parse_string();
            } else if (key == "response_format") {
                if (!parse_response_format(cursor, request.json_object, error)) return false;
            } else if (key == "logprobs") {
                request.logprobs = cursor.parse_bool();
                request.generation.sampling.return_logprobs = request.logprobs;
            } else if (key == "top_logprobs") {
                const auto value = cursor.parse_uint64();
                if (value > 20U) {
                    error = "top_logprobs must be within [0, 20]";
                    return false;
                }
                request.generation.sampling.top_logprobs =
                    static_cast<std::uint32_t>(value);
            } else if (key == "tools") {
                if (cursor.peek() == 'n') {
                    cursor.skip_value();
                } else {
                    cursor.expect('[');
                    while (!cursor.consume(']')) {
                        ChatTool tool;
                        if (!parse_tool(json, cursor, tool, error)) return false;
                        const auto duplicate = std::any_of(
                            request.generation.tools.begin(),
                            request.generation.tools.end(),
                            [&](const ChatTool& existing) {
                                return existing.name == tool.name;
                            });
                        if (duplicate) {
                            error = "duplicate tool name: " + tool.name;
                            return false;
                        }
                        request.generation.tools.push_back(std::move(tool));
                        if (cursor.consume(']')) break;
                        cursor.expect(',');
                    }
                }
            } else if (key == "tool_choice") {
                if (!parse_tool_choice(cursor, request, error)) return false;
            } else if (key == "parallel_tool_calls") {
                if (cursor.peek() == 'n') cursor.skip_value();
                else request.parallel_tool_calls = cursor.parse_bool();
            } else {
                bool handled = false;
                if (!parse_sampler_extension(key, cursor,
                                             request.generation.sampling,
                                             handled, error)) {
                    return false;
                }
                if (!handled) cursor.skip_value();
            }
            if (cursor.consume('}')) break;
            cursor.expect(',');
        }
        if (!cursor.finished()) {
            error = "request has trailing JSON data";
            return false;
        }
    } catch (const std::exception& exception) {
        error = exception.what();
        return false;
    }
    if (!has_model || request.model.empty() || !has_messages) {
        error = "model and messages are required";
        return false;
    }
    if (request.tool_choice == OpenAiToolChoice::None) request.generation.tools.clear();
    if (request.requires_tool_call() && request.generation.tools.empty()) {
        error = "tool_choice requires at least one declared function";
        return false;
    }
    if (request.tool_choice == OpenAiToolChoice::Named &&
        std::none_of(request.generation.tools.begin(), request.generation.tools.end(),
                     [&](const ChatTool& tool) { return tool.name == request.chosen_tool; })) {
        error = "tool_choice names a function that is not declared in tools";
        return false;
    }
    if (request.json_object && !request.generation.tools.empty()) {
        // One turn cannot both answer with a JSON object and call a function:
        // the constrained answer and the call markup would compete for the
        // same bytes.
        error = "response_format json_object cannot be combined with tools";
        return false;
    }
    if (request.n == 0U || request.generation.maximum_new_tokens == 0U) {
        error = "invalid generation parameter range";
        return false;
    }
    if (!validate_request_sampling(request.generation.sampling, error)) return false;
    if (request.generation.sampling.top_logprobs != 0U && !request.logprobs) {
        error = "top_logprobs requires logprobs=true";
        return false;
    }
    if (!validate_chat_messages(request.messages, error)) return false;
    if (request.json_object) {
        request.messages.insert(request.messages.begin(),
            {ChatRole::System, "Return only one valid JSON object."});
    }
    return true;
}

bool prepare_openai_tools(ToolCallFormat format, OpenAiChatRequest& request,
                          std::string& error) {
    error.clear();
    const bool tool_history = std::any_of(request.messages.begin(), request.messages.end(),
        [](const ChatMessage& message) {
            return message.role == ChatRole::Tool || !message.tool_calls.empty();
        });
    if (format == ToolCallFormat::None &&
        (!request.generation.tools.empty() || tool_history)) {
        error = "tool calling is not supported by this loaded base model";
        return false;
    }
    if (!request.requires_tool_call()) return true;
    if (format != ToolCallFormat::NamedJson) {
        error = "required and named tool_choice are not supported by this loaded model";
        return false;
    }
    if (request.tool_choice == OpenAiToolChoice::Named) {
        std::erase_if(request.generation.tools,
            [&](const ChatTool& tool) { return tool.name != request.chosen_tool; });
    }
    // The template has no tool_choice field or constrained decoder. Give the
    // model a system instruction and reject outputs that do not follow it.
    const auto first_non_system = std::find_if(request.messages.begin(), request.messages.end(),
        [](const ChatMessage& message) { return message.role != ChatRole::System; });
    request.messages.insert(first_non_system, ChatMessage{ChatRole::System,
        "For your next turn, call at least one of the declared tools. "
        "Do not give a text answer instead of calling a tool."});
    return true;
}

bool parse_openai_completion_request(
    std::string_view json, OpenAiChatRequest& request, std::string& error) {
    request = {};
    error.clear();
    bool has_model = false;
    bool has_prompt = false;
    std::string prompt;
    try {
        detail::JsonCursor cursor(json);
        cursor.expect('{');
        while (!cursor.consume('}')) {
            const auto key = cursor.parse_string();
            cursor.expect(':');
            if (key == "model") {
                request.model = cursor.parse_string();
                has_model = true;
            } else if (key == "prompt") {
                prompt = cursor.parse_string();
                has_prompt = true;
            } else if (key == "temperature") {
                request.generation.sampling.temperature = cursor.parse_number();
                request.has_temperature = true;
            } else if (key == "top_p") {
                request.generation.sampling.top_p = cursor.parse_number();
                request.has_top_p = true;
            } else if (key == "n") {
                const auto value = cursor.parse_uint64();
                if (value > 16U) {
                    error = "n must be within [1, 16]";
                    return false;
                }
                request.n = static_cast<std::uint32_t>(value);
            } else if (key == "stream") {
                request.stream = cursor.parse_bool();
            } else if (key == "stop") {
                if (!parse_stop(cursor, request.generation.stop, error)) return false;
            } else if (key == "max_tokens") {
                const auto value = cursor.parse_uint64();
                if (value > std::numeric_limits<std::uint32_t>::max()) {
                    error = "max_tokens is too large";
                    return false;
                }
                request.generation.maximum_new_tokens = static_cast<std::uint32_t>(value);
                request.has_max_tokens = true;
            } else if (key == "presence_penalty") {
                request.generation.sampling.presence_penalty = cursor.parse_number();
            } else if (key == "frequency_penalty") {
                request.generation.sampling.frequency_penalty = cursor.parse_number();
            } else if (key == "logit_bias") {
                if (!parse_logit_bias(cursor, request.generation.sampling, error)) return false;
            } else if (key == "seed") {
                if (cursor.peek() == 'n') cursor.skip_value();
                else {
                    request.generation.sampling.seed = cursor.parse_uint64();
                    request.has_seed = true;
                }
            } else if (key == "user") {
                if (cursor.peek() == 'n') cursor.skip_value();
                else request.user = cursor.parse_string();
            } else if (key == "logprobs") {
                const auto count = cursor.parse_uint64();
                if (count > 20U) {
                    error = "logprobs must be within [0, 20]";
                    return false;
                }
                request.logprobs = count != 0U;
                request.generation.sampling.return_logprobs = request.logprobs;
                request.generation.sampling.top_logprobs =
                    static_cast<std::uint32_t>(count);
            } else {
                bool handled = false;
                if (!parse_sampler_extension(key, cursor,
                                             request.generation.sampling,
                                             handled, error)) {
                    return false;
                }
                if (!handled) cursor.skip_value();
            }
            if (cursor.consume('}')) break;
            cursor.expect(',');
        }
        if (!cursor.finished()) {
            error = "request has trailing JSON data";
            return false;
        }
    } catch (const std::exception& exception) {
        error = exception.what();
        return false;
    }
    if (!has_model || request.model.empty() || !has_prompt || prompt.empty()) {
        error = "model and a non-empty string prompt are required";
        return false;
    }
    if (request.n == 0U || request.n > 16U ||
        request.generation.maximum_new_tokens == 0U) {
        error = "invalid generation parameter range";
        return false;
    }
    if (!validate_request_sampling(request.generation.sampling, error)) return false;
    request.messages.push_back({ChatRole::User, std::move(prompt)});
    return true;
}

bool parse_openai_tokenize_request(
    std::string_view json, std::string& model, std::string& text,
    std::string& error) {
    model.clear();
    text.clear();
    error.clear();
    try {
        detail::JsonCursor cursor(json);
        cursor.expect('{');
        while (!cursor.consume('}')) {
            const auto key = cursor.parse_string();
            cursor.expect(':');
            if (key == "model") model = cursor.parse_string();
            else if (key == "text" || key == "prompt") text = cursor.parse_string();
            else cursor.skip_value();
            if (cursor.consume('}')) break;
            cursor.expect(',');
        }
        if (!cursor.finished()) throw detail::JsonError(cursor.offset(), "trailing data");
    } catch (const std::exception& exception) {
        error = exception.what();
        return false;
    }
    if (model.empty() || text.empty()) {
        error = "model and non-empty text are required";
        return false;
    }
    return true;
}

bool parse_openai_model_field(
    std::string_view json, std::string& model, std::string& error) {
    model.clear();
    error.clear();
    if (json.size() > maximum_chat_request_bytes) {
        error = "request exceeds the 16 MiB limit";
        return false;
    }
    bool found = false;
    try {
        detail::JsonCursor cursor(json);
        cursor.expect('{');
        while (!cursor.consume('}')) {
            const auto key = cursor.parse_string();
            cursor.expect(':');
            if (key == "model") {
                if (found) {
                    error = "model must appear exactly once";
                    return false;
                }
                model = cursor.parse_string();
                found = true;
            } else {
                cursor.skip_value();
            }
            if (cursor.consume('}')) break;
            cursor.expect(',');
        }
        if (!cursor.finished()) {
            error = "request has trailing JSON data";
            return false;
        }
    } catch (const std::exception& exception) {
        error = exception.what();
        return false;
    }
    if (!found || model.empty()) {
        error = "model is required";
        return false;
    }
    return true;
}

bool is_json_object(std::string_view json) noexcept {
    try {
        detail::JsonCursor cursor(json);
        if (cursor.peek() != '{') return false;
        cursor.skip_value();
        return cursor.finished();
    } catch (...) {
        return false;
    }
}

std::string render_openai_usage(std::uint64_t prompt_tokens,
                                std::uint64_t completion_tokens,
                                std::uint64_t cached_tokens) {
    std::ostringstream output;
    output << "{\"prompt_tokens\":" << prompt_tokens
           << ",\"completion_tokens\":" << completion_tokens
           << ",\"total_tokens\":" << prompt_tokens + completion_tokens
           << ",\"prompt_tokens_details\":{\"cached_tokens\":"
           << cached_tokens << "}}";
    return output.str();
}

std::string render_openai_timings(const GenerationMetrics& metrics) {
    std::ostringstream output;
    const double prompt_per_token_ms = metrics.prefill_tokens == 0U
        ? 0.0 : metrics.prefill_seconds * 1000.0 / static_cast<double>(metrics.prefill_tokens);
    const double predicted_per_token_ms = metrics.decode_tokens == 0U
        ? 0.0 : metrics.decode_seconds * 1000.0 / static_cast<double>(metrics.decode_tokens);
    const double prompt_per_second = metrics.prefill_seconds > 0.0
        ? static_cast<double>(metrics.prefill_tokens) / metrics.prefill_seconds : 0.0;
    const double predicted_per_second = metrics.decode_seconds > 0.0
        ? static_cast<double>(metrics.decode_tokens) / metrics.decode_seconds : 0.0;
    output << "{\"prompt_n\":" << metrics.prefill_tokens
           << ",\"prompt_ms\":" << metrics.prefill_seconds * 1000.0
           << ",\"prompt_per_token_ms\":" << prompt_per_token_ms
           << ",\"prompt_per_second\":" << prompt_per_second
           << ",\"predicted_n\":" << metrics.decode_tokens
           << ",\"predicted_ms\":" << metrics.decode_seconds * 1000.0
           << ",\"predicted_per_token_ms\":" << predicted_per_token_ms
           << ",\"predicted_per_second\":" << predicted_per_second
           << ",\"cache_n\":" << metrics.reused_prompt_tokens.value_or(0U) << '}';
    return output.str();
}


namespace {

// Longest suffix of `text` that is a proper prefix of `tag`. Those bytes could
// still turn into the delimiter once more text arrives, so they are held back.
[[nodiscard]] std::size_t held_prefix(std::string_view text,
                                      std::string_view tag) noexcept {
    const auto most = std::min(text.size(), tag.size() - 1U);
    for (std::size_t length = most; length != 0U; --length) {
        if (text.substr(text.size() - length) == tag.substr(0U, length)) {
            return length;
        }
    }
    return 0U;
}

}  // namespace

ReasoningSplitter::ReasoningSplitter(const ReasoningFormat& format) noexcept
    : open_(format.open == nullptr ? std::string_view{} : format.open),
      close_(format.close == nullptr ? std::string_view{} : format.close),
      reasoning_(format.splits_reasoning() && format.opened_by_prompt),
      done_(!format.splits_reasoning()) {
    // A format that opens its own block but names no opening tag has no way to
    // find one, so it is treated as carrying no reasoning at all.
    if (!done_ && !reasoning_ && open_.empty()) done_ = true;
}

ReasoningSplitter::Delta ReasoningSplitter::consume(std::string_view piece) {
    Delta delta;
    if (done_) {
        delta.content.assign(piece);
        return delta;
    }
    pending_.append(piece);
    for (;;) {
        const auto target = reasoning_ ? close_ : open_;
        const auto found = pending_.find(target);
        if (found != std::string::npos) {
            auto& sink = reasoning_ ? delta.reasoning : delta.content;
            sink.append(pending_, 0U, found);
            pending_.erase(0U, found + target.size());
            if (reasoning_) {
                // One block per generation: everything after it is answer, and
                // the answer may legitimately contain a tag's literal text.
                reasoning_ = false;
                done_ = true;
                delta.content.append(pending_);
                pending_.clear();
                return delta;
            }
            reasoning_ = true;
            continue;
        }
        const auto held = held_prefix(pending_, target);
        auto& sink = reasoning_ ? delta.reasoning : delta.content;
        sink.append(pending_, 0U, pending_.size() - held);
        pending_.erase(0U, pending_.size() - held);
        return delta;
    }
}

ReasoningSplitter::Delta ReasoningSplitter::finish() {
    Delta delta;
    if (pending_.empty()) return delta;
    // The stream stopped inside what might have been a delimiter. Those bytes
    // are real output and belong to whichever side was open.
    (reasoning_ ? delta.reasoning : delta.content).append(pending_);
    pending_.clear();
    return delta;
}

ReasoningSplitter::Delta split_reasoning(const ReasoningFormat& format,
                                         std::string_view text) {
    ReasoningSplitter splitter(format);
    auto delta = splitter.consume(text);
    auto tail = splitter.finish();
    delta.reasoning += tail.reasoning;
    delta.content += tail.content;
    return delta;
}

namespace {

constexpr std::string_view kToolOpen = "<tool_call>";
constexpr std::string_view kToolClose = "</tool_call>";
constexpr std::string_view kKeyOpen = "<arg_key>";
constexpr std::string_view kKeyClose = "</arg_key>";
constexpr std::string_view kValueOpen = "<arg_value>";
constexpr std::string_view kValueClose = "</arg_value>";

[[nodiscard]] bool is_space(char value) noexcept {
    return std::isspace(static_cast<unsigned char>(value)) != 0;
}

[[nodiscard]] std::string_view trim_space(std::string_view text) noexcept {
    while (!text.empty() && is_space(text.front())) text.remove_prefix(1U);
    while (!text.empty() && is_space(text.back())) text.remove_suffix(1U);
    return text;
}

// True when `text` could still grow into `tag`, which is why those bytes are
// held back instead of emitted.
[[nodiscard]] bool proper_prefix(std::string_view text,
                                 std::string_view tag) noexcept {
    return text.size() < tag.size() && tag.starts_with(text);
}

// The type SGLang's reference parser infers for an argument schema, which is
// what decides whether a value is the raw text between its tags or JSON.
// Mirrors `infer_type_from_json_schema` case for case.
[[nodiscard]] std::string infer_schema_type(const JsonValue& schema) {
    if (schema.kind != JsonValue::Kind::Object) return {};
    if (const auto* type = schema.find("type"); type != nullptr) {
        if (type->kind == JsonValue::Kind::String) return type->text;
        if (type->kind == JsonValue::Kind::Array && !type->items.empty()) {
            // A type array means the value may be any of them; string wins
            // because it is the only one the template writes unquoted.
            for (const auto& item : type->items) {
                if (item.kind == JsonValue::Kind::String && item.text != "null") {
                    return item.text;
                }
            }
            return "string";
        }
    }
    const auto usable_choices = [](const JsonValue* choices) {
        return choices != nullptr && choices->kind == JsonValue::Kind::Array &&
               !choices->items.empty();
    };
    const JsonValue* choices = schema.find("anyOf");
    if (!usable_choices(choices)) {
        const auto* single = schema.find("oneOf");
        if (single != nullptr && single->kind == JsonValue::Kind::Array) {
            choices = single;
        } else {
            choices = nullptr;
        }
    }
    if (usable_choices(choices)) {
        std::vector<std::string> types;
        for (const auto& choice : choices->items) {
            auto inferred = infer_schema_type(choice);
            if (!inferred.empty()) types.push_back(std::move(inferred));
        }
        if (!types.empty()) {
            const auto uniform = std::all_of(
                types.begin(), types.end(),
                [&](const std::string& candidate) { return candidate == types.front(); });
            if (uniform) return types.front();
            if (std::find(types.begin(), types.end(), "string") != types.end()) {
                return "string";
            }
            return types.front();
        }
    }
    if (const auto* values = schema.find("enum");
        values != nullptr && values->kind == JsonValue::Kind::Array) {
        if (values->items.empty()) return "string";
        const auto type_of = [](const JsonValue& value) -> std::string {
            switch (value.kind) {
                case JsonValue::Kind::Null: return "null";
                case JsonValue::Kind::Bool: return "boolean";
                case JsonValue::Kind::Number:
                    // json.loads makes 1 an int and 1.0 or 1e2 a float.
                    return value.text.find_first_of(".eE") == std::string::npos
                               ? "integer" : "number";
                case JsonValue::Kind::String: return "string";
                case JsonValue::Kind::Array: return "array";
                case JsonValue::Kind::Object: return "object";
            }
            return "string";
        };
        std::string uniform;
        bool mixed = false;
        for (const auto& item : values->items) {
            const auto current = type_of(item);
            if (uniform.empty()) uniform = current;
            else if (uniform != current) mixed = true;
        }
        return mixed ? "string" : uniform;
    }
    if (const auto* all = schema.find("allOf");
        all != nullptr && all->kind == JsonValue::Kind::Array) {
        for (const auto& sub : all->items) {
            const auto inferred = infer_schema_type(sub);
            if (!inferred.empty() && inferred != "string") return inferred;
        }
        return "string";
    }
    if (schema.find("properties") != nullptr) return "object";
    if (schema.find("items") != nullptr) return "array";
    return {};
}

}  // namespace

ToolCallParser::ToolCallParser(std::span<const ChatTool> tools,
                               std::string id_prefix, bool whole_text,
                               ToolCallFormat format)
    : id_prefix_(std::move(id_prefix)), whole_text_(whole_text), format_(format) {
    tools_.reserve(tools.size());
    for (const auto& tool : tools) {
        tools_.push_back({tool.name, tool.parameters});
    }
}

bool ToolCallParser::known_tool(std::string_view name) const noexcept {
    return std::any_of(tools_.begin(), tools_.end(), [&](const Tool& tool) {
        return tool.name == name;
    });
}

bool ToolCallParser::string_argument(std::string_view tool,
                                     std::string_view key) const {
    const auto found = std::find_if(
        tools_.begin(), tools_.end(),
        [&](const Tool& candidate) { return candidate.name == tool; });
    if (found == tools_.end() || found->parameters.empty()) return false;
    JsonValue parameters;
    std::string error;
    if (!parse_json(found->parameters, parameters, error)) return false;
    const auto* properties = parameters.find("properties");
    if (properties == nullptr ||
        properties->kind != JsonValue::Kind::Object) {
        return false;
    }
    const auto* argument = properties->find(key);
    if (argument == nullptr || argument->kind != JsonValue::Kind::Object) {
        return false;
    }
    return infer_schema_type(*argument) == "string";
}

ToolCallParser::Delta ToolCallParser::consume(std::string_view piece) {
    Delta delta;
    if (format_ == ToolCallFormat::None) {
        delta.content = piece;
        return delta;
    }
    pending_.append(piece);
    if (format_ == ToolCallFormat::NamedJson) process_named_json(delta);
    else process(delta);
    return delta;
}

void ToolCallParser::emit(Delta& delta, std::string_view text) {
    if (text.empty()) return;
    delta.arguments.push_back(
        {static_cast<std::uint32_t>(calls_.size()), std::string(text)});
    open_.arguments.append(text);
}

void ToolCallParser::start_value(Delta& delta) {
    value_.clear();
    // Fixed when the value opens, so every fragment of one value agrees on
    // whether it is a string.
    string_value_ = string_argument(open_.name, key_);
    if (string_value_) {
        std::string fragment;
        fragment += first_argument_ ? '{' : ',';
        first_argument_ = false;
        fragment += '"';
        fragment += cli::json_escape(key_);
        fragment += "\":\"";
        emit(delta, fragment);
    }
    state_ = State::Value;
}

void ToolCallParser::close_call(Delta& delta) {
    // The closing brace is the last argument fragment, so a streamed call is
    // complete the moment the client receives it.
    emit(delta, first_argument_ ? "{}" : "}");
    calls_.push_back(std::move(open_));
    open_ = ChatToolCall{};
    ++delta.completed_calls;
    first_argument_ = true;
    expecting_value_ = false;
    string_value_ = false;
    key_.clear();
    state_ = State::Scan;
    whitespace_after_call_ = true;
    if (whole_text_) raw_.clear();
}

void ToolCallParser::process(Delta& delta) {
    for (;;) {
        switch (state_) {
            case State::Scan: {
                if (whitespace_after_call_) {
                    // Text between or after calls is dropped when it is only
                    // whitespace; the first real character is content.
                    std::size_t skip = 0U;
                    while (skip < pending_.size() && is_space(pending_[skip])) {
                        ++skip;
                    }
                    pending_.erase(0U, skip);
                    if (pending_.empty()) return;
                    whitespace_after_call_ = false;
                }
                const auto found = pending_.find(kToolOpen);
                if (found != std::string::npos) {
                    if (found != 0U) delta.content.append(pending_, 0U, found);
                    pending_.erase(0U, found + kToolOpen.size());
                    if (whole_text_) raw_.assign(kToolOpen);
                    state_ = State::Name;
                    continue;
                }
                const auto held = held_prefix(pending_, kToolOpen);
                if (pending_.size() > held) {
                    delta.content.append(pending_, 0U, pending_.size() - held);
                }
                pending_.erase(0U, pending_.size() - held);
                return;
            }
            case State::Unparsed: {
                const auto found = pending_.find(kToolClose);
                if (found != std::string::npos) {
                    delta.content.append(pending_, 0U,
                                         found + kToolClose.size());
                    pending_.erase(0U, found + kToolClose.size());
                    state_ = State::Scan;
                    continue;
                }
                const auto held = held_prefix(pending_, kToolClose);
                if (pending_.size() > held) {
                    delta.content.append(pending_, 0U, pending_.size() - held);
                }
                pending_.erase(0U, pending_.size() - held);
                return;
            }
            case State::Name: {
                const auto key_at = pending_.find(kKeyOpen);
                const auto close_at = pending_.find(kToolClose);
                if (key_at == std::string::npos &&
                    close_at == std::string::npos) {
                    // The name is not complete yet, and an unknown name must be
                    // replayed verbatim, so nothing can be emitted.
                    return;
                }
                const auto key_first =
                    key_at != std::string::npos &&
                    (close_at == std::string::npos || key_at < close_at);
                const auto at = key_first ? key_at : close_at;
                const auto tag = key_first ? kKeyOpen : kToolClose;
                const auto name =
                    trim_space(std::string_view(pending_).substr(0U, at));
                if (!known_tool(name)) {
                    // Markup for a function this request did not offer is not
                    // a call. SGLang drops it; keeping it visible loses
                    // nothing and shows what the model actually wrote.
                    delta.content.append(kToolOpen);
                    delta.content.append(pending_, 0U, at + tag.size());
                    pending_.erase(0U, at + tag.size());
                    if (whole_text_) raw_.clear();
                    state_ = key_first ? State::Unparsed : State::Scan;
                    continue;
                }
                open_ = ChatToolCall{};
                open_.id = id_prefix_ + std::to_string(calls_.size());
                open_.name.assign(name);
                first_argument_ = true;
                delta.starts.push_back(
                    {static_cast<std::uint32_t>(calls_.size()),
                     open_.id, open_.name});
                keep_raw(std::string_view(pending_).substr(0U, at + tag.size()));
                pending_.erase(0U, at + tag.size());
                key_.clear();
                if (key_first) {
                    state_ = State::Key;
                } else {
                    close_call(delta);
                }
                continue;
            }
            case State::Key: {
                const auto found = pending_.find(kKeyClose);
                if (found == std::string::npos) return;
                key_.assign(
                    trim_space(std::string_view(pending_).substr(0U, found)));
                keep_raw(std::string_view(pending_).substr(
                    0U, found + kKeyClose.size()));
                pending_.erase(0U, found + kKeyClose.size());
                expecting_value_ = true;
                state_ = State::Between;
                continue;
            }
            case State::Between: {
                const auto open_tag = expecting_value_ ? kValueOpen : kKeyOpen;
                if (pending_.starts_with(open_tag)) {
                    pending_.erase(0U, open_tag.size());
                    keep_raw(open_tag);
                    if (expecting_value_) start_value(delta);
                    else state_ = State::Key;
                    continue;
                }
                if (pending_.starts_with(kToolClose)) {
                    pending_.erase(0U, kToolClose.size());
                    keep_raw(kToolClose);
                    close_call(delta);
                    continue;
                }
                if (proper_prefix(pending_, open_tag) ||
                    proper_prefix(pending_, kToolClose)) {
                    return;
                }
                // Anything else inside a call is markup the format does not
                // define; skip it rather than turn it into an argument.
                keep_raw(pending_.substr(0U, 1U));
                pending_.erase(0U, 1U);
                continue;
            }
            case State::Value: {
                if (!string_value_) {
                    value_.append(pending_);
                    pending_.clear();
                    const auto found = value_.find(kValueClose);
                    if (found == std::string::npos) return;
                    const auto text = trim_space(
                        std::string_view(value_).substr(0U, found));
                    const auto remainder = std::string_view(value_).substr(
                        found + kValueClose.size());
                    JsonValue parsed;
                    std::string error;
                    std::string rendered;
                    if (!text.empty() && parse_json(text, parsed, error)) {
                        rendered = dump_json(parsed);
                    } else {
                        // Not JSON, so the value is the text the model wrote.
                        rendered = '"' + cli::json_escape(text) + '"';
                    }
                    std::string fragment;
                    fragment += first_argument_ ? '{' : ',';
                    first_argument_ = false;
                    fragment += '"';
                    fragment += cli::json_escape(key_);
                    fragment += "\":";
                    fragment += rendered;
                    emit(delta, fragment);
                    keep_raw(std::string_view(value_).substr(0U, found));
                    keep_raw(kValueClose);
                    pending_.assign(remainder);
                    value_.clear();
                    expecting_value_ = false;
                    state_ = State::Between;
                    continue;
                }
                const auto found = pending_.find(kValueClose);
                if (found != std::string::npos) {
                    if (found != 0U) {
                        const auto chunk =
                            std::string_view(pending_).substr(0U, found);
                        emit(delta, cli::json_escape(chunk));
                        keep_raw(chunk);
                    }
                    keep_raw(kValueClose);
                    pending_.erase(0U, found + kValueClose.size());
                    emit(delta, "\"");
                    expecting_value_ = false;
                    state_ = State::Between;
                    continue;
                }
                const auto held = held_prefix(pending_, kValueClose);
                if (pending_.size() > held) {
                    const auto chunk = std::string_view(pending_).substr(
                        0U, pending_.size() - held);
                    emit(delta, cli::json_escape(chunk));
                    keep_raw(chunk);
                    pending_.erase(0U, chunk.size());
                }
                return;
            }
        }
    }
}

ToolCallParser::Delta ToolCallParser::finish() {
    if (format_ == ToolCallFormat::NamedJson) return finish_named_json();
    Delta delta;
    switch (state_) {
        case State::Scan:
        case State::Unparsed:
            delta.content.append(pending_);
            break;
        case State::Name:
            // The opening tag was consumed at the transition, and the call
            // never started: the answer wrote this text, so it stays text.
            delta.content.append(kToolOpen);
            delta.content.append(pending_);
            break;
        case State::Key:
        case State::Between:
        case State::Value:
            if (whole_text_) {
                raw_.append(pending_);
                raw_.append(value_);
                delta.content.append(raw_);
            }
            // Streaming: the call's deltas are already on the wire. Its held
            // bytes belong to an incomplete call, not to the answer text.
            break;
    }
    pending_.clear();
    value_.clear();
    raw_.clear();
    key_.clear();
    open_ = ChatToolCall{};
    state_ = State::Scan;
    expecting_value_ = false;
    string_value_ = false;
    first_argument_ = true;
    whitespace_after_call_ = false;
    return delta;
}

}  // namespace strata
