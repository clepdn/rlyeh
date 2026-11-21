#include "strata/app/openai_protocol.hpp"

#include "strata/platform/json_value.hpp"

#include "../platform/json_cursor.hpp"

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>

namespace strata {
namespace {

constexpr std::string_view model = "<|message_model|>";
constexpr std::string_view invoke = "<|content_invoke_tool_json|>";
constexpr std::string_view text = "<|content_text|>";
constexpr std::string_view end = "<|end_message|>";

// The JSON envelope repeats the function name in the header. Read only the
// envelope here; `args` may not be JSON, and must keep its original bytes.
[[nodiscard]] std::size_t arguments_offset(std::string_view body,
                                           std::string_view expected_name) {
    try {
        detail::JsonCursor cursor(body);
        cursor.expect('{');
        if (cursor.parse_string() != "name") return std::string_view::npos;
        cursor.expect(':');
        if (cursor.parse_string() != expected_name) return std::string_view::npos;
        cursor.expect(',');
        if (cursor.parse_string() != "args") return std::string_view::npos;
        cursor.expect(':');
        return cursor.offset();
    } catch (const detail::JsonError&) {
        return std::string_view::npos;
    }
}

}  // namespace

void ToolCallParser::append_raw_named_frame(std::string& content) const {
    content.append(model).append(frame_name_).append(invoke).append(raw_);
}

void ToolCallParser::close_named_json(Delta& delta) {
    const auto offset = known_tool(frame_name_) ? arguments_offset(raw_, frame_name_)
                                                : std::string_view::npos;
    if (offset == std::string_view::npos) {
        append_raw_named_frame(delta.content);
        delta.content.append(end);
        return;
    }

    const auto last = raw_.find_last_not_of(" \t\r\n");
    const bool closed_wrapper = last != std::string::npos && last >= offset && raw_[last] == '}';
    const auto suffix = std::string_view(raw_).substr(offset);
    auto args = closed_wrapper ? suffix.substr(0, last - offset) : suffix;
    JsonValue parsed;
    std::string error;
    const bool valid = closed_wrapper && parse_json(args, parsed, error);
    if (!valid || parsed.kind != JsonValue::Kind::Object) {
        // If the whole suffix is a JSON value, the final brace belonged to
        // the arguments. Keep it when the model omitted the wrapper's brace.
        if (closed_wrapper && !valid && parse_json(suffix, parsed, error)) args = suffix;
        ++delta.invalid_arguments;
    }
    const auto index = static_cast<std::uint32_t>(calls_.size());
    auto id = id_prefix_ + std::to_string(index);
    delta.starts.push_back({index, id, frame_name_});
    if (!args.empty()) delta.arguments.push_back({index, std::string(args)});
    calls_.push_back({std::move(id), std::move(frame_name_), std::string(args)});
    ++delta.completed_calls;
}

void ToolCallParser::process_named_json(Delta& delta) {
    // The control tokens are delimiters. Move handled bytes in one pass and
    // retain only a partial delimiter in pending_, never rescan a growing
    // argument buffer as the model writes more tokens.
    std::string_view rest(pending_);
    while (!rest.empty()) {
        if (named_state_ == NamedState::Body) {
            const auto closed = rest.find(end);
            const auto restarted = rest.find(model);
            const auto next = std::min(closed, restarted);
            if (next != std::string_view::npos) {
                raw_.append(rest.substr(0, next));
                rest.remove_prefix(next);
                if (next == closed) {
                    close_named_json(delta);
                    rest.remove_prefix(end.size());
                } else {
                    // A new model message can recover from a dropped close.
                    append_raw_named_frame(delta.content);
                }
                raw_.clear();
                frame_name_.clear();
                named_state_ = NamedState::Scan;
                continue;
            }
            std::size_t held = std::min(rest.size(), std::max(end.size(), model.size()) - 1);
            while (held != 0 && !end.starts_with(rest.substr(rest.size() - held)) &&
                   !model.starts_with(rest.substr(rest.size() - held))) --held;
            raw_.append(rest.substr(0, rest.size() - held));
            rest.remove_prefix(rest.size() - held);
            break;
        }

        const auto next = rest.find('<');
        const auto plain = rest.substr(0, next);
        (named_state_ == NamedState::Header ? raw_ : delta.content).append(plain);
        rest.remove_prefix(plain.size());
        if (rest.empty()) break;
        if (named_state_ == NamedState::Header) {
            if (rest.starts_with(invoke)) {
                frame_name_.swap(raw_);
                rest.remove_prefix(invoke.size());
                named_state_ = NamedState::Body;
                continue;
            }
            if (invoke.starts_with(rest)) break;
            // A normal answer has an empty header and a content_text marker.
            // A stripped thinking block may leave back-to-back model labels.
            delta.content.append(raw_);
            raw_.clear();
            named_state_ = NamedState::Scan;
        }
        if (rest.starts_with(model)) {
            rest.remove_prefix(model.size());
            named_state_ = NamedState::Header;
        } else if (rest.starts_with(text)) {
            rest.remove_prefix(text.size());
        } else if (rest.starts_with(end)) {
            rest.remove_prefix(end.size());
        } else if (model.starts_with(rest) || text.starts_with(rest) || end.starts_with(rest)) {
            break;
        } else {
            delta.content.push_back(rest.front());
            rest.remove_prefix(1);
        }
    }
    pending_.erase(0, pending_.size() - rest.size());
}

ToolCallParser::Delta ToolCallParser::finish_named_json() {
    Delta delta;
    if (named_state_ == NamedState::Body) append_raw_named_frame(delta.content);
    else if (named_state_ == NamedState::Header) delta.content.append(raw_);
    delta.content.append(pending_);
    pending_.clear();
    raw_.clear();
    frame_name_.clear();
    named_state_ = NamedState::Scan;
    return delta;
}

}  // namespace strata
