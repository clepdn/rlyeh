#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata {

// A parsed JSON document for the few places that must inspect or re-serialize
// client JSON rather than skim it: tool schemas and tool-call arguments.
//
// Objects keep their members in source order, because a chat template renders
// them in that order. Numbers keep the literal text they were written with, so
// re-serializing never rounds a value the client sent.
struct JsonValue {
    enum class Kind : std::uint8_t { Null, Bool, Number, String, Array, Object };

    Kind kind{Kind::Null};
    bool boolean{};
    // String: the decoded UTF-8 text. Number: the literal as written.
    std::string text;
    std::vector<JsonValue> items;
    std::vector<std::pair<std::string, JsonValue>> members;

    // The value of `key` in an object, the last one when a key repeats (as
    // Python's json.loads keeps it). Null for a missing key or a non-object.
    [[nodiscard]] const JsonValue* find(std::string_view key) const noexcept;
};

// Parses exactly one JSON document; surrounding whitespace is allowed. Returns
// false with `error` set for malformed input or trailing data.
[[nodiscard]] bool parse_json(std::string_view text, JsonValue& value,
                              std::string& error);

// Compact JSON with no insignificant whitespace, for OpenAI wire fields.
[[nodiscard]] std::string dump_json(const JsonValue& value);

// The layout of Python's json.dumps(value, ensure_ascii=False): ", " and ": "
// separators, non-ASCII text unescaped, and numbers as Python prints the value
// json.loads would produce (1E2 becomes 100.0). This is what Jinja's `tojson`
// writes in the chat templates transformers renders.
[[nodiscard]] std::string dump_json_python(const JsonValue& value);

}  // namespace strata
