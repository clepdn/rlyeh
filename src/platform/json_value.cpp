#include "strata/platform/json_value.hpp"

#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <string>

namespace strata {
namespace {

// A hostile body can nest containers as deep as it likes; 512 is far beyond
// any tool schema and keeps the recursive descent within a small stack.
constexpr std::size_t kMaximumDepth = 512U;

[[nodiscard]] int hex_digit(char value) {
    if (value >= '0' && value <= '9') return value - '0';
    if (value >= 'a' && value <= 'f') return value - 'a' + 10;
    if (value >= 'A' && value <= 'F') return value - 'A' + 10;
    return -1;
}

void append_utf8(std::string& output, std::uint32_t codepoint) {
    if (codepoint <= 0x7FU) {
        output.push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7FFU) {
        output.push_back(static_cast<char>(0xC0U | (codepoint >> 6U)));
        output.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    } else if (codepoint <= 0xFFFFU) {
        output.push_back(static_cast<char>(0xE0U | (codepoint >> 12U)));
        output.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
        output.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    } else {
        output.push_back(static_cast<char>(0xF0U | (codepoint >> 18U)));
        output.push_back(static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3FU)));
        output.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
        output.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    }
}

class Parser {
public:
    explicit Parser(std::string_view text) : text_(text) {}

    [[nodiscard]] bool parse(JsonValue& value) {
        skip_whitespace();
        if (!parse_value(0U, value)) return false;
        skip_whitespace();
        if (offset_ != text_.size()) return fail("trailing data");
        return true;
    }

    [[nodiscard]] const std::string& error() const noexcept { return error_; }

private:
    [[nodiscard]] bool fail(std::string message) {
        error_ = "JSON byte " + std::to_string(offset_) + ": " + std::move(message);
        return false;
    }

    void skip_whitespace() noexcept {
        while (offset_ < text_.size()) {
            const char value = text_[offset_];
            if (value != ' ' && value != '\t' && value != '\n' && value != '\r') return;
            ++offset_;
        }
    }

    [[nodiscard]] bool parse_value(std::size_t depth, JsonValue& value) {
        skip_whitespace();
        if (offset_ >= text_.size()) return fail("expected a value");
        switch (text_[offset_]) {
            case '{': return parse_object(depth, value);
            case '[': return parse_array(depth, value);
            case '"':
                value.kind = JsonValue::Kind::String;
                return parse_string(value.text);
            case 't':
                value.kind = JsonValue::Kind::Bool;
                value.boolean = true;
                return parse_literal("true");
            case 'f':
                value.kind = JsonValue::Kind::Bool;
                value.boolean = false;
                return parse_literal("false");
            case 'n':
                value.kind = JsonValue::Kind::Null;
                return parse_literal("null");
            default:
                value.kind = JsonValue::Kind::Number;
                return parse_number(value.text);
        }
    }

    [[nodiscard]] bool parse_literal(std::string_view literal) {
        if (text_.substr(offset_, literal.size()) != literal) {
            return fail("invalid literal");
        }
        offset_ += literal.size();
        return true;
    }

    [[nodiscard]] bool parse_object(std::size_t depth, JsonValue& value) {
        if (depth >= kMaximumDepth) return fail("nesting is too deep");
        ++offset_;  // '{'
        value.kind = JsonValue::Kind::Object;
        skip_whitespace();
        if (offset_ < text_.size() && text_[offset_] == '}') {
            ++offset_;
            return true;
        }
        for (;;) {
            skip_whitespace();
            if (offset_ >= text_.size() || text_[offset_] != '"') {
                return fail("expected an object key");
            }
            std::string key;
            if (!parse_string(key)) return false;
            skip_whitespace();
            if (offset_ >= text_.size() || text_[offset_] != ':') {
                return fail("expected ':'");
            }
            ++offset_;
            JsonValue member;
            if (!parse_value(depth + 1U, member)) return false;
            value.members.emplace_back(std::move(key), std::move(member));
            skip_whitespace();
            if (offset_ >= text_.size()) return fail("unterminated object");
            const char separator = text_[offset_++];
            if (separator == '}') return true;
            if (separator != ',') return fail("expected ',' or '}'");
        }
    }

    [[nodiscard]] bool parse_array(std::size_t depth, JsonValue& value) {
        if (depth >= kMaximumDepth) return fail("nesting is too deep");
        ++offset_;  // '['
        value.kind = JsonValue::Kind::Array;
        skip_whitespace();
        if (offset_ < text_.size() && text_[offset_] == ']') {
            ++offset_;
            return true;
        }
        for (;;) {
            JsonValue item;
            if (!parse_value(depth + 1U, item)) return false;
            value.items.push_back(std::move(item));
            skip_whitespace();
            if (offset_ >= text_.size()) return fail("unterminated array");
            const char separator = text_[offset_++];
            if (separator == ']') return true;
            if (separator != ',') return fail("expected ',' or ']'");
        }
    }

    [[nodiscard]] bool parse_number(std::string& text) {
        const std::size_t start = offset_;
        if (offset_ < text_.size() && text_[offset_] == '-') ++offset_;
        if (offset_ >= text_.size()) return fail("truncated number");
        if (text_[offset_] == '0') {
            ++offset_;
        } else if (text_[offset_] >= '1' && text_[offset_] <= '9') {
            while (offset_ < text_.size() && text_[offset_] >= '0' &&
                   text_[offset_] <= '9') {
                ++offset_;
            }
        } else {
            return fail("invalid number");
        }
        if (offset_ < text_.size() && text_[offset_] == '.') {
            ++offset_;
            if (offset_ >= text_.size() || text_[offset_] < '0' || text_[offset_] > '9') {
                return fail("expected a digit after the decimal point");
            }
            while (offset_ < text_.size() && text_[offset_] >= '0' &&
                   text_[offset_] <= '9') {
                ++offset_;
            }
        }
        if (offset_ < text_.size() && (text_[offset_] == 'e' || text_[offset_] == 'E')) {
            ++offset_;
            if (offset_ < text_.size() &&
                (text_[offset_] == '+' || text_[offset_] == '-')) {
                ++offset_;
            }
            if (offset_ >= text_.size() || text_[offset_] < '0' || text_[offset_] > '9') {
                return fail("expected a digit in the exponent");
            }
            while (offset_ < text_.size() && text_[offset_] >= '0' &&
                   text_[offset_] <= '9') {
                ++offset_;
            }
        }
        text.assign(text_.substr(start, offset_ - start));
        return true;
    }

    [[nodiscard]] bool parse_hex_quad(std::uint32_t& value) {
        value = 0U;
        for (int index = 0; index < 4; ++index) {
            if (offset_ >= text_.size()) return fail("truncated Unicode escape");
            const int digit = hex_digit(text_[offset_++]);
            if (digit < 0) return fail("invalid Unicode escape");
            value = (value << 4U) | static_cast<std::uint32_t>(digit);
        }
        return true;
    }

    [[nodiscard]] bool parse_string(std::string& output) {
        ++offset_;  // opening quote
        while (offset_ < text_.size()) {
            const auto value = static_cast<unsigned char>(text_[offset_]);
            if (value == '"') {
                ++offset_;
                return true;
            }
            if (value < 0x20U) return fail("unescaped control character in string");
            if (value != '\\') {
                if (!consume_utf8(output)) return false;
                continue;
            }
            ++offset_;
            if (offset_ >= text_.size()) return fail("truncated string escape");
            const char escape = text_[offset_++];
            switch (escape) {
                case '"': output.push_back('"'); break;
                case '\\': output.push_back('\\'); break;
                case '/': output.push_back('/'); break;
                case 'b': output.push_back('\b'); break;
                case 'f': output.push_back('\f'); break;
                case 'n': output.push_back('\n'); break;
                case 'r': output.push_back('\r'); break;
                case 't': output.push_back('\t'); break;
                case 'u': {
                    std::uint32_t codepoint = 0U;
                    if (!parse_hex_quad(codepoint)) return false;
                    if (codepoint >= 0xD800U && codepoint <= 0xDBFFU) {
                        if (text_.size() - offset_ < 2U || text_[offset_] != '\\' ||
                            text_[offset_ + 1U] != 'u') {
                            return fail("high surrogate is not followed by a low surrogate");
                        }
                        offset_ += 2U;
                        std::uint32_t low = 0U;
                        if (!parse_hex_quad(low)) return false;
                        if (low < 0xDC00U || low > 0xDFFFU) {
                            return fail("invalid low surrogate");
                        }
                        codepoint = 0x10000U + ((codepoint - 0xD800U) << 10U) +
                                    (low - 0xDC00U);
                    } else if (codepoint >= 0xDC00U && codepoint <= 0xDFFFU) {
                        return fail("lone low surrogate");
                    }
                    append_utf8(output, codepoint);
                    break;
                }
                default: return fail("invalid string escape");
            }
        }
        return fail("unterminated string");
    }

    // Validates and copies one UTF-8 sequence, so a raw string never carries
    // bytes RFC 8259 forbids (overlongs, surrogates, truncation, > U+10FFFF).
    [[nodiscard]] bool consume_utf8(std::string& output) {
        const auto lead = static_cast<unsigned char>(text_[offset_]);
        std::size_t length = 0U;
        unsigned char low = 0x80U;
        unsigned char high = 0xBFU;
        if (lead < 0x80U) {
            length = 1U;
        } else if (lead >= 0xC2U && lead <= 0xDFU) {
            length = 2U;
        } else if (lead == 0xE0U) {
            length = 3U;
            low = 0xA0U;
        } else if ((lead >= 0xE1U && lead <= 0xECU) || lead == 0xEEU || lead == 0xEFU) {
            length = 3U;
        } else if (lead == 0xEDU) {
            length = 3U;
            high = 0x9FU;
        } else if (lead == 0xF0U) {
            length = 4U;
            low = 0x90U;
        } else if (lead >= 0xF1U && lead <= 0xF3U) {
            length = 4U;
        } else if (lead == 0xF4U) {
            length = 4U;
            high = 0x8FU;
        } else {
            return fail("invalid UTF-8 in string");
        }
        if (text_.size() - offset_ < length) return fail("truncated UTF-8 in string");
        for (std::size_t index = 1U; index < length; ++index) {
            const auto continuation = static_cast<unsigned char>(text_[offset_ + index]);
            const unsigned char minimum = index == 1U ? low : 0x80U;
            const unsigned char maximum = index == 1U ? high : 0xBFU;
            if (continuation < minimum || continuation > maximum) {
                return fail("invalid UTF-8 in string");
            }
        }
        output.append(text_.substr(offset_, length));
        offset_ += length;
        return true;
    }

    std::string_view text_;
    std::size_t offset_{};
    std::string error_;
};

void append_escaped_string(std::string& output, std::string_view text) {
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
                break;
        }
    }
    output.push_back('"');
}

void append_compact(const JsonValue& value, std::string& output) {
    switch (value.kind) {
        case JsonValue::Kind::Null: output += "null"; break;
        case JsonValue::Kind::Bool: output += value.boolean ? "true" : "false"; break;
        case JsonValue::Kind::Number: output += value.text; break;
        case JsonValue::Kind::String: append_escaped_string(output, value.text); break;
        case JsonValue::Kind::Array:
            output.push_back('[');
            for (std::size_t index = 0U; index < value.items.size(); ++index) {
                if (index != 0U) output.push_back(',');
                append_compact(value.items[index], output);
            }
            output.push_back(']');
            break;
        case JsonValue::Kind::Object:
            output.push_back('{');
            for (std::size_t index = 0U; index < value.members.size(); ++index) {
                if (index != 0U) output.push_back(',');
                append_escaped_string(output, value.members[index].first);
                output.push_back(':');
                append_compact(value.members[index].second, output);
            }
            output.push_back('}');
            break;
    }
}

// Python's repr(float) layout: the shortest round-trip digits from
// std::to_chars, in fixed notation while the decimal exponent is in [-4, 16)
// and scientific notation otherwise. to_chars general uses its own (printf
// %g-like) switch, which differs from Python for values such as 1e15, so the
// digits are reformatted here rather than emitted directly.
[[nodiscard]] std::string python_float(std::string_view literal) {
    double value = 0.0;
    const auto converted =
        std::from_chars(literal.data(), literal.data() + literal.size(), value,
                        std::chars_format::general);
    if (converted.ec == std::errc::result_out_of_range) {
        // json.loads turns an out-of-range literal into infinity or zero;
        // strtod distinguishes the two, and the "C" locale is process-wide.
        value = std::strtod(std::string(literal).c_str(), nullptr);
    }
    if (std::isnan(value)) return "NaN";
    if (std::isinf(value)) return std::signbit(value) ? "-Infinity" : "Infinity";
    if (value == 0.0) return std::signbit(value) ? "-0.0" : "0.0";

    std::array<char, 64> buffer{};
    const auto text =
        std::to_chars(buffer.data(), buffer.data() + buffer.size(), value,
                      std::chars_format::general);
    std::string_view shortest(buffer.data(), static_cast<std::size_t>(text.ptr - buffer.data()));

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
        const bool negative_exponent =
            !exponent_text.empty() && exponent_text.front() == '-';
        if (!exponent_text.empty() &&
            (exponent_text.front() == '-' || exponent_text.front() == '+')) {
            exponent_text.remove_prefix(1U);
        }
        int magnitude = 0;
        std::from_chars(exponent_text.data(),
                        exponent_text.data() + exponent_text.size(), magnitude);
        exponent = negative_exponent ? -magnitude : magnitude;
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

void append_python(const JsonValue& value, std::string& output) {
    switch (value.kind) {
        case JsonValue::Kind::Null: output += "null"; break;
        case JsonValue::Kind::Bool: output += value.boolean ? "true" : "false"; break;
        case JsonValue::Kind::Number:
            if (value.text.find_first_of(".eE") == std::string::npos) {
                // An integer literal is a Python int: no fractional part, and
                // json.loads folds "-0" into 0.
                output += value.text == "-0" ? "0" : value.text;
            } else {
                output += python_float(value.text);
            }
            break;
        case JsonValue::Kind::String: append_escaped_string(output, value.text); break;
        case JsonValue::Kind::Array:
            output.push_back('[');
            for (std::size_t index = 0U; index < value.items.size(); ++index) {
                if (index != 0U) output += ", ";
                append_python(value.items[index], output);
            }
            output.push_back(']');
            break;
        case JsonValue::Kind::Object:
            output.push_back('{');
            for (std::size_t index = 0U; index < value.members.size(); ++index) {
                if (index != 0U) output += ", ";
                append_escaped_string(output, value.members[index].first);
                output += ": ";
                append_python(value.members[index].second, output);
            }
            output.push_back('}');
            break;
    }
}

}  // namespace

const JsonValue* JsonValue::find(std::string_view key) const noexcept {
    if (kind != Kind::Object) return nullptr;
    const JsonValue* found = nullptr;
    for (const auto& member : members) {
        if (member.first == key) found = &member.second;
    }
    return found;
}

bool parse_json(std::string_view text, JsonValue& value, std::string& error) {
    Parser parser(text);
    value = JsonValue{};
    if (parser.parse(value)) return true;
    error = parser.error();
    return false;
}

std::string dump_json(const JsonValue& value) {
    std::string output;
    append_compact(value, output);
    return output;
}

std::string dump_json_python(const JsonValue& value) {
    std::string output;
    append_python(value, output);
    return output;
}

}  // namespace strata
