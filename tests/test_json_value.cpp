#include "test.hpp"

#include "strata/platform/json_value.hpp"

#include <string>
#include <string_view>

namespace {

[[nodiscard]] bool parses(std::string_view text) {
    strata::JsonValue value;
    std::string error;
    return strata::parse_json(text, value, error);
}

[[nodiscard]] std::string python_dump(std::string_view text) {
    strata::JsonValue value;
    std::string error;
    REQUIRE(strata::parse_json(text, value, error));
    return strata::dump_json_python(value);
}

}  // namespace

TEST_CASE("json value: objects keep source order and repeated keys resolve to the last") {
    strata::JsonValue value;
    std::string error;
    REQUIRE(strata::parse_json(
        R"({"b":[1,2.50,-0,true,false,null],"a":"x","b":{"last":"yes"}})", value,
        error));
    REQUIRE(error.empty());
    REQUIRE(value.kind == strata::JsonValue::Kind::Object);
    REQUIRE(value.members.size() == 3U);
    REQUIRE(value.members[0].first == "b");
    REQUIRE(value.members[0].second.kind == strata::JsonValue::Kind::Array);
    REQUIRE(value.members[0].second.items.size() == 6U);
    REQUIRE(value.members[0].second.items[1].text == "2.50");
    REQUIRE(value.members[0].second.items[2].text == "-0");
    const auto* last_b = value.find("b");
    REQUIRE(last_b != nullptr);
    REQUIRE(last_b->kind == strata::JsonValue::Kind::Object);
    REQUIRE(last_b->find("last")->text == "yes");
    REQUIRE(value.find("missing") == nullptr);
    REQUIRE(value.members[0].second.find("0") == nullptr);

    // Compact form keeps the number literal as written.
    REQUIRE(strata::dump_json(value) ==
            R"({"b":[1,2.50,-0,true,false,null],"a":"x","b":{"last":"yes"}})");
}

TEST_CASE("json value: compact dump escapes quotes, backslashes and control characters") {
    strata::JsonValue root;
    root.kind = strata::JsonValue::Kind::Array;
    for (const std::string piece :
         {std::string("\x01", 1), std::string("\x0b", 1), std::string("\x1f", 1),
          std::string("\x7f", 1), std::string("\"\\\b\f\n\r\t", 7)}) {
        strata::JsonValue item;
        item.kind = strata::JsonValue::Kind::String;
        item.text = piece;
        root.items.push_back(std::move(item));
    }
    const std::string expected =
        "[\"\\u0001\",\"\\u000b\",\"\\u001f\",\"\x7f\","
        "\"\\\"\\\\\\b\\f\\n\\r\\t\"]";
    REQUIRE(strata::dump_json(root) == expected);
}

// Every expected value in this case and the next was produced by
// `python3 -c 'import json; print(json.dumps(json.loads(literal)))'`.
TEST_CASE("json value: Python dump matches json.dumps for numbers") {
    REQUIRE(python_dump("1E2") == "100.0");
    REQUIRE(python_dump("1e16") == "1e+16");
    REQUIRE(python_dump("1e15") == "1000000000000000.0");
    REQUIRE(python_dump("-1e16") == "-1e+16");
    REQUIRE(python_dump("1e-5") == "1e-05");
    REQUIRE(python_dump("1e-4") == "0.0001");
    REQUIRE(python_dump("0.0001") == "0.0001");
    REQUIRE(python_dump("0.1") == "0.1");
    REQUIRE(python_dump("123.456") == "123.456");
    REQUIRE(python_dump("2.5") == "2.5");
    REQUIRE(python_dump("123456789012345678901234567890") ==
            "123456789012345678901234567890");
    REQUIRE(python_dump("9007199254740993") == "9007199254740993");
    REQUIRE(python_dump("-0") == "0");
    REQUIRE(python_dump("-0.0") == "-0.0");
    REQUIRE(python_dump("1.5e300") == "1.5e+300");
    REQUIRE(python_dump("1e999") == "Infinity");
    REQUIRE(python_dump("-1e999") == "-Infinity");
    REQUIRE(python_dump("1e-999") == "0.0");
}

TEST_CASE("json value: Python dump matches json.dumps for strings and containers") {
    // json.dumps leaves DEL and U+2028 unescaped with ensure_ascii=False, and
    // uses its short escapes for the C0 controls Python knows.
    const std::string input =
        R"("a\u0001b\n\t\r\b\f\u000b\u001f\u007f\u2028 emoji \ud83d\ude00 \u00e9")";
    const std::string expected =
        "\"a\\u0001b\\n\\t\\r\\b\\f\\u000b\\u001f"
        "\x7f" "\xe2\x80\xa8" " emoji " "\xf0\x9f\x98\x80" " " "\xc3\xa9" "\"";
    REQUIRE(python_dump(input) == expected);

    REQUIRE(python_dump(R"({"a":[1,2,{"b":null}],"z":"x"})") ==
            R"({"a": [1, 2, {"b": null}], "z": "x"})");
    REQUIRE(python_dump(R"({"type":"object","properties":{"city":{"type":"string"}}})") ==
            R"({"type": "object", "properties": {"city": {"type": "string"}}})");
}

TEST_CASE("json value: string escapes decode fully") {
    strata::JsonValue value;
    std::string error;
    REQUIRE(strata::parse_json(R"("\/\"\\\b\f\n\r\t\u0041\uD834\uDD1E")", value,
                               error));
    REQUIRE(value.kind == strata::JsonValue::Kind::String);
    REQUIRE(value.text == "/\"\\\b\f\n\r\tA" "\xf0\x9d\x84\x9e");
}

TEST_CASE("json value: malformed documents are rejected") {
    REQUIRE(!parses(""));
    REQUIRE(!parses("   "));
    REQUIRE(!parses("1 2"));
    REQUIRE(!parses("{\"a\":1,}"));
    REQUIRE(!parses("[1,]"));
    REQUIRE(!parses("{\"a\" 1}"));
    REQUIRE(!parses("01"));
    REQUIRE(!parses(".5"));
    REQUIRE(!parses("1."));
    REQUIRE(!parses("1e"));
    REQUIRE(!parses("+1"));
    REQUIRE(!parses("tru"));
    REQUIRE(!parses("nul"));
    REQUIRE(!parses("\"unterminated"));
    REQUIRE(!parses("\"bad escape \\x\""));
    REQUIRE(!parses("\"truncated \\u00\""));
    // A lone surrogate is not a Unicode scalar value, and neither a raw
    // control byte nor invalid UTF-8 may appear in a string.
    REQUIRE(!parses(R"("\ud800")"));
    REQUIRE(!parses(R"("\udc00")"));
    REQUIRE(!parses("\"raw\nnewline\""));
    REQUIRE(!parses("\"\xff\""));
    REQUIRE(!parses("\"\xc0\xaf\""));
}

TEST_CASE("json value: nesting depth is bounded") {
    const auto nested = [](std::size_t depth) {
        std::string text(depth, '[');
        text += '0';
        text.append(depth, ']');
        return text;
    };
    REQUIRE(parses(nested(512U)));
    REQUIRE(!parses(nested(513U)));

    std::string deep;
    deep.reserve(200000U);
    for (int index = 0; index < 100000; ++index) deep += '[';
    deep += '0';
    for (int index = 0; index < 100000; ++index) deep += ']';
    REQUIRE(!parses(deep));
}
