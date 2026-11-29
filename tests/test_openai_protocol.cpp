#include "test.hpp"

#include "strata/app/openai_protocol.hpp"
#include "strata/models/inkling2/inkling2_chat.hpp"

#include <array>
#include <span>
#include <string_view>
#include <utility>
#include <string>
#include <vector>

TEST_CASE("OpenAI chat requests preserve messages and generation controls") {
    strata::OpenAiChatRequest request;
    std::string error;
    REQUIRE(strata::parse_openai_chat_request(
        R"({"model":"local","messages":[{"role":"system","content":"brief"},{"role":"user","name":"alice","content":[{"type":"text","text":"hello"},{"type":"text","text":" world"}]}],"temperature":0.7,"top_p":0.8,"n":2,"stream":true,"stop":["END"],"max_tokens":42,"presence_penalty":0.2,"frequency_penalty":-0.3,"logit_bias":{"7":4.5},"seed":9,"user":"u","response_format":{"type":"text"},"logprobs":true,"top_logprobs":3})",
        request, error));
    REQUIRE(error.empty());
    REQUIRE(request.model == "local");
    REQUIRE(request.messages.size() == 2U);
    REQUIRE(request.messages[0].role == strata::ChatRole::System);
    REQUIRE(request.messages[1].content == "hello world");
    REQUIRE(request.messages[1].name == "alice");
    REQUIRE(request.generation.maximum_new_tokens == 42U);
    REQUIRE(request.generation.sampling.temperature == 0.7);
    REQUIRE(request.generation.sampling.top_p == 0.8);
    REQUIRE(request.has_temperature);
    REQUIRE(request.has_top_p);
    REQUIRE(request.generation.sampling.seed == 9U);
    REQUIRE(request.generation.sampling.logit_bias[0].first == 7U);
    REQUIRE(request.generation.sampling.top_logprobs == 3U);
    REQUIRE(request.generation.stop == std::vector<std::string>{"END"});
    REQUIRE(request.n == 2U);
    REQUIRE(request.stream);
    REQUIRE(request.logprobs);
}

TEST_CASE("OpenAI router extraction preserves the original body contract") {
    std::string model;
    std::string error;
    REQUIRE(strata::parse_openai_model_field(
        R"({"messages":[],"model":"creative-large","vendor":{"x":1}})",
        model, error));
    REQUIRE(model == "creative-large");
    REQUIRE(!strata::parse_openai_model_field(
        R"({"model":"a","model":"b"})", model, error));
    REQUIRE(error.find("exactly once") != std::string::npos);
}

TEST_CASE("sampler extensions reach both OpenAI endpoints") {
    const std::string knobs =
        R"("top_k":40,"min_p":0.05,"typical_p":0.9,"xtc_probability":0.5,)"
        R"("xtc_threshold":0.15,"repetition_penalty":1.1,"penalty_window":256,)"
        R"("dry_multiplier":0.8,"dry_base":1.75,"dry_allowed_length":3,)"
        R"("dry_window":512,"no_repeat_ngram":4,)"
        R"("future_entropy_candidates":20,"future_entropy_top_n":30,)"
        R"("alpha":0.5,"future_entropy_curve":"crossfade",)"
        R"("alpha_wave_amplitude":0.6,"alpha_wave_period":50)";
    const auto check = [](const strata::SamplingOptions& sampling) {
        REQUIRE(sampling.top_k == 40U);
        REQUIRE(sampling.min_p == 0.05);
        REQUIRE(sampling.typical_p == 0.9);
        REQUIRE(sampling.xtc_probability == 0.5);
        REQUIRE(sampling.xtc_threshold == 0.15);
        REQUIRE(sampling.repetition_penalty == 1.1);
        REQUIRE(sampling.penalty_window == 256U);
        REQUIRE(sampling.dry_multiplier == 0.8);
        REQUIRE(sampling.dry_allowed_length == 3U);
        REQUIRE(sampling.dry_window == 512U);
        REQUIRE(sampling.no_repeat_ngram == 4U);
        REQUIRE(sampling.future_entropy_candidates == 20U);
        REQUIRE(sampling.future_entropy_top_n == 30U);
        REQUIRE(sampling.future_entropy_alpha == 0.5);
        REQUIRE(sampling.future_entropy_curve ==
                strata::FutureEntropyCurve::Crossfade);
        REQUIRE(sampling.future_entropy_wave_amplitude == 0.6);
        REQUIRE(sampling.future_entropy_wave_period == 50.0);
    };

    strata::OpenAiChatRequest chat;
    std::string error;
    REQUIRE(strata::parse_openai_chat_request(
        R"({"model":"local","messages":[{"role":"user","content":"x"}],)" + knobs + "}",
        chat, error));
    check(chat.generation.sampling);

    strata::OpenAiChatRequest completion;
    REQUIRE(strata::parse_openai_completion_request(
        R"({"model":"local","prompt":"x",)" + knobs + "}", completion, error));
    check(completion.generation.sampling);

    // The shared validator gates the extensions on both endpoints too.
    REQUIRE(!strata::parse_openai_chat_request(
        R"({"model":"local","messages":[{"role":"user","content":"x"}],"min_p":1.5})",
        chat, error));
    REQUIRE(error.find("min_p") != std::string::npos);
    REQUIRE(!strata::parse_openai_completion_request(
        R"({"model":"local","prompt":"x","dry_base":0.5})", completion, error));
    REQUIRE(error.find("dry_base") != std::string::npos);
    REQUIRE(!strata::parse_openai_chat_request(
        R"({"model":"local","messages":[{"role":"user","content":"x"}],)"
        R"("alpha":2.0})", chat, error));
    REQUIRE(error.find("future_entropy_alpha") != std::string::npos);
    // An unknown curve must be named, not silently taken as the default: the
    // two curves are different samplers at every alpha but the endpoints.
    REQUIRE(!strata::parse_openai_chat_request(
        R"({"model":"local","messages":[{"role":"user","content":"x"}],)"
        R"("future_entropy_curve":"balanced"})", chat, error));
    REQUIRE(error.find("future_entropy_curve") != std::string::npos);
}

TEST_CASE("OpenAI protocol rejects silent semantic fallbacks") {
    strata::OpenAiChatRequest request;
    std::string error;
    REQUIRE(!strata::parse_openai_chat_request(
        R"({"model":"local","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]})",
        request, error));
    REQUIRE(error.find("image") != std::string::npos);
    REQUIRE(!strata::parse_openai_chat_request(
        R"({"model":"local","messages":[{"role":"user","content":"x"}],"top_logprobs":2})",
        request, error));
    REQUIRE(error.find("logprobs") != std::string::npos);
    REQUIRE(!strata::parse_openai_chat_request(
        R"({"model":"local","messages":[{"role":"user","content":"x"}],"temperature":3})",
        request, error));
}

TEST_CASE("OpenAI protocol preserves base64 image parts for Gemma 4") {
    strata::OpenAiChatRequest request;
    std::string error;
    REQUIRE(strata::parse_openai_chat_request(
        R"({"model":"local","messages":[{"role":"user","content":[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw=="}}]}]})",
        request, error));
    REQUIRE(request.messages.front().content == "look");
    REQUIRE(request.messages.front().parts.size() == 2U);
    REQUIRE(request.messages.front().parts.back().kind ==
            strata::ChatContentKind::Image);
    REQUIRE(request.messages.front().parts.back().data.size() == 4U);
}

TEST_CASE("OpenAI usage and timings render llama-swap-compatible metrics") {
    const auto usage = strata::render_openai_usage(120U, 40U, 80U);
    REQUIRE(strata::is_json_object(usage));
    REQUIRE(usage.find("\"prompt_tokens\":120") != std::string::npos);
    REQUIRE(usage.find("\"completion_tokens\":40") != std::string::npos);
    REQUIRE(usage.find("\"total_tokens\":160") != std::string::npos);
    REQUIRE(usage.find("\"cached_tokens\":80") != std::string::npos);

    strata::GenerationMetrics metrics;
    metrics.prompt_tokens = 120U;
    metrics.prefill_tokens = 40U;
    metrics.reused_prompt_tokens = 80U;
    metrics.decode_tokens = 30U;
    metrics.prefill_seconds = 2.0;
    metrics.decode_seconds = 3.0;
    const auto timings = strata::render_openai_timings(metrics);
    REQUIRE(strata::is_json_object(timings));
    REQUIRE(timings.find("\"prompt_n\":40") != std::string::npos);
    REQUIRE(timings.find("\"cache_n\":80") != std::string::npos);
    REQUIRE(timings.find("\"predicted_n\":30") != std::string::npos);
    REQUIRE(timings.find("\"prompt_per_second\":20") != std::string::npos);
    REQUIRE(timings.find("\"predicted_per_second\":10") != std::string::npos);
    REQUIRE(timings.find("\"prompt_per_token_ms\":50") != std::string::npos);
    REQUIRE(timings.find("\"predicted_per_token_ms\":100") != std::string::npos);
}

TEST_CASE("usage and timings are finite when no phase ran") {
    const auto timings = strata::render_openai_timings(strata::GenerationMetrics{});
    REQUIRE(strata::is_json_object(timings));
    REQUIRE(timings.find("nan") == std::string::npos);
    REQUIRE(timings.find("inf") == std::string::npos);
    REQUIRE(timings.find("\"prompt_n\":0") != std::string::npos);
    REQUIRE(timings.find("\"prompt_per_second\":0") != std::string::npos);
}

TEST_CASE("legacy completions and tokenize requests parse") {
    strata::OpenAiChatRequest completion;
    std::string error;
    REQUIRE(strata::parse_openai_completion_request(
        R"({"model":"local","prompt":"hello","max_tokens":7,"seed":4})",
        completion, error));
    REQUIRE(completion.messages.size() == 1U);
    REQUIRE(completion.messages[0].content == "hello");
    REQUIRE(completion.generation.maximum_new_tokens == 7U);

    std::string model;
    std::string text;
    REQUIRE(strata::parse_openai_tokenize_request(
        R"({"model":"local","text":"hello"})", model, text, error));
    REQUIRE(model == "local");
    REQUIRE(text == "hello");
    REQUIRE(strata::is_json_object("{\"ok\":true}"));
    REQUIRE(!strata::is_json_object("[1,2]"));
}

namespace {

// GLM-5.3's shape: the prompt already opened the block, so generation starts
// inside it and carries only the closing tag.
constexpr strata::ReasoningFormat kGlm53{"<think>", "</think>", true,
                                         "low,high,max"};

}  // namespace

TEST_CASE("reasoning splits at the closing tag when the prompt opened it") {
    const auto whole = strata::split_reasoning(
        kGlm53, "weighing it up</think>The answer is 555.");
    REQUIRE(whole.reasoning == "weighing it up");
    REQUIRE(whole.content == "The answer is 555.");
}

TEST_CASE("reasoning splitter holds a tag that straddles two pieces") {
    // The tokenizer puts the boundary wherever it likes, so the closing tag
    // arrives in fragments. Nothing may be emitted as content until the tag is
    // resolved, and nothing may be lost.
    strata::ReasoningSplitter splitter(kGlm53);
    std::string reasoning;
    std::string content;
    for (const auto piece : {"think", "ing</", "thi", "nk>ans", "wer"}) {
        const auto delta = splitter.consume(piece);
        reasoning += delta.reasoning;
        content += delta.content;
    }
    const auto tail = splitter.finish();
    reasoning += tail.reasoning;
    content += tail.content;
    REQUIRE(reasoning == "thinking");
    REQUIRE(content == "answer");
}

TEST_CASE("reasoning splitter releases a stream that ended mid-tag") {
    // Truncation inside the scratchpad is the documented failure when --max-new
    // is too small to reach </think>. The held bytes are real output.
    strata::ReasoningSplitter splitter(kGlm53);
    auto delta = splitter.consume("still thinking</thin");
    REQUIRE(delta.reasoning == "still thinking");
    REQUIRE(delta.content.empty());
    const auto tail = splitter.finish();
    REQUIRE(tail.reasoning == "</thin");
    REQUIRE(tail.content.empty());
    REQUIRE(splitter.reasoning_open());
}

TEST_CASE("reasoning splitter stops scanning after the block closes") {
    // One block per generation: an answer may quote a tag's literal text
    // without being re-parsed as reasoning.
    const auto whole = strata::split_reasoning(
        kGlm53, "brief</think>write <think> to open a block");
    REQUIRE(whole.reasoning == "brief");
    REQUIRE(whole.content == "write <think> to open a block");
}

TEST_CASE("an unannotated model passes its whole output through as content") {
    const auto whole = strata::split_reasoning(
        strata::ReasoningFormat{}, "plain <think> output</think>");
    REQUIRE(whole.reasoning.empty());
    REQUIRE(whole.content == "plain <think> output</think>");
}

TEST_CASE("a model that emits its own opening tag is split on both") {
    constexpr strata::ReasoningFormat self_opening{"<think>", "</think>", false,
                                                   ""};
    const auto whole = strata::split_reasoning(
        self_opening, "lead<think>why</think>answer");
    REQUIRE(whole.reasoning == "why");
    REQUIRE(whole.content == "leadanswer");
}

TEST_CASE("chat requests carry a reasoning budget and reasoning visibility") {
    strata::OpenAiChatRequest request;
    std::string error;
    REQUIRE(strata::parse_openai_chat_request(
        R"({"model":"local","messages":[{"role":"user","content":"hi"}],)"
        R"("reasoning_effort":"low","include_reasoning":false})",
        request, error));
    REQUIRE(error.empty());
    REQUIRE(request.generation.reasoning_effort == "low");
    REQUIRE(!request.include_reasoning);
}

TEST_CASE("chat_template_kwargs supplies the budget vLLM clients already send") {
    strata::OpenAiChatRequest request;
    std::string error;
    // A client that also talks to vLLM sends kwargs meant for other models.
    // The ones this server cannot honour are skipped, not rejected.
    REQUIRE(strata::parse_openai_chat_request(
        R"({"model":"local","messages":[{"role":"user","content":"hi"}],)"
        R"("chat_template_kwargs":{"enable_thinking":false,)"
        R"("reasoning_effort":"high","clear_thinking":true}})",
        request, error));
    REQUIRE(error.empty());
    REQUIRE(request.generation.reasoning_effort == "high");
    REQUIRE(request.include_reasoning);
}

TEST_CASE("a request naming no budget leaves the model's own default") {
    strata::OpenAiChatRequest request;
    std::string error;
    REQUIRE(strata::parse_openai_chat_request(
        R"({"model":"local","messages":[{"role":"user","content":"hi"}]})",
        request, error));
    REQUIRE(request.generation.reasoning_effort.empty());
    REQUIRE(request.include_reasoning);
}

namespace {

[[nodiscard]] strata::ChatTool tool(std::string name, std::string parameters) {
    strata::ChatTool tool;
    tool.name = std::move(name);
    tool.parameters = std::move(parameters);
    return tool;
}

// What a client sees from the streaming path: the content it was sent, the
// call starts it was told about, and the per-call argument fragments
// concatenated the way OpenAI's API leaves them.
struct StreamedCalls {
    std::string content;
    std::vector<std::string> ids;
    std::vector<std::string> names;
    std::vector<std::string> arguments;
    std::size_t completed{};
};

[[nodiscard]] StreamedCalls stream_calls(
    std::span<const strata::ChatTool> tools,
    const std::vector<std::string>& pieces,
    strata::ToolCallFormat format = strata::ToolCallFormat::TaggedArguments) {
    strata::ToolCallParser parser(tools, "call_test-", false, format);
    StreamedCalls result;
    const auto take = [&](const strata::ToolCallParser::Delta& delta) {
        result.content += delta.content;
        for (const auto& start : delta.starts) {
            result.ids.push_back(start.id);
            result.names.push_back(start.name);
            if (result.arguments.size() <= start.index) {
                result.arguments.resize(start.index + 1U);
            }
        }
        for (const auto& argument : delta.arguments) {
            if (result.arguments.size() <= argument.index) {
                result.arguments.resize(argument.index + 1U);
            }
            result.arguments[argument.index] += argument.text;
        }
        result.completed += delta.completed_calls;
    };
    for (const auto& piece : pieces) take(parser.consume(piece));
    take(parser.finish());
    return result;
}

struct WholeCalls {
    std::string content;
    std::vector<strata::ChatToolCall> calls;
};

[[nodiscard]] WholeCalls whole_calls(std::span<const strata::ChatTool> tools,
                                     std::string_view text) {
    strata::ToolCallParser parser(tools, "call_test-", true);
    const auto head = parser.consume(text);
    const auto tail = parser.finish();
    return {head.content + tail.content, parser.calls()};
}

}  // namespace

TEST_CASE("OpenAI chat requests carry tools, schemas and tool controls") {
    strata::OpenAiChatRequest request;
    std::string error;
    REQUIRE(strata::parse_openai_chat_request(
        R"({"model":"local","messages":[{"role":"user","content":"weather?"}],)"
        R"("tools":[)"
        R"({"type":"function","function":{"name":"get_weather","description":"Look up",)"
        R"("parameters":{"type":"object","properties":{"city":{"type":"string"}}},"strict":true}},)"
        R"({"type":"function","function":{"name":"now"}}],)"
        R"("tool_choice":"auto","parallel_tool_calls":false})",
        request, error));
    REQUIRE(error.empty());
    REQUIRE(request.generation.tools.size() == 2U);
    REQUIRE(request.generation.tools[0].name == "get_weather");
    REQUIRE(request.generation.tools[0].description == std::string("Look up"));
    REQUIRE(request.generation.tools[0].strict);
    // The schema travels to the template exactly as sent, not re-serialized.
    REQUIRE(request.generation.tools[0].parameters.front() == '{');
    REQUIRE(request.generation.tools[0].parameters.find("\"city\"") !=
            std::string::npos);
    REQUIRE(!request.generation.tools[1].description.has_value());
    REQUIRE(request.generation.tools[1].parameters.empty());
    REQUIRE(!request.generation.tools[1].strict);
    REQUIRE(!request.parallel_tool_calls);
}

TEST_CASE("tool_choice none removes tools and an empty tools list means none") {
    strata::OpenAiChatRequest request;
    std::string error;
    REQUIRE(strata::parse_openai_chat_request(
        R"({"model":"local","messages":[{"role":"user","content":"x"}],)"
        R"("tool_choice":"none","tools":[)"
        R"({"type":"function","function":{"name":"a"}}]})",
        request, error));
    REQUIRE(request.generation.tools.empty());
    // `tool_choice` may precede `tools`; the decision is still a whole-request
    // one, not an ordering accident.
    REQUIRE(strata::parse_openai_chat_request(
        R"({"model":"local","messages":[{"role":"user","content":"x"}],)"
        R"("tools":[],"tool_choice":"auto"})",
        request, error));
    REQUIRE(request.generation.tools.empty());
    REQUIRE(request.parallel_tool_calls);
}

TEST_CASE("tool requests reject what this server cannot honour") {
    const auto rejected = [](std::string_view body, std::string_view needle) {
        strata::OpenAiChatRequest request;
        std::string error;
        REQUIRE(!strata::parse_openai_chat_request(body, request, error));
        REQUIRE(error.find(needle) != std::string::npos);
    };
    constexpr std::string_view head =
        R"({"model":"local","messages":[{"role":"user","content":"x"}],)";
    rejected(std::string(head) +
                 R"("tools":[{"type":"web_search","function":{"name":"a"}}]})",
             "function");
    rejected(std::string(head) +
                 R"("tools":[{"type":"function","function":{"name":""}}]})",
             "name");
    rejected(std::string(head) +
                 R"("tools":[{"type":"function","function":{"name":"a"}},)"
                 R"({"type":"function","function":{"name":"a"}}]})",
             "duplicate");
    rejected(std::string(head) +
                 R"("tools":[{"type":"function","function":{"name":"a","parameters":7}}]})",
             "object");
    rejected(std::string(head) + R"("tool_choice":"required"})",
             "declared function");
    rejected(std::string(head) +
                 R"("tool_choice":{"type":"function","function":{"name":"b"}},)"
                 R"("tools":[{"type":"function","function":{"name":"a"}}]})",
             "not declared");
    rejected(std::string(head) +
                 R"("tool_choice":{"type":"function","function":{}}})",
             "function name");
    rejected(std::string(head) +
                 R"("response_format":{"type":"json_object"},)"
                 R"("tools":[{"type":"function","function":{"name":"a"}}]})",
             "json_object");
}

TEST_CASE("assistant tool calls and tool results round-trip") {
    strata::OpenAiChatRequest request;
    std::string error;
    REQUIRE(strata::parse_openai_chat_request(
        R"({"model":"local","messages":[)"
        R"({"role":"user","content":"weather?"},)"
        R"({"role":"assistant","content":null,"reasoning_content":"need the API",)"
        R"("tool_calls":[)"
        R"({"id":"call_1","type":"function",)"
        R"("function":{"name":"get_weather","arguments":"{\"city\": \"Paris\"}"}},)"
        R"({"id":"call_2","type":"function",)"
        R"("function":{"name":"now","arguments":{"tz":"UTC"}}}]},)"
        R"({"role":"tool","tool_call_id":"call_1","content":""},)"
        R"({"role":"tool","tool_call_id":"call_2","content":"12:00"}]})",
        request, error));
    REQUIRE(error.empty());
    REQUIRE(request.messages.size() == 4U);
    const auto& assistant = request.messages[1];
    REQUIRE(assistant.content.empty());
    REQUIRE(assistant.reasoning == "need the API");
    REQUIRE(assistant.tool_calls.size() == 2U);
    // A JSON-string argument and a raw object both become the compact object
    // text the template needs.
    REQUIRE(assistant.tool_calls[0].arguments == R"({"city":"Paris"})");
    REQUIRE(assistant.tool_calls[1].arguments == R"({"tz":"UTC"})");
    REQUIRE(assistant.tool_calls[1].id == "call_2");
    REQUIRE(request.messages[2].content.empty());
    REQUIRE(request.messages[2].tool_call_id == "call_1");
}

TEST_CASE("an assistant turn with calls may omit content entirely") {
    strata::OpenAiChatRequest request;
    std::string error;
    REQUIRE(strata::parse_openai_chat_request(
        R"({"model":"local","messages":[)"
        R"({"role":"user","content":"weather?"},)"
        R"({"role":"assistant","tool_calls":[)"
        R"({"id":"call_1","type":"function",)"
        R"("function":{"name":"get_weather","arguments":{}}}]},)"
        R"({"role":"tool","tool_call_id":"call_1","content":""}]})",
        request, error));
    REQUIRE(error.empty());
    REQUIRE(request.messages[1].tool_calls[0].arguments == "{}");
}

TEST_CASE("tool call arguments must be JSON objects") {
    strata::OpenAiChatRequest request;
    std::string error;
    REQUIRE(!strata::parse_openai_chat_request(
        R"({"model":"local","messages":[)"
        R"({"role":"user","content":"x"},)"
        R"({"role":"assistant","tool_calls":[)"
        R"({"id":"call_1","type":"function",)"
        R"("function":{"name":"a","arguments":"[1,2]"}}]}]})",
        request, error));
    REQUIRE(error.find("object") != std::string::npos);
    REQUIRE(!strata::parse_openai_chat_request(
        R"({"model":"local","messages":[)"
        R"({"role":"user","content":"x"},)"
        R"({"role":"assistant","tool_calls":[)"
        R"({"id":"call_1","type":"function",)"
        R"("function":{"name":"a","arguments":42}}]}]})",
        request, error));
}

TEST_CASE("an empty tool result is a valid message") {
    std::vector<strata::ChatMessage> messages{
        {strata::ChatRole::User, "run the tests"},
        {strata::ChatRole::Assistant, ""},
        {strata::ChatRole::Tool, ""}};
    std::string error;
    REQUIRE(strata::validate_chat_messages(messages, error));
}

TEST_CASE("tool arguments follow the reference parser's schema typing") {
    strata::ChatTool typed;
    typed.name = "typed";
    typed.parameters =
        R"({"type":"object","properties":{)"
        R"("plain":{"type":"string"},)"
        R"("nullable":{"type":["null","string"]},)"
        R"("either":{"anyOf":[{"type":"integer"},{"type":"string"}]},)"
        R"("enumerated":{"enum":["a","b"]},)"
        R"("count":{"type":"integer"},)"
        R"("flag":{"type":"boolean"},)"
        R"("nothing":{},)"
        R"("raw":{"type":"object"}}})";
    const std::vector<strata::ChatTool> tools{typed};
    const std::string text =
        "<tool_call>typed"
        "<arg_key>plain</arg_key><arg_value> 42 </arg_value>"
        "<arg_key>nullable</arg_key><arg_value> x </arg_value>"
        "<arg_key>either</arg_key><arg_value>7</arg_value>"
        "<arg_key>enumerated</arg_key><arg_value>a</arg_value>"
        "<arg_key>count</arg_key><arg_value> 12 </arg_value>"
        "<arg_key>flag</arg_key><arg_value>true</arg_value>"
        "<arg_key>nothing</arg_key><arg_value>{bad</arg_value>"
        "<arg_key>raw</arg_key><arg_value>{\"k\":1}</arg_value>"
        "</tool_call>";
    const auto whole = whole_calls(tools, text);
    REQUIRE(whole.content.empty());
    REQUIRE(whole.calls.size() == 1U);
    REQUIRE(whole.calls[0].id == "call_test-0");
    // String-typed values keep their bytes -- including surrounding spaces --
    // because that is exactly what the template wrote into the prompt. Every
    // other value is trimmed and parsed, with non-JSON falling back to a JSON
    // string of the text.
    REQUIRE(whole.calls[0].arguments ==
            R"({"plain":" 42 ","nullable":" x ","either":"7",)"
            R"("enumerated":"a","count":12,"flag":true,)"
            R"("nothing":"{bad","raw":{"k":1}})");
}

TEST_CASE("a call with no arguments is an empty object") {
    const std::vector<strata::ChatTool> tools{tool("ping", "")};
    const auto whole = whole_calls(tools, "<tool_call>ping</tool_call>");
    REQUIRE(whole.content.empty());
    REQUIRE(whole.calls.size() == 1U);
    REQUIRE(whole.calls[0].arguments == "{}");
}

TEST_CASE("streamed content and arguments match the whole-text result at every split") {
    const std::vector<strata::ChatTool> tools{tool("get_weather",
        R"({"type":"object","properties":{)"
        R"("city":{"type":"string"},"days":{"type":"integer"},)"
        R"("options":{"type":"object"},"loose":{},)"
        R"("note":{"type":"string"}}})")};
    // Think-free output with a preamble, two calls, every argument shape that
    // has its own parsing rule, and a call to a function the request did not
    // offer. Bytes that could be tag prefixes are spread across every possible
    // boundary by the split loop below.
    const std::string output =
        "Checking the weather.\n"
        "<tool_call>get_weather"
        "<arg_key>city</arg_key><arg_value>Zürich</arg_value>"
        "<arg_key>days</arg_key><arg_value>3</arg_value>"
        "<arg_key>options</arg_key><arg_value>{\"unit\":\"c\"}</arg_value>"
        "<arg_key>loose</arg_key><arg_value>{not json</arg_value>"
        "</tool_call>\n"
        "<tool_call>get_weather"
        "<arg_key>note</arg_key>"
        "<arg_value>a < b </arg and \"quoted\"\nline ünïcode</arg_value>"
        "</tool_call>"
        "<tool_call>not_a_tool<arg_key>x</arg_key><arg_value>1</arg_value>"
        "</tool_call>";

    const auto whole = whole_calls(tools, output);
    REQUIRE(whole.calls.size() == 2U);
    REQUIRE(whole.calls[0].name == "get_weather");
    REQUIRE(whole.calls[0].arguments ==
            R"({"city":"Zürich","days":3,"options":{"unit":"c"},)"
            R"("loose":"{not json"})");
    REQUIRE(whole.calls[1].arguments ==
            "{\"note\":\"a < b </arg and \\\"quoted\\\"\\nline ünïcode\"}");
    // The unknown call is not a call; it stays visible, the newline after each
    // real call is dropped as whitespace-only text, and the preamble is kept.
    REQUIRE(whole.content ==
            "Checking the weather.\n"
            "<tool_call>not_a_tool<arg_key>x</arg_key><arg_value>1</arg_value>"
            "</tool_call>");

    const auto check = [&](const std::vector<std::string>& pieces) {
        const auto streamed = stream_calls(tools, pieces);
        REQUIRE(streamed.content == whole.content);
        REQUIRE(streamed.completed == whole.calls.size());
        REQUIRE(streamed.names.size() == whole.calls.size());
        REQUIRE(streamed.arguments.size() == whole.calls.size());
        for (std::size_t call = 0U; call < whole.calls.size(); ++call) {
            REQUIRE(streamed.names[call] == whole.calls[call].name);
            REQUIRE(streamed.ids[call] == whole.calls[call].id);
            REQUIRE(streamed.arguments[call] == whole.calls[call].arguments);
        }
    };
    for (std::size_t split = 0U; split <= output.size(); ++split) {
        check({output.substr(0U, split), output.substr(split)});
    }
    std::vector<std::string> bytes;
    bytes.reserve(output.size());
    for (const char value : output) bytes.emplace_back(1U, value);
    check(bytes);
}

TEST_CASE("markup for a function the request did not offer stays visible") {
    const std::vector<strata::ChatTool> tools{tool("known", "")};
    const std::string output =
        "before<tool_call>unknown<arg_key>k</arg_key><arg_value>v</arg_value>"
        "</tool_call>after";
    const auto whole = whole_calls(tools, output);
    REQUIRE(whole.calls.empty());
    REQUIRE(whole.content == output);
    const auto streamed = stream_calls(tools, {output});
    REQUIRE(streamed.content == output);
    REQUIRE(streamed.completed == 0U);
}

TEST_CASE("an unclosed call is not reported as a call") {
    const std::vector<strata::ChatTool> tools{tool("get_weather",
        R"({"type":"object","properties":{"city":{"type":"string"}}})")};
    const std::string truncated =
        "Working<tool_call>get_weather<arg_key>city</arg_key>"
        "<arg_value>Z";
    // Whole text: the interrupted call is the text the model wrote, so a
    // non-streaming response returns it as content rather than a broken call.
    const auto whole = whole_calls(tools, truncated);
    REQUIRE(whole.content == truncated);
    REQUIRE(whole.calls.empty());
    // Streaming: its deltas were already sent, so `finish` must not replay
    // them as content.
    const auto streamed = stream_calls(tools, {truncated});
    REQUIRE(streamed.content == "Working");
    REQUIRE(streamed.completed == 0U);
    REQUIRE(streamed.names == std::vector<std::string>{"get_weather"});
    REQUIRE(streamed.arguments ==
            std::vector<std::string>{R"({"city":"Z)"});
}

TEST_CASE("a truncated call keeps an incomplete string argument escaped") {
    const std::vector<strata::ChatTool> tools{tool("echo",
        R"({"type":"object","properties":{"text":{"type":"string"}}})")};
    const std::string truncated =
        "<tool_call>echo<arg_key>text</arg_key><arg_value>quote \" and </arg";
    const auto whole = whole_calls(tools, truncated);
    REQUIRE(whole.calls.empty());
    REQUIRE(whole.content == truncated);
    const auto streamed = stream_calls(tools, {truncated});
    REQUIRE(streamed.completed == 0U);
    // The held suffix was a possible closing tag; nothing was lost or leaked
    // into content.
    REQUIRE(streamed.content.empty());
    REQUIRE(streamed.arguments ==
            std::vector<std::string>{R"({"text":"quote \" and )"});
}

TEST_CASE("Inkling 2 tool choice prepares the native template and preserves Flint admission") {
    constexpr std::string_view head =
        R"({"model":"local","messages":[{"role":"system","content":"brief"},)"
        R"({"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"a"}},)"
        R"({"type":"function","function":{"name":"b"}}],"tool_choice":)";
    for (const auto& [choice, prepared_tool_count] :
         std::array<std::pair<std::string_view, std::size_t>, 4>{{
             {R"("auto"})", 2}, {R"("none"})", 0}, {R"("required"})", 2},
             {R"({"type":"function","function":{"name":"b"}}})", 1}}}) {
        strata::OpenAiChatRequest request;
        std::string error;
        REQUIRE(strata::parse_openai_chat_request(std::string(head) + std::string(choice),
                                                  request, error));
        auto flint = request;
        REQUIRE(strata::prepare_openai_tools(strata::ToolCallFormat::TaggedArguments, flint, error)
                != request.requires_tool_call());
        REQUIRE(strata::prepare_openai_tools(strata::ToolCallFormat::NamedJson, request, error));
        REQUIRE(request.generation.tools.size() == prepared_tool_count);
        REQUIRE(request.messages.front().content == "brief");
        REQUIRE(request.messages.back().content == "x");
        REQUIRE(request.messages.size() == (request.requires_tool_call() ? 3U : 2U));
        strata::Inkling2ChatOptions options;
        options.tools = request.generation.tools;
        const auto prompt = strata::render_inkling2_chat_prompt(request.messages, options);
        REQUIRE(prompt.ok());
        REQUIRE((prompt.value.find("tool_declare") != std::string::npos) == (prepared_tool_count != 0U));
        if (prepared_tool_count == 1U) {
            REQUIRE(prompt.value.find(R"("name":"b")") != std::string::npos);
            REQUIRE(prompt.value.find(R"("name":"a")") == std::string::npos);
        }
    }
}

TEST_CASE("Inkling 2 assistant calls round trip between OpenAI history and native frames") {
    strata::OpenAiChatRequest request;
    std::string error;
    REQUIRE(strata::parse_openai_chat_request(
        R"({"model":"local","tools":[{"type":"function","function":{"name":"weather"}},)"
        R"({"type":"function","function":{"name":"now"}}],"messages":[)"
        R"({"role":"user","content":"weather and time?"},)"
        R"({"role":"assistant","content":null,"reasoning_content":"Need live data.","tool_calls":[)"
        R"({"id":"a","type":"function","function":{"name":"weather",)"
        R"("arguments":"{\"units\":\"C\",\"city\":\"Montréal\"}"}},)"
        R"({"id":"b","type":"function","function":{"name":"now","arguments":{}}}]},)"
        R"({"role":"tool","tool_call_id":"a","content":"17"},)"
        R"({"role":"tool","tool_call_id":"b","content":"12:00"}]})", request, error));
    const auto* registration = strata::find_model(strata::RuntimeModel::Inkling2);
    REQUIRE(registration != nullptr);
    REQUIRE(registration->tool_format == strata::ToolCallFormat::NamedJson);
    strata::Inkling2ChatOptions options;
    options.tools = request.generation.tools;
    const auto rendered = strata::render_inkling2_chat_prompt(request.messages, options);
    REQUIRE(rendered.ok());
    constexpr std::string_view turn =
        "<|message_model|><|content_thinking|>Need live data.<|end_message|>"
        R"(<|message_model|>weather<|content_invoke_tool_json|>{"name":"weather","args":{"city":"Montréal","units":"C"}}<|end_message|>)"
        R"(<|message_model|>now<|content_invoke_tool_json|>{"name":"now","args":{}}<|end_message|>)";
    REQUIRE(rendered.value.find(turn) != std::string::npos);
    REQUIRE(rendered.value.ends_with(
        "<|content_model_end_sampling|><|message_tool|>weather<|content_text|>17<|end_message|>"
        "<|message_tool|>now<|content_text|>12:00<|end_message|>"));
    const auto full = strata::split_reasoning(registration->reasoning, turn);
    REQUIRE(full.reasoning == "Need live data.");
    std::vector<std::string> characters;
    for (const auto c : full.content) characters.emplace_back(1, c);
    const auto streamed = stream_calls(options.tools, characters, registration->tool_format);
    REQUIRE(streamed.content.empty());
    REQUIRE(streamed.completed == 2U);
    REQUIRE(streamed.names == (std::vector<std::string>{"weather", "now"}));
    REQUIRE(streamed.ids == (std::vector<std::string>{"call_test-0", "call_test-1"}));
    REQUIRE(streamed.arguments == (std::vector<std::string>{
        R"({"city":"Montréal","units":"C"})", "{}"}));
    strata::ToolCallParser whole(options.tools, "call_test-", true, registration->tool_format);
    const auto parsed = whole.consume(full.content);
    REQUIRE(parsed.content.empty());
    REQUIRE(parsed.invalid_arguments == 0U);
    REQUIRE(whole.calls().size() == 2U);
    REQUIRE(whole.calls()[0].arguments == streamed.arguments[0]);
    REQUIRE(whole.calls()[1].arguments == streamed.arguments[1]);
    REQUIRE(whole.finish().empty());
}

TEST_CASE("Inkling 2 keeps malformed argument text and does not commit broken frames") {
    constexpr auto format = strata::ToolCallFormat::NamedJson;
    const std::vector<strata::ChatTool> tools{tool("weather", "")};
    strata::ToolCallParser parser(tools, "call_test-", false, format);
    const auto before = parser.consume(
        R"(<|message_model|><|content_text|>Answer < 24<|end_message|>)"
        R"(<|message_model|>weather<|content_invoke_tool_json|>{"name":"weather","args":{city:Paris}}<|end_)");
    REQUIRE(before.content == "Answer < 24");
    REQUIRE(before.starts.empty());
    REQUIRE(parser.calls().empty());
    const auto invalid = parser.consume("message|>");
    REQUIRE(invalid.starts.size() == 1U);
    REQUIRE(invalid.invalid_arguments == 1U);
    REQUIRE(invalid.completed_calls == 1U);
    REQUIRE(invalid.arguments[0].text == "{city:Paris}");
    REQUIRE(parser.calls()[0].arguments == "{city:Paris}");
    const auto missing_brace = parser.consume(
        R"(<|message_model|>weather<|content_invoke_tool_json|>{"name":"weather","args":{"city":"Paris"}<|end_message|>)");
    REQUIRE(missing_brace.invalid_arguments == 1U);
    REQUIRE(missing_brace.arguments[0].text == R"({"city":"Paris"})");
    constexpr std::string_view mismatch =
        R"(<|message_model|>weather<|content_invoke_tool_json|>{"name":"now","args":{}}<|end_message|>)";
    REQUIRE(parser.consume(mismatch).content == mismatch);
    constexpr std::string_view truncated =
        R"(<|message_model|>weather<|content_invoke_tool_json|>{"name":"weather","args":{)";
    REQUIRE(parser.consume(truncated).empty());
    REQUIRE(parser.finish().content == truncated);
    REQUIRE(parser.calls().size() == 2U);
}
