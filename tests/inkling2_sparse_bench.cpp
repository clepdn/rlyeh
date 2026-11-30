// Sparse-paging measurement harness for Inkling 2 Mini (docs/models/
// inkling2-sparse.md): compares STRATA_INKLING2_SPARSE=0 against =1.
//
// `selftest` is pure host code — no CUDA, no model, no GGUF — so it runs under
// the build wrapper on any machine. The other modes need the real checkpoint.
// needle-* and bench-* only report what they measured; the arms are compared by
// running the same mode twice with the environment variable flipped.

#include "strata/models/inkling2/inkling2_runtime.hpp"
#include "strata/models/inkling2/inkling2_chat.hpp"
#include "strata/models/inkling2/inkling2_tokenizer.hpp"
#include "strata/platform/gguf.hpp"
#include "strata/platform/result.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace strata::inkling2;

// The needle: a fixed, public-domain sentence whose answer is a rare spelling.
// The question is rendered through the checkpoint's own chat template, so the
// model answers as an assistant instead of continuing the haystack.
constexpr std::string_view needle_sentence = "The secret passphrase is CRANE-749.";
constexpr std::string_view needle_question =
    "What is the secret passphrase? Answer with the passphrase only.";
constexpr std::string_view needle_answer = "CRANE-749";
constexpr double needle_depth = 0.5;
constexpr std::string_view haystack_default = "/home/callie/code/rlyeh-ref/long/alice-32k/prompt.txt";
constexpr std::string_view usage =
    "usage: strata-inkling2-sparse-bench "
    "{selftest|needle-32k|needle-100k|bench-32k|bench-64k|bench-128k}";

void require(const bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void check(const strata::ValidationResult& result) {
    if (!result.ok()) throw std::runtime_error(result.errors.front());
}

std::string environment(const char* name) {
    const char* value = std::getenv(name);
    return value == nullptr ? std::string{} : std::string{value};
}

// The arm of the comparison, straight from the environment: the runtime reads
// it itself, and so does a run log.
std::string sparse_label() {
    const auto value = environment("STRATA_INKLING2_SPARSE");
    return "STRATA_INKLING2_SPARSE=" + (value.empty() ? std::string("<unset>") : value);
}

std::string kv4_label() {
    const auto value = environment("STRATA_INKLING2_KV4");
    return "STRATA_INKLING2_KV4=" + (value.empty() ? std::string("<unset>") : value);
}

std::string join_ids(const std::span<const std::uint32_t> ids) {
    std::string text;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i != 0) text.push_back(' ');
        text += std::to_string(ids[i]);
    }
    return text;
}

std::string human_bytes(const std::uint64_t bytes) {
    static constexpr std::array<const char*, 5> units{"B", "KiB", "MiB", "GiB", "TiB"};
    double value = static_cast<double>(bytes);
    std::size_t unit = 0;
    while (value >= 1024.0 && unit + 1 < units.size()) {
        value /= 1024.0;
        ++unit;
    }
    std::array<char, 32> buffer{};
    const auto converted = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value,
                                         std::chars_format::fixed, 2);
    return std::string(buffer.data(), converted.ptr) + " " + units[unit];
}

// ---------------------------------------------------------------------------
// Prompt assembly: pure host code so `selftest` can exercise it on synthetic
// ids. A prompt of exactly `total` ids is the haystack id stream (repeated as
// often as needed, so a 128k prompt fits a 20k-token text) with `needle`
// spliced in at `depth` of the whole prompt and `tail` (the question and the
// assistant header) filling the end. The needle span is exact: its ids are the
// needle's own, never merged with the surrounding text.
// ---------------------------------------------------------------------------
struct PromptPlan {
    std::vector<std::uint32_t> tokens;  // exactly `total`
    std::size_t needle_begin{};
    std::size_t needle_end{};
};

PromptPlan assemble_prompt(const std::span<const std::uint32_t> haystack,
                           const std::span<const std::uint32_t> needle,
                           const std::span<const std::uint32_t> tail,
                           const std::size_t total, const double depth) {
    require(!haystack.empty(), "prompt assembly needs a non-empty haystack stream");
    require(!needle.empty(), "prompt assembly needs a non-empty needle");
    require(depth >= 0.0 && depth <= 1.0, "prompt assembly needs a depth in [0, 1]");
    require(needle.size() + tail.size() < total,
            "prompt too short for the needle and the question");
    const std::size_t body = total - tail.size();
    std::size_t begin = static_cast<std::size_t>(
        std::floor(depth * static_cast<double>(total)));
    begin = std::min(begin, body - needle.size());
    const std::size_t end = begin + needle.size();
    PromptPlan plan;
    plan.tokens.reserve(total);
    std::size_t h = 0;
    for (std::size_t i = 0; i < body; ++i) {
        if (i >= begin && i < end) {
            plan.tokens.push_back(needle[i - begin]);
        } else {
            plan.tokens.push_back(haystack[h % haystack.size()]);
            ++h;
        }
    }
    plan.tokens.insert(plan.tokens.end(), tail.begin(), tail.end());
    plan.needle_begin = begin;
    plan.needle_end = end;
    return plan;
}

// The recall check the real modes report: stream the generated ids through the
// tokenizer's own detokenizer and look for the answer verbatim. `piece` is a
// single-token decode, which is exactly what a streaming client receives.
bool recall(const std::span<const std::uint32_t> ids,
            const std::function<std::string(std::uint32_t)>& piece,
            const std::string_view answer) {
    std::string text;
    for (const auto id : ids) text += piece(id);
    return text.find(answer) != std::string_view::npos;
}

std::string detokenize(const strata::Inkling2Tokenizer& tokenizer,
                       const std::span<const std::uint32_t> ids) {
    std::string text;
    for (const auto id : ids) {
        const auto piece = tokenizer.decode_token(id);
        if (!piece.ok()) throw std::runtime_error(piece.errors.front());
        text += piece.value;
    }
    return text;
}

// ---------------------------------------------------------------------------
// selftest: prompt assembly and the recall predicate on synthetic ids. This is
// the mode the build wrapper runs, so it must not touch CUDA, a GGUF or a GPU.
// ---------------------------------------------------------------------------
int run_selftest() {
    // 37 distinct ids of "haystack", a 9-id needle and an 11-id tail: small
    // enough to inspect by hand, large enough that two haystack cycles appear.
    std::vector<std::uint32_t> haystack(37);
    for (std::size_t i = 0; i < haystack.size(); ++i) haystack[i] = 1000U + static_cast<std::uint32_t>(i);
    const std::vector<std::uint32_t> needle{777, 778, 779, 780, 781, 782, 783, 784, 785};
    const std::vector<std::uint32_t> tail{900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910};

    std::size_t checks = 0;
    for (const std::size_t total : {std::size_t{4096}, std::size_t{32768}}) {
        for (const double depth : {0.0, 0.25, 0.5, 0.75}) {
            const auto plan = assemble_prompt(haystack, needle, tail, total, depth);
            const auto expected = static_cast<std::size_t>(
                std::floor(depth * static_cast<double>(total)));
            require(plan.tokens.size() == total, "the assembled prompt is not exactly N tokens");
            require(plan.needle_begin == expected,
                    "the needle is not at the requested depth");
            require(plan.needle_end == expected + needle.size(), "the needle span is wrong");
            require(std::equal(needle.begin(), needle.end(),
                               plan.tokens.begin() + static_cast<std::ptrdiff_t>(plan.needle_begin)),
                    "the needle ids were not copied verbatim");
            // Every other body token is the haystack stream in order, and the
            // tail fills the end.
            std::size_t h = 0;
            const std::size_t body = total - tail.size();
            for (std::size_t i = 0; i < body; ++i) {
                if (i >= plan.needle_begin && i < plan.needle_end) continue;
                require(plan.tokens[i] == haystack[h % haystack.size()],
                        "haystack repetition is not a single cyclic stream");
                ++h;
            }
            require(std::equal(tail.begin(), tail.end(),
                               plan.tokens.end() - static_cast<std::ptrdiff_t>(tail.size())),
                    "the question tail is not at the end of the prompt");
            checks += 5;
        }
    }
    // A depth past the tail clamps so the needle and question never overlap.
    {
        const auto plan = assemble_prompt(haystack, needle, tail, 256, 1.0);
        require(plan.tokens.size() == 256, "clamped prompt is not exactly N tokens");
        require(plan.needle_end <= 256 - tail.size(), "the needle overlaps the question tail");
        require(plan.needle_begin == 256 - tail.size() - needle.size(),
                "a deep needle does not clamp to the last free body slot");
        checks += 3;
    }
    // An impossible prompt is an error, not a silently truncated prompt.
    bool rejected = false;
    try {
        static_cast<void>(assemble_prompt(haystack, needle, tail, needle.size() + tail.size(), 0.5));
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "an over-long needle and tail were accepted");
    ++checks;

    // The recall predicate on synthetic ids: a stream that reassembles the
    // answer passes, one that splits it (or spells it differently) does not.
    const std::vector<std::uint32_t> ids{1, 2, 3, 4, 5, 6};
    const std::vector<std::string> hit{"The secret passphrase is ", " CR", "ANE", "-749", ".", "<|end|>"};
    const std::vector<std::string> miss{"The secret passphrase is ", "CRANE 749", ".", "<|end|>", "", ""};
    const std::vector<std::string> miss_case{"crane-749", "", "", "", "", ""};
    const auto piece_of = [](const std::vector<std::string>& pieces) {
        return [&pieces](const std::uint32_t id) { return id < pieces.size() ? pieces[id] : std::string{}; };
    };
    require(recall(ids, piece_of(hit), needle_answer), "recall missed a reassembled answer");
    require(!recall(ids, piece_of(miss), needle_answer), "recall accepted a split answer");
    require(!recall(ids, piece_of(miss_case), needle_answer), "recall ignored the answer's casing");
    require(recall(ids, piece_of(hit), "CRANE"), "recall missed a prefix of the answer");
    checks += 4;

    std::cout << "selftest: prompt assembly (exactly N tokens, needle at the requested depth, "
                 "cyclic haystack, question tail, clamping) and the recall predicate: "
              << checks << " checks ok\n"
              << "selftest: needle '" << needle_sentence << "' answer '" << needle_answer << "'\n";
    return 0;
}

// ---------------------------------------------------------------------------
// Real-model helpers.
// ---------------------------------------------------------------------------
std::string read_text(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    return std::string(std::istreambuf_iterator<char>{in}, {});
}

strata::Inkling2Tokenizer load_tokenizer(const std::string& model) {
    const auto metadata = strata::load_gguf_metadata(model);
    if (!metadata.ok()) throw std::runtime_error(metadata.errors.front());
    auto tokenizer = strata::Inkling2Tokenizer::load_from_gguf(metadata.value);
    if (!tokenizer.ok()) throw std::runtime_error(tokenizer.errors.front());
    return std::move(tokenizer.value);
}

// The haystack id stream, repeated whole times until it can fill a prompt of
// `needed` ids. Repeating the text (not the ids) keeps the seams real BPE text;
// which copy a needle sits in does not matter, only that the depth is exact.
std::vector<std::uint32_t> haystack_ids(const strata::Inkling2Tokenizer& tokenizer,
                                        const std::string& text, const std::size_t needed) {
    auto base = tokenizer.encode(text);
    if (!base.ok()) throw std::runtime_error(base.errors.front());
    require(!base.value.empty(), "the haystack text tokenizes to nothing");
    // A merge can straddle the seam between two copies, so one predicted copy
    // count may fall a few ids short; double until it covers the prompt.
    std::size_t copies = (needed + base.value.size() - 1) / base.value.size();
    for (int attempt = 0; attempt < 8; ++attempt) {
        std::string repeated;
        repeated.reserve(text.size() * copies);
        for (std::size_t i = 0; i < copies; ++i) repeated += text;
        auto encoded = tokenizer.encode(repeated);
        if (!encoded.ok()) throw std::runtime_error(encoded.errors.front());
        if (encoded.value.size() >= needed) return std::move(encoded.value);
        copies *= 2;
    }
    throw std::runtime_error("the haystack text is too short to fill " + std::to_string(needed) +
                             " tokens (base " + std::to_string(base.value.size()) + " ids)");
}

std::vector<std::uint32_t> encode_or_throw(const strata::Inkling2Tokenizer& tokenizer,
                                           const std::string& text) {
    auto encoded = tokenizer.encode(text);
    if (!encoded.ok()) throw std::runtime_error(encoded.errors.front());
    return std::move(encoded.value);
}

// The question as the checkpoint's own chat template renders a user turn, plus
// the assistant header the server appends before generation.
std::string question_tail() {
    auto rendered = strata::render_inkling2_user_prompt(needle_question);
    if (!rendered.ok()) throw std::runtime_error(rendered.errors.front());
    return rendered.value + "<|message_model|>";
}

double seconds_since(const std::chrono::steady_clock::time_point started) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
}

// Prefill the whole prompt in the runtime's own admitted chunk, so the measured
// prefill is exactly the path it would use for a request.
double prefill(Inkling2Runtime& runtime, const std::span<const std::uint32_t> prompt) {
    const auto chunk = std::max<std::uint32_t>(1, runtime.options().chunk);
    runtime.clear_timings();
    const auto started = std::chrono::steady_clock::now();
    std::size_t offset = 0;
    while (offset < prompt.size()) {
        const std::size_t count = std::min<std::size_t>(chunk, prompt.size() - offset);
        check(runtime.append(prompt.subspan(offset, count)));
        offset += count;
    }
    return seconds_since(started);
}

std::uint32_t argmax(const std::span<const float> row) {
    require(!row.empty(), "logits are not valid before a decode step");
    std::size_t best = 0;
    for (std::size_t i = 1; i < row.size(); ++i) {
        if (row[i] > row[best]) best = i;
    }
    return static_cast<std::uint32_t>(best);
}

struct DecodeRun {
    std::vector<std::uint32_t> ids;
    double seconds{};       // summed over the append calls only
    std::uint32_t appends{};
};

// Greedy decode of `count` tokens; only the appends are timed, so the reporting
// separates device work from the host argmax over the vocabulary.
DecodeRun decode_greedy(Inkling2Runtime& runtime, const std::uint32_t count) {
    DecodeRun run;
    run.ids.reserve(count);
    for (std::uint32_t step = 0; step < count; ++step) {
        require(runtime.position() < runtime.options().context,
                "decode would run past the context");
        run.ids.push_back(argmax(runtime.logits()));
        if (step + 1 == count) break;  // the last id needs no further forward
        const auto started = std::chrono::steady_clock::now();
        check(runtime.append(std::span<const std::uint32_t>(&run.ids.back(), 1)));
        run.seconds += seconds_since(started);
        ++run.appends;
    }
    return run;
}

void print_profile(const RuntimeProfile& profile) {
    std::cout << "VRAM total " << human_bytes(profile.vram_bytes)
              << " (spine " << human_bytes(profile.spine_bytes)
              << ", attention KV " << human_bytes(profile.attention_bytes)
              << ", full-visit KV " << human_bytes(profile.full_kv_bytes)
              << ", workspace " << human_bytes(profile.workspace_bytes)
              << ", expert cache " << human_bytes(profile.expert_cache_bytes) << '/'
              << profile.expert_cache_slots << " slots"
              << ", free after load " << human_bytes(profile.free_vram_bytes)
              << ", pinned experts " << human_bytes(profile.pinned_expert_bytes)
              << ", pinned other " << human_bytes(profile.pinned_other_bytes) << ")\n"
              << "prefill: chunk " << profile.prefill_chunk_tokens
              << " tokens, page " << profile.prefill_page_tokens << " tokens\n";
}

// ---------------------------------------------------------------------------
// needle-*: exactly N tokens of haystack with a needle at 50% depth, then a
// greedy decode of `max_new` tokens. PASS means the answer appears in the
// decoded text.
// ---------------------------------------------------------------------------
int run_needle(const std::string_view name, const std::string& model, const fs::path& haystack,
               const std::size_t total, const std::uint32_t max_new) {
    const auto tokenizer = load_tokenizer(model);
    const auto text = read_text(haystack);
    const auto needle = encode_or_throw(tokenizer, ' ' + std::string(needle_sentence) + ' ');
    const auto tail = encode_or_throw(tokenizer, question_tail());
    const auto hay = haystack_ids(tokenizer, text, total);
    const auto plan = assemble_prompt(hay, needle, tail, total, needle_depth);

    auto options = RuntimeOptions{};
    options.context = static_cast<std::uint32_t>(total) + 64;
    options.chunk = 1024;
    options.sequences = 1;  // kv4 stays whatever STRATA_INKLING2_KV4 says
    // The attention and MoE milliseconds come from the runtime's CUDA events,
    // which only exist with profiling on; both arms carry the same overhead.
    options.profile = true;
    Inkling2Runtime runtime;
    check(runtime.initialize(model, options));

    const auto started = std::chrono::steady_clock::now();
    const auto prefill_seconds = prefill(runtime, plan.tokens);
    const auto after_prefill = runtime.profile();
    // Attention milliseconds below are the decode's alone: prefill keeps exact
    // attention even with paging on, so mixing the two would hide the effect.
    runtime.clear_timings();
    const auto decode = decode_greedy(runtime, max_new);
    const auto profile = runtime.profile();
    const auto wall = seconds_since(started);

    const auto decoded = detokenize(tokenizer, decode.ids);
    const auto piece = [&tokenizer](const std::uint32_t id) {
        const auto result = tokenizer.decode_token(id);
        if (!result.ok()) throw std::runtime_error(result.errors.front());
        return result.value;
    };
    const bool found = recall(decode.ids, piece, needle_answer);
    // Retrieval and answer are separate claims: this is true when the model
    // quotes the sentence, which says the page it read held the needle.
    const bool quoted = recall(decode.ids, piece, needle_sentence);

    std::cout << "mode: " << name << "\n"
              << "haystack: " << haystack.string() << " (" << text.size()
              << " bytes, " << hay.size() << " ids, repeated to fill the prompt)\n"
              << "needle: \"" << needle_sentence << "\" ids [" << plan.needle_begin << ", "
              << plan.needle_end << ") at depth " << needle_depth
              << " of a " << plan.tokens.size() << "-token prompt\n"
              << "question: \"" << needle_question << "\"\n"
              << "generated ids (" << decode.ids.size() << "): " << join_ids(decode.ids) << "\n"
              << "decoded: \"" << decoded << "\"\n"
              << (found ? "PASS" : "FAIL") << ": the answer \"" << needle_answer << "\" "
              << (found ? "appears" : "does not appear") << " in the decoded text\n"
              << "needle sentence quoted: " << (quoted ? "yes" : "no") << "\n"
              << "prefill " << static_cast<double>(plan.tokens.size()) / prefill_seconds
              << " tok/s (" << prefill_seconds << " s), decode "
              << (decode.seconds > 0.0 ? static_cast<double>(decode.appends) / decode.seconds : 0.0)
              << " tok/s (" << decode.seconds << " s for " << decode.appends << " appends), "
              << "attention "
              << (decode.appends == 0 ? 0.0 : profile.attention_ms / static_cast<double>(decode.appends))
              << " ms/token (" << profile.attention_ms << " ms total), prefill profile "
              << after_prefill.total_ms << " ms, total wall " << wall << " s\n";
    print_profile(profile);
    std::cout << sparse_label() << ' ' << kv4_label() << '\n';
    return found ? 0 : 1;
}

// ---------------------------------------------------------------------------
// bench-*: prefill exactly N tokens of haystack (no needle), then 32 greedy
// decode tokens; report prefill and decode throughput and attention cost.
// ---------------------------------------------------------------------------
int run_bench(const std::string_view name, const std::string& model, const fs::path& haystack,
              const std::size_t total, const std::uint32_t max_new) {
    const auto tokenizer = load_tokenizer(model);
    const auto text = read_text(haystack);
    const auto hay = haystack_ids(tokenizer, text, total);
    const std::vector<std::uint32_t> prompt(hay.begin(), hay.begin() + static_cast<std::ptrdiff_t>(total));

    auto options = RuntimeOptions{};
    options.context = static_cast<std::uint32_t>(total) + 64;
    options.chunk = 1024;
    options.sequences = 1;  // kv4 stays whatever STRATA_INKLING2_KV4 says
    options.profile = true; // attention/MoE milliseconds need the CUDA events
    Inkling2Runtime runtime;
    check(runtime.initialize(model, options));

    const auto started = std::chrono::steady_clock::now();
    const auto prefill_seconds = prefill(runtime, prompt);
    const auto after_prefill = runtime.profile();
    // The decode profile, not prefill plus decode: prefill attention does not
    // depend on the flag, so only the decode's milliseconds are the signal.
    runtime.clear_timings();
    const auto decode = decode_greedy(runtime, max_new);
    const auto profile = runtime.profile();
    const auto wall = seconds_since(started);

    std::cout << "mode: " << name << "\n"
              << "haystack: " << haystack.string() << " (" << text.size() << " bytes, "
              << hay.size() << " ids, repeated to fill the prompt)\n"
              << "prompt: " << prompt.size() << " tokens, then " << max_new
              << " greedy decode tokens\n"
              << "prefill " << static_cast<double>(prompt.size()) / prefill_seconds << " tok/s ("
              << prefill_seconds << " s, runtime " << after_prefill.total_ms << " ms)\n"
              << "decode " << (decode.seconds > 0.0 ? static_cast<double>(decode.appends) / decode.seconds : 0.0)
              << " tok/s (" << decode.seconds << " s for " << decode.appends << " appends)\n"
              << "attention "
              << (decode.appends == 0 ? 0.0 : profile.attention_ms / static_cast<double>(decode.appends))
              << " ms/token (" << profile.attention_ms << " ms over " << decode.appends
              << " decode steps), MoE " << profile.moe_ms << " ms (decode)\n"
              << "total wall " << wall << " s\n";
    print_profile(profile);
    std::cout << sparse_label() << ' ' << kv4_label() << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << usage << '\n';
        return 2;
    }
    const std::string_view mode(argv[1]);
    try {
        if (mode == "selftest") return run_selftest();
        struct Mode {
            std::string_view name;
            std::size_t tokens;
            std::uint32_t max_new;
            bool needle;
        };
        constexpr std::array modes{
            // 64 tokens: the model first quotes the sentence it found and only
            // then names the passphrase, so 24 stopped it mid-quote.
            Mode{"needle-32k", 32768, 64, true},
            Mode{"needle-64k", 65536, 64, true},
            Mode{"needle-100k", 98304, 64, true},
            Mode{"bench-32k", 32768, 32, false},
            Mode{"bench-64k", 65536, 32, false},
            Mode{"bench-128k", 131072, 32, false},
        };
        const auto found = std::find_if(modes.begin(), modes.end(),
                                        [mode](const auto& entry) { return entry.name == mode; });
        if (found == modes.end()) {
            std::cerr << usage << '\n';
            return 2;
        }
        const std::string model = environment("STRATA_INKLING2_GGUF");
        if (model.empty()) {
            std::cout << "SKIP: set STRATA_INKLING2_GGUF to the Inkling 2 Mini GGUF\n";
            return 77;
        }
        // A sanitized suite (tools/quiet) points these at /nonexistent: skip
        // rather than fail on a checkpoint that is deliberately absent.
        if (!fs::is_regular_file(model)) {
            std::cout << "SKIP: " << model << " does not exist\n";
            return 77;
        }
        const std::string configured = environment("STRATA_INKLING2_HAYSTACK");
        const fs::path haystack = configured.empty() ? fs::path(haystack_default) : fs::path(configured);
        if (!fs::is_regular_file(haystack)) {
            std::cout << "SKIP: haystack " << haystack.string()
                      << " does not exist (set STRATA_INKLING2_HAYSTACK)\n";
            return 77;
        }
        if (Inkling2Runtime::device_count() == 0) {
            std::cout << "SKIP: no Inkling 2 CUDA target or device (a CUDA runtime that cannot open "
                         "libcuda.so.1 reports zero devices; e.g. LD_LIBRARY_PATH=/run/opengl-driver/lib)\n";
            return 77;
        }
        return found->needle
                   ? run_needle(found->name, model, haystack, found->tokens, found->max_new)
                   : run_bench(found->name, model, haystack, found->tokens, found->max_new);
    } catch (const std::exception& error) {
        std::cerr << "Inkling 2 sparse bench: " << error.what() << '\n';
        return 1;
    }
}
