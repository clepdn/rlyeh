// Verify-cost probe for Inkling 2 speculative decoding: how much more does one
// multi-token forward (the verify step) cost than a one-token decode step on
// the real checkpoint? Loads the model, prefills a prompt, then times single
// appends against block appends of the same total token count.
//
// usage: strata-inkling2-spec-bench <prompt.ids> <prefill tokens> <single steps>
//                                   <block sizes csv> <blocks per size> [chunk] [profile]
// env: STRATA_INKLING2_GGUF (required)

#include "strata/models/inkling2/inkling2_runtime.hpp"
#include "strata/models/inkling2/inkling2_tokenizer.hpp"
#include "strata/platform/gguf.hpp"
#include "../src/models/inkling2/inkling2_sequence.hpp"
#include "strata/engine/model_executor.hpp"

#include <string_view>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace strata::inkling2;
using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void check(const strata::ValidationResult& result) {
    if (!result.ok()) throw std::runtime_error(result.errors.front());
}

std::uint32_t number(std::string_view text) {
    std::uint32_t value{};
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ptr != end || parsed.ec != std::errc{}) throw std::runtime_error("bad number: " + std::string(text));
    return value;
}

std::vector<std::uint32_t> numbers(std::string_view text) {
    std::vector<std::uint32_t> values;
    while (!text.empty()) {
        const auto comma = text.find(',');
        values.push_back(number(text.substr(0, comma)));
        if (comma == std::string_view::npos) break;
        text.remove_prefix(comma + 1);
    }
    return values;
}

std::vector<std::uint32_t> read_ids(const char* path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error(std::string("cannot read ") + path);
    std::vector<std::uint32_t> ids;
    for (std::string token; in >> token;) {
        std::uint32_t id{};
        const auto end = token.data() + token.size();
        const auto parsed = std::from_chars(token.data(), end, id);
        if (parsed.ptr != end || parsed.ec != std::errc{}) throw std::runtime_error("bad token id in " + std::string(path));
        ids.push_back(id);
    }
    return ids;
}

// A prompt is either a file of whitespace-separated token ids or, when it ends
// in `.txt`, text the checkpoint's own tokenizer encodes: the fixtures are ids,
// but a prose/code/tool prompt is easier to keep as text, and every machine with
// the model can then tokenize it instead of shipping a second tool.
std::vector<std::uint32_t> read_prompt(const char* path) {
    const std::string name(path);
    if (name.size() < 4 || name.compare(name.size() - 4, 4, ".txt") != 0) return read_ids(path);
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(std::string("cannot read ") + path);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const char* gguf = std::getenv("STRATA_INKLING2_GGUF");
    if (gguf == nullptr || *gguf == '\0') throw std::runtime_error("set STRATA_INKLING2_GGUF to tokenize a .txt prompt");
    auto metadata = strata::load_gguf_metadata(gguf);
    if (!metadata.ok()) throw std::runtime_error(metadata.errors.empty() ? "bad GGUF" : metadata.errors.front());
    auto tokenizer = strata::Inkling2Tokenizer::load_from_gguf(metadata.value);
    if (!tokenizer.ok()) throw std::runtime_error(tokenizer.errors.empty() ? "bad tokenizer" : tokenizer.errors.front());
    auto encoded = tokenizer.value.encode(text);
    if (!encoded.ok()) throw std::runtime_error(encoded.errors.empty() ? "cannot encode" : encoded.errors.front());
    return encoded.value;
}

void report(const char* label, const RuntimeProfile& p, std::uint64_t tokens, std::uint64_t steps) {
    const auto per = [&](double ms) { return ms / static_cast<double>(tokens); };
    std::cout.precision(4);
    std::cout << label << " steps=" << steps << " tokens=" << tokens << " ms/step=" << p.total_ms / static_cast<double>(steps)
              << " ms/token=" << per(p.total_ms) << " attention=" << per(p.attention_ms) << " moe=" << per(p.moe_ms)
              << " projection=" << per(p.projection_ms) << " gather=" << per(p.gather_ms)
              << " pre_attention=" << per(p.pre_attention_ms) << " pre_moe=" << per(p.pre_moe_ms)
              << " residency=" << per(p.residency_ms) << " launch=" << per(p.launch_ms)
              << " hit=" << (p.expert_uses ? 100.0 * static_cast<double>(p.expert_vram_uses) / static_cast<double>(p.expert_uses) : 0.0)
              << "% cpu_routes=" << static_cast<double>(p.cpu_routes) / static_cast<double>(tokens) << '\n';
}

void summarize(const std::string& label, std::vector<double> values, double reference_median) {
    std::sort(values.begin(), values.end());
    const double median = values[values.size() / 2];
    std::cout << label << " median_ms=" << median << " best_ms=" << values.front() << " worst_ms=" << values.back()
              << " vs_decode=" << (reference_median > 0.0 ? median / reference_median : 0.0) << '\n';
}


// A second mode: the gate and the number together. `spec <prompt.ids> <prefill>
// <decode tokens>` runs the prompt greedily twice -- once one token per step
// and once through the DSpark drafter -- compares the emitted token ids and
// prints both rates plus the acceptance. Needs STRATA_INKLING2_MTP and
// STRATA_INKLING2_SPEC=1.
int run_speculation(const char* ids_path, std::uint32_t prefill_tokens, std::uint32_t decode_tokens) {
    // Unbuffered: a run that aborts after the results (a heap problem used to
    // surface in the control pass) still reports what it measured.
    std::cout << std::unitbuf;
    auto ids = read_prompt(ids_path);
    if (ids.size() < prefill_tokens) throw std::runtime_error("prompt.ids is too short");
    RuntimeOptions options;
    options.context = prefill_tokens + decode_tokens + 16;
    options.chunk = 1024;
    options.speculation = true;
    options.snapshot_gib = 0.0;
    Inkling2Runtime runtime;
    check(runtime.initialize(std::getenv("STRATA_INKLING2_GGUF"), options));
    auto profile = runtime.profile();
    std::cout << "context=" << runtime.options().context << " chunk=" << runtime.options().chunk
              << " arena=" << profile.expert_cache_bytes / (1ULL << 20) << "MiB slots="
              << profile.expert_cache_slots << " drafter=" << (runtime.drafter() != nullptr ? "on" : "off")
              << " drafter_vram=" << profile.drafter_bytes / (1ULL << 20) << "MiB\n";
    const auto prompt = std::span(ids).first(prefill_tokens);

    // One greedy decode of `count` tokens from a fresh sequence: prefill, then
    // one-token appends. Run twice, it is the gate's control.
    // STRATA_INKLING2_SPEC_DEBUG: the same per-step fingerprint the speculative
    // loop prints, so the two runs' logits can be compared step by step.
    const bool debug_steps = [] {
        const char* value = std::getenv("STRATA_INKLING2_SPEC_DEBUG");
        return value != nullptr && *value != '\0';
    }();
    const auto trace_step = [&](const char* label, std::uint32_t index, std::uint32_t token,
                                std::span<const float> row) {
        if (!debug_steps) return;
        float top = -INFINITY, second = -INFINITY;
        for (const float value : row) {
            if (value > top) {
                second = top;
                top = value;
            } else if (value > second) {
                second = value;
            }
        }
        std::fprintf(stderr, "[%s] step %u token %u top %.9g second %.9g\n", label, index, token,
                     static_cast<double>(top), static_cast<double>(second));
    };
    const auto decode_plain = [&](std::uint32_t count, const char* label) {
        check(runtime.reset());
        auto started = Clock::now();
        check(runtime.append(prompt));
        const double prefill = seconds_since(started);
        std::vector<std::uint32_t> tokens;
        started = Clock::now();
        for (std::uint32_t i = 0; i < count; ++i) {
            const auto logits = runtime.logits();
            std::uint32_t best = 0;
            for (std::uint32_t v = 1; v < logits.size(); ++v) {
                if (logits[v] > logits[best]) best = v;
            }
            trace_step(label, i, best, logits);
            tokens.push_back(best);
            check(runtime.append(std::span<const std::uint32_t>(&best, 1)));
        }
        return std::make_pair(tokens, std::make_pair(prefill, seconds_since(started)));
    };

    // 1. plain greedy
    auto first = decode_plain(decode_tokens, "plain");
    const std::vector<std::uint32_t>& plain = first.first;
    const double prefill_seconds = first.second.first;
    const double plain_seconds = first.second.second;
    auto started = Clock::now();

    // 2. the same through the drafter
    SequenceLedger ledger;
    PromptSnapshot snapshot(0);
    DrafterLedger drafter_ledger;
    SequencePresentation presentation;
    presentation.vocabulary = static_cast<std::uint32_t>(runtime.logits().size());
    presentation.keep_frames = true;
    presentation.decode = [](std::uint32_t token) {
        strata::ParseResult<std::string> piece;
        piece.value = std::to_string(token);
        return piece;
    };
    strata::GenerationOptions gen;
    gen.maximum_new_tokens = decode_tokens;
    gen.sampling = strata::greedy_sampling();
    started = Clock::now();
    const auto result = generate_sequence_speculative(runtime, ledger, snapshot, drafter_ledger, prompt, gen,
                                                     presentation, false, {});
    const double spec_seconds = seconds_since(started);
    if (!result.ok()) throw std::runtime_error(result.errors.front());
    const auto& spec = result.generated_token_ids;
    std::size_t matching = 0;
    for (std::size_t i = 0; i < std::min(plain.size(), spec.size()); ++i) matching += plain[i] == spec[i] ? 1U : 0U;
    // The spec run prefills inside generate_sequence_speculative, the plain loop
    // does not: compare decode against decode.
    const double spec_prefill = result.metrics.prefill_seconds;
    const double spec_decode = std::max(0.0, spec_seconds - spec_prefill);
    std::cout.precision(4);
    std::cout << "plain  tokens=" << plain.size() << " seconds=" << plain_seconds
              << " tok/s=" << static_cast<double>(plain.size()) / plain_seconds << '\n';
    std::cout << "spec   tokens=" << spec.size() << " seconds=" << spec_decode
              << " tok/s=" << (spec_decode > 0.0 ? static_cast<double>(spec.size()) / spec_decode : 0.0)
              << " prefill=" << spec_prefill
              << " blocks=" << result.metrics.verify_blocks.value_or(0)
              << " accepted/block=" << result.metrics.accepted_per_block.value_or(0.0) << '\n';
    // The control: a second plain decode, after the speculative run has moved the
    // expert residency. If these two disagree the target's own bits depend on
    // residency and the identity comparison above is between two moving targets.
    // A reset the CPU expert handshake refuses (a reply still in flight) is
    // reported rather than fatal: the identity line matters more.
    try {
        const auto second = decode_plain(decode_tokens, "control");
        std::size_t control = 0;
        for (std::size_t i = 0; i < std::min(plain.size(), second.first.size()); ++i) {
            control += plain[i] == second.first[i] ? 1U : 0U;
        }
        // The control is also the warm baseline: it runs with the expert arena
        // exactly as warm as the speculative pass left it, so its rate is what
        // plain decode costs once the model has seen this prompt.
        std::cout.precision(4);
        std::cout << "control " << control << "/" << std::min(plain.size(), second.first.size())
                  << " plain-vs-plain tokens match"
                  << " warm_tok/s=" << static_cast<double>(second.first.size()) / second.second.second << '\n';
    } catch (const std::exception& error) {
        std::cout << "control unavailable: " << error.what() << '\n';
    }
    std::cout << "identity " << matching << "/" << std::min(plain.size(), spec.size()) << " tokens match";
    if (matching != std::min(plain.size(), spec.size())) {
        for (std::size_t i = 0; i < matching; ++i) std::cout << ' ';
        std::cout << "(first difference at index " << matching << ")";
    }
    std::cout << "   prefill " << prefill_seconds << " s\n";
    return matching == std::min(plain.size(), spec.size()) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string_view(argv[1]) == "spec") {
        if (argc < 5) {
            std::cerr << "usage: " << argv[0] << " spec <prompt.ids|prompt.txt> <prefill tokens> <decode tokens>\n";
            return 2;
        }
        return run_speculation(argv[2], number(argv[3]), number(argv[4]));
    }
    if (argc < 6) {
        std::cerr << "usage: " << argv[0] << " <prompt.ids|prompt.txt> <prefill tokens> <single steps> <block sizes csv>"
                     " <blocks per size> [chunk] [profile]\n";
        return 2;
    }
    const char* gguf = std::getenv("STRATA_INKLING2_GGUF");
    if (gguf == nullptr || *gguf == '\0') {
        std::cerr << "set STRATA_INKLING2_GGUF\n";
        return 77;
    }
    const auto prompt_tokens = number(argv[2]);
    const auto single_steps = number(argv[3]);
    const auto sizes = numbers(argv[4]);
    const auto blocks = number(argv[5]);
    std::uint32_t widest = 1;
    for (const auto s : sizes) widest = std::max(widest, s);
    std::uint32_t tail = single_steps;
    for (const auto s : sizes) tail += s * blocks;
    auto ids = read_prompt(argv[1]);
    if (ids.size() < prompt_tokens + tail) throw std::runtime_error("prompt.ids is too short for the requested steps");

    RuntimeOptions options;
    options.context = prompt_tokens + tail + 8;
    options.chunk = argc > 6 ? number(argv[6]) : 1024U;
    options.profile = argc > 7 && number(argv[7]) != 0;
    Inkling2Runtime runtime;
    check(runtime.initialize(gguf, options));
    const auto effective = runtime.options();
    const auto profile = runtime.profile();
    std::cout << "context=" << effective.context << " chunk=" << effective.chunk << " page=" << profile.prefill_chunk_tokens
              << " vram=" << profile.vram_bytes / (1ULL << 20) << "MiB spine=" << profile.spine_bytes / (1ULL << 20)
              << "MiB attention=" << profile.attention_bytes / (1ULL << 20) << "MiB arena="
              << profile.expert_cache_bytes / (1ULL << 20) << "MiB slots=" << profile.expert_cache_slots
              << " free=" << profile.free_vram_bytes / (1ULL << 20) << "MiB\n";

    auto started = Clock::now();
    check(runtime.append(std::span(ids).first(prompt_tokens)));
    const double prefill_seconds = seconds_since(started);
    std::cout << "prefill tokens=" << prompt_tokens << " seconds=" << prefill_seconds
              << " tok/s=" << static_cast<double>(prompt_tokens) / prefill_seconds << '\n';

    runtime.clear_timings();
    std::vector<double> single_ms;
    for (std::uint32_t i = 0; i < single_steps; ++i) {
        started = Clock::now();
        check(runtime.append(std::span(ids).subspan(prompt_tokens + i, 1)));
        single_ms.push_back(seconds_since(started) * 1000.0);
    }
    if (effective.profile) report("single", runtime.profile(), single_steps, single_steps);
    auto sorted = single_ms;
    std::sort(sorted.begin(), sorted.end());
    const double single_median = sorted[sorted.size() / 2];
    summarize("single", single_ms, 0.0);

    std::size_t base = prompt_tokens + single_steps;
    for (const auto size : sizes) {
        runtime.clear_timings();
        std::vector<double> block_ms;
        for (std::uint32_t b = 0; b < blocks; ++b) {
            started = Clock::now();
            check(runtime.append(std::span(ids).subspan(base, size)));
            block_ms.push_back(seconds_since(started) * 1000.0);
            base += size;
        }
        if (effective.profile) report(("block" + std::to_string(size)).c_str(), runtime.profile(),
                                     static_cast<std::uint64_t>(blocks) * size, blocks);
        summarize("block" + std::to_string(size), block_ms, single_median);
        std::cout << "block" << size << " ms/token=" << (block_ms[block_ms.size() / 2] / static_cast<double>(size)) << '\n';
    }
    (void)widest;
    return 0;
}
