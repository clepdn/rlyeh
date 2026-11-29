// Verify-cost probe for Inkling 2 speculative decoding: how much more does one
// multi-token forward (the verify step) cost than a one-token decode step on
// the real checkpoint? Loads the model, prefills a prompt, then times single
// appends against block appends of the same total token count.
//
// usage: strata-inkling2-spec-bench <prompt.ids> <prefill tokens> <single steps>
//                                   <block sizes csv> <blocks per size> [chunk] [profile]
// env: STRATA_INKLING2_GGUF (required)

#include "strata/models/inkling2/inkling2_runtime.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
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

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "usage: " << argv[0] << " <prompt.ids> <prefill tokens> <single steps> <block sizes csv>"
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
    auto ids = read_ids(argv[1]);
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
