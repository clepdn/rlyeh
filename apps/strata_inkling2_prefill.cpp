// One-shot prefill/decode benchmark for the Inkling 2 runtime.
//
// The track's numbers come from strata-chat, which reports a single tok/s and
// hides the device's own CUDA-event profile. This harness drives
// Inkling2Runtime directly with recorded token IDs, so an A/B of one option is
// one environment variable and the report carries the profile the device
// measured: attention, MoE projection, staging copies and the residency totals.
//
//   strata-inkling2-prefill --model M.gguf --ids prompt.ids [--tokens N]
//                           [--context C] [--chunk K] [--span S] [--profile]
//                           [--decode N] [--label TEXT]
//
// The IDs are the long-context fixtures' prompt.ids (whitespace-separated
// integers); --tokens takes a prefix of them, which is what makes the 1k, 10k
// and 32k shapes comparable.
#include "strata/models/inkling2/inkling2_runtime.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace strata::inkling2;

void usage() {
    std::cerr <<
        R"(strata-inkling2-prefill -- prefill benchmark for the Inkling 2 runtime

usage:
  strata-inkling2-prefill --model FILE.gguf --ids FILE [options]

required:
  --model FILE               Inkling-2-Mini GGUF
  --ids FILE                 whitespace-separated token IDs

options:
  --tokens N                 use the first N ids (default: all)
  --context N                context window (default: tokens + decode + 8)
  --chunk N                  prefill chunk capacity (default 1024)
  --span N                   visit-major page in tokens, 0 for the chunked path
  --decode N                 decode N tokens after the prefill (default 0)
  --profile                  record the device's CUDA-event profile
  --label TEXT               printed with every line
  --repeat N                 run the prefill N times (default 1), report each
  --dump FILE                write the final logits as raw f32, for bit compares
)";
}

struct Options {
    std::string model, ids_path, label;
    std::size_t tokens{};
    std::uint32_t context{}, chunk{1024}, span{}, decode{};
    int repeat{1};
    std::string dump;
    bool profile{};
};

bool parse(int argc, char** argv, Options& o) {
    auto need = [&](int& i) -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        auto number = [&](std::uint64_t& out) {
            const char* text = need(i);
            if (!text) return false;
            const auto end = text + std::string_view(text).size();
            const auto parsed = std::from_chars(text, end, out);
            return parsed.ec == std::errc{} && parsed.ptr == end;
        };
        if (a == "--model") { const char* v = need(i); if (!v) return false; o.model = v; }
        else if (a == "--ids") { const char* v = need(i); if (!v) return false; o.ids_path = v; }
        else if (a == "--label") { const char* v = need(i); if (!v) return false; o.label = v; }
        else if (a == "--tokens") { std::uint64_t v{}; if (!number(v)) return false; o.tokens = v; }
        else if (a == "--context") { std::uint64_t v{}; if (!number(v)) return false; o.context = static_cast<std::uint32_t>(v); }
        else if (a == "--chunk") { std::uint64_t v{}; if (!number(v)) return false; o.chunk = static_cast<std::uint32_t>(v); }
        else if (a == "--span") { std::uint64_t v{}; if (!number(v)) return false; o.span = static_cast<std::uint32_t>(v); }
        else if (a == "--decode") { std::uint64_t v{}; if (!number(v)) return false; o.decode = static_cast<std::uint32_t>(v); }
        else if (a == "--repeat") { std::uint64_t v{}; if (!number(v)) return false; o.repeat = static_cast<int>(v); }
        else if (a == "--dump") { const char* v = need(i); if (!v) return false; o.dump = v; }
        else if (a == "--profile") o.profile = true;
        else if (a == "--help" || a == "-h") { usage(); std::exit(0); }
        else { std::cerr << "unknown option " << a << '\n'; return false; }
    }
    return !o.model.empty() && !o.ids_path.empty();
}

std::vector<std::uint32_t> read_ids(const std::string& path) {
    std::ifstream in(path);
    std::vector<std::uint32_t> ids;
    for (std::string token; in >> token;) {
        std::uint32_t id{};
        const auto end = token.data() + token.size();
        const auto parsed = std::from_chars(token.data(), end, id);
        if (parsed.ec != std::errc{} || parsed.ptr != end) {
            std::cerr << "malformed token id '" << token << "' in " << path << '\n';
            std::exit(2);
        }
        ids.push_back(id);
    }
    return ids;
}

double seconds(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

void print_profile(const char* label, const RuntimeProfile& p, double prefill_tokens, double prefill_seconds,
                   double decode_tokens, double decode_seconds) {
    const double hit = p.expert_uses ? 100.0 * static_cast<double>(p.expert_vram_uses) /
                                           static_cast<double>(p.expert_uses) : 0.0;
    std::cout << label << " prefill_tokens=" << prefill_tokens << " prefill_s=" << std::fixed << std::setprecision(3)
              << prefill_seconds << " prefill_tok_s=" << (prefill_seconds > 0 ? prefill_tokens / prefill_seconds : 0.0)
              << " ms_per_token=" << (prefill_tokens > 0 ? 1000.0 * prefill_seconds / prefill_tokens : 0.0) << '\n';
    if (decode_tokens > 0) {
        std::cout << label << " decode_tokens=" << decode_tokens << " decode_s=" << decode_seconds
                  << " decode_tok_s=" << (decode_seconds > 0 ? decode_tokens / decode_seconds : 0.0) << '\n';
    }
    std::cout << label << " total_ms=" << p.total_ms << " attention_ms=" << p.attention_ms << " moe_ms=" << p.moe_ms
              << " projection_ms=" << p.projection_ms << " pre_attention_ms=" << p.pre_attention_ms
              << " pre_moe_ms=" << p.pre_moe_ms << " launch_ms=" << p.launch_ms
              << " residency_ms=" << p.residency_ms << '\n';
    std::cout << label << " stage_ms=" << p.stage_ms << " stage_copy_ms=" << p.stage_copy_ms
              << " project_kernel_ms=" << p.project_kernel_ms << " staged_experts=" << p.staged_experts
              << " staged_bytes=" << p.staged_bytes << '\n';
    std::cout << label << " expert_uses=" << p.expert_uses << " vram_uses=" << p.expert_vram_uses << " hit=" << hit
              << "% promotions=" << p.promotions << " promoted_bytes=" << p.promoted_bytes
              << " cpu_routes=" << p.cpu_routes << " cpu_ms=" << p.cpu_ms << '\n';
    std::cout << label << " chunk=" << p.prefill_chunk_tokens << " page=" << p.prefill_page_tokens
              << " vram=" << (p.vram_bytes >> 20) << "MiB spine=" << (p.spine_bytes >> 20)
              << "MiB attention=" << (p.attention_bytes >> 20) << "MiB workspace=" << (p.workspace_bytes >> 20)
              << "MiB arena=" << (p.expert_cache_bytes >> 20) << "MiB slots=" << p.expert_cache_slots
              << " free=" << (p.free_vram_bytes >> 20) << "MiB pinned=" << (p.pinned_expert_bytes >> 20) << "MiB\n";
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    if (!parse(argc, argv, options)) {
        usage();
        return 2;
    }
    auto ids = read_ids(options.ids_path);
    if (options.tokens == 0 || options.tokens > ids.size()) options.tokens = ids.size();
    ids.resize(options.tokens);
    if (options.context == 0) {
        options.context = static_cast<std::uint32_t>(ids.size() + options.decode + 8);
    }
    const std::string label = options.label.empty() ? "bench" : options.label;

    RuntimeOptions opts;
    opts.context = options.context;
    opts.chunk = options.chunk;
    opts.prefill_span = options.span;
    opts.profile = options.profile;
    opts.record_routes = false;

    Inkling2Runtime runtime;
    const auto started = std::chrono::steady_clock::now();
    if (auto result = runtime.initialize(options.model, opts); !result.ok()) {
        for (const auto& error : result.errors) std::cerr << "error: " << error << '\n';
        return 1;
    }
    const auto admitted = runtime.options();
    std::cout << label << " load_s=" << std::fixed << std::setprecision(2)
              << seconds(started, std::chrono::steady_clock::now()) << " chunk=" << admitted.chunk
              << " span=" << admitted.prefill_span << '\n';

    for (int run = 0; run < options.repeat; ++run) {
        runtime.clear_timings();
        if (run > 0) {
            if (auto result = runtime.reset(); !result.ok()) {
                std::cerr << "error: " << result.errors.front() << '\n';
                return 1;
            }
        }
        const auto prefill_start = std::chrono::steady_clock::now();
        if (auto result = runtime.append(ids); !result.ok()) {
            std::cerr << "error: " << result.errors.front() << '\n';
            return 1;
        }
        const auto prefill_end = std::chrono::steady_clock::now();
        double decode_seconds = 0.0;
        double decoded = 0.0;
        if (options.decode > 0) {
            std::uint32_t next = 0;
            const auto row = runtime.logits();
            if (!row.empty()) {
                next = static_cast<std::uint32_t>(
                    std::max_element(row.begin(), row.end()) - row.begin());
            }
            std::vector<std::uint32_t> step{next};
            const auto decode_start = std::chrono::steady_clock::now();
            for (std::uint32_t i = 0; i < options.decode; ++i) {
                if (auto result = runtime.append(step); !result.ok()) {
                    std::cerr << "error: " << result.errors.front() << '\n';
                    return 1;
                }
                const auto logits = runtime.logits();
                if (logits.empty()) break;
                step[0] = static_cast<std::uint32_t>(
                    std::max_element(logits.begin(), logits.end()) - logits.begin());
                decoded += 1.0;
            }
            decode_seconds = seconds(decode_start, std::chrono::steady_clock::now());
        }
        if (!options.dump.empty()) {
            std::ofstream out(options.dump, std::ios::binary | std::ios::trunc);
            const auto logits = runtime.logits();
            out.write(reinterpret_cast<const char*>(logits.data()),
                      static_cast<std::streamsize>(logits.size() * sizeof(float)));
            if (!out) {
                std::cerr << "error: cannot write " << options.dump << '\n';
                return 1;
            }
            std::cout << label << " dumped " << logits.size() << " logits to " << options.dump << '\n';
        }
        const auto profile = runtime.profile();
        print_profile(label.c_str(), profile, static_cast<double>(ids.size()), seconds(prefill_start, prefill_end),
                      decoded, decode_seconds);
    }
    return 0;
}
