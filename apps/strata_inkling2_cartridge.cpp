// strata-inkling2-cartridge: pack, inspect and measure KV cartridges.
//
// docs/models/inkling2-cartridges.md is the design. This tool is the only
// writer of a cartridge and the measurement harness for the feature:
//
//   inspect  <file.cart>                     header and sizes, no model
//   plan     --dir D --prompt-file F         the segments a request would use
//   pack     --model M --file F --out D      prefill a file standalone, save it
//   compare  --model M --prompt-file F --dir D
//                                            full prefill against mounts: logits,
//                                            top-1, KL, seconds. --condition also
//                                            builds a cartridge from the prompt's
//                                            real prefix and mounts it, which
//                                            must be bit-identical: that row is
//                                            the mount's own error, and the
//                                            standalone row's excess over it is
//                                            the prefix + log-scale-tau shift.
//   qa       --model M --prompt-file F --dir D --expect WORD
//                                            greedy answers both ways over the
//                                            same prompt, and whether each names
//                                            the expected word
//   bench    --model M --dir D --repo P --context C
//                                            an agent-shaped re-read of real
//                                            files, flag off against flag on
//
// Everything that loads the checkpoint must run under
// tools/modelrun flock /tmp/rlyeh-gpu.lock, like every other model run here.

#include "strata/models/inkling2/inkling2_cartridge.hpp"
#include "strata/models/inkling2/inkling2_runtime.hpp"
#include "strata/models/inkling2/inkling2_tokenizer.hpp"
#include "strata/platform/gguf.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace strata::inkling2;
using strata::ValidationResult;
using Clock = std::chrono::steady_clock;

constexpr char kSystemFrame[] =
    "<|message_system|><|content_text|>Thinking effort level: 0.1<|end_message|>";
// The frame a file follows inside a tool result, then the file's own bytes.
// Ending the prefix on <|content_text|> matters for more than plausibility: the
// tokenizer encodes the text after a control token as its own byte segment, so
// a cartridge packed behind this frame tokenizes exactly as the same file does
// inside a request.
constexpr char kToolFrame[] =
    "<|message_user|><|content_text|>Reference files follow.<|end_message|>"
    "<|message_tool|><|content_text|>";

void fail(const std::string& message) {
    std::cerr << "strata-inkling2-cartridge: " << message << '\n';
    std::exit(2);
}

void check(const ValidationResult& result) {
    if (!result.ok()) fail(result.errors.empty() ? "unknown error" : result.errors.front());
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) fail("cannot read " + path);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::string mib(std::uint64_t bytes) {
    char text[32]{};
    std::snprintf(text, sizeof(text), "%.1f MiB", static_cast<double>(bytes) / (1024.0 * 1024.0));
    return text;
}

struct Arguments {
    std::string command;
    std::map<std::string, std::string> values;
    std::vector<std::string> positional;

    Arguments() = default;

    explicit Arguments(int argc, char** argv) {
        if (argc < 2) usage();
        command = argv[1];
        for (int i = 2; i < argc; ++i) {
            std::string_view argument = argv[i];
            if (argument.rfind("--", 0) == 0) {
                std::string key(argument.substr(2));
                if (key == "kv4" || key == "rings" || key == "condition" || key == "raw") {
                    values[key] = "1";
                    continue;
                }
                if (i + 1 >= argc) fail("missing value for " + key);
                values[key] = argv[++i];
            } else {
                positional.push_back(std::string(argument));
            }
        }
    }

    [[nodiscard]] bool has(const std::string& key) const { return values.count(key) != 0; }
    [[nodiscard]] std::string get(const std::string& key, const std::string& fallback = {}) const {
        const auto it = values.find(key);
        return it == values.end() ? fallback : it->second;
    }
    [[nodiscard]] std::uint64_t number(const std::string& key, std::uint64_t fallback) const {
        if (!has(key)) return fallback;
        return std::strtoull(values.at(key).c_str(), nullptr, 10);
    }
    [[noreturn]] static void usage() {
        std::cerr <<
            "usage: strata-inkling2-cartridge <command> [options]\n"
            "  inspect  <file.cart>\n"
            "  plan     --dir D --prompt-file F [--min-tokens N] [--context C] [--kv4]\n"
            "  pack     --model M --file F --out D [--max-tokens N] [--context C]\n"
            "           [--kv4] [--rings] [--chunk N] [--seam S] [--sink-prefix none]\n"
            "           (--seam defaults to 1024 above 8192 tokens; 0 disables)\n"
            "  pack-repo --model M --repo P --out D [--reads N] [--context C] [--rings]\n"
            "  selfcheck --model M [--prompt-file F] [--dir D] [--repo P] [--expect W]\n"
            "            [--pack-file F --pack-out D --seam S --rings] [--condition]\n"
            "            [--context C] [--decode N]   (all checks in one model load)\n"
            "  verify   --model M [--tokens N] [--rows-only] [--split K]\n"
            "  compare  --model M --prompt-file F --dir D [--decode N] [--condition]\n"
            "  qa       --model M --prompt-file F --dir D --expect WORD [--new-tokens N]\n"
            "  bench    --model M --dir D --repo P --context C [--reads N]\n"
            "           [--max-file-tokens N] [--decode N]\n";
        std::exit(2);
    }
};

struct Model {
    Inkling2Runtime runtime;
    strata::Inkling2Tokenizer tokenizer;
    RuntimeOptions options;
};

void load_model(Model& model, const Arguments& args) {
    const auto path = args.get("model");
    if (path.empty()) fail("--model is required");
    auto metadata = strata::load_gguf_metadata(path);
    if (!metadata.ok()) fail(metadata.errors.front());
    auto tokenizer = strata::Inkling2Tokenizer::load_from_gguf(metadata.value);
    if (!tokenizer.ok()) fail(tokenizer.errors.front());
    model.tokenizer = std::move(tokenizer.value);
    RuntimeOptions options;
    options.device = static_cast<int>(args.number("device", 0));
    options.chunk = static_cast<std::uint32_t>(args.number("chunk", 1024));
    options.context = static_cast<std::uint32_t>(args.number("context", 4096));
    options.kv4 = args.has("kv4");
    check(model.runtime.initialize(path, options));
    model.options = model.runtime.options();
}

std::vector<std::uint32_t> encode_text(const Model& model, std::string_view text) {
    auto encoded = model.tokenizer.encode(text);
    if (!encoded.ok()) fail(encoded.errors.front());
    return encoded.value;
}

std::string decode_tokens(const Model& model, std::span<const std::uint32_t> tokens) {
    auto text = model.tokenizer.decode(tokens);
    return text.ok() ? text.value : std::string();
}

std::size_t top1(std::span<const float> row) {
    return static_cast<std::size_t>(std::max_element(row.begin(), row.end()) - row.begin());
}

struct Run {
    double prefilled_seconds{};
    std::uint64_t prefilled{};
    std::uint64_t mounted{};
    std::uint64_t mount_bytes{};
    std::size_t mounts{};
    std::vector<std::vector<float>> rows;
    std::vector<std::uint32_t> teacher;
};

struct Delta {
    double max_abs{}, rel_l2{}, kl{};
    bool top1{};
};

Delta delta(std::span<const float> actual, std::span<const float> reference) {
    Delta result;
    double noise = 0.0, signal = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double difference = static_cast<double>(actual[i]) - reference[i];
        noise += difference * difference;
        signal += static_cast<double>(reference[i]) * reference[i];
        result.max_abs = std::max(result.max_abs, std::fabs(difference));
    }
    result.rel_l2 = std::sqrt(noise / std::max(signal, 1e-30));
    result.top1 = top1(actual) == top1(reference);
    // KL over the reference's 64 most likely tokens, renormalized: the tail is
    // 200k logits whose absolute values do not matter to a decision.
    std::vector<std::size_t> order(reference.size());
    std::iota(order.begin(), order.end(), 0U);
    const std::size_t width = std::min<std::size_t>(64U, order.size());
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(width), order.end(),
                      [&](std::size_t a, std::size_t b) { return reference[a] > reference[b]; });
    std::vector<double> p(width), q(width);
    const double reference_max = reference[order[0]];
    const double actual_max = actual[order[0]];
    double p_sum = 0.0, q_sum = 0.0;
    for (std::size_t i = 0; i < width; ++i) {
        p[i] = std::exp(static_cast<double>(reference[order[i]]) - reference_max);
        q[i] = std::exp(static_cast<double>(actual[order[i]]) - actual_max);
        p_sum += p[i];
        q_sum += q[i];
    }
    for (std::size_t i = 0; i < width; ++i) {
        p[i] /= p_sum;
        q[i] /= q_sum;
        result.kl += p[i] * std::log(std::max(p[i], 1e-12) / std::max(q[i], 1e-12));
    }
    return result;
}

std::size_t differing_bytes(std::span<const std::byte> a, std::span<const std::byte> b) {
    std::size_t count = 0U;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) count += a[i] != b[i];
    return count + (a.size() > b.size() ? a.size() - b.size() : b.size() - a.size());
}

struct Report {
    std::size_t steps{};
    std::size_t top1_matches{};
    double worst_max_abs{}, worst_rel_l2{}, worst_kl{};
    Delta first;
};

Report summarize(const Run& reference, const Run& mounted) {
    Report report;
    report.steps = std::min(reference.rows.size(), mounted.rows.size());
    for (std::size_t i = 0; i < report.steps; ++i) {
        const auto row = delta(mounted.rows[i], reference.rows[i]);
        if (i == 0U) report.first = row;
        report.top1_matches += row.top1;
        report.worst_max_abs = std::max(report.worst_max_abs, row.max_abs);
        report.worst_rel_l2 = std::max(report.worst_rel_l2, row.rel_l2);
        report.worst_kl = std::max(report.worst_kl, row.kl);
    }
    return report;
}

void print_report(const std::string& label, const Run& reference, const Run& mounted) {
    const auto report = summarize(reference, mounted);
    const double ratio = mounted.prefilled_seconds > 0.0
                             ? reference.prefilled_seconds / mounted.prefilled_seconds : 0.0;
    std::printf("%-28s prefill %6llu tok %8.2f s | mounts %6llu tok %8.2f s %5.1fx | "
                "logits max|d| %.3g rel-L2 %.3g KL %.3g top-1 %zu/%zu (prefill row: max|d| %.3g KL %.3g)\n",
                label.c_str(),
                static_cast<unsigned long long>(reference.prefilled), reference.prefilled_seconds,
                static_cast<unsigned long long>(mounted.mounted), mounted.prefilled_seconds, ratio,
                report.worst_max_abs, report.worst_rel_l2, report.worst_kl, report.top1_matches,
                report.steps, report.first.max_abs, report.first.kl);
}

CartridgeIndex load_index(const Arguments& args, bool kv4, std::uint32_t context) {
    CartridgeIndex index;
    std::string error;
    std::vector<std::string> warnings;
    if (!CartridgeIndex::load(args.get("dir"), kv4, context, index, error, &warnings)) fail(error);
    for (const auto& warning : warnings) std::cerr << "warning: " << warning << '\n';
    return index;
}

// Full prefill and `steps` greedy teacher-forced decode steps. The teacher is
// returned so the mounted run replays exactly the same inputs.
Run run_reference(Model& model, std::span<const std::uint32_t> tokens, std::size_t steps) {
    Run run;
    check(model.runtime.reset());
    const auto started = Clock::now();
    check(model.runtime.append(tokens));
    run.prefilled_seconds = std::chrono::duration<double>(Clock::now() - started).count();
    run.prefilled = tokens.size();
    for (std::size_t step = 0;; ++step) {
        const auto row = model.runtime.logits();
        if (row.empty()) fail("no logits after the prompt");
        run.rows.emplace_back(row.begin(), row.end());
        if (step == steps) break;
        const auto next = static_cast<std::uint32_t>(top1(row));
        run.teacher.push_back(next);
        check(model.runtime.append(std::span(&next, 1)));
    }
    return run;
}

Run run_mounts(Model& model, std::span<const std::uint32_t> tokens, CartridgePrefiller& prefiller,
               std::span<const std::uint32_t> teacher) {
    Run run;
    check(model.runtime.reset());
    std::uint64_t mounted = 0;
    std::vector<CartridgeSegment> applied;
    const auto started = Clock::now();
    check(prefiller.prefill(model.runtime, tokens, 0U, &mounted, &applied));
    run.prefilled_seconds = std::chrono::duration<double>(Clock::now() - started).count();
    run.mounted = mounted;
    run.mounts = applied.size();
    for (const auto& segment : applied) {
        const auto& record = prefiller.index().record(segment.cartridge);
        run.mount_bytes += cartridge_mount_bytes(record.header.tokens, record.header.geometry());
    }
    run.prefilled = tokens.size() - mounted;
    for (std::size_t step = 0;; ++step) {
        const auto row = model.runtime.logits();
        if (row.empty()) fail("no logits after the mounted prompt");
        run.rows.emplace_back(row.begin(), row.end());
        if (step >= teacher.size()) break;
        check(model.runtime.append(teacher.subspan(step, 1)));
    }
    return run;
}

int command_inspect(const Arguments& args) {
    if (args.positional.size() != 1U) Arguments::usage();
    CartridgeRecord record;
    std::string error;
    if (!read_cartridge(args.positional.front(), record, error)) fail(error);
    const auto layout = cartridge_layout(record.header.tokens, record.header.geometry());
    std::cout << "cartridge " << args.positional.front() << '\n'
              << "  source      " << record.header.source_name() << '\n'
              << "  tokens      " << record.header.tokens << " (id " << cartridge_id(record.tokens) << ")\n"
              << "  kv          " << (record.header.geometry().kv4 ? "kv4" : "fp16") << '\n'
              << "  rings       "
              << (record.header.geometry().rings ? "yes (mount anywhere)"
                                                 : "no (needs 1024 live tokens after it)")
              << '\n'
              << "  sink        " << record.header.sink_prefix_tokens << " prefix tokens (dropped)\n"
              << "  chunk       " << record.header.build_chunk << " (provenance only)\n"
              << "  state       " << layout.full_len << " full + " << layout.window_len << " window + "
              << layout.conv_len << " conv + " << layout.ffn_len << " ffn = "
              << mib(layout.total_bytes) << '\n';
    return 0;
}

int command_plan(const Arguments& args) {
    // Tokenizer metadata only: this path never opens the checkpoint's weights or
    // touches a GPU, which is what makes it usable as a cheap planner check.
    const auto path = args.get("model");
    if (path.empty()) fail("--model is required (for the tokenizer metadata)");
    auto metadata = strata::load_gguf_metadata(path);
    if (!metadata.ok()) fail(metadata.errors.front());
    auto tokenizer = strata::Inkling2Tokenizer::load_from_gguf(metadata.value);
    if (!tokenizer.ok()) fail(tokenizer.errors.front());
    auto index = load_index(args, args.has("kv4"), static_cast<std::uint32_t>(args.number("context", 4096)));
    auto encoded = tokenizer.value.encode(read_file(args.get("prompt-file")));
    if (!encoded.ok()) fail(encoded.errors.front());
    const auto& prompt = encoded.value;
    CartridgePrefiller prefiller(std::move(index), static_cast<std::size_t>(args.number("min-tokens", 512)));
    const auto segments = prefiller.index().plan(prompt, 0U, prefiller.minimum_tokens());
    std::uint64_t prefilled = 0, mounted = 0;
    for (const auto& segment : segments) {
        (segment.mount ? mounted : prefilled) += segment.tokens();
    }
    std::cout << "prompt " << prompt.size() << " tokens, " << prefiller.index().size()
              << " cartridges: " << prefilled << " to prefill, " << mounted << " to mount\n";
    for (const auto& segment : segments) {
        if (!segment.mount) {
            std::cout << "  plain  [" << segment.begin << ", " << segment.end << ") "
                      << segment.tokens() << " tok\n";
            continue;
        }
        const auto& record = prefiller.index().record(segment.cartridge);
        std::cout << "  mount  [" << segment.begin << ", " << segment.end << ") "
                  << segment.tokens() << " tok from " << record.header.source_name() << " id "
                  << cartridge_id(record.tokens) << " ("
                  << (record.header.geometry().rings ? "rings" : "rows only") << ", "
                  << mib(record.header.state_bytes) << ")\n";
    }
    return 0;
}

std::vector<fs::path> repo_files(const fs::path& root, std::size_t limit) {
    std::vector<fs::path> files;
    std::error_code ec;
    for (const auto& entry : fs::recursive_directory_iterator(root, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec)) continue;
        const auto extension = entry.path().extension().string();
        if (extension != ".cpp" && extension != ".hpp" && extension != ".h" && extension != ".cuh") continue;
        const auto size = entry.file_size(ec);
        if (size < 2048U || size > 96U * 1024U) continue;
        files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());
    if (files.size() > limit) files.resize(limit);
    return files;
}

int pack_one(Model& model, const Arguments& args, const std::string& file, const std::string& out,
             bool rings, bool verbose);

// Pack every file a `bench` would read, in one model load: a directory of
// cartridges has to be built without paying the 16 GiB load per file.
int command_pack_repo(const Arguments& args, Model* shared) {
    const auto repo = args.get("repo");
    const auto out = args.get("out");
    if (repo.empty() || out.empty()) Arguments::usage();
    Model local;
    Model& model = shared != nullptr ? *shared : local;
    if (shared == nullptr) load_model(model, args);
    const auto files = repo_files(repo, static_cast<std::size_t>(args.number("reads", 6)));
    for (const auto& file : files) {
        pack_one(model, args, file.string(), out, args.has("rings"), false);
    }
    return 0;
}

int command_pack(const Arguments& args) {
    const auto file = args.get("file");
    const auto out = args.get("out");
    if (file.empty() || out.empty()) Arguments::usage();
    Model model;
    load_model(model, args);
    pack_one(model, args, file, out, args.has("rings"), true);
    return 0;
}

int pack_one(Model& model, const Arguments& args, const std::string& file, const std::string& out,
             bool rings, bool verbose) {
    auto body = encode_text(model, read_file(file));
    const auto maximum = static_cast<std::size_t>(args.number("max-tokens", 0));
    if (maximum != 0U && body.size() > maximum) body.resize(maximum);
    // --seam S builds the cartridge S tokens short: the server prefills the
    // last S tokens live, which is the only way those rows can be exact. Above
    // 8192 tokens the default is 1024, because that measured strictly better
    // at 3% more prefill time (docs/models/inkling2-cartridges.md); --seam 0
    // turns it off.
    const auto seam = args.has("seam") ? static_cast<std::size_t>(args.number("seam", 0))
                                       : (body.size() > 8192U ? 1024U : 0U);
    if (seam != 0U) {
        if (seam + 1U >= body.size()) fail("--seam must leave at least one token in the cartridge");
        body.resize(body.size() - seam);
    }
    if (body.empty()) fail("the file tokenizes to nothing");
    // The frame a file follows in a tool result, so the file's own tokens start
    // a fresh tokenizer segment; `--sink-prefix none` drops it.
    const auto prefix = args.get("sink-prefix") == "none"
                            ? std::vector<std::uint32_t>{}
                            : encode_text(model, std::string(kSystemFrame) + kToolFrame);
    if (body.size() + prefix.size() > model.options.context) {
        // A batch of files must not die because one of them is too big for the
        // context this run admitted; the bench skips the same file.
        std::cerr << "skipping " << file << ": " << body.size() << " tokens do not fit the context ("
                  << model.options.context << ")\n";
        return 1;
    }
    const bool kv4 = model.options.kv4;
    CartridgeHeader header;
    header.flags = (kv4 ? kCartridgeKv4 : 0U) | (rings ? kCartridgeRings : 0U) |
                   (prefix.empty() ? 0U : kCartridgeSinkPrefix);
    header.tokens = static_cast<std::uint32_t>(body.size());
    header.token_hash = cartridge_token_hash(body);
    header.build_chunk = model.options.chunk;
    header.sink_prefix_tokens = static_cast<std::uint32_t>(prefix.size());
    header.state_bytes = cartridge_state_bytes(header.tokens, header.geometry());
    const auto name = fs::path(file).string();
    std::copy(name.begin(), name.begin() + std::min(name.size(), header.source.size() - 1U), header.source.begin());

    if (verbose) {
        std::cerr << "[pack] " << body.size() << " tokens, prefix " << prefix.size() << ", context "
                  << model.options.context << ", chunk " << model.options.chunk << '\n';
    }
    check(model.runtime.reset());
    const auto started = Clock::now();
    if (!prefix.empty()) check(model.runtime.append(prefix));
    check(model.runtime.append(body));
    const double prefilled = std::chrono::duration<double>(Clock::now() - started).count();
    if (verbose) std::cerr << "[pack] prefilled in " << prefilled << " s; saving " << mib(header.state_bytes) << '\n';
    std::vector<std::byte> state(static_cast<std::size_t>(header.state_bytes));
    check(model.runtime.save_cartridge(state, static_cast<std::uint32_t>(prefix.size()), header.tokens, rings));

    fs::create_directories(out);
    const auto path = fs::path(out) / (cartridge_id(body) + ".cart");
    std::string error;
    if (!write_cartridge(path.string(), header, body, state, error)) fail(error);
    std::printf("packed %s: %u tokens, %s, %s in %.2f s -> %s\n", name.c_str(), header.tokens,
                (kv4 ? "kv4" : "fp16"), (rings ? "with rings" : "rows only"), prefilled, path.c_str());
    return 0;
}

// Pure machinery check, no prefix divergence and no partition difference: a
// cartridge saved from a prefill and mounted at the same position must leave
// byte-identical state, and the next token must produce bit-identical logits.
int command_verify(const Arguments& args, Model* shared) {
    Model local;
    Model& model = shared != nullptr ? *shared : local;
    if (shared == nullptr) load_model(model, args);
    const auto count = static_cast<std::uint32_t>(args.number("tokens", 900));
    if (count == 0U || count + 2U > model.options.context) fail("--tokens does not fit the context");
    std::vector<std::uint32_t> tokens(count);
    std::uint64_t state = 0x243F6A8885A308D3ULL;
    for (auto& token : tokens) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        token = static_cast<std::uint32_t>((state >> 33) % (model.tokenizer.vocabulary_size() - 8U));
    }
    const bool rings = !args.has("rows-only");
    check(model.runtime.reset());
    check(model.runtime.append(tokens));
    auto reference_state = std::vector<std::byte>(model.runtime.sequence_state_bytes());
    check(model.runtime.save_sequence(0, reference_state));
    std::vector<std::byte> cartridge(static_cast<std::size_t>(model.runtime.cartridge_bytes(count, rings)));
    check(model.runtime.save_cartridge(cartridge, 0U, count, rings));
    const auto next_token = static_cast<std::uint32_t>(top1(model.runtime.logits()));
    check(model.runtime.append(std::span(&next_token, 1)));
    const std::vector<float> reference_logits(model.runtime.logits().begin(), model.runtime.logits().end());

    check(model.runtime.reset());
    check(model.runtime.mount_cartridge(0, cartridge, count, 0U));
    auto mounted_state = std::vector<std::byte>(model.runtime.sequence_state_bytes());
    check(model.runtime.save_sequence(0, mounted_state));
    check(model.runtime.append(std::span(&next_token, 1)));
    const std::vector<float> mounted_logits(model.runtime.logits().begin(), model.runtime.logits().end());

    std::size_t differing = 0U, first = std::string::npos;
    for (std::size_t i = 0; i < std::min(reference_state.size(), mounted_state.size()); ++i) {
        if (reference_state[i] == mounted_state[i]) continue;
        differing += 1U;
        if (first == std::string::npos) first = i;
    }
    const auto attention_bytes = model.runtime.sequence_state_bytes() - 48U * 2304U * 3U * sizeof(float);
    std::string region = "beyond the state";
    if (first != std::string::npos) {
        region = first < attention_bytes ? "attention state" : "FFN conv history";
    }
    std::printf("verify: %u tokens, %s, cartridge %s\n", count, (rings ? "with rings" : "rows only"),
                mib(cartridge.size()).c_str());
    // The whole buffer includes ring slots no token can read (the device never
    // clears them, and they are masked by position), so the byte count is
    // informational. What decides the mount is the next token: it reads every
    // byte of state that matters.
    std::printf("  state: %zu bytes, %zu differing including unread ring slots (first at %s, %s)\n",
                reference_state.size(), differing,
                first == std::string::npos ? "-" : std::to_string(first).c_str(), region.c_str());
    const auto row = delta(mounted_logits, reference_logits);
    std::printf("  next token after the mount: max|d| %.3g rel-L2 %.3g KL %.3g top-1 %s\n", row.max_abs,
                row.rel_l2, row.kl, row.top1 ? "same" : "DIFFERENT");

    // Control: the same tokens prefilled as two appends instead of one. No
    // cartridge is involved, so this is the prompt partition's own noise floor
    // (the pages before the split are the same; the one spanning it is not).
    const auto cut = static_cast<std::uint32_t>(args.number("split", 0));
    if (cut != 0U && cut < count) {
        check(model.runtime.reset());
        check(model.runtime.append(std::span(tokens).first(cut)));
        check(model.runtime.append(std::span(tokens).subspan(cut)));
        auto split_state = std::vector<std::byte>(model.runtime.sequence_state_bytes());
        check(model.runtime.save_sequence(0, split_state));
        check(model.runtime.append(std::span(&next_token, 1)));
        const std::vector<float> split_logits(model.runtime.logits().begin(), model.runtime.logits().end());
        std::size_t split_differing = 0U;
        for (std::size_t i = 0; i < std::min(reference_state.size(), split_state.size()); ++i) {
            if (reference_state[i] != split_state[i]) split_differing += 1U;
        }
        const auto split_row = delta(split_logits, reference_logits);
        std::printf("  control, split at %u (no cartridge): state %zu differing, "
                    "next token max|d| %.3g rel-L2 %.3g KL %.3g top-1 %s\n",
                    cut, split_differing, split_row.max_abs, split_row.rel_l2, split_row.kl,
                    split_row.top1 ? "same" : "DIFFERENT");
    }
    return row.max_abs == 0.0 && row.top1 ? 0 : 1;
}

int command_compare(const Arguments& args, Model* shared) {
    Model local;
    Model& model = shared != nullptr ? *shared : local;
    if (shared == nullptr) load_model(model, args);
    auto index = load_index(args, model.options.kv4, model.options.context);
    const auto prompt = encode_text(model, read_file(args.get("prompt-file")));
    std::cout << "prompt " << prompt.size() << " tokens, context " << model.options.context << ", "
              << index.size() << " cartridges\n";
    const auto steps = static_cast<std::size_t>(args.number("decode", 16));
    const auto reference = run_reference(model, prompt, steps);
    CartridgePrefiller prefiller(index, static_cast<std::size_t>(args.number("min-tokens", 512)));
    const auto standalone = run_mounts(model, prompt, prefiller, reference.teacher);
    print_report("standalone pack", reference, standalone);

    if (args.has("condition")) {
        // A cartridge built from the prompt's own prefix, mounted where it was
        // built: the rows, tau and conv state are the reference's, so this row
        // is the mount machinery's own error and nothing else.
        const auto segments = index.plan(prompt, 0U, prefiller.minimum_tokens());
        const auto mount = std::find_if(segments.begin(), segments.end(),
                                        [](const CartridgeSegment& segment) { return segment.mount; });
        if (mount == segments.end()) {
            std::cout << "condition: no span matched, nothing to rebuild\n";
            return 0;
        }
        const auto& source = index.record(mount->cartridge);
        // Always with rings: only then does the cartridge carry every piece of
        // the state the reference had, so a difference here is the mount's own
        // error rather than the rows-only approximation.
        const bool rings = true;
        (void)source;
        const auto length = static_cast<std::uint32_t>(mount->tokens());
        const auto at = static_cast<std::uint32_t>(mount->begin);
        std::vector<std::byte> state(static_cast<std::size_t>(model.runtime.cartridge_bytes(length, rings)));
        check(model.runtime.reset());
        check(model.runtime.append(std::span(prompt).first(mount->end)));
        check(model.runtime.save_cartridge(state, at, length, rings));
        // The state this cartridge was cut from, at the boundary it will be
        // mounted at: the mount has to reproduce it byte for byte.
        auto reference_state = std::vector<std::byte>(model.runtime.sequence_state_bytes());
        check(model.runtime.save_sequence(0, reference_state));
        const auto span = std::span(prompt).subspan(mount->begin, mount->tokens());
        CartridgeHeader header = source.header;
        header.token_hash = cartridge_token_hash(span);
        header.state_bytes = state.size();
        const auto directory = fs::temp_directory_path() / "strata-cartridge-conditioned";
        fs::remove_all(directory);
        fs::create_directories(directory);
        std::string error;
        if (!write_cartridge((directory / (cartridge_id(span) + ".cart")).string(), header, span, state,
                             error)) {
            fail(error);
        }
        Arguments conditioned = args;
        conditioned.values["dir"] = directory.string();
        auto conditioned_index = load_index(conditioned, model.options.kv4, model.options.context);
        CartridgePrefiller conditioned_prefiller(std::move(conditioned_index), prefiller.minimum_tokens());
        const auto conditioned_run = run_mounts(model, prompt, conditioned_prefiller, reference.teacher);
        print_report("prefix-conditioned pack", reference, conditioned_run);
        auto mounted_state = std::vector<std::byte>(model.runtime.sequence_state_bytes());
        check(model.runtime.save_sequence(0, mounted_state));
        std::printf("  state at the mount boundary: %zu bytes, %zu differ from the prefill it was cut from\n",
                    reference_state.size(), differing_bytes(reference_state, mounted_state));
        fs::remove_all(directory);
    }
    return 0;
}

int command_qa(const Arguments& args, Model* shared) {
    Model local;
    Model& model = shared != nullptr ? *shared : local;
    if (shared == nullptr) load_model(model, args);
    auto index = load_index(args, model.options.kv4, model.options.context);
    const auto prompt = encode_text(model, read_file(args.get("prompt-file")));
    const auto expect = args.get("expect");
    const auto count = static_cast<std::size_t>(args.number("new-tokens", 48));
    CartridgePrefiller prefiller(index, static_cast<std::size_t>(args.number("min-tokens", 512)));

    check(model.runtime.reset());
    check(model.runtime.append(prompt));
    std::vector<std::uint32_t> reference_tokens;
    for (std::size_t i = 0; i < count; ++i) {
        const auto row = model.runtime.logits();
        if (row.empty()) break;
        const auto token = static_cast<std::uint32_t>(top1(row));
        reference_tokens.push_back(token);
        check(model.runtime.append(std::span(&token, 1)));
    }
    const auto reference_text = decode_tokens(model, reference_tokens);

    std::uint64_t mounted = 0;
    std::vector<CartridgeSegment> applied;
    check(model.runtime.reset());
    check(prefiller.prefill(model.runtime, prompt, 0U, &mounted, &applied));
    std::vector<std::uint32_t> mounted_tokens;
    for (std::size_t i = 0; i < count; ++i) {
        const auto row = model.runtime.logits();
        if (row.empty()) break;
        const auto token = static_cast<std::uint32_t>(top1(row));
        mounted_tokens.push_back(token);
        check(model.runtime.append(std::span(&token, 1)));
    }
    const auto mounted_text = decode_tokens(model, mounted_tokens);
    std::size_t agree = 0;
    for (std::size_t i = 0; i < std::min(reference_tokens.size(), mounted_tokens.size()); ++i) {
        if (reference_tokens[i] == mounted_tokens[i]) {
            ++agree;
        } else {
            break;
        }
    }
    const auto contains = [&](const std::string& text) {
        return expect.empty() ? false : text.find(expect) != std::string::npos;
    };
    std::printf("qa: %zu mounted tokens in %zu spans; %zu/%zu greedy tokens agree\n",
                static_cast<std::size_t>(mounted), applied.size(), agree,
                std::min(reference_tokens.size(), mounted_tokens.size()));
    std::printf("  expected %s: full prefill %s, cartridges %s\n", expect.c_str(),
                contains(reference_text) ? "HIT" : "miss", contains(mounted_text) ? "HIT" : "miss");
    std::printf("  full : %s\n  cart : %s\n", reference_text.c_str(), mounted_text.c_str());
    return 0;
}

int command_bench(const Arguments& args, Model* shared) {
    Model local;
    Model& model = shared != nullptr ? *shared : local;
    if (shared == nullptr) load_model(model, args);
    auto index = load_index(args, model.options.kv4, model.options.context);
    std::string prompt_text;
    if (args.has("prompt-file")) {
        prompt_text = read_file(args.get("prompt-file"));
    } else {
        const auto repo = args.get("repo");
        if (repo.empty()) Arguments::usage();
        const auto budget = model.options.context - 64U;
        const auto files = repo_files(repo, static_cast<std::size_t>(args.number("reads", 6)));
        prompt_text = std::string(kSystemFrame) +
                      "<|message_user|><|content_text|>Read these files and answer about them.<|end_message|>";
        for (const auto& file : files) {
            const auto body = read_file(file.string());
            if (encode_text(model, prompt_text + std::string(kToolFrame) + body).size() > budget) continue;
            prompt_text += kToolFrame;
            prompt_text += body;
            prompt_text += "<|end_message|>";
        }
        prompt_text +=
            "<|message_user|><|content_text|>What does the first function in the first file do?"
            "<|end_message|><|message_model|><|content_text|>";
    }
    const auto prompt = encode_text(model, prompt_text);
    if (prompt.size() + 8U > model.options.context) fail("the prompt does not fit the context");
    std::cout << "agent prompt " << prompt.size() << " tokens, context " << model.options.context
              << ", " << index.size() << " cartridges\n";
    const auto steps = static_cast<std::size_t>(args.number("decode", 0));
    const auto reference = run_reference(model, prompt, steps);
    CartridgePrefiller prefiller(index, static_cast<std::size_t>(args.number("min-tokens", 512)));
    const auto mounted = run_mounts(model, prompt, prefiller, reference.teacher);
    print_report("agent re-read", reference, mounted);
    std::printf("  cartridge bytes read: %s over %zu spans\n", mib(mounted.mount_bytes).c_str(), mounted.mounts);
    return 0;
}

// One model load for the whole measurement set. Four agents share one GPU lock,
// so the harness batches instead of paying 16 GiB of checkpoint load per
// command: machinery, blind stitch (with the conditioned row), factual recall,
// and the agent re-read over real files.
int command_selfcheck(const Arguments& args) {
    Model model;
    load_model(model, args);
    {
        std::printf("== machinery: mount at the position the cartridge was cut from (verify)\n");
        Arguments step = args;
        step.values["tokens"] = args.get("tokens", "900");
        command_verify(step, &model);
    }
    if (!args.get("pack-file").empty()) {
        const auto out = args.get("pack-out", args.get("dir"));
        std::printf("== packing %s into %s (seam %s, %s)\n", args.get("pack-file").c_str(), out.c_str(),
                    args.get("seam", "0").c_str(), args.has("rings") ? "rings" : "rows only");
        (void)pack_one(model, args, args.get("pack-file"), out, args.has("rings"), true);
    }
    if (!args.get("prompt-file").empty()) {
        Arguments step = args;
        if (args.has("condition")) step.values["condition"] = "1";
        std::printf("== blind stitch: full prefill vs a mount%s\n",
                    args.has("condition") ? " (with the conditioned row)" : "");
        command_compare(step, &model);
        if (!args.get("expect").empty()) {
            std::printf("== factual recall over the pasted file (qa)\n");
            command_qa(step, &model);
        }
    }
    if (!args.get("repo").empty()) {
        const auto directory = fs::temp_directory_path() / "strata-cartridge-selfcheck";
        fs::remove_all(directory);
        Arguments pack = args;
        pack.values["out"] = directory.string();
        std::printf("== packing the files the re-read reads (pack-repo, rows only)\n");
        command_pack_repo(pack, &model);
        Arguments bench = args;
        bench.values["dir"] = directory.string();
        bench.values.erase("prompt-file");
        bench.values.erase("expect");
        std::printf("== agent re-read: flag off vs flag on (bench)\n");
        command_bench(bench, &model);
        fs::remove_all(directory);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const Arguments args(argc, argv);
    const std::string& command = args.command;
    if (command == "inspect") return command_inspect(args);
    if (command == "plan") return command_plan(args);
    if (command == "pack") return command_pack(args);
    if (command == "pack-repo") return command_pack_repo(args, nullptr);
    if (command == "selfcheck") return command_selfcheck(args);
    if (command == "verify") return command_verify(args, nullptr);
    if (command == "compare") return command_compare(args, nullptr);
    if (command == "qa") return command_qa(args, nullptr);
    if (command == "bench") return command_bench(args, nullptr);
    Arguments::usage();
}
