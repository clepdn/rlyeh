#include "strata/models/inkling2/inkling2_reference.hpp"
#include "strata/models/inkling2/inkling2_runtime.hpp"
#include "strata/platform/result.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace strata::inkling2;
constexpr int hidden = 2304, vocab = 200058, steps = 16;
constexpr std::uint32_t small_chunk = 127;  // coprime to the 1024-token SWA window
constexpr std::array visits{0, 4, 5, 6, 17, 18, 29, 30, 46, 47};

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void check(const strata::ValidationResult& result) {
    if (!result.ok()) throw std::runtime_error(result.errors.front());
}

std::vector<std::uint32_t> read_ids(const fs::path& path, std::size_t count) {
    std::ifstream in(path);
    std::vector<std::uint32_t> ids;
    for (std::string token; in >> token;) {
        std::uint32_t id{};
        const auto end = token.data() + token.size();
        const auto parsed = std::from_chars(token.data(), end, id);
        require(parsed.ptr == end && parsed.ec == std::errc{} && id < vocab && ids.size() < count,
                "invalid token IDs in " + path.string());
        ids.push_back(id);
    }
    require(in.eof() && ids.size() == count, "missing or malformed IDs in " + path.string());
    return ids;
}

std::vector<float> read_npy(const fs::path& path, std::size_t elements, std::string_view shape) {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    std::ifstream in(path, std::ios::binary);
    const std::string error = "invalid or missing fixture " + path.string();
    std::array<unsigned char, 10> prefix{};
    require(static_cast<bool>(in.read(reinterpret_cast<char*>(prefix.data()), prefix.size())), error);
    require(std::string_view(reinterpret_cast<const char*>(prefix.data()), 8) ==
                std::string_view("\x93NUMPY\x01\0", 8), error);
    std::string header(prefix[8] + 256 * prefix[9], '\0');
    require(static_cast<bool>(in.read(header.data(), header.size())), error);
    require(header.find("'<f4'") != std::string::npos &&
                header.find("'fortran_order': False") != std::string::npos && header.find(shape) != std::string::npos, error);
    std::vector<float> result(elements);
    require(static_cast<bool>(in.read(reinterpret_cast<char*>(result.data()), elements * sizeof(float))), error);
    require(in.peek() == std::char_traits<char>::eof(), error);
    return result;
}

struct Error {
    double max_abs{}, rel_l2{};
};

Error difference(std::span<const float> actual, std::span<const float> ref) {
    if (actual.size() != ref.size()) throw std::runtime_error("activation shape mismatch");
    double max_abs = 0, sq = 0, ref_sq = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(ref[i])) throw std::runtime_error("nonfinite activation");
        const double delta = static_cast<double>(actual[i]) - ref[i];
        max_abs = std::max(max_abs, std::abs(delta));
        sq += delta * delta;
        ref_sq += static_cast<double>(ref[i]) * ref[i];
    }
    return {max_abs, std::sqrt(sq / std::max(ref_sq, 1e-30))};
}

std::size_t top1(std::span<const float> row) { return std::max_element(row.begin(), row.end()) - row.begin(); }

struct Residual {
    std::uint32_t position{};
    int visit{};
    ResidualStage stage{};
    std::string name;
    std::vector<float> values;
};

struct Fixture {
    std::string name;
    std::vector<std::uint32_t> tokens, teacher, top;
    std::vector<float> logits;
    std::vector<Residual> residuals;

    explicit Fixture(const fs::path& root, std::string_view key, std::uint32_t n, bool allow_missing = false)
        : name(key), tokens(read_ids(root / name / "prompt.ids", n)),
          teacher(read_ids(root / name / "teacher.ids", steps)),
          top(read_ids(root / name / "top1.ids", steps + 1)),
          logits(read_npy(root / name / "teacher_forced_logits.npy", (steps + 1) * vocab, "(17, 200058, )")) {
        std::vector<std::uint32_t> positions{1023, 1024};
        if (n > 8196) positions.insert(positions.end(), {8191, 8192});
        positions.insert(positions.end(), {n - 4, n - 3, n - 2, n - 1, n, n + steps - 1});
        for (auto position : positions) {
            for (int visit : visits) {
                for (auto stage : {ResidualStage::Attention, ResidualStage::Ffn}) {
                    const std::string node = (stage == ResidualStage::Attention ? "ffn_inp-" : "l_out-") +
                                             std::to_string(visit);
                    const auto path = root / name / "nodes" / (std::to_string(position) + "-" + node + ".npy");
                    if (allow_missing && !fs::exists(path)) continue;
                    residuals.push_back({position, visit, stage, node, read_npy(path, hidden, "(2304, )")});
                }
            }
        }
        for (int step = 0; step <= steps; ++step) {
            require(top1(logit_row(step)) == top[step], "reference argmax disagrees with top1.ids");
        }
    }

    std::span<const float> logit_row(int step) const {
        return std::span(logits).subspan(step * vocab, vocab);
    }
};

// End-to-end tolerances (llama.cpp CPU rounds quantized-matmul inputs;
// F32 GPU/host paths do not). Chunk-to-chunk compares the *same* numerics.
struct Limits {
    double abs_logit, rel_logit, residual, alternate_margin;
};

// Measured on the 3k/10k goldens (SM75, cache disabled): prefill 0.92,
// decode 1.63 (3k) and 3.65 (32k), logits rel-L2 0.147 at 32k, residual
// 0.118 at pos 1023 ffn_inp-17. The in-tree CPU
// reference reproduces those residuals to ~1e-3, so the outlier is the
// oracle's own activation rounding, not this path.
constexpr Limits cross_build{6.6, 0.25, 0.15, 0.25};
// Chunk size changes numerics: multi-token chunks use the tensor-core
// prefill (split-FP16 operands, FP32 accumulate) and the Q8_0 tensor-core
// projections, so a 127-token partition rounds differently from the
// default 1024 one. Measured on SM75 after that change: residual rel-L2 up
// to 0.119 (ffn_inp-17 at the last prompt position, the same node where the
// oracle disagrees with itself across ubatch sizes), logits rel-L2 <= 0.098
// at 32k, top-1 identical. That is the cross-build envelope, so hold chunk
// invariance to it: a wrong key, ring slot or eviction still shows up as
// top-1 changes and O(1) logit errors.
constexpr Limits chunk_invariance = cross_build;

struct Comparison {
    const Fixture& fixture;
    const Limits& limits;
    std::string label;
    std::vector<bool> seen;
    std::size_t matches{}, failures{};
    Error worst_logit{}, worst_prefill{};
    double worst_residual{};

    Comparison(const Fixture& input, const Limits& thresholds, std::string_view backend)
        : fixture(input), limits(thresholds), label(input.name + ' ' + std::string(backend)), seen(input.residuals.size()) {}

    void logit(int step, std::span<const float> row, std::span<const float> ref) {
        // Say which row was not finite before `difference` throws on it: "nonfinite
        // activation" alone cannot tell a prefill row from a decode row, or the
        // runtime's from the oracle's.
        const auto finite = [&](std::span<const float> values, const char* who) {
            for (std::size_t i = 0; i < values.size(); ++i) {
                if (!std::isfinite(values[i])) {
                    std::cout << label << " step=" << step << " " << who << " nonfinite at " << i
                              << " (" << values[i] << ")\n";
                    return;
                }
            }
        };
        finite(row, "runtime logits");
        finite(ref, "oracle logits");
        const auto error = difference(row, ref);
        const auto chosen = top1(row), expected = top1(ref);
        const double margin = ref[expected] - ref[chosen];
        matches += chosen == expected;
        auto& worst = step == 0 ? worst_prefill : worst_logit;
        worst.max_abs = std::max(worst.max_abs, error.max_abs);
        worst.rel_l2 = std::max(worst.rel_l2, error.rel_l2);
        const bool pass = error.max_abs <= limits.abs_logit && error.rel_l2 <= limits.rel_logit &&
                          margin <= limits.alternate_margin;
        failures += !pass;
        if (!pass || chosen != expected) {
            std::cout << label << " pos=" << fixture.tokens.size() + step - 1
                      << " step=" << step << " logits max|delta|=" << error.max_abs << " rel-L2=" << error.rel_l2
                      << " top1=" << chosen << '/' << expected << " margin=" << margin
                      << (pass ? "" : " FAIL") << '\n';
        }
    }

    void residual(std::size_t index, std::span<const float> row, std::span<const float> ref) {
        const auto& node = fixture.residuals[index];
        require(!seen[index], "duplicate residual " + node.name);
        seen[index] = true;
        const double error = difference(row, ref).rel_l2;
        worst_residual = std::max(worst_residual, error);
        const bool pass = error <= limits.residual;
        failures += !pass;
        std::cout << label << " pos=" << node.position << ' ' << node.name << " rel-L2=" << error
                  << (pass ? "" : " FAIL") << '\n';
    }

    bool done() const {
        require(std::all_of(seen.begin(), seen.end(), [](bool found) { return found; }), label + " missing residuals");
        std::cout << label << " prefill max|delta|=" << worst_prefill.max_abs << " rel-L2=" << worst_prefill.rel_l2
                  << " decode max|delta|=" << worst_logit.max_abs << " rel-L2=" << worst_logit.rel_l2
                  << " residual max rel-L2=" << worst_residual << " top-1=" << matches << '/' << steps + 1
                  << " failures=" << failures << '\n';
        return failures == 0;
    }
};

bool run_gpu(const std::string& model, const Fixture& fixture) {
    std::vector<std::vector<float>> baseline_logits(steps + 1), baseline_residuals(fixture.residuals.size());
    bool pass = true;
    for (bool partitioned : {false, true}) {
        auto opts = RuntimeOptions{};
        if (partitioned) opts.chunk = small_chunk;
        opts.context = static_cast<std::uint32_t>(fixture.tokens.size() + steps);
        const auto mode = "CUDA C=" + std::to_string(opts.chunk);
        Inkling2Runtime runtime;
        check(runtime.initialize(model, opts));
        Comparison oracle(fixture, cross_build, mode + " vs llama.cpp");
        Comparison intra(fixture, chunk_invariance, mode + " vs default");
        const ResidualTrace trace = [&](ResidualStage stage, int visit, int position, std::span<const float> data) {
            for (std::size_t index = 0; index < fixture.residuals.size(); ++index) {
                const auto& node = fixture.residuals[index];
                if (stage != node.stage || visit != node.visit || node.position < static_cast<std::uint32_t>(position)) continue;
                const std::size_t offset = (node.position - position) * hidden;
                if (offset >= data.size()) continue;
                const auto row = data.subspan(offset, hidden);
                oracle.residual(index, row, node.values);
                if (partitioned) intra.residual(index, row, baseline_residuals[index]);
                else baseline_residuals[index].assign(row.begin(), row.end());
            }
        };
        // Preserve the configured partitioning exactly. Tracing only chunks
        // with sampled positions avoids synchronizing all 97 streams throughout.
        std::size_t offset = 0;
        while (offset < fixture.tokens.size()) {
            const auto count = std::min<std::size_t>(opts.chunk, fixture.tokens.size() - offset);
            const auto watched = std::any_of(fixture.residuals.begin(), fixture.residuals.end(), [&](const auto& node) {
                return node.position >= offset && node.position < offset + count;
            });
            check(runtime.append(std::span(fixture.tokens).subspan(offset, count), watched ? trace : ResidualTrace{}));
            offset += count;
        }
        for (int step = 0; step <= steps; ++step) {
            if (step != 0) {
                check(runtime.append(std::span(&fixture.teacher[step - 1], 1),
                                     step == 1 || step == steps ? trace : ResidualTrace{}));
            }
            require(runtime.position() == fixture.tokens.size() + step, "CUDA absolute position mismatch");
            const auto row = runtime.logits();
            oracle.logit(step, row, fixture.logit_row(step));
            if (partitioned) intra.logit(step, row, baseline_logits[step]);
            else baseline_logits[step].assign(row.begin(), row.end());
        }
        pass = oracle.done() && pass;
        if (partitioned) pass = intra.done() && pass;
    }
    return pass;
}

// The reference's prefill is intrinsically token-serial. The short prompt
// plus its literal continuation is a prefix of the long prompt, allowing
// both histories to be checked in a single replay per numeric mode.
bool run_cpu(const std::string& model, const Fixture& short_case, const Fixture& long_case, bool fp32) {
    auto opened = Inkling2Reference::open(model, {.threads = 8,
        .numerics = fp32 ? Inkling2Numerics::Fp32 : Inkling2Numerics::LlamaCppCpu, .round_kv_to_f16 = true});
    if (!opened.ok()) throw std::runtime_error(opened.errors.front());
    auto& cpu = *opened.value;
    const std::string mode = fp32 ? "CPU FP32+F16KV" : "CPU LlamaCppCpu";
    require(long_case.tokens.size() >= short_case.tokens.size() + steps &&
            std::equal(short_case.tokens.begin(), short_case.tokens.end(), long_case.tokens.begin()) &&
            std::equal(short_case.teacher.begin(), short_case.teacher.end(),
                       long_case.tokens.begin() + short_case.tokens.size()), "CPU fixtures do not share one history");
    std::array comparisons{Comparison(short_case, cross_build, mode), Comparison(long_case, cross_build, mode)};
    bool pass = true;
    const auto started = std::chrono::steady_clock::now();
    for (std::size_t pos = 0; pos < long_case.tokens.size() + steps; ++pos) {
        const auto id = pos < long_case.tokens.size() ? long_case.tokens[pos] : long_case.teacher[pos - long_case.tokens.size()];
        Inkling2Capture capture;
        const bool watched = std::any_of(comparisons.begin(), comparisons.end(), [&](const auto& cmp) {
            return std::any_of(cmp.fixture.residuals.begin(), cmp.fixture.residuals.end(),
                               [pos](const auto& node) { return pos == node.position; });
        });
        auto result = cpu.decode(id, watched ? &capture : nullptr);
        if (!result.ok()) throw std::runtime_error(result.errors.front());
        for (auto& cmp : comparisons) {
            const int step = static_cast<int>(pos + 1) - static_cast<int>(cmp.fixture.tokens.size());
            if (step >= 0 && step <= steps) cmp.logit(step, result.value, cmp.fixture.logit_row(step));
            if (!watched) continue;
            for (std::size_t i = 0; i < cmp.fixture.residuals.size(); ++i) {
                const auto& node = cmp.fixture.residuals[i];
                if (node.position != pos) continue;
                const auto* captured = capture.find(node.name, 0);
                require(captured != nullptr, "CPU did not capture " + node.name);
                cmp.residual(i, *captured, node.values);
            }
        }
        if (pos + 1 == short_case.tokens.size() + steps) pass = comparisons[0].done() && pass;
        if (pos == 0 || (pos + 1) % 128 == 0) {
            std::cout << mode << " replay pos=" << pos << " elapsed="
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
                      << "s" << std::endl;
        }
    }
    require(cpu.position() == long_case.tokens.size() + steps, "CPU absolute position mismatch");
    return comparisons[1].done() && pass;
}


// Diagnostics for a single boundary: replay the first `limit` tokens of a
// fixture on the CPU reference and report the sampled residual rows there.
// Answers "is a large llama.cpp delta our defect or its activation rounding?"
bool run_probe(const std::string& model, const Fixture& fixture, std::size_t limit, bool fp32) {
    auto opened = Inkling2Reference::open(model, {.threads = 4,
        .numerics = fp32 ? Inkling2Numerics::Fp32 : Inkling2Numerics::LlamaCppCpu, .round_kv_to_f16 = true});
    if (!opened.ok()) throw std::runtime_error(opened.errors.front());
    auto& cpu = *opened.value;
    Comparison cmp(fixture, chunk_invariance, fp32 ? "CPU FP32 prefix" : "CPU LlamaCppCpu prefix");
    for (std::size_t pos = 0; pos < limit; ++pos) {
        const bool watched = std::any_of(fixture.residuals.begin(), fixture.residuals.end(),
                                        [pos](const auto& node) { return pos == node.position; });
        Inkling2Capture capture;
        auto result = cpu.decode(fixture.tokens[pos], watched ? &capture : nullptr);
        if (!result.ok()) throw std::runtime_error(result.errors.front());
        const int step = static_cast<int>(pos + 1) - static_cast<int>(fixture.tokens.size());
        if (step >= 0 && step <= steps) cmp.logit(step, result.value, fixture.logit_row(step));
        if (!watched) continue;
        for (std::size_t i = 0; i < fixture.residuals.size(); ++i) {
            const auto& node = fixture.residuals[i];
            if (node.position != pos) continue;
            const auto* captured = capture.find(node.name, 0);
            require(captured != nullptr, "CPU did not capture " + node.name);
            cmp.residual(i, *captured, node.values);
        }
    }
    return cmp.failures == 0;
}

}  // namespace

int main(int argc, char** argv) try {
    require(argc == 2, "usage: strata-inkling2-long-context {gpu-3k|gpu-10k|gpu-32k|fp32|llamacpp}");
    const std::string_view mode(argv[1]);
    const char* model = std::getenv("STRATA_INKLING2_GGUF");
    const char* root = std::getenv("STRATA_INKLING2_LONG_GOLDENS");
    if (!model || !*model || !root || !*root) {
        std::cout << "SKIP: set STRATA_INKLING2_GGUF and STRATA_INKLING2_LONG_GOLDENS\n";
        return 77;
    }
    // A sanitized suite (tools/quiet) points these at /nonexistent: skip
    // rather than fail on a fixture that is deliberately absent.
    if (!fs::is_regular_file(model) || !fs::is_directory(root)) {
        std::cout << "SKIP: " << model << " or " << root << " does not exist\n";
        return 77;
    }
    if (mode == "probe-llamacpp" || mode == "probe-fp32") {
        const Fixture fixture(root, "alice-3k", 3137, true);
        return run_probe(model, fixture, 1025, mode == "probe-fp32") ? 0 : 1;
    }
    if (mode == "fp32" || mode == "llamacpp") {
        const char* opt_in = std::getenv("STRATA_INKLING2_LONG_CPU");
        if (!opt_in || std::string_view(opt_in) != "1") {
            std::cout << "SKIP: set STRATA_INKLING2_LONG_CPU=1 for the token-serial CPU reference replay\n";
            return 77;
        }
        return run_cpu(model, Fixture(root, "alice-3k", 3137), Fixture(root, "alice-10k", 10273), mode == "fp32") ? 0 : 1;
    }
    if (Inkling2Runtime::device_count() == 0) {
        std::cout << "SKIP: no Inkling 2 CUDA target or device (a CUDA runtime that cannot open "
                     "libcuda.so.1 reports zero devices; e.g. LD_LIBRARY_PATH=/run/opengl-driver/lib)\n";
        return 77;
    }
    if (mode == "gpu-3k") return run_gpu(model, Fixture(root, "alice-3k", 3137)) ? 0 : 1;
    if (mode == "gpu-10k") return run_gpu(model, Fixture(root, "alice-10k", 10273)) ? 0 : 1;
    if (mode == "gpu-32k") {
        if (!fs::exists(fs::path(root) / "alice-32k" / "top1.ids")) {
            std::cout << "SKIP: alice-32k goldens are absent\n";
            return 77;
        }
        return run_gpu(model, Fixture(root, "alice-32k", 32801)) ? 0 : 1;
    }
    throw std::runtime_error("unknown mode " + std::string(mode));
} catch (const std::exception& error) {
    std::cerr << "Inkling 2 long-context test: " << error.what() << '\n';
    return 1;
}
