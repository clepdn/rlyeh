#include "test.hpp"

#include "strata/models/inkling2/inkling2_reference.hpp"
#include "strata/platform/json_value.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace strata::inkling2;

// ---------------------------------------------------------------------------
// Storage decode and llama.cpp rounding units (no checkpoint needed).
// ---------------------------------------------------------------------------

TEST_CASE("Inkling2 reference decodes NVFP4 blocks like ggml") {
    // One 64-value block: sub-scales 0x38 (1.0 -> x0.5 = 0.5), 0x40 (2.0 ->
    // 1.0), 0x00 (zero) and 0x7F (ggml decodes it to zero, not NaN).
    std::array<std::uint8_t, 36> block{};
    block[0] = 0x38;
    block[1] = 0x40;
    block[2] = 0x00;
    block[3] = 0x7F;
    for (std::size_t j = 0; j < 32; ++j) {
        block[4 + j] = static_cast<std::uint8_t>((j & 0xFU) | ((15U - (j & 0xFU)) << 4U));
    }
    std::array<float, 64> out{};
    REQUIRE(inkling2_decode_row(40, block.data(), out.size(), out.data()).ok());
    constexpr std::array<float, 16> kTable{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    for (std::size_t s = 0; s < 4; ++s) {
        const float d = s == 0 ? 0.5F : s == 1 ? 1.0F : 0.0F;
        for (std::size_t j = 0; j < 8; ++j) {
            const std::uint8_t q = block[4 + s * 8 + j];
            REQUIRE(out[s * 16 + j] == kTable[q & 0xFU] * d);
            REQUIRE(out[s * 16 + j + 8] == kTable[q >> 4U] * d);
        }
    }
    REQUIRE(!inkling2_decode_row(40, block.data(), 32, out.data()).ok());
    REQUIRE(!inkling2_decode_row(2, block.data(), 32, out.data()).ok());
    REQUIRE(inkling2_row_bytes(40, 2304) == 2304 / 64 * 36);
    REQUIRE(inkling2_row_bytes(13, 2304) == 2304 / 256 * 176);
}

TEST_CASE("Inkling2 reference reproduces llama.cpp activation roundings") {
    std::vector<float> x(256);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = i == 77 ? -3.0F : std::sin(0.37F * static_cast<float>(i));
    }
    // Q8_0: 32-value blocks, d = amax/127 stored as f16, q = round(x*127/amax).
    const auto q8 = inkling2_llamacpp_activation(8, x);
    REQUIRE(q8.size() == x.size());
    for (std::size_t b = 0; b < 8; ++b) {
        float amax = 0;
        for (std::size_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b * 32 + j]));
        for (std::size_t j = 0; j < 32; ++j) {
            // half a step of d = f16(amax/127), plus f16's rounding of d over |q| <= 127
            REQUIRE(std::fabs(q8[b * 32 + j] - x[b * 32 + j]) <= amax / 127.0F * 0.57F);
        }
    }
    REQUIRE(inkling2_llamacpp_activation(40, x) == q8);  // NVFP4 weights meet Q8_0 too
    // Q8_K: one 256 block scaled by the signed value of largest magnitude, x[77].
    const auto q8k = inkling2_llamacpp_activation(13, x);
    const float d = 1.0F / (-127.0F / x[77]);
    REQUIRE(q8k[77] == d * -127.0F);
    for (std::size_t i = 0; i < x.size(); ++i) {
        REQUIRE(std::fabs(q8k[i] - x[i]) <= std::fabs(d) * 0.5F * 1.01F);
    }
    // F32 weights: activation untouched; BF16: round to nearest even.
    REQUIRE(inkling2_llamacpp_activation(0, x) == x);
    const auto bf = inkling2_llamacpp_activation(30, std::vector<float>{1.0F + 0x1p-8F, 1.0F + 0x3p-8F});
    REQUIRE(bf[0] == 1.0F);
    REQUIRE(bf[1] == 1.0F + 0x1p-6F);
}

// ---------------------------------------------------------------------------
// Golden comparison against the S0 llama.cpp oracle dumps.
// ---------------------------------------------------------------------------

struct Npy {
    std::vector<std::size_t> shape;
    std::vector<float> data;
};

Npy read_npy(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    char magic[8];
    in.read(magic, 8);
    if (std::memcmp(magic, "\x93NUMPY", 6) != 0) throw std::runtime_error("not npy: " + path.string());
    std::uint32_t header_len = 0;
    if (magic[6] == 1) {
        std::uint16_t len = 0;
        in.read(reinterpret_cast<char*>(&len), 2);
        header_len = len;
    } else {
        in.read(reinterpret_cast<char*>(&header_len), 4);
    }
    std::string header(header_len, '\0');
    in.read(header.data(), header_len);
    if (header.find("'<f4'") == std::string::npos || header.find("'fortran_order': False") == std::string::npos) {
        throw std::runtime_error("unsupported npy layout: " + path.string());
    }
    Npy npy;
    const auto open = header.find('(', header.find("'shape'"));
    const auto close = header.find(')', open);
    std::stringstream dims(header.substr(open + 1, close - open - 1));
    std::string item;
    std::size_t count = 1;
    while (std::getline(dims, item, ',')) {
        if (item.find_first_not_of(' ') == std::string::npos) continue;
        npy.shape.push_back(std::stoul(item));
        count *= npy.shape.back();
    }
    npy.data.resize(count);
    in.read(reinterpret_cast<char*>(npy.data.data()), static_cast<std::streamsize>(count * sizeof(float)));
    if (!in) throw std::runtime_error("short npy: " + path.string());
    return npy;
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

strata::JsonValue read_json(const std::filesystem::path& path) {
    strata::JsonValue value;
    std::string error;
    if (!strata::parse_json(read_text(path), value, error)) {
        throw std::runtime_error(path.string() + ": " + error);
    }
    return value;
}

std::vector<std::uint32_t> id_list(const strata::JsonValue& array) {
    std::vector<std::uint32_t> ids;
    for (const auto& item : array.items) ids.push_back(static_cast<std::uint32_t>(std::stoul(item.text)));
    return ids;
}

struct GoldenNode {
    std::size_t order = 0;
    std::string name;
    std::string op;
    std::vector<std::size_t> ne;  // ggml order
    std::string file;
};

struct Golden {
    std::filesystem::path dir;
    std::vector<std::uint32_t> prompt;
    std::vector<GoldenNode> nodes;
    std::vector<std::uint32_t> greedy;
};

Golden load_golden(const std::filesystem::path& dir) {
    Golden golden;
    golden.dir = dir;
    const auto manifest = read_json(dir / "manifest.json");
    golden.prompt = id_list(*manifest.find("prompt_ids"));
    for (const auto& node : manifest.find("nodes")->items) {
        GoldenNode n;
        n.order = std::stoul(node.find("order")->text);
        n.name = node.find("name")->text;
        n.op = node.find("op")->text;
        for (const auto& extent : node.find("ggml_ne")->items) n.ne.push_back(std::stoul(extent.text));
        n.file = node.find("file")->text;
        golden.nodes.push_back(std::move(n));
    }
    golden.greedy = id_list(*read_json(dir / "greedy.json").find("ids"));
    return golden;
}

std::optional<std::filesystem::path> model_path() {
    std::filesystem::path path;
    if (const char* override = std::getenv("STRATA_INKLING2_GGUF")) path = override;
    else if (const char* home = std::getenv("HOME")) {
        path = std::filesystem::path(home) / "models/inkling2/Inkling-2-Mini-UD-Q4_K_M.gguf";
    }
    if (!std::filesystem::is_regular_file(path)) return std::nullopt;
    return path;
}

std::optional<std::filesystem::path> golden_root() {
    std::filesystem::path path;
    if (const char* override = std::getenv("STRATA_INKLING2_GOLDENS")) path = override;
    else if (const char* home = std::getenv("HOME")) {
        path = std::filesystem::path(home) / "code/rlyeh-ref/activations";
    }
    if (!std::filesystem::is_regular_file(path / "one-token" / "manifest.json")) return std::nullopt;
    return path;
}

// Per-node agreement, accumulated over tokens.
struct NodeError {
    std::size_t count = 0;   // compared tokens
    double max_abs = 0.0;    // max |ours - golden|
    double max_ref = 0.0;    // max |golden|
    double max_rel_l2 = 0.0; // max over tokens of ||ours - golden|| / ||golden||
    std::size_t mismatches = 0;  // integer nodes: differing ids
};

void accumulate(NodeError& error, const std::vector<float>& ours, const float* golden, std::size_t n) {
    double diff2 = 0.0;
    double ref2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(ours[i]) - golden[i];
        error.max_abs = std::max(error.max_abs, std::fabs(d));
        error.max_ref = std::max(error.max_ref, std::fabs(static_cast<double>(golden[i])));
        diff2 += d * d;
        ref2 += static_cast<double>(golden[i]) * golden[i];
        if (ours[i] != golden[i]) ++error.mismatches;
    }
    error.max_rel_l2 = std::max(error.max_rel_l2, std::sqrt(diff2 / std::max(ref2, 1e-300)));
    ++error.count;
}

void merge(NodeError& into, const NodeError& from) {
    into.count += from.count;
    into.max_abs = std::max(into.max_abs, from.max_abs);
    into.max_ref = std::max(into.max_ref, from.max_ref);
    into.max_rel_l2 = std::max(into.max_rel_l2, from.max_rel_l2);
    into.mismatches += from.mismatches;
}

std::string base_name(const std::string& name, int& visit) {
    const auto dash = name.rfind('-');
    visit = -1;
    if (dash == std::string::npos || dash + 1 == name.size()) return name;
    for (std::size_t i = dash + 1; i < name.size(); ++i) {
        if (name[i] < '0' || name[i] > '9') return name;
    }
    visit = std::stoi(name.substr(dash + 1));
    return name.substr(0, dash);
}

const std::set<std::string, std::less<>> kSameName{
    "Qcur", "Kcur", "Vcur", "Rcur", "kq", "kq_b", "kq_mask_rel_pos", "kq_soft_max", "kqv", "kqv_out",
    "attn_out", "ffn_inp", "loop_q_inp", "loop_ffn_inp", "ffn_out", "l_out", "ffn_moe_logits",
    "ffn_moe_probs", "ffn_moe_probs_biased", "ffn_moe_argsort", "ffn_moe_topk", "ffn_moe_weights",
    "ffn_moe_weights_sum", "ffn_moe_weights_sum_clamped", "ffn_moe_weights_norm",
    "ffn_moe_weights_scaled", "ffn_moe_gate_up", "ffn_moe_gate_up_scaled", "ffn_moe_gate", "ffn_moe_up",
    "ffn_moe_situ", "ffn_moe_down", "ffn_moe_down_scaled", "ffn_moe_weighted", "ffn_moe_out"};

bool is_score(std::string_view base) {
    return base == "kq" || base == "kq_b" || base == "kq_mask_rel_pos" || base == "kq_soft_max";
}

struct Comparison {
    std::map<std::string, NodeError> by_base;  // keyed by golden base name (or name)
    std::vector<std::pair<std::string, NodeError>> by_node;  // every compared golden node, in order
    std::size_t compared = 0;
    std::vector<std::string> unmapped;
};

// Compares every golden node we can name with our capture of the prefill.
Comparison compare_nodes(const Golden& golden, const Inkling2Capture& capture,
                         const Inkling2Config& config) {
    Comparison result;
    const std::size_t n_tok = golden.prompt.size();
    std::size_t plain_norm = 0;
    std::map<int, std::size_t> visit_norms;
    for (const auto& node : golden.nodes) {
        int visit = -1;
        const std::string base = base_name(node.name, visit);
        std::string ours;
        if (visit >= 0 && kSameName.contains(base)) {
            ours = node.name;
        } else if (visit < 0 && (base == "embd" || base == "result_norm" || base == "result_output")) {
            ours = base;
        } else if (visit < 0 && base == "norm") {
            ours = plain_norm++ == 0 ? "embd_rms" : "output_rms";
        } else if (visit >= 0 && base == "norm") {
            // Graph order of the pre-weight norms within a visit: K, V, Q, then the FFN input.
            const bool swa = config.sliding_window_pattern.at(static_cast<std::size_t>(visit));
            const bool messages = capture.find("loop_q_inp-" + std::to_string(visit), 0) != nullptr;
            static const std::vector<std::string> kShared{"attn_rms_q", "ffn_rms"};
            static const std::vector<std::string> kSplit{"attn_rms_k", "attn_rms_v", "attn_rms_q", "ffn_rms"};
            const auto& order = (swa && !messages) ? kShared : kSplit;
            const std::size_t index = visit_norms[visit]++;
            if (index >= order.size()) throw std::runtime_error("unexpected norm node " + node.name);
            ours = order[index] + "-" + std::to_string(visit);
        } else {
            continue;  // unnamed intermediates and cache views
        }
        const auto found = capture.nodes.find(ours);
        if (found == capture.nodes.end()) {
            result.unmapped.push_back(node.name + " (as " + ours + ")");
            continue;
        }
        const Npy npy = read_npy(golden.dir / node.file);
        const std::string key = base == "norm" ? (visit < 0 ? ours : "norm(" + ours.substr(0, ours.rfind('-')) + ")") : base;
        NodeError error;
        if (base == "result_norm" || base == "result_output") {
            // Only the last prompt token's output row is computed by the oracle.
            accumulate(error, found->second.at(n_tok - 1), npy.data.data(), npy.data.size());
            merge(result.by_base[key], error);
            result.by_node.emplace_back(node.name, error);
            ++result.compared;
            continue;
        }
        for (std::size_t t = 0; t < n_tok; ++t) {
            const std::vector<float>& mine = found->second.at(t);
            if (is_score(base)) {
                // ggml [n_kv cells, n_tok, heads]; cell j holds position j. Compare visible keys 0..t.
                const std::size_t n_kv = node.ne[0];
                const std::size_t heads = node.ne[2];
                const std::size_t keys = t + 1;
                if (mine.size() != heads * keys) throw std::runtime_error("score width " + node.name);
                std::vector<float> theirs(heads * keys);
                for (std::size_t h = 0; h < heads; ++h) {
                    for (std::size_t j = 0; j < keys; ++j) theirs[h * keys + j] = npy.data[(h * n_tok + t) * n_kv + j];
                }
                accumulate(error, mine, theirs.data(), theirs.size());
            } else if (base == "kqv") {
                // ggml [head_dim, n_tok, heads]: the token is the middle axis.
                const std::size_t dim = node.ne[0];
                const std::size_t heads = node.ne[2];
                std::vector<float> theirs(heads * dim);
                for (std::size_t h = 0; h < heads; ++h) {
                    std::copy_n(npy.data.data() + (h * n_tok + t) * dim, dim, theirs.data() + h * dim);
                }
                accumulate(error, mine, theirs.data(), theirs.size());
            } else {
                const std::size_t per = npy.data.size() / n_tok;
                if (mine.size() != per) {
                    throw std::runtime_error("size mismatch for " + node.name + ": ours " +
                                             std::to_string(mine.size()) + " golden " + std::to_string(per));
                }
                accumulate(error, mine, npy.data.data() + t * per, per);
            }
        }
        merge(result.by_base[key], error);
        result.by_node.emplace_back(node.name, error);
        ++result.compared;
    }
    return result;
}

std::size_t argmax(const std::vector<float>& logits) {
    return static_cast<std::size_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

double max_abs_diff(const std::vector<float>& a, const float* b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
    return m;
}

struct PromptRun {
    Comparison nodes;
    double prefill_logit_max_abs = 0.0;
    double decode_logit_max_abs = 0.0;
    std::vector<std::uint32_t> greedy;
    std::string greedy_note;
};

// Prefill with the residual stream anchored to the golden dumps (every
// `ffn_inp-v` / `l_out-v` replaced by the oracle's value), then compare every
// named node: each visit starts from the oracle's inputs, so this measures
// per-op agreement.
Comparison anchored_nodes(Inkling2Reference& reference, const Golden& golden) {
    const std::size_t n_tok = golden.prompt.size();
    std::map<std::string, std::vector<float>, std::less<>> stream;  // name -> [n_tok * 2304]
    for (const auto& node : golden.nodes) {
        int visit = -1;
        const std::string base = base_name(node.name, visit);
        if (visit >= 0 && (base == "ffn_inp" || base == "l_out")) {
            stream[node.name] = read_npy(golden.dir / node.file).data;
        }
    }
    Inkling2Capture capture;
    capture.anchor = [&](std::string_view name, std::size_t token, std::vector<float>& value) {
        const auto found = stream.find(name);
        if (found == stream.end()) throw std::runtime_error("no golden value for " + std::string(name));
        if (found->second.size() != n_tok * value.size()) throw std::runtime_error("bad anchor size");
        std::copy_n(found->second.data() + token * value.size(), value.size(), value.data());
    };
    reference.reset();
    const auto out = reference.prefill(golden.prompt, &capture);
    if (!out.ok()) throw std::runtime_error(out.errors.front());
    return compare_nodes(golden, capture, reference.config());
}

// Free-running: prefill, then 31 decode steps fed with the golden's greedy
// ids (so every step's logits row stays comparable), comparing each row.
PromptRun free_run(Inkling2Reference& reference, const Golden& golden) {
    PromptRun run;
    const Npy logits = read_npy(golden.dir / "final_logits.npy");
    const std::size_t vocab = logits.shape.at(1);
    reference.reset();
    auto out = reference.prefill(golden.prompt);
    if (!out.ok()) throw std::runtime_error(out.errors.front());
    const std::size_t steps = logits.shape.at(0);
    for (std::size_t step = 0; step < steps; ++step) {
        if (step > 0) {
            out = reference.decode(golden.greedy.at(step - 1));
            if (!out.ok()) throw std::runtime_error(out.errors.front());
        }
        REQUIRE(out.value.size() == vocab);
        const float* row = logits.data.data() + step * vocab;
        const double diff = max_abs_diff(out.value, row);
        if (std::getenv("STRATA_INKLING2_REFERENCE_VERBOSE") != nullptr) {
            std::cout << "    step " << step << " logits max|d| " << diff << " argmax " << argmax(out.value)
                      << " golden " << golden.greedy.at(step) << '\n';
        }
        double& worst = step == 0 ? run.prefill_logit_max_abs : run.decode_logit_max_abs;
        worst = std::max(worst, diff);
        const auto ours = static_cast<std::uint32_t>(argmax(out.value));
        run.greedy.push_back(ours);
        if (ours != golden.greedy.at(step) && run.greedy_note.empty()) {
            std::vector<float> sorted(row, row + vocab);
            std::partial_sort(sorted.begin(), sorted.begin() + 2, sorted.end(), std::greater<>());
            std::ostringstream note;
            note << "step " << step << ": ours " << ours << " golden " << golden.greedy.at(step)
                 << " (golden top-2 margin " << sorted[0] - sorted[1] << ", our logits "
                 << out.value[ours] << " vs " << out.value[golden.greedy.at(step)] << ")";
            run.greedy_note = note.str();
        }
    }
    return run;
}

void print_run(std::ostream& out, const std::string& label, const PromptRun& run) {
    out << "inkling2 reference [" << label << "] prefill logits max|d| " << run.prefill_logit_max_abs
        << ", decode logits max|d| " << run.decode_logit_max_abs << ", nodes compared "
        << run.nodes.compared << (run.greedy_note.empty() ? "" : ", greedy diverges at " + run.greedy_note)
        << '\n';
    for (const auto& [name, error] : run.nodes.by_base) {
        out << "  " << std::left << std::setw(30) << name << " max|d| " << std::setw(12) << error.max_abs
            << " max|ref| " << std::setw(12) << error.max_ref << " max relL2 " << error.max_rel_l2 << '\n';
    }
    if (std::getenv("STRATA_INKLING2_REFERENCE_VERBOSE") != nullptr) {
        for (const auto& [name, error] : run.nodes.by_node) {
            out << "    " << std::left << std::setw(34) << name << " max|d| " << std::setw(12) << error.max_abs
                << " relL2 " << error.max_rel_l2 << '\n';
        }
    }
}

}  // namespace

// Nodes whose value, given the anchored residual stream, involves no
// quantized or BF16 weight: depth mixes, norms, loop controllers, the F32
// router. These agree with the oracle to F32 rounding in either mode.
bool f32_only(std::string_view key) {
    static const std::set<std::string, std::less<>> kNames{
        "embd", "embd_rms", "output_rms", "result_norm", "loop_q_inp", "loop_ffn_inp",
        "norm(attn_rms_q)", "norm(attn_rms_k)", "norm(attn_rms_v)", "norm(ffn_rms)",
        "ffn_moe_logits", "ffn_moe_probs", "ffn_moe_probs_biased", "ffn_moe_weights",
        "ffn_moe_weights_sum", "ffn_moe_weights_sum_clamped", "ffn_moe_weights_norm",
        "ffn_moe_weights_scaled"};
    return kNames.contains(key);
}

// Tolerances, from the S0 README / activations/cross-build-verification.json:
// two independent llama.cpp CPU builds of the same oracle differ by up to
// 0.91 (prefill) and 6.57 (decode, code-prefix step 26) in logit max-abs, and
// both diverge from the dumps' greedy ids exactly where the oracle's own top-2
// margin is a near-tie (short-fact step 3, margin 0.0077). The oracle itself
// rounds every quantized matmul's activation to Q8_0/Q8_K (~0.5% per op), so:
//  - anchored nodes, LlamaCppCpu numerics (same roundings): F32-only nodes
//    within 1e-5 relative L2, the rest within 1e-2 (a single Q8 rounding flip
//    from a 1-ulp accumulation-order difference moves a node by ~1e-4..4e-3);
//  - anchored nodes, Fp32 numerics: F32-only nodes 1e-5, the rest 0.15 (the
//    oracle's activation quantization is itself 0.5-10% on small vectors);
//  - router top-8 ids identical everywhere;
//  - free-running logits: prefill max-abs <= 1.5, decode <= 7.5 (the
//    cross-build envelope with headroom), greedy ids identical at every step
//    whose oracle top-2 margin exceeds 0.05.
constexpr double kF32OnlyRelL2 = 1e-5;
constexpr double kOracleRelL2 = 1e-2;
constexpr double kFp32RelL2 = 0.15;
constexpr double kPrefillLogitMaxAbs = 1.5;
constexpr double kDecodeLogitMaxAbs = 7.5;
constexpr double kGreedyTieMargin = 0.05;

TEST_CASE("Inkling2 reference matches the llama.cpp oracle dumps") {
    const auto model = model_path();
    if (!model) SKIP("Inkling-2-Mini-UD-Q4_K_M.gguf not found; set STRATA_INKLING2_GGUF");
    const auto root = golden_root();
    if (!root) SKIP("golden activations not found; set STRATA_INKLING2_GOLDENS (rlyeh-ref/activations)");
    for (const auto numerics : {Inkling2Numerics::LlamaCppCpu, Inkling2Numerics::Fp32}) {
        const bool oracle = numerics == Inkling2Numerics::LlamaCppCpu;
        auto opened = Inkling2Reference::open(model->string(), {.threads = 0, .numerics = numerics, .round_kv_to_f16 = false});
        if (!opened.ok()) throw std::runtime_error(opened.errors.front());
        auto& reference = *opened.value;
        for (const char* prompt : {"one-token", "short-fact", "code-prefix"}) {
            const Golden golden = load_golden(*root / prompt);
            PromptRun run = free_run(reference, golden);
            run.nodes = anchored_nodes(reference, golden);
            print_run(std::cout, std::string(prompt) + (oracle ? ", llama.cpp numerics" : ", fp32"), run);

            REQUIRE(run.nodes.unmapped.empty());
            REQUIRE(run.nodes.compared == 1685);  // every named node of the 48-visit graph
            for (const auto& [key, error] : run.nodes.by_base) {
                if (key == "ffn_moe_argsort") continue;  // order below the top 8 is not used
                const bool ids = key == "ffn_moe_topk";
                const double limit = ids ? 0.0 : f32_only(key) ? kF32OnlyRelL2 : oracle ? kOracleRelL2 : kFp32RelL2;
                if (!(ids ? error.mismatches == 0 : error.max_rel_l2 <= limit)) {
                    throw std::runtime_error(std::string(prompt) + ": node " + key + " relL2 " +
                                             std::to_string(error.max_rel_l2) + " exceeds " + std::to_string(limit));
                }
            }
            REQUIRE(run.prefill_logit_max_abs <= kPrefillLogitMaxAbs);
            REQUIRE(run.decode_logit_max_abs <= kDecodeLogitMaxAbs);

            const Npy logits = read_npy(golden.dir / "final_logits.npy");
            const std::size_t vocab = logits.shape.at(1);
            REQUIRE(run.greedy.size() == golden.greedy.size());
            for (std::size_t step = 0; step < run.greedy.size(); ++step) {
                if (run.greedy[step] == golden.greedy[step]) continue;
                std::vector<float> row(logits.data.begin() + static_cast<std::ptrdiff_t>(step * vocab),
                                       logits.data.begin() + static_cast<std::ptrdiff_t>((step + 1) * vocab));
                std::partial_sort(row.begin(), row.begin() + 2, row.end(), std::greater<>());
                if (row[0] - row[1] > kGreedyTieMargin) {
                    throw std::runtime_error(std::string(prompt) + ": greedy id differs at step " +
                                             std::to_string(step) + " (oracle margin " +
                                             std::to_string(row[0] - row[1]) + ")");
                }
            }
        }
    }
}
