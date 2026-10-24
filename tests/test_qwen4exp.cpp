#include "test.hpp"

#include "strata/engine/chat_protocol.hpp"
#include "strata/models/common/tokenizer.hpp"
#include "strata/models/qwen4exp/qwen4exp_device.hpp"
#include "strata/models/qwen4exp/qwen4exp_runtime.hpp"
#include "strata/platform/safetensors.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

namespace dev = strata::qwen4exp::dev;

std::filesystem::path qwen4exp_model_path() {
    if (const char* env = std::getenv("STRATA_QWEN4EXP_MODEL")) return env;
    const auto local = std::filesystem::path(STRATA_SOURCE_DIR) / "models/qwen4exp";
    if (std::filesystem::exists(local)) return local;
    return std::filesystem::path(STRATA_SOURCE_DIR) / "../models/Qwen3.8-Flash-Next-FP4-Local";
}

bool qwen4exp_checkpoint_present() {
    return std::filesystem::exists(qwen4exp_model_path() / "model.safetensors.index.json");
}

bool cuda_device_present() {
    if (!dev::available() || dev::device_count() <= 0) return false;
    std::string error;
    return dev::initialize(0, error);
}

float e4m3_value(std::uint8_t b) {
    const int sign = (b & 0x80) != 0 ? -1 : 1;
    const int e = (b >> 3) & 15, m = b & 7;
    const float mag = e == 0 ? std::ldexp(static_cast<float>(m) / 8.0F, -6)
                             : std::ldexp(1.0F + static_cast<float>(m) / 8.0F, e - 7);
    return static_cast<float>(sign) * mag;
}

float bf16_value(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16U;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::uint16_t to_bf16(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>(u >> 16U);
}

template <class T>
T* upload(const std::vector<T>& host, dev::Stream stream) {
    auto* d = static_cast<T*>(dev::device_alloc(host.size() * sizeof(T)));
    REQUIRE(d != nullptr);
    REQUIRE(dev::copy_h2d(d, host.data(), host.size() * sizeof(T), stream));
    return d;
}

template <class T>
std::vector<T> download(const T* d, std::size_t n, dev::Stream stream) {
    std::vector<T> host(n);
    REQUIRE(dev::copy_d2h(host.data(), d, n * sizeof(T), stream));
    REQUIRE(dev::stream_synchronize(stream));
    return host;
}

}  // namespace

TEST_CASE("Qwen4-Exp chat template renders effort, turns and the opened think block") {
    const std::array messages{
        strata::ChatMessage{strata::ChatRole::System, "Be terse."},
        strata::ChatMessage{strata::ChatRole::User, "hi"},
        strata::ChatMessage{strata::ChatRole::Assistant, "Greeting.\n</think>\n\nHello!"},
        strata::ChatMessage{strata::ChatRole::User, " next "}};
    const auto rendered = strata::render_qwen4exp_chat_prompt(messages, "low", true);
    REQUIRE(rendered ==
            "<|im_start|>system\nReasoning effort is set to low. Keep your thinking brief and focused, "
            "moving directly to the conclusion without unnecessary elaboration.\n\nBe terse.<|im_end|>\n"
            "<|im_start|>user\nhi<|im_end|>\n"
            "<|im_start|>assistant\n<think>\nGreeting.\n</think>\n\nHello!<|im_end|>\n"
            "<|im_start|>user\nnext<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n");
    // medium adds no instruction, so there is no system turn at all
    const std::array user_only{strata::ChatMessage{strata::ChatRole::User, "q"}};
    REQUIRE(strata::render_qwen4exp_chat_prompt(user_only, "medium", true) ==
            "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>\n");
}

TEST_CASE("Qwen pretokenizer splits digits singly and keeps combining marks in words") {
    const auto pieces = strata::pretokenize(strata::TokenizerContract::Qwen4Exp, "abc 123 e\xCC\x81x it's");
    REQUIRE(pieces.ok());
    const std::vector<std::string> expected{"abc", " ", "1", "2", "3", " e\xCC\x81x", " it", "'s"};
    REQUIRE(pieces.value == expected);
}

TEST_CASE("Qwen4-Exp tokenizer reproduces reference ids when the checkpoint is present") {
    if (!qwen4exp_checkpoint_present()) SKIP("Qwen3.8-Flash-Next-FP4-Local checkpoint is absent");
    auto tokenizer = strata::ModelTokenizer::load((qwen4exp_model_path() / "tokenizer.json").string());
    REQUIRE(tokenizer.ok());
    const auto ids = tokenizer.value.encode("The capital of France is");
    REQUIRE(ids.ok());
    REQUIRE(ids.value == (std::vector<std::uint32_t>{760U, 6511U, 314U, 9338U, 369U}));
    REQUIRE(tokenizer.value.token_id("<|im_end|>") == 248046);
}

TEST_CASE("Qwen4-Exp device decodes every E2M1 and E4M3 code exactly on both GEMM paths") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Qwen4-Exp kernels");
    auto stream = dev::stream_create();
    // NVFP4: rows enumerate all 16 codes; scale E4M3 1.0 (0x38), global 2.
    const int N = 64, K = 64;
    std::vector<std::uint8_t> w(static_cast<std::size_t>(N) * K / 2), s(static_cast<std::size_t>(N) * K / 16, 0x38);
    std::vector<float> expected(static_cast<std::size_t>(N) * K);
    const float e2m1[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) {
            const int code = (n + 3 * k) & 15;
            auto& byte = w[static_cast<std::size_t>(n) * K / 2 + static_cast<std::size_t>(k) / 2];
            byte = static_cast<std::uint8_t>((k & 1) ? (byte | (code << 4)) : (byte | code));
            expected[static_cast<std::size_t>(n) * K + static_cast<std::size_t>(k)] =
                ((code & 8) ? -1.0F : 1.0F) * e2m1[code & 7] * 2.0F;
        }
    // X = identity, so Y[m][n] = W[n][m].
    std::vector<float> eye(static_cast<std::size_t>(K) * K, 0.0F);
    for (int i = 0; i < K; ++i) eye[static_cast<std::size_t>(i) * K + static_cast<std::size_t>(i)] = 1.0F;
    auto* w_d = upload(w, stream);
    auto* s_d = upload(s, stream);
    auto* x_d = upload(eye, stream);
    auto* y_d = static_cast<float*>(dev::device_alloc(static_cast<std::size_t>(K) * N * 4));
    dev::Linear lin;
    lin.kind = dev::WeightKind::Nvfp4;
    lin.rows = N;
    lin.columns = K;
    lin.weight = w_d;
    lin.scale = s_d;
    lin.global_scale = 2.0F;
    for (const int tokens : {K, 1}) {  // tiled path, then per-token GEMV
        if (tokens == 1) {
            for (int m = 0; m < K; ++m) dev::linear(lin, x_d + m * K, K, y_d + m * N, N, 1, false, stream);
        } else {
            dev::linear(lin, x_d, K, y_d, N, K, false, stream);
        }
        const auto y = download(y_d, static_cast<std::size_t>(K) * N, stream);
        for (int m = 0; m < K; ++m)
            for (int n = 0; n < N; ++n)
                REQUIRE(y[static_cast<std::size_t>(m) * N + static_cast<std::size_t>(n)] ==
                        expected[static_cast<std::size_t>(n) * K + static_cast<std::size_t>(m)]);
    }
    // MXFP8: every finite E4M3 byte with E8M0 scale 2^-1 (126).
    const int N8 = 64, K8 = 256;
    std::vector<std::uint8_t> w8(static_cast<std::size_t>(N8) * K8), s8(static_cast<std::size_t>(N8) * K8 / 32, 126);
    std::vector<float> eye8(static_cast<std::size_t>(K8) * K8, 0.0F);
    for (int i = 0; i < K8; ++i) eye8[static_cast<std::size_t>(i) * K8 + static_cast<std::size_t>(i)] = 1.0F;
    for (int n = 0; n < N8; ++n)
        for (int k = 0; k < K8; ++k) {
            auto b = static_cast<std::uint8_t>((n * 7 + k) & 0xff);
            if ((b & 0x7f) == 0x7f) b = 0x00;  // E4M3 NaN is not a weight
            w8[static_cast<std::size_t>(n) * K8 + static_cast<std::size_t>(k)] = b;
        }
    auto* w8_d = upload(w8, stream);
    auto* s8_d = upload(s8, stream);
    auto* x8_d = upload(eye8, stream);
    auto* y8_d = static_cast<float*>(dev::device_alloc(static_cast<std::size_t>(K8) * N8 * 4));
    dev::Linear l8;
    l8.kind = dev::WeightKind::Mxfp8;
    l8.rows = N8;
    l8.columns = K8;
    l8.weight = w8_d;
    l8.scale = s8_d;
    dev::linear(l8, x8_d, K8, y8_d, N8, K8, false, stream);
    const auto y8 = download(y8_d, static_cast<std::size_t>(K8) * N8, stream);
    for (int m = 0; m < K8; ++m)
        for (int n = 0; n < N8; ++n)
            REQUIRE(y8[static_cast<std::size_t>(m) * N8 + static_cast<std::size_t>(n)] ==
                    0.5F * e4m3_value(w8[static_cast<std::size_t>(n) * K8 + static_cast<std::size_t>(m)]));
    for (void* ptr : {static_cast<void*>(w_d), static_cast<void*>(s_d), static_cast<void*>(x_d), static_cast<void*>(y_d),
                      static_cast<void*>(w8_d), static_cast<void*>(s8_d), static_cast<void*>(x8_d), static_cast<void*>(y8_d)})
        dev::device_free(ptr);
    dev::stream_destroy(stream);
}

TEST_CASE("Qwen4-Exp CSF scale expansion matches a host decode of real expert bytes") {
    if (!qwen4exp_checkpoint_present()) SKIP("Qwen3.8-Flash-Next-FP4-Local checkpoint is absent");
    if (!cuda_device_present()) SKIP("no CUDA device for the Qwen4-Exp kernels");
    const auto dir = qwen4exp_model_path().string();
    const auto index = strata::load_safetensors_index(dir);
    REQUIRE(index.ok());
    const std::string base = "model.language_model.layers.0.mlp.experts.0.";
    const char* projs[3] = {"gate_proj", "up_proj", "down_proj"};
    const int rows[3] = {640, 640, 2560}, cols[3] = {160, 160, 40};
    auto stream = dev::stream_create();
    for (int p = 0; p < 3; ++p) {
        std::string fixed_name = base + projs[p] + ".weight_scale.nvfp4_csf_fixed";
        std::string exc_name = base + projs[p] + ".weight_scale.nvfp4_csf_exceptions";
        std::string shard;
        for (const auto& e : index.value.entries) if (e.name == fixed_name) shard = e.shard;
        REQUIRE(!shard.empty());
        const auto header = strata::load_safetensors_shard(dir + "/" + shard, 256ULL << 20U);
        REQUIRE(header.ok());
        std::vector<std::byte> fixed, exc;
        for (const auto& t : header.value.tensors) {
            if (t.name == fixed_name) fixed = strata::read_safetensors_tensor(header.value.path, t, 1U << 24U).value;
            if (t.name == exc_name) exc = strata::read_safetensors_tensor(header.value.path, t, 1U << 24U).value;
        }
        REQUIRE(!fixed.empty());
        const int R = rows[p], C = cols[p];
        // host reference: 16-row slabs of 16 bases then nibbles; exceptions override
        std::vector<std::uint8_t> want(static_cast<std::size_t>(R) * C);
        const int W = 16 * (1 + C / 2);
        for (int slab = 0; slab < R / 16; ++slab)
            for (int i = 0; i < 16 * C; ++i) {
                const auto* sp = reinterpret_cast<const std::uint8_t*>(fixed.data()) + slab * W;
                const int nib = (i & 1) ? (sp[16 + i / 2] >> 4) : (sp[16 + i / 2] & 15);
                want[static_cast<std::size_t>(slab * 16 + i / C) * C + static_cast<std::size_t>(i % C)] =
                    static_cast<std::uint8_t>(sp[i / C] + nib);
            }
        const auto nexc = static_cast<int>(exc.size() / 4);
        for (int i = 0; i < nexc; ++i) {
            std::uint32_t e;
            std::memcpy(&e, exc.data() + 4 * i, 4);
            want[e & 0xffffffU] = static_cast<std::uint8_t>(e >> 24U);
        }
        std::vector<std::uint8_t> fixed_u8(fixed.size());
        std::memcpy(fixed_u8.data(), fixed.data(), fixed.size());
        std::vector<std::uint32_t> exc_u32(static_cast<std::size_t>(std::max(nexc, 1)));
        if (nexc > 0) std::memcpy(exc_u32.data(), exc.data(), exc.size());
        auto* f_d = upload(fixed_u8, stream);
        auto* e_d = upload(exc_u32, stream);
        auto* o_d = static_cast<std::uint8_t*>(dev::device_alloc(want.size()));
        // the fused per-expert decoder, with this projection in every slot
        const std::uint8_t* fx[3] = {f_d, f_d, f_d};
        const std::uint32_t* ex[3] = {e_d, e_d, e_d};
        const int ne[3] = {nexc, nexc, nexc};
        std::uint8_t* out[3] = {o_d, o_d, o_d};
        const int rr[3] = {R, R, R}, cc[3] = {C, C, C};
        dev::csf_decode_expert(fx, ex, ne, out, rr, cc, stream);
        REQUIRE(download(o_d, want.size(), stream) == want);
        dev::device_free(f_d);
        dev::device_free(e_d);
        dev::device_free(o_d);
    }
    dev::stream_destroy(stream);
}

TEST_CASE("Qwen4-Exp QSA indexer selects the reference blocks across chunk boundaries") {
    if (!cuda_device_present()) SKIP("no CUDA device for the Qwen4-Exp kernels");
    const int nh = 4, dim = 128, ratio = 4, rot = 64, topk = 8, T = 157, ld = (nh + 1) * dim;
    const float theta = 1e7F, eps = 1e-6F;
    const int sel_stride = topk * ratio + ratio - 1;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> qk(static_cast<std::size_t>(T) * ld);
    for (auto& v : qk) v = normal(rng);
    std::vector<std::uint16_t> qn(dim), kn(dim);
    for (auto& v : qn) v = to_bf16(0.1F * normal(rng));
    for (auto& v : kn) v = to_bf16(0.1F * normal(rng));
    auto stream = dev::stream_create();
    auto* qk_d = static_cast<float*>(dev::device_alloc(qk.size() * 4));
    auto* raw_d = static_cast<float*>(dev::device_alloc(static_cast<std::size_t>(T) * dim * 4));
    auto* blk_d = static_cast<float*>(dev::device_alloc(static_cast<std::size_t>(T / ratio + 1) * dim * 4));
    auto* sc_d = static_cast<float*>(dev::device_alloc(static_cast<std::size_t>(T) * (T / ratio + 2) * 4));
    auto* sel_d = static_cast<int*>(dev::device_alloc(static_cast<std::size_t>(T) * sel_stride * 4));
    auto* qn_d = upload(qn, stream);
    auto* kn_d = upload(kn, stream);
    const int cuts[] = {0, 37, 38, T};  // a prefill chunk, a decode step, the rest
    std::vector<int> selected(static_cast<std::size_t>(T) * sel_stride);
    for (int c = 0; c < 3; ++c) {
        const int p0 = cuts[c], M = cuts[c + 1] - cuts[c];
        REQUIRE(dev::copy_h2d(qk_d, qk.data() + static_cast<std::size_t>(p0) * ld, static_cast<std::size_t>(M) * ld * 4, stream));
        dev::indexer_append(qk_d, ld, M, p0, nh, dim, ratio, rot, theta, kn_d, eps, raw_d, blk_d, stream);
        dev::indexer_select(qk_d, ld, M, p0, nh, dim, ratio, rot, theta, qn_d, eps, blk_d, topk, sc_d, sel_d, sel_stride, stream);
        const auto part = download(sel_d, static_cast<std::size_t>(M) * sel_stride, stream);
        std::copy(part.begin(), part.end(), selected.begin() + static_cast<long>(p0) * sel_stride);
    }
    const auto rope = [&](std::vector<float>& v, int off, int pos) {
        for (int i = 0; i < rot / 2; ++i) {
            const float inv = std::pow(theta, -2.0F * static_cast<float>(i) / static_cast<float>(rot));
            const float a = static_cast<float>(pos) * inv;
            const float x1 = v[static_cast<std::size_t>(off + i)], x2 = v[static_cast<std::size_t>(off + i + rot / 2)];
            v[static_cast<std::size_t>(off + i)] = x1 * std::cos(a) - x2 * std::sin(a);
            v[static_cast<std::size_t>(off + i + rot / 2)] = x2 * std::cos(a) + x1 * std::sin(a);
        }
    };
    const auto norm = [&](std::vector<float>& v, int off, const std::vector<std::uint16_t>& w) {
        double ss = 0.0;
        for (int i = 0; i < dim; ++i) ss += static_cast<double>(v[static_cast<std::size_t>(off + i)]) * v[static_cast<std::size_t>(off + i)];
        const float inv = 1.0F / std::sqrt(static_cast<float>(ss / dim) + eps);
        for (int i = 0; i < dim; ++i) v[static_cast<std::size_t>(off + i)] *= inv * (1.0F + bf16_value(w[static_cast<std::size_t>(i)]));
    };
    int checked = 0;
    for (int m = 0; m < T; ++m) {
        const int visible = m + 1, blocks = visible / ratio;
        if (blocks <= topk) continue;
        std::vector<float> q(qk.begin() + static_cast<long>(m) * ld, qk.begin() + static_cast<long>(m) * ld + nh * dim);
        for (int h = 0; h < nh; ++h) { norm(q, h * dim, qn); rope(q, h * dim, m); }
        std::vector<std::pair<float, int>> scores;
        for (int b = 0; b < blocks; ++b) {
            std::vector<float> key(dim, 0.0F);
            for (int r = 0; r < ratio; ++r)
                for (int d = 0; d < dim; ++d) key[static_cast<std::size_t>(d)] += qk[static_cast<std::size_t>(b * ratio + r) * ld + static_cast<std::size_t>(nh * dim + d)];
            for (auto& v : key) v = bf16_value(to_bf16(v / static_cast<float>(ratio)));
            norm(key, 0, kn);
            rope(key, 0, b * ratio);
            double total = 0.0;
            for (int h = 0; h < nh; ++h) {
                double d = 0.0;
                for (int i = 0; i < dim; ++i) d += static_cast<double>(q[static_cast<std::size_t>(h * dim + i)]) * key[static_cast<std::size_t>(i)];
                total += std::max(0.0, d);
            }
            scores.emplace_back(static_cast<float>(total / std::sqrt(static_cast<double>(dim))), b);
        }
        std::sort(scores.begin(), scores.end(), [](const auto& a, const auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        if (std::fabs(scores[static_cast<std::size_t>(topk - 1)].first - scores[static_cast<std::size_t>(topk)].first) < 1e-4F) continue;
        std::set<int> want, got;
        for (int i = 0; i < topk; ++i)
            for (int r = 0; r < ratio; ++r) want.insert(scores[static_cast<std::size_t>(i)].second * ratio + r);
        for (int t = blocks * ratio; t < visible; ++t) want.insert(t);
        for (int j = 0; j < sel_stride; ++j) {
            const int v = selected[static_cast<std::size_t>(m) * sel_stride + static_cast<std::size_t>(j)];
            if (v >= 0) got.insert(v);
        }
        REQUIRE(got == want);
        ++checked;
    }
    REQUIRE(checked > 100);
    for (void* ptr : {static_cast<void*>(qk_d), static_cast<void*>(raw_d), static_cast<void*>(blk_d), static_cast<void*>(sc_d),
                      static_cast<void*>(sel_d), static_cast<void*>(qn_d), static_cast<void*>(kn_d)})
        dev::device_free(ptr);
    dev::stream_destroy(stream);
}

TEST_CASE("Qwen4-Exp runtime predicts Paris and agrees between batched and stepwise prefill") {
    if (!qwen4exp_checkpoint_present()) SKIP("Qwen3.8-Flash-Next-FP4-Local checkpoint is absent");
    if (!cuda_device_present()) SKIP("no CUDA device for the Qwen4-Exp kernels");
    strata::Qwen4ExpRuntimeConfig config;
    config.maximum_context_tokens = 256U;
    config.host_expert_cache_bytes = 1ULL;  // the layer floor: keep the test's pinned footprint small
    strata::Qwen4ExpRuntime runtime;
    const auto init = runtime.initialize(qwen4exp_model_path().string(), config);
    REQUIRE(init.ok());
    const auto ids = runtime.tokenize("The capital of France is");
    REQUIRE(ids.ok());
    const auto batched = runtime.forward_tokens(ids.value);
    REQUIRE(batched.ok());
    const auto best = static_cast<std::uint32_t>(std::max_element(batched.value.begin(), batched.value.end()) - batched.value.begin());
    REQUIRE(runtime.detokenize(std::vector<std::uint32_t>{best}) == " Paris");
    runtime.reset_sequence();
    strata::ParseResult<std::vector<float>> stepwise;
    for (const auto id : ids.value) stepwise = runtime.forward_tokens(std::vector<std::uint32_t>{id});
    REQUIRE(stepwise.ok());
    float max_diff = 0.0F;
    for (std::size_t i = 0; i < stepwise.value.size(); ++i)
        max_diff = std::max(max_diff, std::fabs(stepwise.value[i] - batched.value[i]));
    REQUIRE(max_diff < 0.1F);
}
