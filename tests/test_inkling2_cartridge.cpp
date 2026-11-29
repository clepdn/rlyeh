#include "test.hpp"

#include "../src/models/inkling2/inkling2_sequence.hpp"

#include "strata/models/inkling2/inkling2_cartridge.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <span>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

using namespace strata::inkling2;
using strata::GenerationOptions;
using strata::ValidationResult;

constexpr std::uint32_t kContext = 4096U;

std::string temporary_directory(const char* name) {
    auto path = std::filesystem::temp_directory_path() /
                (std::string("strata-cartridge-") + name + "-" + std::to_string(::getpid()));
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
    return path.string();
}

// A pseudo-random token run: no accidental self-matches at shifted offsets,
// which a periodic fixture would have.
std::vector<std::uint32_t> sequence(std::uint32_t seed, std::size_t length) {
    std::vector<std::uint32_t> tokens(length);
    std::uint64_t state = 0x9E3779B97F4A7C15ULL ^ seed;
    for (std::size_t i = 0; i < length; ++i) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        tokens[i] = 100U + static_cast<std::uint32_t>((state >> 33) % 190000U);
    }
    return tokens;
}

// Write a cartridge of `tokens` whose state is a deterministic function of the
// tokens, so a mount can be checked byte for byte.
CartridgeHeader write_test_cartridge(const std::string& path, std::span<const std::uint32_t> tokens,
                                     CartridgeGeometry geometry) {
    CartridgeHeader header;
    header.flags = (geometry.kv4 ? kCartridgeKv4 : 0U) | (geometry.rings ? kCartridgeRings : 0U);
    header.tokens = static_cast<std::uint32_t>(tokens.size());
    header.token_hash = cartridge_token_hash(tokens);
    header.state_bytes = cartridge_state_bytes(header.tokens, geometry);
    const std::string name = "fixture";
    std::copy(name.begin(), name.end(), header.source.begin());
    std::vector<std::byte> state(static_cast<std::size_t>(header.state_bytes));
    for (std::size_t i = 0; i < state.size(); ++i) state[i] = static_cast<std::byte>((i * 31U + tokens.size()) & 0xFFU);
    std::string error;
    REQUIRE(write_cartridge(path, header, tokens, state, error));
    REQUIRE(error.empty());
    return header;
}

// A runtime that only records what a plan did to it.
class FakeRuntime {
public:
    [[nodiscard]] ValidationResult reset() {
        consumed.clear();
        mounts.clear();
        position_ = 0U;
        return {};
    }
    [[nodiscard]] ValidationResult append(std::span<const std::uint32_t> tokens) {
        ValidationResult result;
        if (tokens.empty()) {
            result.errors.emplace_back("empty append");
            return result;
        }
        appends.emplace_back(tokens.begin(), tokens.end());
        consumed.insert(consumed.end(), tokens.begin(), tokens.end());
        position_ += static_cast<std::uint32_t>(tokens.size());
        return result;
    }
    [[nodiscard]] ValidationResult mount_cartridge(int, std::span<const std::byte> state,
                                                   std::uint32_t tokens, std::uint32_t at) {
        ValidationResult result;
        if (at != position_) {
            result.errors.emplace_back("mount at the wrong position");
            return result;
        }
        mounts.push_back({at, tokens, state.size()});
        position_ = at + tokens;
        return result;
    }
    [[nodiscard]] std::uint32_t position() const noexcept { return position_; }
    [[nodiscard]] std::span<const float> logits() const noexcept { return {}; }

    struct Mount {
        std::uint32_t at{};
        std::uint32_t tokens{};
        std::size_t bytes{};
        friend bool operator==(const Mount&, const Mount&) = default;
    };
    std::uint32_t position_{};
    std::vector<std::uint32_t> consumed;
    std::vector<std::vector<std::uint32_t>> appends;
    std::vector<Mount> mounts;
};

}  // namespace

TEST_CASE("cartridge layout is aligned, exact and chunk-free") {
    const CartridgeGeometry fp16{false, true};
    const auto layout = cartridge_layout(1024, fp16);
    REQUIRE(layout.tokens_off == kCartridgeHeaderBytes);
    REQUIRE(layout.tokens_len == 4096U);
    REQUIRE(layout.full_off % kCartridgeAlignment == 0U);
    REQUIRE(layout.window_off % kCartridgeAlignment == 0U);
    REQUIRE(layout.conv_off % kCartridgeAlignment == 0U);
    REQUIRE(layout.ffn_off % kCartridgeAlignment == 0U);
    REQUIRE(layout.total_bytes == layout.ffn_off + layout.ffn_len);
    // 32 KiB per token of full rows, a full 1024-row window, 2.5 MiB + 1.3 MiB
    // of conv history.
    REQUIRE(layout.full_len == 1024ULL * 1024U * 32U);
    REQUIRE(layout.window_rows == 1024U);
    REQUIRE(layout.window_len == 2ULL * 40U * 1024U * kCartridgeRowBytes);
    REQUIRE(layout.conv_len == kCartridgeConvBytes);
    REQUIRE(layout.ffn_len == kCartridgeFfnBytes);

    // Short spans carry only their own rows and a short window.
    const auto short_layout = cartridge_layout(100, fp16);
    REQUIRE(short_layout.window_rows == 100U);
    REQUIRE(short_layout.full_len == 2ULL * 8U * 100U * kCartridgeRowBytes);
    REQUIRE(short_layout.total_bytes < layout.total_bytes);

    // kv4 shrinks only the full rows.
    const auto compressed = cartridge_layout(1024, CartridgeGeometry{true, true});
    REQUIRE(compressed.full_len == 2ULL * 8U * 1024U * kCartridgeKv4RowBytes);
    REQUIRE(compressed.window_len == layout.window_len);

    // Rows-only drops the window and both histories.
    const auto rows_only = cartridge_layout(1024, CartridgeGeometry{false, false});
    REQUIRE(rows_only.window_len == 0U);
    REQUIRE(rows_only.conv_len == 0U);
    REQUIRE(rows_only.ffn_len == 0U);
    REQUIRE(rows_only.total_bytes < layout.total_bytes / 5U);
    REQUIRE(cartridge_state_bytes(1024, fp16) ==
            layout.full_len + layout.window_len + layout.conv_len + layout.ffn_len);
    REQUIRE(cartridge_mount_bytes(1024, fp16) == cartridge_state_bytes(1024, fp16));

    // The state blob is the four sections concatenated; the file puts each on a
    // 4 KiB boundary after the header and tokens. Mixing the two is a heap
    // overflow, so pin both here.
    const auto state = cartridge_state_layout(1024, fp16);
    REQUIRE(state.full_off == 0U);
    REQUIRE(state.window_off == state.full_len);
    REQUIRE(state.conv_off == state.window_off + state.window_len);
    REQUIRE(state.ffn_off == state.conv_off + state.conv_len);
    REQUIRE(state.total_bytes == cartridge_state_bytes(1024, fp16));
    REQUIRE(state.ffn_off + state.ffn_len == state.total_bytes);
    // The file offsets are larger by the header and token table (plus padding).
    REQUIRE(layout.ffn_off > state.ffn_off);
    REQUIRE(layout.ffn_off - state.ffn_off < kCartridgeAlignment * 4U);
    REQUIRE(layout.total_bytes == layout.ffn_off + layout.ffn_len);
}

TEST_CASE("cartridge header round-trips and rejects what it cannot use") {
    CartridgeHeader header;
    header.flags = kCartridgeKv4 | kCartridgeRings | kCartridgeSinkPrefix;
    header.tokens = 700U;
    header.build_chunk = 512U;
    header.sink_prefix_tokens = 9U;
    header.token_hash = 0x0123456789abcdefULL;
    header.state_bytes = cartridge_state_bytes(700U, CartridgeGeometry{true, true});
    const std::string name = "src/a.cpp";
    std::copy(name.begin(), name.end(), header.source.begin());

    const auto bytes = header.encode();
    CartridgeHeader decoded;
    std::string error;
    REQUIRE(CartridgeHeader::decode(bytes, decoded, error));
    REQUIRE(error.empty());
    REQUIRE(decoded.tokens == header.tokens);
    REQUIRE(decoded.build_chunk == header.build_chunk);
    REQUIRE(decoded.sink_prefix() == header.sink_prefix());
    REQUIRE(decoded.geometry() == (CartridgeGeometry{true, true}));
    REQUIRE(decoded.source_name() == name);

    auto bad_magic = bytes;
    bad_magic[0] = std::byte{'X'};
    REQUIRE(!CartridgeHeader::decode(bad_magic, decoded, error));

    auto bad_version = bytes;
    bad_version[4] = std::byte{9};
    REQUIRE(!CartridgeHeader::decode(bad_version, decoded, error));

    CartridgeHeader wrong_geometry = header;
    wrong_geometry.visits = 47U;
    REQUIRE(!CartridgeHeader::decode(wrong_geometry.encode(), decoded, error));

    CartridgeHeader wrong_size = header;
    wrong_size.state_bytes += 1U;
    REQUIRE(!CartridgeHeader::decode(wrong_size.encode(), decoded, error));

    CartridgeHeader unknown_flag = header;
    unknown_flag.flags |= 1U << 20;
    REQUIRE(!CartridgeHeader::decode(unknown_flag.encode(), decoded, error));
}

TEST_CASE("cartridge file round-trips its tokens and state") {
    const std::string directory = temporary_directory("roundtrip");
    const auto tokens = sequence(100U, 1500U);
    const CartridgeGeometry geometry{false, true};
    const auto path = directory + "/fixture.cart";
    write_test_cartridge(path, tokens, geometry);

    CartridgeRecord record;
    std::string error;
    REQUIRE(read_cartridge(path, record, error));
    REQUIRE(record.tokens == tokens);
    REQUIRE(record.header.tokens == tokens.size());
    REQUIRE(record.header.token_hash == cartridge_token_hash(tokens));
    REQUIRE(cartridge_id(tokens) == cartridge_id(tokens));
    REQUIRE(cartridge_id(sequence(100U, 1500U)) == cartridge_id(tokens));

    std::vector<std::byte> state(static_cast<std::size_t>(record.header.state_bytes));
    REQUIRE(read_cartridge_state(record, state, error));
    for (std::size_t i = 0; i < state.size(); ++i) {
        REQUIRE(state[i] == static_cast<std::byte>((i * 31U + tokens.size()) & 0xFFU));
    }
    // A short buffer is refused rather than read past its end.
    REQUIRE(!read_cartridge_state(record, std::span(state).first(state.size() - 1U), error));

    // A flipped token breaks the hash.
    std::vector<std::byte> bytes(static_cast<std::size_t>(record.header.state_bytes));
    REQUIRE(read_cartridge_state(record, bytes, error));
    std::vector<std::uint32_t> wrong = tokens;
    wrong[3] += 1U;
    REQUIRE(write_cartridge(path + ".bad", record.header, wrong, bytes, error) == false);

    std::filesystem::remove_all(directory);
}

TEST_CASE("cartridge index skips what it cannot use") {
    const std::string directory = temporary_directory("index");
    const auto tokens = sequence(200U, 800U);
    write_test_cartridge(directory + "/good.cart", tokens, CartridgeGeometry{false, true});
    write_test_cartridge(directory + "/kv4.cart", sequence(900U, 800U), CartridgeGeometry{true, true});
    {
        std::ofstream broken(directory + "/broken.cart", std::ios::binary);
        broken << "not a cartridge";
    }
    CartridgeIndex index;
    std::string error;
    std::vector<std::string> warnings;
    REQUIRE(CartridgeIndex::load(directory, false, kContext, index, error, &warnings));
    REQUIRE(index.size() == 1U);
    REQUIRE(index.record(0).tokens == tokens);
    REQUIRE(index.kv4() == false);
    REQUIRE(warnings.size() == 2U);

    // A directory with nothing usable is not an error, but says so.
    const std::string empty = temporary_directory("empty");
    std::vector<std::string> empty_warnings;
    REQUIRE(CartridgeIndex::load(empty, false, kContext, index, error, &empty_warnings));
    REQUIRE(index.empty());
    REQUIRE(empty_warnings.size() == 1U);

    // A missing directory is an error, and an empty path disables cartridges.
    REQUIRE(!CartridgeIndex::load(directory + "/nope", false, kContext, index, error, nullptr));
    REQUIRE(CartridgeIndex::load("", false, kContext, index, error, nullptr));
    REQUIRE(index.empty());
    std::filesystem::remove_all(directory);
    std::filesystem::remove_all(empty);
}

TEST_CASE("cartridge planner mounts the longest span it can and ends with a plain run") {
    const std::string directory = temporary_directory("plan");
    const auto span = sequence(500U, 2048U);
    const auto longer = sequence(500U, 2500U);  // extends `span`: the longer one must win
    write_test_cartridge(directory + "/span.cart", span, CartridgeGeometry{false, true});
    write_test_cartridge(directory + "/longer.cart", longer, CartridgeGeometry{false, true});
    CartridgeIndex index;
    std::string error;
    std::vector<std::string> warnings;
    REQUIRE(CartridgeIndex::load(directory, false, kContext, index, error, &warnings));
    REQUIRE(index.size() == 2U);

    // [prefix][longer][suffix]: one mount of the longer span.
    std::vector<std::uint32_t> prompt = sequence(1U, 300U);
    prompt.insert(prompt.end(), longer.begin(), longer.end());
    prompt.insert(prompt.end(), {7U, 8U, 9U, 10U});
    auto plan = index.plan(prompt, 0U, 512U);
    REQUIRE(plan.size() == 3U);
    REQUIRE(plan[0].mount == false);
    REQUIRE(plan[0].begin == 0U);
    REQUIRE(plan[0].end == 300U);
    REQUIRE(plan[1].mount);
    REQUIRE(plan[1].begin == 300U);
    REQUIRE(plan[1].end == 300U + 2500U);
    REQUIRE(index.record(plan[1].cartridge).tokens == longer);
    REQUIRE(plan[2].mount == false);
    REQUIRE(plan[2].end == prompt.size());

    // Every plan covers the prompt contiguously and never overlaps.
    std::size_t cursor = 0U;
    for (const auto& segment : plan) {
        REQUIRE(segment.begin == cursor);
        REQUIRE(segment.end > segment.begin);
        cursor = segment.end;
    }
    REQUIRE(cursor == prompt.size());

    // A cartridge that ends the prompt leaves no logits, so the planner falls
    // back to the shorter span that does leave a tail -- not to a full prefill.
    std::vector<std::uint32_t> ending = longer;
    plan = index.plan(ending, 0U, 512U);
    REQUIRE(plan.size() == 2U);
    REQUIRE(plan[0].mount);
    REQUIRE(plan[0].end == span.size());
    REQUIRE(index.record(plan[0].cartridge).tokens == span);
    REQUIRE(!plan[1].mount);
    REQUIRE(plan[1].end == ending.size());

    // With nothing shorter to fall back to, the whole span is prefilled.
    const std::string solo = temporary_directory("solo");
    const auto only = sequence(7000U, 900U);
    write_test_cartridge(solo + "/only.cart", only, CartridgeGeometry{false, true});
    CartridgeIndex one;
    std::vector<std::string> solo_warnings;
    REQUIRE(CartridgeIndex::load(solo, false, kContext, one, error, &solo_warnings));
    plan = one.plan(only, 0U, 512U);
    REQUIRE(plan.size() == 1U);
    REQUIRE(!plan[0].mount);
    std::filesystem::remove_all(solo);

    // From a later offset the prefix is untouched.
    std::vector<std::uint32_t> tail = sequence(1U, 300U);
    tail.insert(tail.end(), longer.begin(), longer.end());
    tail.push_back(3U);
    plan = index.plan(tail, 300U, 512U);
    REQUIRE(plan.size() == 2U);
    REQUIRE(plan[0].mount);
    REQUIRE(plan[0].begin == 300U);
    REQUIRE(plan[1].mount == false);
    REQUIRE(plan[1].end == tail.size());

    // Below the minimum a span is prefilled, not mounted.
    plan = index.plan(prompt, 0U, 4096U);
    REQUIRE(plan.size() == 1U);
    REQUIRE(!plan[0].mount);
    std::filesystem::remove_all(directory);
}

TEST_CASE("rows-only cartridges need a window of live text after them") {
    const std::string directory = temporary_directory("rows");
    const auto span = sequence(300U, 700U);
    write_test_cartridge(directory + "/rows.cart", span, CartridgeGeometry{false, false});
    CartridgeIndex index;
    std::string error;
    std::vector<std::string> warnings;
    REQUIRE(CartridgeIndex::load(directory, false, kContext, index, error, &warnings));
    REQUIRE(index.size() == 1U);

    // 1023 tokens after the span: the sliding window would never be rebuilt.
    std::vector<std::uint32_t> prompt = span;
    prompt.insert(prompt.end(), 1023U, 4U);
    auto plan = index.plan(prompt, 0U, 512U);
    REQUIRE(plan.size() == 1U);
    REQUIRE(!plan[0].mount);

    prompt.insert(prompt.end(), 1U, 4U);
    plan = index.plan(prompt, 0U, 512U);
    REQUIRE(plan.size() == 2U);
    REQUIRE(plan[0].mount);
    REQUIRE(plan[0].end == span.size());
    REQUIRE(plan[1].end == prompt.size());
    std::filesystem::remove_all(directory);
}

TEST_CASE("a no-rings mount is followed by a window of appended tokens, not another mount") {
    const std::string directory = temporary_directory("barrier");
    const auto first = sequence(3000U, 700U);
    const auto second = sequence(4000U, 600U);
    write_test_cartridge(directory + "/first.cart", first, CartridgeGeometry{false, false});
    write_test_cartridge(directory + "/second.cart", second, CartridgeGeometry{false, false});
    CartridgeIndex index;
    std::string error;
    std::vector<std::string> warnings;
    REQUIRE(CartridgeIndex::load(directory, false, 8192U, index, error, &warnings));
    REQUIRE(index.size() == 2U);

    // first ++ second ++ 1024 plain: second would start inside first's rebuild
    // window, so it is prefilled instead.
    std::vector<std::uint32_t> prompt = first;
    prompt.insert(prompt.end(), second.begin(), second.end());
    prompt.insert(prompt.end(), 1024U, 9U);
    auto plan = index.plan(prompt, 0U, 512U);
    REQUIRE(plan.size() == 2U);
    REQUIRE(plan[0].mount);
    REQUIRE(plan[0].end == first.size());
    REQUIRE(!plan[1].mount);
    REQUIRE(plan[1].begin == first.size());
    REQUIRE(plan[1].end == prompt.size());
    REQUIRE(plan[1].tokens() >= CartridgeIndex::kWindowRebuildTokens);

    // 1024 appended tokens between them: both mount, each with its own window.
    std::vector<std::uint32_t> spaced = first;
    spaced.insert(spaced.end(), 1024U, 9U);
    spaced.insert(spaced.end(), second.begin(), second.end());
    spaced.insert(spaced.end(), 1024U, 9U);
    plan = index.plan(spaced, 0U, 512U);
    REQUIRE(plan.size() == 4U);
    REQUIRE(plan[0].mount);
    REQUIRE(plan[0].end == first.size());
    REQUIRE(!plan[1].mount);
    REQUIRE(plan[1].tokens() == CartridgeIndex::kWindowRebuildTokens);
    REQUIRE(plan[2].mount);
    REQUIRE(plan[2].begin == first.size() + 1024U);
    REQUIRE(!plan[3].mount);
    REQUIRE(plan[3].tokens() == CartridgeIndex::kWindowRebuildTokens);
    std::filesystem::remove_all(directory);
}

TEST_CASE("cartridge planner respects the context and abutting mounts") {
    const std::string directory = temporary_directory("context");
    const auto first = sequence(10U, 600U);
    const auto second = sequence(20U, 600U);
    write_test_cartridge(directory + "/first.cart", first, CartridgeGeometry{false, true});
    write_test_cartridge(directory + "/second.cart", second, CartridgeGeometry{false, true});
    CartridgeIndex small;
    std::string error;
    std::vector<std::string> warnings;
    // A context of 1024 cannot hold a mount at 512 + 600.
    REQUIRE(CartridgeIndex::load(directory, false, 1024U, small, error, &warnings));
    std::vector<std::uint32_t> prompt = sequence(1U, 512U);
    prompt.insert(prompt.end(), first.begin(), first.end());
    prompt.push_back(1U);
    auto plan = small.plan(prompt, 0U, 512U);
    REQUIRE(plan.size() == 1U);
    REQUIRE(!plan[0].mount);

    CartridgeIndex large;
    REQUIRE(CartridgeIndex::load(directory, false, 4096U, large, error, &warnings));
    // Two cartridges back to back, then a plain tail.
    std::vector<std::uint32_t> abutting = first;
    abutting.insert(abutting.end(), second.begin(), second.end());
    abutting.insert(abutting.end(), {1U, 2U, 3U});
    plan = large.plan(abutting, 0U, 512U);
    REQUIRE(plan.size() == 3U);
    REQUIRE(plan[0].mount);
    REQUIRE(plan[0].end == first.size());
    REQUIRE(plan[1].mount);
    REQUIRE(plan[1].begin == first.size());
    REQUIRE(plan[1].end == first.size() + second.size());
    REQUIRE(!plan[2].mount);
    REQUIRE(plan[2].end == abutting.size());
    std::filesystem::remove_all(directory);
}

TEST_CASE("the prefiller mounts what the planner names and falls back on a read failure") {
    const std::string directory = temporary_directory("prefill");
    const auto span = sequence(400U, 900U);
    write_test_cartridge(directory + "/span.cart", span, CartridgeGeometry{false, true});
    CartridgeIndex index;
    std::string error;
    std::vector<std::string> warnings;
    REQUIRE(CartridgeIndex::load(directory, false, kContext, index, error, &warnings));
    REQUIRE(index.size() == 1U);

    std::vector<std::uint32_t> prompt = sequence(1U, 300U);
    prompt.insert(prompt.end(), span.begin(), span.end());
    prompt.insert(prompt.end(), {1U, 2U, 3U});
    CartridgePrefiller prefiller(index, 512U);
    FakeRuntime runtime;
    std::uint64_t mounted = 0U;
    std::vector<CartridgeSegment> applied;
    const auto result = prefiller.prefill(runtime, prompt, 0U, &mounted, &applied);
    REQUIRE(result.ok());
    REQUIRE(mounted == span.size());
    REQUIRE(runtime.mounts.size() == 1U);
    REQUIRE(runtime.mounts[0].at == 300U);
    REQUIRE(runtime.mounts[0].tokens == span.size());
    REQUIRE(runtime.mounts[0].bytes == cartridge_state_bytes(static_cast<std::uint32_t>(span.size()),
                                                       CartridgeGeometry{false, true}));
    REQUIRE(runtime.appends.size() == 2U);
    REQUIRE(runtime.appends[0] == sequence(1U, 300U));
    REQUIRE(runtime.position() == prompt.size());
    REQUIRE(applied.size() == 1U);

    // The cartridge disappears after the index was loaded: the span is
    // prefilled instead, and the request still completes.
    std::filesystem::remove(directory + "/span.cart");
    FakeRuntime second;
    std::uint64_t second_mounted = 0U;
    const auto fallback = prefiller.prefill(second, prompt, 0U, &second_mounted);
    REQUIRE(fallback.ok());
    REQUIRE(second_mounted == 0U);
    REQUIRE(second.mounts.empty());
    REQUIRE(second.position() == prompt.size());

    // No cartridges at all is one plain prefill.
    CartridgePrefiller none{CartridgeIndex{}, 512U};
    FakeRuntime third;
    REQUIRE(none.prefill(third, prompt, 0U).ok());
    REQUIRE(third.mounts.empty());
    REQUIRE(third.appends.size() == 1U);
    std::filesystem::remove_all(directory);
}

TEST_CASE("a planned prefill consumes exactly the prompt it replaces") {
    // Property: for any prompt and cartridge set, applying the plan lands the
    // runtime at prompt.size() with each token either appended or mounted, in
    // order. This is the invariant the sequence loop relies on to keep its
    // ledger honest.
    const std::string directory = temporary_directory("cover");
    std::vector<std::string> names;
    for (int i = 0; i < 3; ++i) {
        const auto tokens = sequence(static_cast<std::uint32_t>(1000 + i * 50), 520U + static_cast<std::size_t>(i) * 40U);
        write_test_cartridge(directory + "/c" + std::to_string(i) + ".cart", tokens,
                             CartridgeGeometry{false, i != 1});
    }
    CartridgeIndex index;
    std::string error;
    std::vector<std::string> warnings;
    REQUIRE(CartridgeIndex::load(directory, false, 8192U, index, error, &warnings));
    REQUIRE(index.size() == 3U);
    CartridgePrefiller prefiller(index, 500U);
    for (std::size_t length = 1; length < 2600; length += 137) {
        std::vector<std::uint32_t> prompt = sequence(7U, length);
        if (length > 600U) {
            const auto& tokens = index.record(0).tokens;
            prompt.insert(prompt.begin() + 200, tokens.begin(), tokens.end());
        }
        FakeRuntime runtime;
        std::uint64_t mounted = 0U;
        REQUIRE(prefiller.prefill(runtime, prompt, 0U, &mounted).ok());
        REQUIRE(runtime.position() == prompt.size());
    }
    std::filesystem::remove_all(directory);
}

namespace {

// A runtime that records the token stream it is given, so the sequence loop's
// cartridge path can be checked without CUDA. Its logits always prefer token 3.
class LoopRuntime {
public:
    [[nodiscard]] ValidationResult reset() {
        consumed.clear();
        mounts.clear();
        resets += 1;
        return {};
    }
    [[nodiscard]] ValidationResult append(std::span<const std::uint32_t> tokens) {
        ValidationResult result;
        if (tokens.empty()) {
            result.errors.emplace_back("empty append");
            return result;
        }
        consumed.insert(consumed.end(), tokens.begin(), tokens.end());
        counts.push_back(static_cast<std::uint32_t>(tokens.size()));
        return result;
    }
    [[nodiscard]] ValidationResult mount_cartridge(int, std::span<const std::byte>, std::uint32_t tokens,
                                                   std::uint32_t at) {
        ValidationResult result;
        if (at != consumed.size()) {
            result.errors.emplace_back("mount at the wrong position");
            return result;
        }
        mounts.push_back({at, tokens});
        consumed.insert(consumed.end(), tokens, 0U);
        counts.push_back(0U);
        return result;
    }
    [[nodiscard]] std::span<const float> logits() const noexcept { return logits_; }
    [[nodiscard]] std::uint64_t sequence_state_bytes() const noexcept { return 0U; }
    [[nodiscard]] ValidationResult save_sequence(std::span<std::byte>) const { return {}; }
    [[nodiscard]] ValidationResult restore_sequence(std::span<const std::byte>, std::uint32_t) { return {}; }
    [[nodiscard]] std::uint32_t position() const noexcept {
        return static_cast<std::uint32_t>(consumed.size());
    }

    struct Mount {
        std::uint32_t at{};
        std::uint32_t tokens{};
    };
    std::vector<std::uint32_t> consumed;
    std::vector<std::uint32_t> counts;
    std::vector<Mount> mounts;
    std::size_t resets{};
    std::vector<float> logits_ = [] {
        std::vector<float> row(64U, 0.0F);
        row[3] = 10.0F;
        return row;
    }();
};

}  // namespace

TEST_CASE("the sequence loop mounts cartridges, reports them and still decodes") {
    const std::string directory = temporary_directory("loop");
    const auto span = sequence(900U, 900U);
    write_test_cartridge(directory + "/span.cart", span, CartridgeGeometry{false, true});
    CartridgeIndex index;
    std::string error;
    std::vector<std::string> warnings;
    REQUIRE(CartridgeIndex::load(directory, false, kContext, index, error, &warnings));
    REQUIRE(index.size() == 1U);

    std::vector<std::uint32_t> prompt = sequence(1U, 200U);
    prompt.insert(prompt.end(), span.begin(), span.end());
    prompt.insert(prompt.end(), {5U, 6U, 7U, 8U});

    CartridgePrefiller prefiller(index, 512U);
    LoopRuntime runtime;
    SequenceLedger ledger;
    PromptSnapshot no_snapshot(0U);
    GenerationOptions generation;
    generation.maximum_new_tokens = 2U;
    generation.sampling = strata::greedy_sampling();
    SequencePresentation presentation;
    presentation.vocabulary = 64U;
    presentation.keep_frames = true;
    presentation.decode = [](std::uint32_t) { return strata::ParseResult<std::string>{"x", {}}; };
    const auto result = generate_sequence(runtime, ledger, no_snapshot, prompt, generation, presentation, false,
                                          strata::TokenStreamCallback{}, &prefiller);
    REQUIRE(result.ok());
    REQUIRE(runtime.mounts.size() == 1U);
    REQUIRE(runtime.mounts[0].at == 200U);
    REQUIRE(runtime.mounts[0].tokens == span.size());
    // prefix, mount, suffix, then the two generated tokens.
    REQUIRE(runtime.counts.size() == 4U);
    REQUIRE(runtime.counts[0] == 200U);
    REQUIRE(runtime.counts[1] == 0U);
    REQUIRE(runtime.counts[2] == 4U);
    REQUIRE(runtime.counts[3] == 1U);
    REQUIRE(result.generated_token_ids == std::vector<std::uint32_t>({3U, 3U}));
    REQUIRE(result.metrics.cartridge_tokens == span.size());
    REQUIRE(result.metrics.reused_prompt_tokens.has_value());
    REQUIRE(*result.metrics.reused_prompt_tokens == 0U);
    REQUIRE(result.metrics.prefill_tokens == prompt.size() - span.size());
    std::filesystem::remove_all(directory);
}

TEST_CASE("a reused prefix still lets a cartridge cover the new suffix") {
    const std::string directory = temporary_directory("reuse");
    const auto span = sequence(1300U, 700U);
    write_test_cartridge(directory + "/span.cart", span, CartridgeGeometry{false, true});
    CartridgeIndex index;
    std::string error;
    std::vector<std::string> warnings;
    REQUIRE(CartridgeIndex::load(directory, false, kContext, index, error, &warnings));
    CartridgePrefiller prefiller(index, 512U);

    LoopRuntime runtime;
    SequenceLedger ledger;
    PromptSnapshot no_snapshot(0U);
    GenerationOptions generation;
    generation.maximum_new_tokens = 2U;
    generation.sampling = strata::greedy_sampling();
    SequencePresentation presentation;
    presentation.vocabulary = 64U;
    presentation.keep_frames = true;
    presentation.decode = [](std::uint32_t) { return strata::ParseResult<std::string>{"x", {}}; };

    std::vector<std::uint32_t> first = sequence(1U, 100U);
    auto result = generate_sequence(runtime, ledger, no_snapshot, first, generation, presentation, true,
                                    strata::TokenStreamCallback{}, &prefiller);
    REQUIRE(result.ok());
    REQUIRE(runtime.mounts.empty());
    // The fake prefers token 3; the loop appends every generated token except
    // the last one it samples, so the live sequence is the prompt plus one 3.
    REQUIRE(ledger.consumed().size() == first.size() + 1U);
    REQUIRE(ledger.consumed().back() == 3U);

    std::vector<std::uint32_t> second = first;
    second.insert(second.end(), {3U});
    second.insert(second.end(), span.begin(), span.end());
    second.insert(second.end(), {7U, 8U, 9U});
    runtime.mounts.clear();
    runtime.counts.clear();
    result = generate_sequence(runtime, ledger, no_snapshot, second, generation, presentation, true,
                               strata::TokenStreamCallback{}, &prefiller);
    REQUIRE(result.ok());
    REQUIRE(runtime.mounts.size() == 1U);
    REQUIRE(runtime.mounts[0].at == first.size() + 1U);
    REQUIRE(runtime.mounts[0].tokens == span.size());
    // Only the new suffix is consumed, and only its tail is prefilled: the
    // mount, then the three tail tokens, then the generated token.
    REQUIRE(runtime.counts.size() == 3U);
    REQUIRE(runtime.counts[0] == 0U);
    REQUIRE(runtime.counts[1] == 3U);
    REQUIRE(runtime.counts[2] == 1U);
    REQUIRE(result.metrics.cartridge_tokens == span.size());
    REQUIRE(result.metrics.reused_prompt_tokens.has_value());
    REQUIRE(*result.metrics.reused_prompt_tokens == first.size() + 1U);
    std::filesystem::remove_all(directory);
}

namespace {

// A runtime that can hand out a cartridge for the span it just consumed, the
// way Inkling2Runtime::save_cartridge does: the state is a deterministic
// function of (prefix, tokens) so a mount can be checked.
class HarvestRuntime {
public:
    [[nodiscard]] ValidationResult reset() {
        consumed.clear();
        return {};
    }
    [[nodiscard]] ValidationResult append(std::span<const std::uint32_t> tokens) {
        ValidationResult result;
        if (tokens.empty()) {
            result.errors.emplace_back("empty append");
            return result;
        }
        consumed.insert(consumed.end(), tokens.begin(), tokens.end());
        chunks.push_back(static_cast<std::uint32_t>(tokens.size()));
        return result;
    }
    [[nodiscard]] ValidationResult mount_cartridge(int, std::span<const std::byte>, std::uint32_t tokens,
                                                   std::uint32_t at) {
        if (at != position()) {
            ValidationResult result;
            result.errors.emplace_back("mount at the wrong position");
            return result;
        }
        consumed.insert(consumed.end(), tokens, 0U);
        ++mounts;
        return {};
    }
    [[nodiscard]] std::uint64_t cartridge_bytes(std::uint32_t tokens, bool rings) const noexcept {
        // The real layout, so the file the library writes parses back.
        return cartridge_state_bytes(tokens, CartridgeGeometry{false, rings});
    }
    [[nodiscard]] ValidationResult save_cartridge(std::span<std::byte> out, std::uint32_t prefix,
                                                  std::uint32_t tokens, bool rings) {
        if (prefix + tokens != position() || out.size() != cartridge_bytes(tokens, rings)) {
            ValidationResult failed;
            failed.errors.emplace_back("save_cartridge at the wrong position or size");
            return failed;
        }
        saved_spans.push_back({prefix, tokens});
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = static_cast<std::byte>((i * 7U + prefix) & 0xFFU);
        return {};
    }
    [[nodiscard]] std::uint32_t position() const noexcept { return static_cast<std::uint32_t>(consumed.size()); }
    [[nodiscard]] std::span<const float> logits() const noexcept { return {}; }

    std::vector<std::uint32_t> consumed;
    std::vector<std::uint32_t> chunks;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> saved_spans;
    std::size_t mounts{};
};

}  // namespace

TEST_CASE("a prefilled span is harvested into the live directory and mounts next time") {
    const std::string directory = temporary_directory("harvest");
    CartridgeLibrary library;
    std::string error;
    std::vector<std::string> warnings;
    REQUIRE(CartridgeLibrary::open(directory, false, kContext, 64U * 1024U * 1024U, false, library, error, &warnings));
    REQUIRE(library.writable());
    CartridgePrefiller prefiller(library, 512U);

    const auto body = sequence(2500U, 1300U);
    std::vector<std::uint32_t> prompt = sequence(1U, 300U);
    prompt.insert(prompt.end(), body.begin(), body.end());
    prompt.insert(prompt.end(), {4U, 5U, 6U});
    const CartridgeSpan span{300U, 300U + body.size()};

    HarvestRuntime runtime;
    std::uint64_t mounted = 0U;
    auto result = prefiller.prefill(runtime, prompt, 0U, &mounted, nullptr, std::span(&span, 1));
    REQUIRE(result.ok());
    REQUIRE(mounted == 0U);
    REQUIRE(runtime.mounts == 0U);
    // The plain run is split at the span boundary: prefix, body, tail.
    REQUIRE(runtime.chunks.size() == 3U);
    REQUIRE(runtime.chunks[0] == 300U);
    REQUIRE(runtime.chunks[1] == body.size());
    REQUIRE(runtime.chunks[2] == 3U);
    REQUIRE(runtime.saved_spans.size() == 1U);
    REQUIRE(runtime.saved_spans[0].first == 300U);
    REQUIRE(runtime.saved_spans[0].second == body.size());
    REQUIRE(prefiller.library().harvested() == 1U);
    REQUIRE(prefiller.index().size() == 1U);
    REQUIRE(prefiller.index().record(0).tokens == body);
    REQUIRE(std::filesystem::exists(prefiller.index().record(0).path));

    // The file parses back on a fresh open, so the harvest survives a restart.
    CartridgeLibrary reloaded;
    std::vector<std::string> reload_warnings;
    REQUIRE(CartridgeLibrary::open(directory, false, kContext, 0U, false, reloaded, error, &reload_warnings));
    REQUIRE(reloaded.index().size() == 1U);
    REQUIRE(reloaded.index().record(0).tokens == body);
    REQUIRE(reloaded.index().record(0).header.state_bytes ==
            cartridge_state_bytes(static_cast<std::uint32_t>(body.size()), CartridgeGeometry{false, false}));

    // A later request that repeats the body, with a window of text after it,
    // mounts it instead of prefilling it.
    std::vector<std::uint32_t> later = sequence(9U, 200U);
    later.insert(later.end(), body.begin(), body.end());
    later.insert(later.end(), 1100U, 7U);
    HarvestRuntime second;
    std::uint64_t second_mounted = 0U;
    result = prefiller.prefill(second, later, 0U, &second_mounted);
    REQUIRE(result.ok());
    REQUIRE(second_mounted == body.size());
    REQUIRE(second.mounts == 1U);
    std::filesystem::remove_all(directory);
}

TEST_CASE("the cartridge directory evicts the least recently used file") {
    const std::string directory = temporary_directory("lru");
    CartridgeLibrary library;
    std::string error;
    std::vector<std::string> warnings;
    // Room for exactly one of the two spans.
    const auto first = sequence(3100U, 600U);
    const auto second = sequence(3200U, 600U);
    const auto size_of_one = cartridge_state_bytes(600U, CartridgeGeometry{false, false});
    REQUIRE(CartridgeLibrary::open(directory, false, kContext, size_of_one + size_of_one / 2U, false, library,
                                   error, &warnings));
    CartridgePrefiller prefiller(library, 512U);

    const auto run = [&](const std::vector<std::uint32_t>& body) {
        std::vector<std::uint32_t> prompt(body);
        prompt.insert(prompt.end(), {1U, 2U});
        const CartridgeSpan span{0U, body.size()};
        HarvestRuntime runtime;
        REQUIRE(prefiller.prefill(runtime, prompt, 0U, nullptr, nullptr, std::span(&span, 1)).ok());
    };
    run(first);
    REQUIRE(prefiller.index().size() == 1U);
    REQUIRE(prefiller.library().evicted() == 0U);
    run(second);
    REQUIRE(prefiller.index().size() == 1U);
    REQUIRE(prefiller.library().evicted() == 1U);
    REQUIRE(prefiller.index().record(0).tokens == second);
    // Exactly one file is left on disk.
    std::size_t files = 0U;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (entry.is_regular_file()) ++files;
    }
    REQUIRE(files == 1U);
    std::filesystem::remove_all(directory);
}

TEST_CASE("a long harvested span is cut short by the seam and its tail prefilled live") {
    const std::string directory = temporary_directory("seam");
    CartridgeLibrary library;
    std::string error;
    std::vector<std::string> warnings;
    REQUIRE(CartridgeLibrary::open(directory, false, kContext, 512ULL * 1024U * 1024U, false, library, error,
                                   &warnings, 256U, 1000U));
    REQUIRE(library.seam() == 256U);
    REQUIRE(library.stored_span({0U, 500U}) == (CartridgeSpan{0U, 500U}));      // below the threshold
    REQUIRE(library.stored_span({0U, 2000U}) == (CartridgeSpan{0U, 1744U}));    // 2000 - 256
    CartridgePrefiller prefiller(library, 512U);
    const auto body = sequence(6000U, 2000U);
    std::vector<std::uint32_t> prompt = sequence(1U, 100U);
    prompt.insert(prompt.end(), body.begin(), body.end());
    prompt.insert(prompt.end(), {2U, 3U});
    const CartridgeSpan span{100U, 100U + body.size()};
    HarvestRuntime runtime;
    REQUIRE(prefiller.prefill(runtime, prompt, 0U, nullptr, nullptr, std::span(&span, 1)).ok());
    REQUIRE(runtime.saved_spans.size() == 1U);
    REQUIRE(runtime.saved_spans[0].first == 100U);
    REQUIRE(runtime.saved_spans[0].second == body.size() - 256U);
    REQUIRE(prefiller.index().size() == 1U);
    REQUIRE(prefiller.index().record(0).tokens.size() == body.size() - 256U);
    // prefix, the stored head, then the seam tail and the closing tokens (one
    // plain run, because only harvest boundaries split it).
    REQUIRE(runtime.chunks.size() == 3U);
    REQUIRE(runtime.chunks[1] == body.size() - 256U);
    REQUIRE(runtime.chunks[2] == 256U + 2U);
    std::filesystem::remove_all(directory);
}

TEST_CASE("a read-only library never harvests") {
    const std::string directory = temporary_directory("readonly");
    CartridgeLibrary library;
    std::string error;
    std::vector<std::string> warnings;
    REQUIRE(CartridgeLibrary::open(directory, false, kContext, 0U, false, library, error, &warnings));
    REQUIRE(!library.writable());
    CartridgePrefiller prefiller(library, 512U);
    const auto body = sequence(4000U, 800U);
    std::vector<std::uint32_t> prompt = sequence(1U, 50U);
    prompt.insert(prompt.end(), body.begin(), body.end());
    const CartridgeSpan span{50U, 50U + body.size()};
    HarvestRuntime runtime;
    REQUIRE(prefiller.prefill(runtime, prompt, 0U, nullptr, nullptr, std::span(&span, 1)).ok());
    REQUIRE(runtime.saved_spans.empty());
    REQUIRE(prefiller.library().harvested() == 0U);
    std::filesystem::remove_all(directory);
}
