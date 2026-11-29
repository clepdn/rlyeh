#pragma once

// Host-side KV cartridges: precomputed attention state for a span of tokens,
// pasted into a live sequence at any position.
//
// Why the model allows it: the eight full-attention visits have no RoPE, so a
// stored K/V row keeps its meaning when the span moves; the 40 sliding visits
// keep a 1024-token ring, so only a span's last 1024 rows can ever be read; and
// the short-conv and FFN post-conv histories are bounded, position-free taps.
// Everything else a forward carries across tokens (loop messages, residual
// banks, rank buffers, the MoE workspace) is scratch inside one forward, which
// is why Inkling2Runtime::save_sequence is exactly the state a cartridge needs.
//
// This header owns the on-disk layout, the index and the planner, and has no
// CUDA in it: tests/test_inkling2_cartridge.cpp runs it against a fake runtime.
// docs/models/inkling2-cartridges.md is the design; the short version is the
// sections below.
//
// Layout (all little-endian, every section start aligned to 4 KiB):
//
//   header      256 B, see CartridgeHeader
//   tokens      n x u32, the span's token ids (matching is always on tokens)
//   full rows   per full visit, all K rows then all V rows, oldest first:
//                 8 x n x 2048 B (FP16) or 8 x n x 8 x 72 B (kv4)
//   window      per sliding visit, all K rows then all V rows, **oldest to
//               newest**, only the last min(n, 1024) rows: 40 x W x 2048 B.
//               Omitted when the rings flag is clear.
//   attention short conv  48 x 13056 floats, the device layout verbatim
//   FFN post conv         48 x 6912 floats, the device layout verbatim
//
// The window is ordered by age rather than by ring slot on purpose: the device
// ring has min(context, 1024 + chunk - 1) slots and `chunk` is admitted per
// machine (it is halved at load to fit VRAM), so a slot-ordered window would
// not be portable between the packer and a runtime. Age order is chunk-free.
//
// A cartridge that carries no rings ("rows only", the default pack mode) makes
// the span's sliding state unusable: mounting it is only sound when at least
// 1024 tokens follow the span in the prompt, because those live tokens rebuild
// the ring. The planner enforces that, and it is the "multi-file collapse" from
// the reference work: only a trailing file needs its own ring, which is why the
// default cartridge is small (32 KiB per token, 9 KiB with kv4).

#include "strata/platform/result.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strata::inkling2 {

inline constexpr std::uint32_t kCartridgeVersion = 1;
inline constexpr std::size_t kCartridgeHeaderBytes = 256;
inline constexpr std::uint32_t kCartridgeAlignment = 4096;
// Geometry this cut of the format is written for. A cartridge with any other
// value is refused at load rather than mounted into the wrong rings.
inline constexpr int kCartridgeVisits = 48;
inline constexpr int kCartridgeFullVisits = 8;
inline constexpr int kCartridgeSlidingVisits = 40;
inline constexpr int kCartridgeKvHeads = 8;
inline constexpr int kCartridgeHeadSize = 128;
inline constexpr int kCartridgeWindowRows = 1024;
inline constexpr int kCartridgeEmbedding = 2304;
// One K or one V row of one visit: 8 heads x 128 coordinates of binary16.
inline constexpr std::size_t kCartridgeRowBytes = std::size_t{kCartridgeKvHeads} * kCartridgeHeadSize * 2;
inline constexpr std::size_t kCartridgeKv4RowBytes = std::size_t{kCartridgeKvHeads} * 72;
// The attention short conv keeps [2*1024 + 2304][3] floats per visit and the
// FFN post conv [2304][3] floats per visit (inkling2_attention.cu's kHistory
// and inkling2_runtime_device.cu's taps).
inline constexpr std::size_t kCartridgeConvBytes = std::size_t{kCartridgeVisits} * 3 * (2 * kCartridgeWindowRows + kCartridgeEmbedding) * 4;
inline constexpr std::size_t kCartridgeFfnBytes = std::size_t{kCartridgeVisits} * kCartridgeEmbedding * 3 * 4;

enum CartridgeFlag : std::uint32_t {
    // Full visits store four-bit rotated rows (STRATA_INKLING2_KV4) instead of
    // FP16, so the cartridge matches a kv4 runtime and no other.
    kCartridgeKv4 = 1U << 0,
    // The sliding window and both conv histories are present. Without them the
    // mount needs 1024 live tokens after the span.
    kCartridgeRings = 1U << 1,
    // The span was packed behind a throwaway sink prefix whose rows were
    // dropped (provenance only; the mount does not need it).
    kCartridgeSinkPrefix = 1U << 2,
};

struct CartridgeGeometry {
    bool kv4{};
    bool rings{true};

    friend bool operator==(const CartridgeGeometry&, const CartridgeGeometry&) = default;
};

// Section offsets for a span of `tokens`. Every size is exact; the last section
// ends at total_bytes.
struct CartridgeLayout {
    std::uint64_t tokens_off{};
    std::uint64_t tokens_len{};
    std::uint64_t full_off{};
    std::uint64_t full_len{};
    std::uint64_t window_off{};
    std::uint64_t window_len{};
    std::uint64_t conv_off{};
    std::uint64_t conv_len{};
    std::uint64_t ffn_off{};
    std::uint64_t ffn_len{};
    std::uint64_t total_bytes{};
    // Rows of the sliding window section per visit: min(tokens, 1024), or 0.
    std::uint32_t window_rows{};
};

[[nodiscard]] CartridgeLayout cartridge_layout(std::uint32_t tokens, CartridgeGeometry geometry);

// Offsets inside the state blob: the four non-token sections concatenated with
// NO alignment padding. That is what a save fills and a mount reads; the file's
// section offsets are different because every section there starts on a 4 KiB
// boundary (the header and token table come first). Mixing the two is a heap
// overflow, so the device code uses this type only.
struct CartridgeStateLayout {
    std::uint64_t full_off{}, full_len{};
    std::uint64_t window_off{}, window_len{};
    std::uint64_t conv_off{}, conv_len{};
    std::uint64_t ffn_off{}, ffn_len{};
    std::uint64_t total_bytes{};
    // Rows of the window section per sliding visit: min(tokens, 1024), or 0.
    std::uint32_t window_rows{};
};

[[nodiscard]] CartridgeStateLayout cartridge_state_layout(std::uint32_t tokens,
                                                          CartridgeGeometry geometry);
// Bytes of the state sections alone (everything after the tokens): what a mount
// reads and writes.
[[nodiscard]] std::uint64_t cartridge_state_bytes(std::uint32_t tokens, CartridgeGeometry geometry);
// Bytes a mount copies to the device: the same, plus nothing else.
[[nodiscard]] std::uint64_t cartridge_mount_bytes(std::uint32_t tokens, CartridgeGeometry geometry);

// FNV-1a over the token ids: the cache key. Two cartridges with the same ids
// are interchangeable by construction, so the key is never over the text.
[[nodiscard]] std::uint64_t cartridge_token_hash(std::span<const std::uint32_t> tokens) noexcept;
// `<hex id>` for the file name; the header keeps the source path for humans.
[[nodiscard]] std::string cartridge_id(std::span<const std::uint32_t> tokens);

struct CartridgeHeader {
    std::uint32_t version{kCartridgeVersion};
    std::uint32_t flags{};
    std::uint32_t tokens{};      // span length
    std::uint32_t visits{kCartridgeVisits};
    std::uint32_t full_visits{kCartridgeFullVisits};
    std::uint32_t sliding_visits{kCartridgeSlidingVisits};
    std::uint32_t kv_heads{kCartridgeKvHeads};
    std::uint32_t head_size{kCartridgeHeadSize};
    std::uint32_t build_chunk{};  // provenance only: the layout is chunk-free
    std::uint32_t sink_prefix_tokens{};
    std::uint64_t token_hash{};
    std::uint64_t state_bytes{};
    std::array<char, 64> source{};  // NUL-padded, truncated, for humans

    [[nodiscard]] CartridgeGeometry geometry() const noexcept {
        return CartridgeGeometry{(flags & kCartridgeKv4) != 0U, (flags & kCartridgeRings) != 0U};
    }
    [[nodiscard]] bool sink_prefix() const noexcept { return (flags & kCartridgeSinkPrefix) != 0U; }
    [[nodiscard]] std::string source_name() const { return std::string(source.data()); }

    [[nodiscard]] std::array<std::byte, kCartridgeHeaderBytes> encode() const noexcept;
    // Rejects a bad magic, an unknown version, or geometry this build does not
    // implement. Does not know the tokens; see read_cartridge().
    [[nodiscard]] static bool decode(std::span<const std::byte, kCartridgeHeaderBytes> bytes,
                                     CartridgeHeader& header, std::string& error);
};

// A cartridge as the planner sees it: header and tokens, no state blob. The
// state is read only when a mount actually happens.
struct CartridgeRecord {
    std::string path;
    CartridgeHeader header;
    std::vector<std::uint32_t> tokens;
};

// Read the header and token section of one file (`pread`s only those bytes).
[[nodiscard]] bool read_cartridge(const std::string& path, CartridgeRecord& record, std::string& error);
// Read the state sections of `record` into `state`, which must be exactly
// cartridge_state_bytes(header.tokens, geometry).
[[nodiscard]] bool read_cartridge_state(const CartridgeRecord& record, std::span<std::byte> state,
                                        std::string& error);
// Write a cartridge atomically (temp file, then rename), so a reader never sees
// a torn cartridge.
[[nodiscard]] bool write_cartridge(const std::string& path, const CartridgeHeader& header,
                                   std::span<const std::uint32_t> tokens, std::span<const std::byte> state,
                                   std::string& error);

// One piece of a prefill plan: either a plain run of prompt tokens, or a
// cartridge mounted at `begin` covering [begin, end).
struct CartridgeSegment {
    bool mount{};
    std::size_t begin{};
    std::size_t end{};
    std::size_t cartridge{};  // index into the index's records; unused when plain

    [[nodiscard]] std::size_t tokens() const noexcept { return end - begin; }
    friend bool operator==(const CartridgeSegment&, const CartridgeSegment&) = default;
};

// One loaded directory of cartridges. Matching is token-level and never
// rewrites the prompt: a match is a span of the token ids the request is about
// to prefill, or it is nothing.
class CartridgeIndex {
public:
    // `context` is the runtime's sequence capacity: a mount must satisfy
    // at + tokens <= context, and `kv4` must match the runtime's full-attention
    // KV. A file that does not parse or does not match is skipped with a
    // message appended to `warnings`; only an unreadable directory is an error.
    [[nodiscard]] static bool load(const std::string& directory, bool kv4, std::uint32_t context,
                                   CartridgeIndex& index, std::string& error,
                                   std::vector<std::string>* warnings = nullptr);

    [[nodiscard]] bool empty() const noexcept { return records_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return records_.size(); }
    [[nodiscard]] const std::vector<CartridgeRecord>& records() const noexcept { return records_; }
    [[nodiscard]] const CartridgeRecord& record(std::size_t i) const { return records_[i]; }
    [[nodiscard]] bool kv4() const noexcept { return kv4_; }
    [[nodiscard]] std::uint32_t context() const noexcept { return context_; }

    // Greedy leftmost-longest plan over `prompt[from..]`. Every mount is at a
    // position its own length and the context allow; every no-rings mount is
    // followed by `kWindowRebuildTokens` tokens that are actually prefilled (no
    // other mount starts inside that window, because a mount writes no sliding
    // rows and so rebuilds nothing); and the plan always ends with a non-empty
    // plain run so the request has logits at its last position. No match yields one plain segment covering [from, prompt.size()).
    [[nodiscard]] std::vector<CartridgeSegment> plan(std::span<const std::uint32_t> prompt,
                                                     std::size_t from, std::size_t minimum_tokens) const;

    // Tokens a no-rings mount needs after the span; the planner's default.
    static constexpr std::size_t kWindowRebuildTokens = kCartridgeWindowRows;

private:
    // Every cartridge that starts at prompt[i], longest first, appended to
    // `out` (which is cleared). The planner walks these in order so a longest
    // match that cannot be used does not hide a shorter usable one.
    void match_candidates(std::span<const std::uint32_t> prompt, std::size_t i,
                          std::vector<std::size_t>& out) const;

    std::vector<CartridgeRecord> records_;
    // First four token ids -> record indices, so the per-position walk is a
    // hash lookup instead of a scan over every cartridge.
    std::vector<std::pair<std::uint64_t, std::vector<std::size_t>>> buckets_;
    bool kv4_{};
    std::uint32_t context_{};
};

// Applies a plan to a runtime: plain runs through append(), mounts through
// mount_cartridge(). Duck-typed on the runtime so the sequence loop and the
// host tests share one implementation:
//
//   ValidationResult append(std::span<const std::uint32_t> tokens);
//   ValidationResult mount_cartridge(int slot, std::span<const std::byte> state,
//                                    std::uint32_t tokens, std::uint32_t at);
//   std::uint32_t position() const;
class CartridgePrefiller {
public:
    explicit CartridgePrefiller(CartridgeIndex index, std::size_t minimum_tokens = 512U);

    // Prefill `prompt[from..]`, mounting the cartridges the plan names. A mount
    // that fails to read falls back to prefilling that span, so a cartridge
    // directory that vanishes mid-request costs time, never correctness.
    template <class Runtime>
    ValidationResult prefill(Runtime& runtime, std::span<const std::uint32_t> prompt, std::size_t from,
                             std::uint64_t* mounted_tokens = nullptr,
                             std::vector<CartridgeSegment>* applied = nullptr) {
        ValidationResult result;
        const auto segments = index_.plan(prompt, from, minimum_tokens_);
        // A runtime that cannot mount (a test double, or a build without CUDA)
        // prefills every span instead: the plan is an optimization, the token
        // stream is not.
        constexpr bool can_mount = requires(Runtime& r, std::span<const std::byte> bytes,
                                            std::uint32_t tokens, std::uint32_t at) {
            r.mount_cartridge(0, bytes, tokens, at);
        };
        for (const auto& segment : segments) {
            auto append = [&] {
                auto appended = runtime.append(prompt.subspan(segment.begin, segment.tokens()));
                if (!appended.ok()) {
                    result.errors.insert(result.errors.end(), appended.errors.begin(), appended.errors.end());
                }
                return appended.ok();
            };
            if (!segment.mount) {
                if (!append()) return result;
                continue;
            }
            if constexpr (can_mount) {
                const auto& record = index_.record(segment.cartridge);
                state_.resize(static_cast<std::size_t>(
                    cartridge_state_bytes(record.header.tokens, record.header.geometry())));
                std::string error;
                if (!read_cartridge_state(record, state_, error)) {
                    // The directory changed under us: prefill the span and keep
                    // going, so a cartridge never costs correctness.
                    if (!append()) return result;
                    continue;
                }
                auto mounted = runtime.mount_cartridge(0, state_, record.header.tokens,
                                                       static_cast<std::uint32_t>(segment.begin));
                if (!mounted.ok()) {
                    result.errors.insert(result.errors.end(), mounted.errors.begin(), mounted.errors.end());
                    return result;
                }
                if (mounted_tokens) *mounted_tokens += record.header.tokens;
                if (applied) applied->push_back(segment);
            } else {
                if (!append()) return result;
            }
        }
        return result;
    }

    [[nodiscard]] const CartridgeIndex& index() const noexcept { return index_; }
    [[nodiscard]] std::size_t minimum_tokens() const noexcept { return minimum_tokens_; }

private:
    CartridgeIndex index_;
    std::size_t minimum_tokens_{512U};
    std::vector<std::byte> state_;
};

}  // namespace strata::inkling2
