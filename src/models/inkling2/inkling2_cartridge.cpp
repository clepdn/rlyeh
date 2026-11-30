#include "strata/models/inkling2/inkling2_cartridge.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sys/types.h>
#include <system_error>

namespace strata::inkling2 {
namespace {

constexpr std::array<char, 4> kMagic{'S', 'T', 'R', 'K'};

[[nodiscard]] std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) noexcept {
    return (value + alignment - 1U) / alignment * alignment;
}

// The format is little-endian on disk whatever the host is. The FP16/F32 state
// sections are written by the device, which is little-endian everywhere this
// runs; keeping the header and token table explicit makes the file portable
// without a byte-swapped tail.
void put_u32(std::byte* dst, std::uint32_t value) noexcept {
    for (int i = 0; i < 4; ++i) dst[i] = static_cast<std::byte>((value >> (8 * i)) & 0xFFU);
}
void put_u64(std::byte* dst, std::uint64_t value) noexcept {
    for (int i = 0; i < 8; ++i) dst[i] = static_cast<std::byte>((value >> (8 * i)) & 0xFFU);
}
[[nodiscard]] std::uint32_t get_u32(const std::byte* src) noexcept {
    std::uint32_t value = 0U;
    for (int i = 0; i < 4; ++i) value |= static_cast<std::uint32_t>(src[i]) << (8 * i);
    return value;
}
[[nodiscard]] std::uint64_t get_u64(const std::byte* src) noexcept {
    std::uint64_t value = 0U;
    for (int i = 0; i < 8; ++i) value |= static_cast<std::uint64_t>(src[i]) << (8 * i);
    return value;
}
void put_tokens(std::byte* dst, std::span<const std::uint32_t> tokens) noexcept {
    for (std::size_t i = 0; i < tokens.size(); ++i) put_u32(dst + 4U * i, tokens[i]);
}
[[nodiscard]] std::uint32_t get_token(const std::byte* src) noexcept { return get_u32(src); }

// FNV-1a over raw bytes, stable across builds (the cache key).
[[nodiscard]] std::uint64_t fnv1a(const void* data, std::size_t bytes) noexcept {
    constexpr std::uint64_t kOffset = 1469598103934665603ULL;
    constexpr std::uint64_t kPrime = 1099511628211ULL;
    auto hash = kOffset;
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
        hash ^= p[i];
        hash *= kPrime;
    }
    return hash;
}

[[nodiscard]] std::size_t read_at(std::FILE* file, void* dst, std::size_t bytes, std::uint64_t offset) {
    // fseeko takes off_t, which is 64-bit here; a cartridge can exceed 2 GiB.
    if (::fseeko(file, static_cast<off_t>(offset), SEEK_SET) != 0) return 0U;
    return std::fread(dst, 1, bytes, file);
}

}  // namespace

CartridgeLayout cartridge_layout(std::uint32_t tokens, CartridgeGeometry geometry) {
    CartridgeLayout layout;
    // kv4 compresses the eight full-attention visits only; every sliding visit
    // keeps exact FP16 rows (inkling2_attention.cu decides that per visit).
    const std::size_t row = geometry.kv4 ? kCartridgeKv4RowBytes : kCartridgeRowBytes;
    const std::size_t window_rows = geometry.rings
        ? std::min<std::size_t>(tokens, kCartridgeWindowRows) : 0U;
    layout.window_rows = static_cast<std::uint32_t>(window_rows);

    layout.tokens_off = kCartridgeHeaderBytes;
    layout.tokens_len = std::uint64_t{tokens} * sizeof(std::uint32_t);
    layout.full_off = align_up(layout.tokens_off + layout.tokens_len, kCartridgeAlignment);
    // Every full visit keeps a K row block and a V row block.
    layout.full_len = std::uint64_t{2 * kCartridgeFullVisits} * tokens * row;
    layout.window_off = align_up(layout.full_off + layout.full_len, kCartridgeAlignment);
    layout.window_len = std::uint64_t{2 * kCartridgeSlidingVisits} * window_rows * kCartridgeRowBytes;
    layout.conv_off = align_up(layout.window_off + layout.window_len, kCartridgeAlignment);
    layout.conv_len = geometry.rings ? kCartridgeConvBytes : 0U;
    layout.ffn_off = align_up(layout.conv_off + layout.conv_len, kCartridgeAlignment);
    layout.ffn_len = geometry.rings ? kCartridgeFfnBytes : 0U;
    layout.total_bytes = layout.ffn_off + layout.ffn_len;
    return layout;
}

CartridgeStateLayout cartridge_state_layout(std::uint32_t tokens, CartridgeGeometry geometry) {
    const auto file = cartridge_layout(tokens, geometry);
    CartridgeStateLayout state;
    state.full_off = 0U;
    state.full_len = file.full_len;
    state.window_off = state.full_off + state.full_len;
    state.window_len = file.window_len;
    state.conv_off = state.window_off + state.window_len;
    state.conv_len = file.conv_len;
    state.ffn_off = state.conv_off + state.conv_len;
    state.ffn_len = file.ffn_len;
    state.total_bytes = state.ffn_off + state.ffn_len;
    state.window_rows = file.window_rows;
    return state;
}

std::uint64_t cartridge_state_bytes(std::uint32_t tokens, CartridgeGeometry geometry) {
    return cartridge_state_layout(tokens, geometry).total_bytes;
}

std::uint64_t cartridge_mount_bytes(std::uint32_t tokens, CartridgeGeometry geometry) {
    return cartridge_state_bytes(tokens, geometry);
}

std::uint64_t cartridge_token_hash(std::span<const std::uint32_t> tokens) noexcept {
    return fnv1a(tokens.data(), tokens.size() * sizeof(std::uint32_t));
}

std::string cartridge_id(std::span<const std::uint32_t> tokens) {
    char text[17]{};
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(cartridge_token_hash(tokens)));
    return text;
}

std::array<std::byte, kCartridgeHeaderBytes> CartridgeHeader::encode() const noexcept {
    std::array<std::byte, kCartridgeHeaderBytes> bytes{};
    std::memcpy(bytes.data(), kMagic.data(), kMagic.size());
    auto* p = bytes.data() + 4;
    put_u32(p, version); p += 4;
    put_u32(p, flags); p += 4;
    put_u32(p, tokens); p += 4;
    put_u32(p, visits); p += 4;
    put_u32(p, full_visits); p += 4;
    put_u32(p, sliding_visits); p += 4;
    put_u32(p, kv_heads); p += 4;
    put_u32(p, head_size); p += 4;
    put_u32(p, build_chunk); p += 4;
    put_u32(p, sink_prefix_tokens); p += 4;
    put_u64(p, token_hash); p += 8;
    put_u64(p, state_bytes); p += 8;
    std::memcpy(p, source.data(), source.size()); p += source.size();
    return bytes;
}

bool CartridgeHeader::decode(std::span<const std::byte, kCartridgeHeaderBytes> bytes,
                             CartridgeHeader& header, std::string& error) {
    if (std::memcmp(bytes.data(), kMagic.data(), kMagic.size()) != 0) {
        error = "cartridge: bad magic";
        return false;
    }
    const auto* p = bytes.data() + 4;
    CartridgeHeader parsed;
    parsed.version = get_u32(p); p += 4;
    if (parsed.version != kCartridgeVersion) {
        error = "cartridge: unsupported version " + std::to_string(parsed.version);
        return false;
    }
    parsed.flags = get_u32(p); p += 4;
    parsed.tokens = get_u32(p); p += 4;
    parsed.visits = get_u32(p); p += 4;
    parsed.full_visits = get_u32(p); p += 4;
    parsed.sliding_visits = get_u32(p); p += 4;
    parsed.kv_heads = get_u32(p); p += 4;
    parsed.head_size = get_u32(p); p += 4;
    parsed.build_chunk = get_u32(p); p += 4;
    parsed.sink_prefix_tokens = get_u32(p); p += 4;
    parsed.token_hash = get_u64(p); p += 8;
    parsed.state_bytes = get_u64(p); p += 8;
    std::memcpy(parsed.source.data(), p, parsed.source.size());
    parsed.source.back() = '\0';
    if (parsed.visits != kCartridgeVisits || parsed.full_visits != kCartridgeFullVisits ||
        parsed.sliding_visits != kCartridgeSlidingVisits || parsed.kv_heads != kCartridgeKvHeads ||
        parsed.head_size != kCartridgeHeadSize) {
        error = "cartridge: geometry does not match this build";
        return false;
    }
    if (parsed.tokens == 0U) {
        error = "cartridge: empty span";
        return false;
    }
    if (parsed.flags & ~(kCartridgeKv4 | kCartridgeRings | kCartridgeSinkPrefix)) {
        error = "cartridge: unknown flags";
        return false;
    }
    if (parsed.state_bytes != cartridge_state_bytes(parsed.tokens, parsed.geometry())) {
        error = "cartridge: state size does not match its span";
        return false;
    }
    header = parsed;
    error.clear();
    return true;
}

bool read_cartridge(const std::string& path, CartridgeRecord& record, std::string& error) {
    std::FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) {
        error = "cartridge: cannot open " + path;
        return false;
    }
    struct Close {
        std::FILE* f;
        ~Close() { if (f) std::fclose(f); }
    } close{file};
    std::array<std::byte, kCartridgeHeaderBytes> header_bytes{};
    if (read_at(file, header_bytes.data(), header_bytes.size(), 0) != header_bytes.size()) {
        error = "cartridge: truncated header in " + path;
        return false;
    }
    CartridgeHeader header;
    if (!CartridgeHeader::decode(header_bytes, header, error)) {
        error += " (" + path + ")";
        return false;
    }
    const auto layout = cartridge_layout(header.tokens, header.geometry());
    std::vector<std::byte> token_bytes(static_cast<std::size_t>(layout.tokens_len));
    if (read_at(file, token_bytes.data(), token_bytes.size(), layout.tokens_off) != token_bytes.size()) {
        error = "cartridge: truncated token section in " + path;
        return false;
    }
    std::vector<std::uint32_t> tokens(header.tokens);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = get_token(token_bytes.data() + 4U * i);
    }
    if (cartridge_token_hash(tokens) != header.token_hash) {
        error = "cartridge: token hash mismatch in " + path;
        return false;
    }
    record.path = path;
    record.header = header;
    record.tokens = std::move(tokens);
    error.clear();
    return true;
}

bool read_cartridge_state(const CartridgeRecord& record, std::span<std::byte> state, std::string& error) {
    if (state.size() != cartridge_state_bytes(record.header.tokens, record.header.geometry())) {
        error = "cartridge: state buffer has the wrong size";
        return false;
    }
    std::FILE* file = std::fopen(record.path.c_str(), "rb");
    if (!file) {
        error = "cartridge: cannot open " + record.path;
        return false;
    }
    struct Close {
        std::FILE* f;
        ~Close() { if (f) std::fclose(f); }
    } close{file};
    const auto layout = cartridge_layout(record.header.tokens, record.header.geometry());
    std::size_t offset = 0U;
    const std::pair<std::uint64_t, std::uint64_t> sections[] = {
        {layout.full_off, layout.full_len},
        {layout.window_off, layout.window_len},
        {layout.conv_off, layout.conv_len},
        {layout.ffn_off, layout.ffn_len},
    };
    for (const auto& [file_offset, bytes] : sections) {
        if (bytes == 0U) continue;
        if (read_at(file, state.data() + offset, static_cast<std::size_t>(bytes), file_offset) != bytes) {
            error = "cartridge: truncated state section in " + record.path;
            return false;
        }
        offset += static_cast<std::size_t>(bytes);
    }
    error.clear();
    return true;
}

bool write_cartridge(const std::string& path, const CartridgeHeader& header,
                     std::span<const std::uint32_t> tokens, std::span<const std::byte> state,
                     std::string& error) {
    if (tokens.size() != header.tokens) {
        error = "cartridge: header token count does not match the tokens";
        return false;
    }
    const auto layout = cartridge_layout(header.tokens, header.geometry());
    if (state.size() != cartridge_state_bytes(header.tokens, header.geometry())) {
        error = "cartridge: state buffer has the wrong size";
        return false;
    }
    if (cartridge_token_hash(tokens) != header.token_hash) {
        error = "cartridge: header token hash does not match the tokens";
        return false;
    }
    const std::string temp = path + ".tmp";
    std::FILE* file = std::fopen(temp.c_str(), "wb");
    if (!file) {
        error = "cartridge: cannot create " + temp;
        return false;
    }
    bool ok = true;
    auto write_section = [&](const void* data, std::size_t bytes, std::uint64_t offset) {
        if (!ok || bytes == 0U) return;
        if (::fseeko(file, static_cast<off_t>(offset), SEEK_SET) != 0 ||
            std::fwrite(data, 1, bytes, file) != bytes) {
            ok = false;
        }
    };
    const auto header_bytes = header.encode();
    write_section(header_bytes.data(), header_bytes.size(), 0);
    std::vector<std::byte> token_bytes(static_cast<std::size_t>(layout.tokens_len));
    put_tokens(token_bytes.data(), tokens);
    write_section(token_bytes.data(), token_bytes.size(), layout.tokens_off);
    std::size_t offset = 0U;
    const std::pair<std::uint64_t, std::uint64_t> sections[] = {
        {layout.full_off, layout.full_len},
        {layout.window_off, layout.window_len},
        {layout.conv_off, layout.conv_len},
        {layout.ffn_off, layout.ffn_len},
    };
    for (const auto& [file_offset, bytes] : sections) {
        write_section(state.data() + offset, static_cast<std::size_t>(bytes), file_offset);
        offset += static_cast<std::size_t>(bytes);
    }
    if (ok && std::fflush(file) != 0) ok = false;
    if (std::fclose(file) != 0) ok = false;
    if (!ok) {
        std::remove(temp.c_str());
        error = "cartridge: write failed for " + path;
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(temp, path, ec);
    if (ec) {
        std::remove(temp.c_str());
        error = "cartridge: cannot rename " + temp + ": " + ec.message();
        return false;
    }
    error.clear();
    return true;
}

bool CartridgeIndex::load(const std::string& directory, bool kv4, std::uint32_t context,
                          CartridgeIndex& index, std::string& error, std::vector<std::string>* warnings) {
    index = CartridgeIndex{};
    index.kv4_ = kv4;
    index.context_ = context;
    if (directory.empty()) {
        error.clear();
        return true;
    }
    std::error_code ec;
    if (!std::filesystem::is_directory(directory, ec)) {
        error = "cartridge: " + directory + " is not a directory";
        return false;
    }
    std::vector<std::filesystem::path> paths;
    for (const auto& entry : std::filesystem::directory_iterator(directory, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec)) continue;
        if (entry.path().extension() == ".cart") paths.push_back(entry.path());
    }
    std::sort(paths.begin(), paths.end());
    for (const auto& path : paths) {
        CartridgeRecord record;
        std::string reason;
        if (!read_cartridge(path.string(), record, reason)) {
            if (warnings) warnings->push_back(reason);
            continue;
        }
        // The rings flag is per cartridge (a directory may hold both), but the
        // KV format must match the runtime's full-attention visits.
        if (record.header.geometry().kv4 != kv4) {
            if (warnings) {
                warnings->push_back("cartridge: " + path.string() + " is " +
                                    (record.header.geometry().kv4 ? "kv4" : "fp16") +
                                    ", the runtime stores " + (kv4 ? "kv4" : "fp16"));
            }
            continue;
        }
        if (record.header.tokens > context) {
            if (warnings) warnings->push_back("cartridge: " + path.string() + " is longer than the context");
            continue;
        }
        index.records_.push_back(std::move(record));
    }
    index.rebuild_buckets();
    if (index.records_.empty() && warnings) {
        warnings->push_back("cartridge: no usable cartridge in " + directory);
    }
    error.clear();
    return true;
}

void CartridgeIndex::rebuild_buckets() {
    // Bucket by the first four token ids so the planner is a hash lookup per
    // position rather than a scan over the directory.
    buckets_.clear();
    for (std::size_t i = 0; i < records_.size(); ++i) {
        const auto& tokens = records_[i].tokens;
        if (tokens.size() < 4U) continue;
        const auto key = fnv1a(tokens.data(), 4U * sizeof(std::uint32_t));
        auto it = std::lower_bound(buckets_.begin(), buckets_.end(), key,
                                   [](const auto& lhs, std::uint64_t rhs) { return lhs.first < rhs; });
        if (it == buckets_.end() || it->first != key) {
            it = buckets_.insert(it, {key, {}});
        }
        it->second.push_back(i);
    }
}

void CartridgeIndex::add(CartridgeRecord record) {
    records_.push_back(std::move(record));
    rebuild_buckets();
}

void CartridgeIndex::remove(std::size_t cartridge) {
    if (cartridge >= records_.size()) return;
    records_.erase(records_.begin() + static_cast<std::ptrdiff_t>(cartridge));
    rebuild_buckets();
}

void CartridgeIndex::match_candidates(std::span<const std::uint32_t> prompt, std::size_t i,
                                      std::vector<std::size_t>& out) const {
    out.clear();
    if (i + 4U > prompt.size()) return;
    const auto key = fnv1a(prompt.data() + i, 4U * sizeof(std::uint32_t));
    auto it = std::lower_bound(buckets_.begin(), buckets_.end(), key,
                               [](const auto& lhs, std::uint64_t rhs) { return lhs.first < rhs; });
    if (it == buckets_.end() || it->first != key) return;
    for (const auto candidate : it->second) {
        const auto& tokens = records_[candidate].tokens;
        if (i + tokens.size() > prompt.size()) continue;
        if (!std::equal(tokens.begin(), tokens.end(), prompt.begin() + static_cast<std::ptrdiff_t>(i))) continue;
        out.push_back(candidate);
    }
    std::sort(out.begin(), out.end(), [&](std::size_t a, std::size_t b) {
        return records_[a].tokens.size() > records_[b].tokens.size();
    });
}

std::vector<CartridgeSegment> CartridgeIndex::plan(std::span<const std::uint32_t> prompt, std::size_t from,
                                                   std::size_t minimum_tokens) const {
    std::vector<CartridgeSegment> segments;
    if (from >= prompt.size()) return segments;
    std::size_t plain_start = from;
    std::size_t i = from;
    // A no-rings mount writes no sliding rows, so the next 1024 positions must
    // be appended rather than mounted; this is the earliest a later mount may
    // start.
    std::size_t mountable_from = from;
    std::vector<std::size_t> candidates;
    while (i < prompt.size()) {
        if (i < mountable_from) {
            ++i;
            continue;
        }
        match_candidates(prompt, i, candidates);
        std::size_t chosen = std::string::npos;
        std::size_t length = 0U;
        bool rings = false;
        for (const auto candidate : candidates) {
            const auto& record = records_[candidate];
            const auto candidate_length = record.tokens.size();
            const auto candidate_rings = record.header.geometry().rings;
            // A mount must fit the context, leave the request with at least one
            // prefilled token after it (logits), and -- without rings -- leave
            // enough appended tokens after it to rebuild the sliding window.
            const bool fits = candidate_length >= minimum_tokens && i + candidate_length <= context_ &&
                              i + candidate_length < prompt.size();
            const bool rebuilds = candidate_rings ||
                                  prompt.size() - (i + candidate_length) >= kWindowRebuildTokens;
            if (!fits || !rebuilds) continue;
            chosen = candidate;
            length = candidate_length;
            rings = candidate_rings;
            break;
        }
        if (chosen == std::string::npos) {
            ++i;
            continue;
        }
        if (i > plain_start) segments.push_back({false, plain_start, i, 0U});
        segments.push_back({true, i, i + length, chosen});
        if (!rings) mountable_from = i + length + kWindowRebuildTokens;
        i += length;
        plain_start = i;
    }
    if (plain_start < prompt.size()) segments.push_back({false, plain_start, prompt.size(), 0U});
    // A mount after the last plain run would leave the request without logits
    // at its final position: demote it to plain.
    if (!segments.empty() && segments.back().mount) {
        const auto begin = segments.back().begin;
        segments.pop_back();
        segments.push_back({false, begin, prompt.size(), 0U});
    }
    return segments;
}

CartridgeLibrary CartridgeLibrary::read_only(CartridgeIndex index) noexcept {
    CartridgeLibrary library;
    library.index_ = std::move(index);
    return library;
}

bool CartridgeLibrary::open(std::string directory, bool kv4, std::uint32_t context,
                            std::uint64_t budget_bytes, bool rings, CartridgeLibrary& library,
                            std::string& error, std::vector<std::string>* warnings,
                            std::uint32_t seam, std::uint32_t seam_threshold) {
    library = CartridgeLibrary{};
    library.directory_ = std::move(directory);
    library.budget_bytes_ = budget_bytes;
    library.rings_ = rings;
    library.seam_ = seam;
    library.seam_threshold_ = seam_threshold;
    if (library.directory_.empty()) {
        error.clear();
        return true;
    }
    std::error_code ec;
    if (budget_bytes != 0U) {
        std::filesystem::create_directories(library.directory_, ec);
    }
    return CartridgeIndex::load(library.directory_, kv4, context, library.index_, error, warnings);
}

std::uint64_t CartridgeLibrary::bytes() const noexcept {
    std::uint64_t total = 0U;
    for (const auto& record : index_.records()) total += record.header.state_bytes;
    return total;
}

void CartridgeLibrary::touch(std::size_t cartridge) const noexcept {
    if (cartridge >= index_.records().size()) return;
    std::error_code ec;
    std::filesystem::last_write_time(index_.record(cartridge).path,
                                     std::filesystem::file_time_type::clock::now(), ec);
}

bool CartridgeLibrary::evict_for(std::uint64_t incoming, std::size_t keep, std::string& error) {
    (void)incoming;
    while (bytes() > budget_bytes_) {
        std::size_t victim = std::string::npos;
        std::filesystem::file_time_type oldest{};
        for (std::size_t i = 0; i < index_.records().size(); ++i) {
            if (i == keep) continue;
            std::error_code ec;
            const auto stamp = std::filesystem::last_write_time(index_.record(i).path, ec);
            if (victim == std::string::npos || (!ec && stamp < oldest)) {
                victim = i;
                oldest = stamp;
            }
        }
        if (victim == std::string::npos) break;
        std::error_code ec;
        std::filesystem::remove(index_.record(victim).path, ec);
        index_.remove(victim);
        if (victim < keep) --keep;
        ++evicted_;
    }
    error.clear();
    return true;
}

CartridgePrefiller::CartridgePrefiller(CartridgeIndex index, std::size_t minimum_tokens)
    : library_(CartridgeLibrary::read_only(std::move(index))), minimum_tokens_(minimum_tokens) {}

CartridgePrefiller::CartridgePrefiller(CartridgeLibrary library, std::size_t minimum_tokens)
    : library_(std::move(library)), minimum_tokens_(minimum_tokens) {}

}  // namespace strata::inkling2
