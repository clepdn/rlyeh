#pragma once

// Model-neutral GGUF metadata reader (format version 3).
//
// This layer only decodes the metadata section: the key/value table and the
// tensor descriptions. It never maps or reads tensor payloads; tensor offsets
// are reported both relative to the data section (the on-disk field) and as
// absolute file offsets. Every length and offset is bounds-checked against the
// file size supplied by the caller, so a truncated or hostile header is
// rejected rather than turned into an out-of-range read.

#include "strata/platform/result.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata {

enum class GgufValueType : std::uint32_t {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
};

struct GgufValue {
    GgufValueType type{GgufValueType::U8};
    // Element type for Array values; U8 otherwise.
    GgufValueType element_type{GgufValueType::U8};
    std::uint64_t unsigned_value{};
    std::int64_t signed_value{};
    double floating_value{};
    bool bool_value{};
    std::string string_value;
    std::vector<GgufValue> array;

    [[nodiscard]] bool is_integer() const noexcept;
    [[nodiscard]] bool is_number() const noexcept;
    // Any integer type, widened to 64 bits. Boolean and floating values are
    // not integers here; metadata that must be integral is checked strictly.
    [[nodiscard]] std::optional<std::int64_t> as_int() const noexcept;
    [[nodiscard]] std::optional<double> as_number() const noexcept;
    [[nodiscard]] std::optional<bool> as_bool() const noexcept;
    [[nodiscard]] const std::string* as_string() const noexcept;
    [[nodiscard]] const std::vector<GgufValue>* as_array() const noexcept;
};

struct GgufTensorInfo {
    std::string name;
    // ggml order: shape[0] is ne0 (innermost, the input-feature dimension).
    std::vector<std::uint64_t> shape;
    std::uint32_t type{};
    // Offset field as stored: relative to the start of the data section.
    std::uint64_t offset{};
    // data_offset + offset, checked against the file size.
    std::uint64_t absolute_offset{};
    // Payload bytes for the supported types; the loader rejects other types.
    std::uint64_t bytes{};

    [[nodiscard]] std::uint64_t element_count() const noexcept;
};

struct GgufMetadata {
    std::uint32_t version{};
    std::uint64_t alignment{32};
    // Absolute file offset of the first tensor payload byte.
    std::uint64_t data_offset{};
    std::uint64_t file_size{};
    std::vector<std::pair<std::string, GgufValue>> values;
    std::vector<GgufTensorInfo> tensors;

    [[nodiscard]] const GgufValue* find(std::string_view key) const noexcept;
    [[nodiscard]] const GgufTensorInfo* find_tensor(std::string_view name) const noexcept;

    // Built by the parser; exposed for callers that look tensors up in bulk.
    std::unordered_map<std::string, std::size_t> tensor_index;
};

// `header` must hold the complete metadata section (prefix of the file) and
// `file_size` the real size of the file on disk. Trailing bytes in `header`
// after the data offset are ignored.
[[nodiscard]] ParseResult<GgufMetadata> parse_gguf_metadata(
    std::span<const std::byte> header, std::uint64_t file_size);

// Reads at most `maximum_header_bytes` (the metadata of the 22 GiB Flint file
// is about 5.5 MiB) and parses it. The whole file is never read.
[[nodiscard]] ParseResult<GgufMetadata> load_gguf_metadata(
    const std::string& path, std::uint64_t maximum_header_bytes = 64ULL << 20U);

// Payload bytes for a tensor (scalar or block-encoded GGML storage types).
// Returns nullopt for an unsupported type, an empty or overflowing shape, or
// a total element count that is not a multiple of the storage block size.
// Sizing a storage type does not imply that any runtime can decode it.
[[nodiscard]] std::optional<std::uint64_t> gguf_tensor_bytes(
    std::uint32_t type, std::span<const std::uint64_t> shape) noexcept;

[[nodiscard]] std::string_view gguf_value_type_name(GgufValueType type) noexcept;

}  // namespace strata
