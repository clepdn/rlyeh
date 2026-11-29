#include "strata/platform/gguf.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

namespace strata {

namespace {

constexpr std::uint32_t kGgufVersion = 3;
constexpr std::uint64_t kMaximumDims = 8;

[[nodiscard]] bool checked_add(std::uint64_t left, std::uint64_t right,
                               std::uint64_t& output) noexcept {
    if (right > std::numeric_limits<std::uint64_t>::max() - left) return false;
    output = left + right;
    return true;
}

[[nodiscard]] bool checked_multiply(std::uint64_t left, std::uint64_t right,
                                    std::uint64_t& output) noexcept {
    if (left != 0U && right > std::numeric_limits<std::uint64_t>::max() / left) {
        return false;
    }
    output = left * right;
    return true;
}

// Minimum encoded size of one value of `type`; used to bound array counts
// before allocating anything for them.
[[nodiscard]] std::uint64_t minimum_value_bytes(GgufValueType type) noexcept {
    switch (type) {
        case GgufValueType::U8:
        case GgufValueType::I8:
        case GgufValueType::Bool:
            return 1;
        case GgufValueType::U16:
        case GgufValueType::I16:
            return 2;
        case GgufValueType::U32:
        case GgufValueType::I32:
        case GgufValueType::F32:
            return 4;
        case GgufValueType::U64:
        case GgufValueType::I64:
        case GgufValueType::F64:
        case GgufValueType::String:
        case GgufValueType::Array:
            return 8;
    }
    return 8;
}

// Sizes the tensor payload: `block_bytes` for a type laid out as fixed-size
// records of `block` values, `checked_scale` for one record per value.
[[nodiscard]] std::optional<std::uint64_t> block_bytes(std::uint64_t count,
                                                       std::uint64_t bytes,
                                                       std::uint64_t block) noexcept {
    if (block == 0U || count % block != 0U) return std::nullopt;
    std::uint64_t blocks = 0;
    if (!checked_multiply(count / block, bytes, blocks)) return std::nullopt;
    return blocks;
}

[[nodiscard]] std::optional<std::uint64_t> checked_scale(std::uint64_t count,
                                                         std::uint64_t bytes) noexcept {
    std::uint64_t total = 0;
    if (!checked_multiply(count, bytes, total)) return std::nullopt;
    return total;
}

[[nodiscard]] bool is_known_type(std::uint32_t type) noexcept {
    return type <= static_cast<std::uint32_t>(GgufValueType::F64);
}

class Reader {
public:
    Reader(std::span<const std::byte> data, std::uint64_t file_size)
        : data_(data), file_size_(file_size) {}

    [[nodiscard]] std::uint64_t position() const noexcept { return position_; }
    [[nodiscard]] std::uint64_t remaining() const noexcept {
        return static_cast<std::uint64_t>(data_.size()) - position_;
    }

    void require(std::uint64_t bytes) const {
        if (bytes <= remaining()) return;
        if (static_cast<std::uint64_t>(data_.size()) < file_size_) {
            throw std::runtime_error(
                "GGUF metadata extends past the " +
                std::to_string(data_.size()) +
                "-byte read buffer (file is " + std::to_string(file_size_));
        }
        throw std::runtime_error("GGUF file is truncated: metadata needs " +
                                 std::to_string(position_ + bytes) +
                                 " bytes but the file has only " +
                                 std::to_string(file_size_));
    }

    [[nodiscard]] std::uint8_t u8() {
        require(1);
        return static_cast<std::uint8_t>(data_[position_++]);
    }
    [[nodiscard]] std::uint16_t u16() { return static_cast<std::uint16_t>(le(2)); }
    [[nodiscard]] std::uint32_t u32() { return static_cast<std::uint32_t>(le(4)); }
    [[nodiscard]] std::uint64_t u64() { return le(8); }
    [[nodiscard]] std::int8_t i8() { return static_cast<std::int8_t>(u8()); }
    [[nodiscard]] std::int16_t i16() { return static_cast<std::int16_t>(u16()); }
    [[nodiscard]] std::int32_t i32() {
        const auto bits = u32();
        std::int32_t value = 0;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    [[nodiscard]] std::int64_t i64() {
        const auto bits = u64();
        std::int64_t value = 0;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    [[nodiscard]] float f32() {
        const auto bits = u32();
        float value = 0.0F;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    [[nodiscard]] double f64() {
        const auto bits = u64();
        double value = 0.0;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    [[nodiscard]] bool boolean() { return u8() != 0U; }

    [[nodiscard]] std::string string() {
        const auto length = u64();
        require(length);
        std::string value(reinterpret_cast<const char*>(data_.data() + position_),
                          static_cast<std::size_t>(length));
        position_ += length;
        return value;
    }

private:
    [[nodiscard]] std::uint64_t le(std::size_t width) {
        require(width);
        std::uint64_t value = 0;
        for (std::size_t index = 0; index < width; ++index) {
            value |= static_cast<std::uint64_t>(
                         static_cast<unsigned char>(data_[position_ + index]))
                     << (index * 8U);
        }
        position_ += width;
        return value;
    }

    std::span<const std::byte> data_;
    std::uint64_t file_size_{};
    std::uint64_t position_{};
};

[[nodiscard]] GgufValue read_value(Reader& reader, GgufValueType type);

[[nodiscard]] GgufValue read_array(Reader& reader) {
    const auto element_raw = reader.u32();
    if (!is_known_type(element_raw)) {
        throw std::runtime_error("GGUF array has unknown element type " +
                                 std::to_string(element_raw));
    }
    const auto element_type = static_cast<GgufValueType>(element_raw);
    const auto count = reader.u64();
    const auto minimum = minimum_value_bytes(element_type);
    if (minimum != 0U && count > reader.remaining() / minimum) {
        throw std::runtime_error("GGUF array of " + std::to_string(count) +
                                 " elements does not fit in the metadata section");
    }
    GgufValue value;
    value.type = GgufValueType::Array;
    value.element_type = element_type;
    value.array.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t index = 0; index < count; ++index) {
        value.array.push_back(read_value(reader, element_type));
    }
    return value;
}

[[nodiscard]] GgufValue read_value(Reader& reader, GgufValueType type) {
    GgufValue value;
    value.type = type;
    switch (type) {
        case GgufValueType::U8:
            value.unsigned_value = reader.u8();
            break;
        case GgufValueType::I8:
            value.signed_value = reader.i8();
            break;
        case GgufValueType::U16:
            value.unsigned_value = reader.u16();
            break;
        case GgufValueType::I16:
            value.signed_value = reader.i16();
            break;
        case GgufValueType::U32:
            value.unsigned_value = reader.u32();
            break;
        case GgufValueType::I32:
            value.signed_value = reader.i32();
            break;
        case GgufValueType::F32:
            value.floating_value = static_cast<double>(reader.f32());
            break;
        case GgufValueType::Bool:
            value.bool_value = reader.boolean();
            break;
        case GgufValueType::String:
            value.string_value = reader.string();
            break;
        case GgufValueType::Array:
            return read_array(reader);
        case GgufValueType::U64:
            value.unsigned_value = reader.u64();
            break;
        case GgufValueType::I64:
            value.signed_value = reader.i64();
            break;
        case GgufValueType::F64:
            value.floating_value = reader.f64();
            break;
    }
    return value;
}

[[nodiscard]] bool pread_exact(int file, void* output, std::size_t bytes,
                               std::uint64_t offset, std::string& error) {
    auto* cursor = static_cast<unsigned char*>(output);
    std::size_t completed = 0;
    while (completed < bytes) {
        const auto result = pread(file, cursor + completed, bytes - completed,
                                  static_cast<off_t>(offset + completed));
        if (result == 0) {
            error = "unexpected end of file";
            return false;
        }
        if (result < 0) {
            if (errno == EINTR) continue;
            error = std::strerror(errno);
            return false;
        }
        completed += static_cast<std::size_t>(result);
    }
    return true;
}

}  // namespace

bool GgufValue::is_integer() const noexcept {
    switch (type) {
        case GgufValueType::U8:
        case GgufValueType::I8:
        case GgufValueType::U16:
        case GgufValueType::I16:
        case GgufValueType::U32:
        case GgufValueType::I32:
        case GgufValueType::U64:
        case GgufValueType::I64:
            return true;
        default:
            return false;
    }
}

bool GgufValue::is_number() const noexcept {
    return is_integer() || type == GgufValueType::F32 || type == GgufValueType::F64;
}

std::optional<std::int64_t> GgufValue::as_int() const noexcept {
    switch (type) {
        case GgufValueType::U8:
        case GgufValueType::U16:
        case GgufValueType::U32:
        case GgufValueType::U64:
            if (unsigned_value >
                static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
                return std::nullopt;
            }
            return static_cast<std::int64_t>(unsigned_value);
        case GgufValueType::I8:
        case GgufValueType::I16:
        case GgufValueType::I32:
        case GgufValueType::I64:
            return signed_value;
        default:
            return std::nullopt;
    }
}

std::optional<double> GgufValue::as_number() const noexcept {
    if (type == GgufValueType::F32 || type == GgufValueType::F64) {
        return floating_value;
    }
    const auto integer = as_int();
    if (!integer) return std::nullopt;
    return static_cast<double>(*integer);
}

std::optional<bool> GgufValue::as_bool() const noexcept {
    if (type != GgufValueType::Bool) return std::nullopt;
    return bool_value;
}

const std::string* GgufValue::as_string() const noexcept {
    return type == GgufValueType::String ? &string_value : nullptr;
}

const std::vector<GgufValue>* GgufValue::as_array() const noexcept {
    return type == GgufValueType::Array ? &array : nullptr;
}

std::uint64_t GgufTensorInfo::element_count() const noexcept {
    if (shape.empty()) return 0U;
    std::uint64_t count = 1U;
    for (const auto dimension : shape) {
        if (!checked_multiply(count, dimension, count)) return 0U;
    }
    return count;
}

const GgufValue* GgufMetadata::find(std::string_view key) const noexcept {
    for (const auto& item : values) {
        if (item.first == key) return &item.second;
    }
    return nullptr;
}

const GgufTensorInfo* GgufMetadata::find_tensor(std::string_view name) const noexcept {
    const auto found = tensor_index.find(std::string(name));
    if (found == tensor_index.end()) return nullptr;
    return &tensors[found->second];
}

std::optional<std::uint64_t> gguf_tensor_bytes(
    std::uint32_t type, std::span<const std::uint64_t> shape) noexcept {
    if (shape.empty()) return std::nullopt;
    std::uint64_t count = 1U;
    for (const auto dimension : shape) {
        if (dimension == 0U || !checked_multiply(count, dimension, count)) {
            return std::nullopt;
        }
    }
    // Block sizes follow ggml's type table (ggml-common.h), the wire format
    // GGUF tensor payloads use. Types the runtime does not decode still have
    // to be SIZED here so a metadata-only pass over a mixed checkpoint can
    // describe every tensor and fail later, with names, not now.
    constexpr std::uint64_t kQk32 = 32U;
    constexpr std::uint64_t kQkK = 256U;
    switch (type) {
        case 0:  // F32
            return checked_scale(count, 4U);
        case 1:   // F16
        case 30:  // BF16
            return checked_scale(count, 2U);
        case 2:  // Q4_0: 18 B per 32
            return block_bytes(count, 18U, kQk32);
        case 3:  // Q4_1: 20 B per 32
            return block_bytes(count, 20U, kQk32);
        case 6:  // Q5_0: 22 B per 32
            return block_bytes(count, 22U, kQk32);
        case 7:  // Q5_1: 24 B per 32
            return block_bytes(count, 24U, kQk32);
        case 8:  // Q8_0: 34 B per 32
            return block_bytes(count, 34U, kQk32);
        case 9:  // Q8_1: 36 B per 32
            return block_bytes(count, 36U, kQk32);
        case 10:  // Q2_K: 84 B per 256
            return block_bytes(count, 84U, kQkK);
        case 11:  // Q3_K: 110 B per 256
            return block_bytes(count, 110U, kQkK);
        case 12:  // Q4_K: 144 B per 256
            return block_bytes(count, 144U, kQkK);
        case 13:  // Q5_K: 176 B per 256
            return block_bytes(count, 176U, kQkK);
        case 14:  // Q6_K: 210 B per 256
            return block_bytes(count, 210U, kQkK);
        case 15:  // Q8_K: 292 B per 256
            return block_bytes(count, 292U, kQkK);
        case 16:  // IQ2_XXS: 66 B per 256
            return block_bytes(count, 66U, kQkK);
        case 17:  // IQ2_XS: 74 B per 256
            return block_bytes(count, 74U, kQkK);
        case 18:  // IQ3_XXS: 110 B per 256
            return block_bytes(count, 110U, kQkK);
        case 19:  // IQ1_S: 50 B per 256
            return block_bytes(count, 50U, kQkK);
        case 20:  // IQ4_NL: 18 B per 32
            return block_bytes(count, 18U, kQk32);
        case 21:  // IQ3_S: 110 B per 256
            return block_bytes(count, 110U, kQkK);
        case 22:  // IQ2_S: 82 B per 256
            return block_bytes(count, 82U, kQkK);
        case 23:  // IQ4_XS: 136 B per 256
            return block_bytes(count, 136U, kQkK);
        case 24:  // I8
            return checked_scale(count, 1U);
        case 25:  // I16
            return checked_scale(count, 2U);
        case 26:  // I32
            return checked_scale(count, 4U);
        case 27:  // I64
            return checked_scale(count, 8U);
        case 28:  // F64
            return checked_scale(count, 8U);
        case 29:  // IQ1_M: 56 B per 256
            return block_bytes(count, 56U, kQkK);
        case 39:  // MXFP4: 32 values (17 B) per block
            return block_bytes(count, 17U, kQk32);
        case 40:  // NVFP4: 64 values (36 B) per block
            if (count % 64U != 0U) return std::nullopt;
            return (count / 64U) * 36U;
        default:
            return std::nullopt;
    }
}

std::string_view gguf_value_type_name(GgufValueType type) noexcept {
    switch (type) {
        case GgufValueType::U8: return "u8";
        case GgufValueType::I8: return "i8";
        case GgufValueType::U16: return "u16";
        case GgufValueType::I16: return "i16";
        case GgufValueType::U32: return "u32";
        case GgufValueType::I32: return "i32";
        case GgufValueType::F32: return "f32";
        case GgufValueType::Bool: return "bool";
        case GgufValueType::String: return "string";
        case GgufValueType::Array: return "array";
        case GgufValueType::U64: return "u64";
        case GgufValueType::I64: return "i64";
        case GgufValueType::F64: return "f64";
    }
    return "unknown";
}

ParseResult<GgufMetadata> parse_gguf_metadata(std::span<const std::byte> header,
                                              std::uint64_t file_size) {
    ParseResult<GgufMetadata> result;
    try {
        if (header.size() > file_size) {
            throw std::runtime_error("GGUF metadata buffer is larger than the file");
        }
        Reader reader(header, file_size);
        reader.require(4);
        const auto magic = reader.u32();
        if (magic != 0x46554747U) {
            throw std::runtime_error("file does not start with the GGUF magic");
        }
        GgufMetadata metadata;
        metadata.file_size = file_size;
        metadata.version = reader.u32();
        if (metadata.version != kGgufVersion) {
            throw std::runtime_error("GGUF version " + std::to_string(metadata.version) +
                                     " is unsupported; only version 3 is supported");
        }
        const auto tensor_count = reader.u64();
        const auto value_count = reader.u64();
        if (value_count > reader.remaining() / 16U) {
            throw std::runtime_error("GGUF header claims " + std::to_string(value_count) +
                                     " metadata values, which cannot fit in the file");
        }
        if (tensor_count > reader.remaining() / 24U) {
            throw std::runtime_error("GGUF header claims " + std::to_string(tensor_count) +
                                     " tensors, which cannot fit in the file");
        }

        metadata.values.reserve(static_cast<std::size_t>(value_count));
        std::unordered_set<std::string> keys;
        for (std::uint64_t index = 0; index < value_count; ++index) {
            auto key = reader.string();
            const auto type_raw = reader.u32();
            if (!is_known_type(type_raw)) {
                throw std::runtime_error("metadata key " + key +
                                         " has unknown value type " +
                                         std::to_string(type_raw));
            }
            if (!keys.insert(key).second) {
                throw std::runtime_error("duplicate GGUF metadata key " + key);
            }
            metadata.values.emplace_back(std::move(key),
                                         read_value(reader,
                                                    static_cast<GgufValueType>(type_raw)));
        }

        metadata.tensors.reserve(static_cast<std::size_t>(tensor_count));
        metadata.tensor_index.reserve(static_cast<std::size_t>(tensor_count));
        for (std::uint64_t index = 0; index < tensor_count; ++index) {
            GgufTensorInfo tensor;
            tensor.name = reader.string();
            const auto dimensions = reader.u32();
            if (dimensions == 0U || dimensions > kMaximumDims) {
                throw std::runtime_error("tensor " + tensor.name + " has " +
                                         std::to_string(dimensions) + " dimensions");
            }
            tensor.shape.reserve(dimensions);
            for (std::uint32_t dimension = 0; dimension < dimensions; ++dimension) {
                const auto size = reader.u64();
                if (size == 0U) {
                    throw std::runtime_error("tensor " + tensor.name +
                                             " has a zero-length dimension");
                }
                tensor.shape.push_back(size);
            }
            tensor.type = reader.u32();
            tensor.offset = reader.u64();
            const auto bytes = gguf_tensor_bytes(tensor.type, tensor.shape);
            if (!bytes) {
                throw std::runtime_error(
                    "tensor " + tensor.name + " has unsupported GGML type " +
                    std::to_string(tensor.type) +
                    " (supported: F32=0, F16=1, BF16=30, NVFP4=40) or an invalid shape");
            }
            tensor.bytes = *bytes;
            if (!metadata.tensor_index.emplace(tensor.name, metadata.tensors.size()).second) {
                throw std::runtime_error("duplicate GGUF tensor name " + tensor.name);
            }
            metadata.tensors.push_back(std::move(tensor));
        }

        const auto alignment_value = metadata.find("general.alignment");
        if (alignment_value != nullptr) {
            const auto value = alignment_value->as_int();
            if (!value || *value <= 0 ||
                *value > static_cast<std::int64_t>(1U << 30U) ||
                (*value & (*value - 1)) != 0) {
                throw std::runtime_error(
                    "general.alignment is not a positive power of two");
            }
            metadata.alignment = static_cast<std::uint64_t>(*value);
        }

        const auto metadata_end = reader.position();
        const auto remainder = metadata_end % metadata.alignment;
        const auto padding = remainder == 0U ? 0U : metadata.alignment - remainder;
        if (!checked_add(metadata_end, padding, metadata.data_offset)) {
            throw std::runtime_error("GGUF data offset overflows");
        }
        if (metadata.data_offset > file_size) {
            throw std::runtime_error("GGUF data offset " +
                                     std::to_string(metadata.data_offset) +
                                     " is past the end of the file (" +
                                     std::to_string(file_size) + " bytes)");
        }
        for (auto& tensor : metadata.tensors) {
            if (!checked_add(metadata.data_offset, tensor.offset,
                             tensor.absolute_offset)) {
                throw std::runtime_error("tensor " + tensor.name + " has an overflowing offset");
            }
            std::uint64_t end = 0;
            if (!checked_add(tensor.absolute_offset, tensor.bytes, end) ||
                end > file_size) {
                throw std::runtime_error(
                    "tensor " + tensor.name + " extends past the end of the file (" +
                    std::to_string(tensor.absolute_offset) + " + " +
                    std::to_string(tensor.bytes) + " > " + std::to_string(file_size) + ")");
            }
        }
        result.value = std::move(metadata);
    } catch (const std::exception& exception) {
        result.errors.emplace_back(std::string("GGUF: ") + exception.what());
    }
    return result;
}

ParseResult<GgufMetadata> load_gguf_metadata(const std::string& path,
                                             std::uint64_t maximum_header_bytes) {
    ParseResult<GgufMetadata> result;
    const auto file = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file < 0) {
        result.errors.emplace_back(path + ": " + std::strerror(errno));
        return result;
    }
    struct stat status {};
    if (fstat(file, &status) != 0 || status.st_size < 0) {
        result.errors.emplace_back(path + ": " + std::strerror(errno));
        close(file);
        return result;
    }
    const auto file_size = static_cast<std::uint64_t>(status.st_size);
    if (file_size < 8U) {
        result.errors.emplace_back(path + ": file is too small to be a GGUF file");
        close(file);
        return result;
    }
    const auto header_bytes = std::min(file_size, maximum_header_bytes);
    std::vector<std::byte> header(static_cast<std::size_t>(header_bytes));
    std::string error;
    if (!pread_exact(file, header.data(), header.size(), 0U, error)) {
        result.errors.emplace_back(path + ": " + error);
        close(file);
        return result;
    }
    close(file);
    return parse_gguf_metadata(header, file_size);
}

}  // namespace strata
