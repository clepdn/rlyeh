#include "test.hpp"

#include "strata/platform/gguf.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

void append_u32(std::vector<std::byte>& output, std::uint32_t value) {
    for (std::size_t index = 0; index < 4U; ++index) {
        output.push_back(static_cast<std::byte>((value >> (index * 8U)) & 0xFFU));
    }
}

void append_u64(std::vector<std::byte>& output, std::uint64_t value) {
    for (std::size_t index = 0; index < 8U; ++index) {
        output.push_back(static_cast<std::byte>((value >> (index * 8U)) & 0xFFU));
    }
}

void append_string(std::vector<std::byte>& output, std::string_view text) {
    append_u64(output, text.size());
    for (const char value : text) {
        output.push_back(static_cast<std::byte>(static_cast<unsigned char>(value)));
    }
}

class GgufBuilder {
public:
    explicit GgufBuilder(std::uint64_t alignment = 32) : alignment_(alignment) {}

    void string_key(std::string_view key, std::string_view value) {
        append_string(values_, key);
        append_u32(values_, 8);
        append_string(values_, value);
        ++value_count_;
    }

    void u32_key(std::string_view key, std::uint32_t value) {
        append_string(values_, key);
        append_u32(values_, 4);
        append_u32(values_, value);
        ++value_count_;
    }

    void bool_array_key(std::string_view key, const std::vector<bool>& values) {
        append_string(values_, key);
        append_u32(values_, 9);
        append_u32(values_, 7);
        append_u64(values_, values.size());
        for (const bool value : values) {
            values_.push_back(static_cast<std::byte>(value ? 1 : 0));
        }
        ++value_count_;
    }

    void string_array_key(std::string_view key,
                          const std::vector<std::string>& values) {
        append_string(values_, key);
        append_u32(values_, 9);
        append_u32(values_, 8);
        append_u64(values_, values.size());
        for (const auto& value : values) append_string(values_, value);
        ++value_count_;
    }

    void tensor(std::string name, std::vector<std::uint64_t> shape,
                std::uint32_t type, std::size_t payload_bytes) {
        while (payload_.size() % alignment_ != 0U) payload_.push_back(std::byte{0});
        TensorSpec spec;
        spec.name = std::move(name);
        spec.shape = std::move(shape);
        spec.type = type;
        spec.offset = payload_.size();
        payload_.resize(payload_.size() + payload_bytes);
        tensors_.push_back(std::move(spec));
    }

    [[nodiscard]] std::vector<std::byte> build() {
        std::vector<std::byte> file;
        file.push_back(std::byte{'G'});
        file.push_back(std::byte{'G'});
        file.push_back(std::byte{'U'});
        file.push_back(std::byte{'F'});
        append_u32(file, 3);
        append_u64(file, tensors_.size());
        append_u64(file, value_count_);
        file.insert(file.end(), values_.begin(), values_.end());
        for (const auto& spec : tensors_) {
            append_string(file, spec.name);
            append_u32(file, static_cast<std::uint32_t>(spec.shape.size()));
            for (const auto dimension : spec.shape) append_u64(file, dimension);
            append_u32(file, spec.type);
            append_u64(file, spec.offset);
        }
        while (file.size() % alignment_ != 0U) file.push_back(std::byte{0});
        data_offset_ = file.size();
        file.insert(file.end(), payload_.begin(), payload_.end());
        return file;
    }

    [[nodiscard]] std::uint64_t data_offset() const noexcept { return data_offset_; }

private:
    struct TensorSpec {
        std::string name;
        std::vector<std::uint64_t> shape;
        std::uint32_t type{};
        std::uint64_t offset{};
    };

    std::uint64_t alignment_{32};
    std::uint64_t value_count_{};
    std::uint64_t data_offset_{};
    std::vector<std::byte> values_;
    std::vector<std::byte> payload_;
    std::vector<TensorSpec> tensors_;
};

[[nodiscard]] std::vector<std::byte> flip_byte(std::vector<std::byte> file,
                                               std::size_t index, char value) {
    file[index] = static_cast<std::byte>(static_cast<unsigned char>(value));
    return file;
}

[[nodiscard]] std::filesystem::path temporary_path(std::string_view name) {
    return std::filesystem::temp_directory_path() /
           ("strata-" + std::string(name) + "-" + std::to_string(getpid()) + ".gguf");
}

}  // namespace

TEST_CASE("GGUF metadata decodes values, alignment and absolute tensor offsets") {
    GgufBuilder builder(32);
    builder.string_key("general.architecture", "flint");
    builder.u32_key("general.alignment", 32);
    builder.u32_key("test.number", 7U);
    builder.bool_array_key("test.flags", {true, false, true});
    builder.string_array_key("test.strings", {"alpha", "beta"});
    builder.tensor("w.f32", {2, 3}, 0, 24);
    builder.tensor("w.nvfp4", {64}, 40, 36);
    const auto file = builder.build();

    const auto result = strata::parse_gguf_metadata(file, file.size());
    REQUIRE(result.ok());
    const auto& metadata = result.value;
    REQUIRE(metadata.version == 3U);
    REQUIRE(metadata.alignment == 32U);
    REQUIRE(metadata.file_size == file.size());
    REQUIRE(metadata.data_offset == builder.data_offset());
    REQUIRE(metadata.data_offset % 32U == 0U);
    REQUIRE(metadata.tensors.size() == 2U);

    const auto* architecture = metadata.find("general.architecture");
    REQUIRE(architecture != nullptr);
    REQUIRE(architecture->as_string() != nullptr);
    REQUIRE(*architecture->as_string() == "flint");
    REQUIRE(metadata.find("test.number")->as_int() == 7);
    const auto* flags = metadata.find("test.flags");
    REQUIRE(flags != nullptr);
    REQUIRE(flags->as_array() != nullptr);
    REQUIRE(flags->as_array()->size() == 3U);
    REQUIRE((*flags->as_array())[1].as_bool() == false);
    REQUIRE(metadata.find("test.strings")->as_array()->size() == 2U);
    REQUIRE(*(*metadata.find("test.strings")->as_array())[1].as_string() == "beta");

    const auto* f32 = metadata.find_tensor("w.f32");
    REQUIRE(f32 != nullptr);
    REQUIRE(f32->type == 0U);
    REQUIRE(f32->bytes == 24U);
    REQUIRE(f32->absolute_offset == metadata.data_offset);
    const auto* nvfp4 = metadata.find_tensor("w.nvfp4");
    REQUIRE(nvfp4 != nullptr);
    REQUIRE(nvfp4->bytes == 36U);
    REQUIRE(nvfp4->absolute_offset == metadata.data_offset + 32U);
    REQUIRE(metadata.find_tensor("missing") == nullptr);
}

TEST_CASE("GGUF metadata loads from a file with a custom alignment") {
    GgufBuilder builder(64);
    builder.u32_key("general.alignment", 64U);
    builder.tensor("w", {64}, 40, 36);
    const auto file = builder.build();
    const auto path = temporary_path("gguf-alignment");
    {
        std::ofstream stream(path, std::ios::binary | std::ios::trunc);
        REQUIRE(stream.good());
        stream.write(reinterpret_cast<const char*>(file.data()),
                     static_cast<std::streamsize>(file.size()));
    }
    const auto result = strata::load_gguf_metadata(path.string());
    std::filesystem::remove(path);
    REQUIRE(result.ok());
    REQUIRE(result.value.alignment == 64U);
    REQUIRE(result.value.data_offset % 64U == 0U);
    REQUIRE(result.value.tensors.size() == 1U);
}

TEST_CASE("GGUF rejects a bad magic") {
    GgufBuilder builder;
    builder.u32_key("general.alignment", 32U);
    builder.tensor("w", {4}, 0, 16);
    auto file = builder.build();
    file = flip_byte(std::move(file), 0U, 'X');
    const auto result = strata::parse_gguf_metadata(file, file.size());
    REQUIRE(!result.ok());
    REQUIRE(result.errors.front().find("magic") != std::string::npos);
}

TEST_CASE("GGUF rejects a truncated metadata section") {
    GgufBuilder builder;
    builder.u32_key("general.alignment", 32U);
    builder.tensor("w", {4}, 0, 16);
    const auto file = builder.build();
    const auto bucket = std::span<const std::byte>(file).first(file.size() / 2U);
    const auto result = strata::parse_gguf_metadata(bucket, file.size());
    REQUIRE(!result.ok());
}

TEST_CASE("GGUF rejects a tensor that extends past the end of the file") {
    GgufBuilder builder;
    builder.u32_key("general.alignment", 32U);
    builder.tensor("w", {64}, 40, 36);
    const auto file = builder.build();
    // The header buffer must not be larger than the claimed file size, or the
    // parser rejects the buffer before it ever reaches the tensor bounds
    // check. Truncate the claim to 8 payload bytes while passing the real
    // metadata prefix.
    const auto header = std::span<const std::byte>(file).first(
        static_cast<std::size_t>(builder.data_offset()));
    const auto result =
        strata::parse_gguf_metadata(header, builder.data_offset() + 8U);
    REQUIRE(!result.ok());
    REQUIRE(result.errors.front().find("past the end of the file") != std::string::npos);
}

TEST_CASE("GGUF rejects non-power-of-two alignment and unknown tensor types") {
    {
        GgufBuilder builder(24);
        builder.u32_key("general.alignment", 24U);
        builder.tensor("w", {4}, 0, 16);
        const auto file = builder.build();
        const auto result = strata::parse_gguf_metadata(file, file.size());
        REQUIRE(!result.ok());
        REQUIRE(result.errors.front().find("alignment") != std::string::npos);
    }
    {
        GgufBuilder builder;
        builder.u32_key("general.alignment", 32U);
        builder.tensor("w", {64}, 0xFFFFFFFFU, 16);
        const auto file = builder.build();
        const auto result = strata::parse_gguf_metadata(file, file.size());
        REQUIRE(!result.ok());
        REQUIRE(result.errors.front().find("unsupported GGML type") != std::string::npos);
    }
}

TEST_CASE("GGUF payload sizes are exact for the supported types") {
    const std::vector<std::uint64_t> vector{64};
    const std::vector<std::uint64_t> matrix{2, 3};
    REQUIRE(strata::gguf_tensor_bytes(0, matrix) == 24U);
    REQUIRE(strata::gguf_tensor_bytes(1, matrix) == 12U);
    REQUIRE(strata::gguf_tensor_bytes(30, matrix) == 12U);
    REQUIRE(strata::gguf_tensor_bytes(40, vector) == 36U);
    REQUIRE(!strata::gguf_tensor_bytes(40, matrix).has_value());
    REQUIRE(!strata::gguf_tensor_bytes(2, matrix).has_value());
    REQUIRE(!strata::gguf_tensor_bytes(0, std::vector<std::uint64_t>{}).has_value());
    REQUIRE(!strata::gguf_tensor_bytes(0, std::vector<std::uint64_t>{0}).has_value());
}
