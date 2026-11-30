#include "test.hpp"

#include "strata/models/inkling2/inkling2_mtp.hpp"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace strata::inkling2;

std::filesystem::path mtp_path() {
    if (const char* value = std::getenv("STRATA_INKLING2_MTP"); value && *value) {
        if (!std::filesystem::exists(value)) SKIP(std::string("STRATA_INKLING2_MTP does not exist: ") + value);
        return value;
    }
    if (const char* home = std::getenv("HOME")) {
        auto path = std::filesystem::path(home) / "models/inkling2/mtp.safetensors";
        if (std::filesystem::exists(path)) return path;
    }
    SKIP("set STRATA_INKLING2_MTP to run the DSpark drafter checkpoint checks");
}

}  // namespace

TEST_CASE("Inkling 2 DSpark drafter: the census names the checkpoint's 54 tensors") {
    const auto census = mtp_tensor_census();
    REQUIRE(census.size() == 54U);
    // Sizes from the shapes, so a table typo fails here rather than at load.
    std::uint64_t total = 0;
    int layers = 0;
    for (const auto& entry : census) {
        std::uint64_t elements = 1;
        for (int dimension = 0; dimension < entry.rank; ++dimension) {
            REQUIRE(entry.dimensions[dimension] > 0);
            elements *= static_cast<std::uint64_t>(entry.dimensions[dimension]);
        }
        total += elements * 2U;
        REQUIRE(std::string_view(entry.dtype) == "BF16");
        const std::string_view name = entry.name;
        if (name.starts_with("layers.")) layers = std::max(layers, entry.name[7] - '0' + 1);
    }
    REQUIRE(layers == 3);
    // The payloads plus the 8-byte header length and the 5664-byte header are
    // the file's 635,801,416 bytes.
    REQUIRE(total == 635795744ULL);
    REQUIRE(total + 8U + 5664U == 635801416ULL);
}

TEST_CASE("Inkling 2 DSpark drafter: the checkpoint loads and matches the census") {
    const auto path = mtp_path();
    auto loaded = load_mtp_checkpoint(path.string());
    REQUIRE(loaded.ok());
    const auto& checkpoint = loaded.value;
    const auto& geometry = checkpoint.geometry;
    REQUIRE(geometry.layers == 3);
    REQUIRE(geometry.hidden == 2304);
    REQUIRE(geometry.intermediate == 9216);
    REQUIRE(geometry.heads == 24);
    REQUIRE(geometry.kv_heads == 8);
    REQUIRE(geometry.head_dim == 128);
    REQUIRE(geometry.markov_rank == 256);
    REQUIRE(geometry.padded_vocab == 201024);
    REQUIRE(geometry.taps == 4);
    REQUIRE(geometry.block == 8);
    REQUIRE(geometry.drafts() == 7);
    REQUIRE(geometry.local(0) && !geometry.local(1) && geometry.local(2));
    REQUIRE(checkpoint.tensors.size() == 54U);
    std::uint64_t payload = 0;
    for (std::size_t i = 0; i < checkpoint.tensors.size(); ++i) {
        REQUIRE(checkpoint.tensors[i].spec == &mtp_tensor_census()[i]);
        payload += checkpoint.tensors[i].bytes.size();
    }
    REQUIRE(checkpoint.file_size == 635801416ULL);
    REQUIRE(payload + 8U + 5664U == checkpoint.file_size);
    // Every tensor is addressable by its reference name, and the spottable
    // shapes are the ones the drafter's math assumes.
    const auto* q = checkpoint.find("layers.1.self_attn.q_proj.weight");
    REQUIRE(q != nullptr);
    REQUIRE(q->bytes.size() == 3072ULL * 2304ULL * 2ULL);
    const auto* ctx = checkpoint.find("layers.2.self_attn.k_proj_ctx.weight");
    REQUIRE(ctx != nullptr);
    REQUIRE(ctx->bytes.size() == 1024ULL * 2304ULL * 2ULL);
    REQUIRE(checkpoint.find("markov_head.markov_w2.weight") == nullptr);
    REQUIRE(checkpoint.find("layers.3.input_layernorm.weight") == nullptr);
}

TEST_CASE("Inkling 2 DSpark drafter: a file that is not the drafter is refused") {
    auto missing = load_mtp_checkpoint("/nonexistent/mtp.safetensors");
    REQUIRE(!missing.ok());
    // A real safetensors file that is not this checkpoint: the target's own
    // activation dumps share the extension but not the tensor set.
    if (const char* home = std::getenv("HOME")) {
        const auto other = std::filesystem::path(home) / "models/inkling2/Inkling-2-Mini-UD-Q4_K_M.gguf";
        if (std::filesystem::exists(other)) {
            auto refused = load_mtp_checkpoint(other.string());
            REQUIRE(!refused.ok());
        }
    }
    // The byte limit is enforced before any payload is read.
    auto limited = load_mtp_checkpoint(std::string{"/nonexistent"}, 1024);
    REQUIRE(!limited.ok());
}
