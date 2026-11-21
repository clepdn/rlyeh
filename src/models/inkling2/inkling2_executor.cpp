#include "strata/engine/model_executor.hpp"
#include "strata/engine/runtime_support.hpp"
#include "strata/models/inkling2/inkling2_chat.hpp"
#include "strata/models/inkling2/inkling2_runtime.hpp"
#include "strata/models/inkling2/inkling2_tokenizer.hpp"
#include "strata/platform/gguf.hpp"

#include <chrono>
#include <iostream>
#include <random>
#include <utility>

namespace strata {
namespace {

using Clock = std::chrono::steady_clock;
constexpr char kThinking[] = "<|content_thinking|>";
constexpr char kEndMessage[] = "<|end_message|>";
constexpr char kModelMessage[] = "<|message_model|>";
constexpr char kText[] = "<|content_text|>";

ParseResult<Inkling2Tokenizer> load_tokenizer(const std::string& path) {
    auto metadata = load_gguf_metadata(path);
    if (!metadata.ok()) return {{}, std::move(metadata.errors)};
    return Inkling2Tokenizer::load_from_gguf(metadata.value);
}

class Inkling2Executor final : public ModelExecutor {
public:
    ValidationResult initialize(const std::string& path, const RuntimeConfig& cfg,
                                const PlacementPlan*) override {
        if (cfg.devices.size() > 1) return {{"Inkling 2 runs on one GPU; pass --devices <id>"}};
        inkling2::RuntimeOptions options;
        if (!cfg.devices.empty()) options.device = cfg.devices.front();
        if (options.device < 0 || options.device >= inkling2::Inkling2Runtime::device_count()) {
            return {{"Inkling 2 requires an available CUDA device (SM75 or newer)"}};
        }
        options.context = cfg.maximum_context_tokens;
        if (cfg.prefill_page_tokens != 0) options.chunk = cfg.prefill_page_tokens;
        auto tokenizer = load_tokenizer(path);
        if (!tokenizer.ok()) return {std::move(tokenizer.errors)};
        if (cfg.verbose || cfg.load_progress) {
            std::cerr << "[inkling2] loading the spine on GPU " << options.device
                      << " and the experts in mapped pinned RAM\n";
        }
        auto loaded = runtime_.initialize(path, options);
        if (!loaded.ok()) return loaded;
        if (cfg.verbose || cfg.load_progress) {
            const auto mem = runtime_.profile();
            std::cerr << "[inkling2] context " << options.context << ", prefill page " << mem.prefill_chunk_tokens
                      << " tokens; device allocations " << format_bytes(mem.vram_bytes)
                      << " (spine " << format_bytes(mem.spine_bytes)
                      << ", attention+KV " << format_bytes(mem.attention_bytes) << " (full-attention KV "
                      << format_bytes(mem.full_kv_bytes) << ", FP16)"
                      << ", workspace " << format_bytes(mem.workspace_bytes)
                      << ", expert arena " << format_bytes(mem.expert_cache_bytes) << ", "
                      << mem.expert_cache_slots << " slots); device free " << format_bytes(mem.free_vram_bytes)
                      << "; pinned host experts " << format_bytes(mem.pinned_expert_bytes)
                      << ", embeddings " << format_bytes(mem.pinned_other_bytes) << '\n';
        }
        tokenizer_ = std::move(tokenizer.value);
        context_ = options.context;
        return {};
    }

    const ModelTokenizer* transport_tokenizer() const noexcept override { return &tokenizer_.bpe(); }

    GenerationResult generate_chat_stream(std::span<const ChatMessage> messages,
                                           const GenerationOptions& options,
                                           const TokenStreamCallback& on_token) override {
        GenerationResult result;
        Inkling2ChatOptions chat;
        chat.tools = options.tools;
        if (!options.reasoning_effort.empty()) {
            auto parsed = inkling2_effort_from_name(options.reasoning_effort);
            if (!parsed.ok()) {
                result.errors = std::move(parsed.errors);
                return result;
            }
            chat.reasoning_effort = parsed.value;
        }
        auto prompt = render_inkling2_chat_prompt(messages, chat);
        if (!prompt.ok()) {
            result.errors = std::move(prompt.errors);
            return result;
        }
        auto encoded = tokenizer_.encode(prompt.value);
        if (!encoded.ok()) {
            result.errors = std::move(encoded.errors);
            return result;
        }
        if (encoded.value.empty() || encoded.value.size() + options.maximum_new_tokens > context_) {
            result.errors.emplace_back("Inkling 2: prompt and requested generation do not fit the context");
            return result;
        }
        if (options.sampling.future_entropy_candidates != 0) {
            result.errors.emplace_back("Inkling 2 does not support future-entropy lookahead");
            return result;
        }
        result.prompt_token_ids = std::move(encoded.value);
        result.metrics.prompt_tokens = result.prompt_token_ids.size();
        if (options.maximum_new_tokens == 0) return result;
        // This facade starts a fresh sequence per chat request. The low-level
        // runtime supports contiguous appends, not arbitrary prefix rewind.
        const auto prefill = Clock::now();
        auto checked = runtime_.reset();
        if (checked.ok()) checked = runtime_.append(result.prompt_token_ids);
        if (!checked.ok()) {
            result.errors = std::move(checked.errors);
            return result;
        }
        result.metrics.prefill_tokens = result.prompt_token_ids.size();
        result.metrics.prefill_seconds = std::chrono::duration<double>(Clock::now() - prefill).count();

        const auto begin = Clock::now();
        StopSequenceBuffer output(options.stop);
        std::mt19937_64 random(options.sampling.seed);
        std::vector<std::uint32_t> counts(tokenizer_.vocabulary_size());
        const auto model_tag = tokenizer_.token_id(kModelMessage);
        const auto text_tag = tokenizer_.token_id(kText);
        const auto thinking_tag = tokenizer_.token_id(kThinking);
        const auto end_tag = tokenizer_.token_id(kEndMessage);
        const bool keep_frames = !options.tools.empty();
        bool thinking = false;
        for (std::uint32_t i = 0; i < options.maximum_new_tokens; ++i) {
            auto sampled = sample_logits(runtime_.logits(), options.sampling,
                                         {counts, result.generated_token_ids}, random);
            if (!sampled.ok()) {
                result.errors = std::move(sampled.errors);
                break;
            }
            const auto token = sampled.token;
            if (tokenizer_.eos_token_id() == token || tokenizer_.eot_token_id() == token) {
                result.stopped = true;
                break;
            }
            ++counts[token];
            result.generated_token_ids.push_back(token);
            if (options.sampling.return_logprobs) result.logprobs.push_back(std::move(sampled));

            // The tool protocol needs the model header (before the function
            // name) and end_message to find each invocation. With no tools,
            // keep the existing plain-text + reasoning stream.
            const auto id = static_cast<std::int32_t>(token);
            if (keep_frames ||
                (id != model_tag && id != text_tag && (id != end_tag || thinking))) {
                auto piece = tokenizer_.decode_token(token);
                if (!piece.ok()) {
                    result.errors = std::move(piece.errors);
                    break;
                }
                output.append(token, piece.value, on_token);
            }
            if (id == thinking_tag) thinking = true;
            if (id == end_tag) thinking = false;
            if (output.stopped() || output.cancelled() || i + 1 == options.maximum_new_tokens) break;
            checked = runtime_.append(std::span(&token, 1));
            if (!checked.ok()) {
                result.errors = std::move(checked.errors);
                break;
            }
        }
        output.finish(on_token);
        result.stopped = result.stopped || output.stopped() || output.cancelled();
        result.text = output.text();
        result.metrics.decode_tokens = result.generated_token_ids.size();
        result.metrics.decode_seconds = std::chrono::duration<double>(Clock::now() - begin).count();
        return result;
    }

private:
    inkling2::Inkling2Runtime runtime_;
    Inkling2Tokenizer tokenizer_;
    std::uint32_t context_{};
};

const ModelRegistrar registrar{{
    RuntimeModel::Inkling2, "Inkling 2 Mini", "inkling2", PlacementModel::Inkling2,
    false, true, false, false,
    ReasoningFormat{kThinking, kEndMessage, false, "none,minimal,low,medium,high,xhigh,max"},
    []() -> std::unique_ptr<ModelExecutor> { return std::make_unique<Inkling2Executor>(); },
    ToolCallFormat::NamedJson, true}};

}  // namespace
}  // namespace strata
