#include "inkling2_batch.hpp"
#include "inkling2_sequence.hpp"

#include "strata/models/inkling2/inkling2_cartridge.hpp"

#include "strata/engine/model_executor.hpp"
#include "strata/engine/runtime_support.hpp"
#include "strata/models/inkling2/inkling2_chat.hpp"
#include "strata/models/inkling2/inkling2_runtime.hpp"
#include "strata/models/inkling2/inkling2_tokenizer.hpp"
#include "strata/platform/gguf.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <utility>

namespace strata {
namespace {

constexpr char kThinking[] = "<|content_thinking|>";
constexpr char kEndMessage[] = "<|end_message|>";
constexpr char kModelMessage[] = "<|message_model|>";
constexpr char kText[] = "<|content_text|>";
constexpr char kUserMessage[] = "<|message_user|>";
constexpr char kToolMessage[] = "<|message_tool|>";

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
        // One sequence slot per concurrent request the server allows. A single
        // slot keeps the one-sequence path every earlier build ran.
        options.sequences = std::max(1U, cfg.batch_slots);
        options.speculation = cfg.speculative;
        if (options.speculation && options.sequences > 1) {
            return {{"Inkling 2: speculative decoding needs --batch-slots 1"}};
        }
        // LoopCD: off unless the session asked for a spec. The runtime's own
        // STRATA_INKLING2_LOOPCD override is applied inside initialize().
        auto loopcd = inkling2::parse_loopcd_spec(cfg.loopcd);
        if (!loopcd.ok()) return {std::move(loopcd.errors)};
        options.loopcd = loopcd.value;
        auto tokenizer = load_tokenizer(path);
        if (!tokenizer.ok()) return {std::move(tokenizer.errors)};
        if (cfg.verbose || cfg.load_progress) {
            std::cerr << "[inkling2] loading the spine on GPU " << options.device
                      << "; expert placement (" << inkling2::vram_expert_mode_name(options.vram_experts)
                      << ") follows free VRAM\n";
        }
        auto loaded = runtime_.initialize(path, options);
        if (!loaded.ok()) return loaded;
        if (cfg.verbose || cfg.load_progress) {
            const auto mem = runtime_.profile();
            std::cerr << "[inkling2] context " << options.context << ", prefill page " << mem.prefill_chunk_tokens
                      << " tokens, LoopCD " << inkling2::loopcd_spec_name(runtime_.loopcd())
                      << "; device allocations " << format_bytes(mem.vram_bytes)
                      << " (spine " << format_bytes(mem.spine_bytes)
                      << ", attention+KV " << format_bytes(mem.attention_bytes) << " (full-attention KV "
                      << format_bytes(mem.full_kv_bytes) << ")"
                      << ", workspace " << format_bytes(mem.workspace_bytes);
            if (mem.vram_expert_bytes == 0) {
                std::cerr << ", expert arena " << format_bytes(mem.expert_cache_bytes) << ", "
                          << mem.expert_cache_slots << " slots";
            }
            std::cerr << "); device free " << format_bytes(mem.free_vram_bytes)
                      << "; pinned host experts " << format_bytes(mem.pinned_expert_bytes)
                      << ", embeddings " << format_bytes(mem.pinned_other_bytes);
            if (mem.vram_expert_bytes != 0) {
                std::cerr << "; all " << format_bytes(mem.vram_expert_bytes)
                          << " of routed expert records are in VRAM (no pinned copy, no promotions,"
                             " CPU workers off)";
            }
            std::cerr << '\n';
        }
        tokenizer_ = std::move(tokenizer.value);
        context_ = options.context;
        // One prompt-boundary snapshot, if the sequence state fits the host
        // budget (STRATA_INKLING2_SNAPSHOT_GIB; 0 disables it). The state size
        // grows with the consumed positions, so the budget is checked at each
        // capture rather than here.
        snapshot_ = inkling2::PromptSnapshot(static_cast<std::size_t>(
            options.snapshot_gib * 1024.0 * 1024.0 * 1024.0));
        // Several slots: requests share the device, one prefill at a time and one
        // batched decode step for every request that has a token to consume.
        // Each slot gets an equal share of the snapshot budget, because every
        // slot keeps the end of its own prompt.
        const auto applied = runtime_.options();
        if (runtime_.slots() > 1) {
            inkling2::BatchLimits limits{};
            limits.context = context_;
            limits.slots = runtime_.slots();
            limits.queue_limit = 64U;
            limits.snapshot_bytes_per_slot = static_cast<std::size_t>(
                applied.snapshot_gib * 1024.0 * 1024.0 * 1024.0) /
                static_cast<std::size_t>(limits.slots);
            limits.continuation = continuation_;
            // Prefill one page per scheduler iteration so the decoding requests
            // keep advancing. STRATA_INKLING2_PREFILL_SLICE=0 restores the
            // whole-prompt prefill (one request at a time, as before).
            limits.prefill_slice_tokens =
                static_cast<std::uint32_t>(std::min<std::uint32_t>(applied.chunk, 256U));
            if (const char* slice = std::getenv("STRATA_INKLING2_PREFILL_SLICE"); slice && *slice) {
                char* end{};
                const unsigned long value = std::strtoul(slice, &end, 10);
                if (end != slice && *end == '\0' && value <= applied.chunk) {
                    limits.prefill_slice_tokens = static_cast<std::uint32_t>(value);
                }
            }
            scheduler_ = std::make_unique<inkling2::BatchScheduler<inkling2::Inkling2Runtime>>(runtime_, limits);
            if (cfg.verbose || cfg.load_progress) {
                std::cerr << "[inkling2] continuous batching over " << limits.slots
                          << " sequence slots (queue " << limits.queue_limit
                          << ", snapshot budget "
                          << format_bytes(static_cast<std::uint64_t>(limits.snapshot_bytes_per_slot))
                          << " per slot)\n";
            }
        }
        // A fresh runtime holds no history, whatever the previous executor did.
        ledger_.invalidate();
        continuation_ = cfg.enable_incremental_kv_continuation;
        // KV cartridges (docs/models/inkling2-cartridges.md): opt-in through the
        // directory of `*.cart` files, and off with --batch-slots > 1 because a
        // batch slot would need its own cartridge reads inside the generation
        // thread.
        if (const char* directory = std::getenv("STRATA_INKLING2_CARTRIDGES"); directory && *directory) {
            std::size_t minimum = 512U;
            std::size_t harvest_minimum = 1024U;
            std::uint64_t budget_bytes = 4ULL * 1024 * 1024 * 1024;
            bool harvest_rings = false;
            const auto number = [](const char* name, unsigned long fallback) {
                const char* text = std::getenv(name);
                if (text == nullptr || *text == '\0') return fallback;
                char* end{};
                const unsigned long value = std::strtoul(text, &end, 10);
                return end != text && *end == '\0' ? value : fallback;
            };
            minimum = number("STRATA_INKLING2_CARTRIDGE_MIN_TOKENS", 512UL);
            const auto seam = static_cast<std::uint32_t>(number("STRATA_INKLING2_CARTRIDGE_SEAM", 1024UL));
            harvest_minimum = number("STRATA_INKLING2_CARTRIDGE_HARVEST_MIN_TOKENS", 1024UL);
            // 4 GiB by default: a directory named on the command line is meant
            // to grow from the requests it serves. 0 keeps it read-only.
            budget_bytes = static_cast<std::uint64_t>(number("STRATA_INKLING2_CARTRIDGE_CACHE_GIB", 4UL)) *
                           1024ULL * 1024ULL * 1024ULL;
            if (const char* rings = std::getenv("STRATA_INKLING2_CARTRIDGE_RINGS"); rings != nullptr && *rings != '\0' &&
                                                                                         std::strcmp(rings, "0") != 0) {
                harvest_rings = true;
            }
            inkling2::CartridgeLibrary library;
            std::string error;
            std::vector<std::string> warnings;
            const bool kv4 = runtime_.options().kv4;
            if (!inkling2::CartridgeLibrary::open(directory, kv4, context_, budget_bytes, harvest_rings, library,
                                                  error, &warnings, seam, 8192U)) {
                std::cerr << "[inkling2] cartridges: " << error << '\n';
            } else {
                for (const auto& warning : warnings) std::cerr << "[inkling2] cartridges: " << warning << '\n';
                if (scheduler_) {
                    std::cerr << "[inkling2] cartridges: ignored while continuous batching holds the device\n";
                } else {
                    cartridges_ = std::make_unique<inkling2::CartridgePrefiller>(std::move(library), minimum);
                    harvest_minimum_ = harvest_minimum;
                    if (cfg.verbose || cfg.load_progress) {
                        std::cerr << "[inkling2] cartridges: " << cartridges_->index().size() << " spans from "
                                  << directory << " (minimum " << cartridges_->minimum_tokens()
                                  << " tokens, harvest from " << harvest_minimum_
                                  << ", cache "
                                  << format_bytes(static_cast<std::uint64_t>(budget_bytes)) << ")\n";
                    }
                }
            }
        }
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
        // The request keeps whatever its slot already holds when its whole
        // prompt is an exact extension of it; see inkling2_sequence.hpp.
        auto presentation = presentation_for(options);
        if (scheduler_) {
            std::string admission;
            auto ticket = scheduler_->submit(std::move(encoded.value), options, presentation, admission);
            if (!ticket) {
                result.errors.push_back(admission);
                return result;
            }
            // The generation thread owns the device; this thread only streams the
            // pieces of its own request, and a false return from on_token cancels
            // just this one.
            return scheduler_->pump(ticket, on_token);
        }
        // Bodies of user and tool messages are the spans worth cutting into a
        // cartridge after this request prefills them.
        harvest_.clear();
        if (cartridges_ && cartridges_->library().writable()) {
            const auto user_tag = tokenizer_.token_id(kUserMessage);
            const auto tool_tag = tokenizer_.token_id(kToolMessage);
            const auto text_tag = tokenizer_.token_id(kText);
            const auto end_tag = tokenizer_.token_id(kEndMessage);
            const auto& tokens = encoded.value;
            for (std::size_t i = 0; i + 2U < tokens.size(); ++i) {
                const auto id = static_cast<std::int32_t>(tokens[i]);
                if (id != user_tag && id != tool_tag) continue;
                if (static_cast<std::int32_t>(tokens[i + 1U]) != text_tag) continue;
                const auto begin = i + 2U;
                std::size_t end = begin;
                while (end < tokens.size() && static_cast<std::int32_t>(tokens[end]) != end_tag) ++end;
                if (end - begin >= harvest_minimum_) harvest_.push_back({begin, end});
                i = end;
            }
        }
        const auto harvested_before = cartridges_ ? cartridges_->library().harvested() : 0U;
        // Speculative decoding when the runtime loaded the DSpark drafter and the
        // request is greedy: it emits exactly the greedy tokens, faster when the
        // drafter's blocks land.
        // Greedy means the sampler draws the argmax: temperature 0 and no stage
        // that rewrites the scores (penalties, DRY, n-gram bans, XTC, entropy).
        const auto& sampling = options.sampling;
        const bool greedy = sampling.temperature <= 0.0 && sampling.top_k <= 1 &&
                            sampling.presence_penalty == 0.0 && sampling.frequency_penalty == 0.0 &&
                            sampling.repetition_penalty == 1.0 && sampling.dry_multiplier == 0.0 &&
                            sampling.no_repeat_ngram == 0 && sampling.xtc_probability == 0.0 &&
                            sampling.future_entropy_candidates == 0;
        if (runtime_.drafter() != nullptr && greedy && runtime_.slots() == 1) {
            // The speculative loop prefills and rewinds the sequence itself, so it
            // neither mounts cartridges nor fills the harvest list. Refusing is
            // the honest answer: silently dropping either feature would change
            // what the request costs without saying so.
            if (cartridges_) {
                result.errors.emplace_back(
                    "Inkling 2: speculative decoding does not mount or harvest cartridges; "
                    "unset STRATA_INKLING2_CARTRIDGE_DIR or turn --speculative off");
                return result;
            }
            return inkling2::generate_sequence_speculative(runtime_, ledger_, snapshot_, drafter_ledger_,
                                                          encoded.value, options, presentation, continuation_,
                                                          on_token);
        }
        result = inkling2::generate_sequence(runtime_, ledger_, snapshot_, encoded.value, options,
                                             presentation, continuation_, on_token, cartridges_.get(),
                                             harvest_);
        if (cartridges_ && cartridges_->library().harvested() != harvested_before) {
            std::cerr << "[inkling2] cartridges: harvested "
                      << cartridges_->library().harvested() - harvested_before << " spans, "
                      << cartridges_->library().index().size() << " in the directory ("
                      << format_bytes(cartridges_->library().bytes()) << " of "
                      << format_bytes(cartridges_->library().budget_bytes()) << ", "
                      << cartridges_->library().evicted() << " evicted)\n";
        }
        if (cartridges_ && result.metrics.cartridge_tokens != 0U) {
            std::cerr << "[inkling2] cartridges: " << result.metrics.cartridge_tokens
                      << " prompt tokens mounted, " << result.metrics.prefill_tokens << " prefilled\n";
        }
        return result;
    }

private:
    [[nodiscard]] inkling2::SequencePresentation presentation_for(
        const GenerationOptions& options) const {
        inkling2::SequencePresentation presentation;
        presentation.model_tag = tokenizer_.token_id(kModelMessage);
        presentation.text_tag = tokenizer_.token_id(kText);
        presentation.thinking_tag = tokenizer_.token_id(kThinking);
        presentation.end_tag = tokenizer_.token_id(kEndMessage);
        presentation.keep_frames = !options.tools.empty();
        presentation.vocabulary = tokenizer_.vocabulary_size();
        for (const auto id : {tokenizer_.eos_token_id(), tokenizer_.eot_token_id()}) {
            if (id) presentation.end_turn_tokens.push_back(*id);
        }
        presentation.decode = [this](std::uint32_t token) {
            return tokenizer_.decode_token(token);
        };
        return presentation;
    }

    inkling2::Inkling2Runtime runtime_;
    Inkling2Tokenizer tokenizer_;
    // What this sequence has consumed, so the next request can prefill only its
    // suffix. Reset by initialize(); never shared between executors.
    inkling2::SequenceLedger ledger_;
    // The tokens the drafter's context ring holds, so a reused request cannot
    // hand it a prefix whose rows were never written (docs/models/inkling2-mtp.md).
    inkling2::DrafterLedger drafter_ledger_;
    // The state at the end of the last request's prompt, for a client that
    // replays its own history rather than the model's tokens.
    inkling2::PromptSnapshot snapshot_;
    // Present when the runtime holds several slots: the admission queue and the
    // generation thread that shares one batched decode step between requests.
    std::unique_ptr<inkling2::BatchScheduler<inkling2::Inkling2Runtime>> scheduler_;
    // Precomputed spans for the parts of a prompt a cartridge covers; null when
    // the directory is unset or empty. Not shared between executors.
    std::unique_ptr<inkling2::CartridgePrefiller> cartridges_;
    // Spans of this request worth cutting into cartridges, and the shortest one
    // worth it (STRATA_INKLING2_CARTRIDGE_HARVEST_MIN_TOKENS, 1024).
    std::vector<inkling2::CartridgeSpan> harvest_;
    std::size_t harvest_minimum_{1024U};
    bool continuation_{true};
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
