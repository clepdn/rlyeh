#include "test.hpp"

#include "../src/models/inkling2/inkling2_batch.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace strata::inkling2;
using strata::GenerationOptions;
using strata::GenerationResult;
using strata::greedy_sampling;
using strata::ParseResult;
using strata::TokenStreamCallback;
using strata::ValidationResult;

constexpr std::uint32_t kVocabulary = 64U;

// Stands in for Inkling2Runtime with the slot API: every slot records what a
// real sequence would have consumed, its logits are a deterministic function of
// exactly that, and decode_batch is one batched step whose rows must each be the
// next token of their own slot. A snapshot is a copy of the slot's consumed
// prefix, so restore/save are meaningfully exercised.
class FakeSlots {
public:
    explicit FakeSlots(int slots) : slots_(static_cast<std::size_t>(slots)) {
        for (auto& slot : slots_) recompute(slot);
    }

    [[nodiscard]] int slots() const noexcept { return static_cast<int>(slots_.size()); }

    [[nodiscard]] ValidationResult reset(int slot) {
        ValidationResult result;
        if (!valid(slot, result)) return result;
        slots_[static_cast<std::size_t>(slot)].consumed.clear();
        recompute(slots_[static_cast<std::size_t>(slot)]);
        resets_.fetch_add(1);
        return result;
    }

    [[nodiscard]] ValidationResult append(int slot, std::span<const std::uint32_t> tokens) {
        ValidationResult result;
        if (!valid(slot, result)) return result;
        if (tokens.empty()) {
            result.errors.emplace_back("empty append");
            return result;
        }
        auto& state = slots_[static_cast<std::size_t>(slot)];
        {
            const std::lock_guard lock(batch_mutex_);
            appends_.emplace_back(slot, tokens.size());
        }
        state.consumed.insert(state.consumed.end(), tokens.begin(), tokens.end());
        recompute(state);
        prefills_.fetch_add(1);
        if (delay_.count() > 0) std::this_thread::sleep_for(delay_ * static_cast<int>(tokens.size()));
        return result;
    }

    [[nodiscard]] ValidationResult decode_batch(std::span<const int> rows,
                                                std::span<const std::uint32_t> tokens) {
        ValidationResult result;
        if (rows.size() != tokens.size() || rows.empty()) {
            result.errors.emplace_back("rows and tokens disagree");
            return result;
        }
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (!valid(rows[i], result)) return result;
        }
        {
            const std::lock_guard lock(batch_mutex_);
            batch_sizes_.push_back(rows.size());
        }
        for (std::size_t i = 0; i < rows.size(); ++i) {
            auto& state = slots_[static_cast<std::size_t>(rows[i])];
            state.consumed.push_back(tokens[i]);
            recompute(state);
        }
        if (delay_.count() > 0) std::this_thread::sleep_for(delay_);
        return result;
    }

    [[nodiscard]] std::span<const float> logits(int slot) const noexcept {
        if (slot < 0 || slot >= slots()) return {};
        return slots_[static_cast<std::size_t>(slot)].logits;
    }

    [[nodiscard]] std::uint32_t position(int slot) const noexcept {
        if (slot < 0 || slot >= slots()) return 0;
        return static_cast<std::uint32_t>(slots_[static_cast<std::size_t>(slot)].consumed.size());
    }

    [[nodiscard]] std::uint64_t sequence_state_bytes(int slot) const noexcept {
        if (slot < 0 || slot >= slots()) return 0;
        return 4U * (slots_[static_cast<std::size_t>(slot)].consumed.size() + 1U);
    }

    [[nodiscard]] ValidationResult save_sequence(int slot, std::span<std::byte> out) {
        ValidationResult result;
        if (slot < 0 || slot >= slots() || out.size() != sequence_state_bytes(slot)) {
            result.errors.emplace_back("bad snapshot buffer");
            return result;
        }
        const auto& consumed = slots_[static_cast<std::size_t>(slot)].consumed;
        std::memcpy(out.data(), consumed.data(), consumed.size() * sizeof(std::uint32_t));
        const std::uint32_t size = static_cast<std::uint32_t>(consumed.size());
        std::memcpy(out.data() + consumed.size() * sizeof(std::uint32_t), &size, sizeof(size));
        saves_.fetch_add(1);
        return result;
    }

    [[nodiscard]] ValidationResult restore_sequence(int slot, std::span<const std::byte> in,
                                                    std::uint32_t position) {
        ValidationResult result;
        if (slot < 0 || slot >= slots() || in.size() != 4U * (position + 1U)) {
            result.errors.emplace_back("bad snapshot buffer");
            return result;
        }
        std::uint32_t size = 0;
        std::memcpy(&size, in.data() + in.size() - sizeof(size), sizeof(size));
        if (size != position) {
            result.errors.emplace_back("snapshot position mismatch");
            return result;
        }
        auto& state = slots_[static_cast<std::size_t>(slot)];
        state.consumed.resize(position);
        std::memcpy(state.consumed.data(), in.data(), position * sizeof(std::uint32_t));
        recompute(state);
        restores_.fetch_add(1);
        return result;
    }

    // Slows every step so a test can cancel a request while it is running.
    void set_delay(std::chrono::microseconds delay) noexcept { delay_ = delay; }

    // Observations for the test.
    // (slot, tokens) of every append() call, in order.
    [[nodiscard]] std::vector<std::pair<int, std::size_t>> appends() const {
        const std::lock_guard lock(batch_mutex_);
        return appends_;
    }
    [[nodiscard]] std::vector<std::size_t> batch_sizes() const {
        const std::lock_guard lock(batch_mutex_);
        return batch_sizes_;
    }
    [[nodiscard]] int resets() const noexcept { return resets_.load(); }
    [[nodiscard]] int restores() const noexcept { return restores_.load(); }
    [[nodiscard]] std::vector<std::uint32_t> consumed(int slot) const {
        return slots_[static_cast<std::size_t>(slot)].consumed;
    }

private:
    struct Slot {
        std::vector<std::uint32_t> consumed;
        std::vector<float> logits;
    };

    [[nodiscard]] bool valid(int slot, ValidationResult& result) const {
        if (slot < 0 || slot >= slots()) {
            result.errors.emplace_back("slot out of range");
            return false;
        }
        return true;
    }

    // Greedy argmax lands on 1 + (sum over i of token_i + i) % (vocabulary - 1),
    // so the generated token is a function of the history and never of the
    // sampler -- and never the end-of-turn token 0, which would end every
    // request on its first token.
    static void recompute(Slot& slot) {
        slot.logits.assign(kVocabulary, 0.0F);
        std::uint64_t sum = 0U;
        for (std::size_t i = 0; i < slot.consumed.size(); ++i) {
            sum += slot.consumed[i] + static_cast<std::uint64_t>(i);
        }
        slot.logits[static_cast<std::size_t>(1U + sum % (kVocabulary - 1U))] = 1.0F;
    }

    std::vector<Slot> slots_;
    std::chrono::microseconds delay_{};
    mutable std::mutex batch_mutex_;
    std::vector<std::size_t> batch_sizes_;
    std::vector<std::pair<int, std::size_t>> appends_;
    std::atomic<int> resets_{};
    std::atomic<int> saves_{};
    std::atomic<int> restores_{};
    std::atomic<int> prefills_{};
};

SequencePresentation presentation() {
    SequencePresentation p;
    p.vocabulary = kVocabulary;
    p.model_tag = 60;
    p.text_tag = 61;
    p.thinking_tag = 62;
    p.end_tag = 63;
    p.end_turn_tokens = {0U};
    p.decode = [](std::uint32_t token) {
        ParseResult<std::string> piece;
        piece.value = std::string(1, static_cast<char>('a' + (token % 26U)));
        return piece;
    };
    return p;
}

GenerationOptions options_for(std::uint32_t maximum_new_tokens) {
    GenerationOptions options;
    options.maximum_new_tokens = maximum_new_tokens;
    options.sampling = greedy_sampling();
    return options;
}

std::vector<std::uint32_t> tokens(std::initializer_list<std::uint32_t> values) {
    return std::vector<std::uint32_t>(values);
}

}  // namespace

TEST_CASE("Inkling2 batching advances requests in shared steps and queues beyond the slots") {
    FakeSlots runtime(2);
    BatchLimits limits{};
    limits.context = 64;
    limits.slots = 2;
    limits.queue_limit = 8;
    runtime.set_delay(std::chrono::milliseconds(2));
    BatchScheduler<FakeSlots> scheduler(runtime, limits);

    std::string error;
    std::vector<BatchScheduler<FakeSlots>::TicketPtr> tickets;
    for (int i = 0; i < 3; ++i) {
        auto ticket = scheduler.submit(tokens({1U + static_cast<std::uint32_t>(i), 2U, 3U}),
                                       options_for(3), presentation(), error);
        REQUIRE(ticket != nullptr);
        REQUIRE(error.empty());
        tickets.push_back(ticket);
    }

    const TokenStreamCallback stream = [](std::uint32_t, std::string_view) { return true; };
    std::vector<GenerationResult> results;
    for (auto& ticket : tickets) results.push_back(scheduler.pump(ticket, stream));
    for (const auto& result : results) {
        REQUIRE(result.errors.empty());
        REQUIRE(result.generated_token_ids.size() == 3U);
        REQUIRE(result.metrics.prompt_tokens == 3U);
        REQUIRE(result.metrics.decode_tokens == 3U);
        REQUIRE(!result.text.empty());
    }
    // The first two requests shared decode steps; the third could not start
    // before one of them was retired.
    std::size_t widest = 0;
    std::size_t rows_total = 0;
    for (const auto size : runtime.batch_sizes()) {
        widest = std::max(widest, size);
        rows_total += size;
    }
    // Three requests of three tokens each consume two tokens apiece (the third
    // one ends the request), and the first two of them shared those steps.
    REQUIRE(widest == 2U);
    REQUIRE(rows_total == 6U);
    REQUIRE(scheduler.outstanding() == 0U);
    REQUIRE(scheduler.batched_steps() >= 1U);
}

TEST_CASE("Inkling2 batching streams on the caller thread and cancels only the refusing request") {
    FakeSlots runtime(2);
    BatchLimits limits{};
    limits.context = 64;
    limits.slots = 2;
    runtime.set_delay(std::chrono::milliseconds(10));
    BatchScheduler<FakeSlots> scheduler(runtime, limits);

    std::string error;
    auto stop_early = scheduler.submit(tokens({5U, 6U}), options_for(8), presentation(), error);
    auto run_out = scheduler.submit(tokens({7U, 8U}), options_for(8), presentation(), error);
    REQUIRE(stop_early != nullptr);
    REQUIRE(run_out != nullptr);

    const auto caller = std::this_thread::get_id();
    std::atomic<bool> wrong_thread{false};
    std::atomic<int> pieces{0};
    const TokenStreamCallback refusing = [&](std::uint32_t, std::string_view) {
        if (std::this_thread::get_id() != caller) wrong_thread.store(true);
        return ++pieces < 2;
    };
    const auto stopped = scheduler.pump(stop_early, refusing);
    REQUIRE(!wrong_thread.load());
    REQUIRE(stopped.stopped);
    REQUIRE(pieces.load() == 2);

    std::atomic<int> other_pieces{0};
    const TokenStreamCallback counting = [&](std::uint32_t, std::string_view) {
        if (std::this_thread::get_id() != caller) wrong_thread.store(true);
        ++other_pieces;
        return true;
    };
    const auto finished = scheduler.pump(run_out, counting);
    REQUIRE(!wrong_thread.load());
    REQUIRE(finished.errors.empty());
    REQUIRE(finished.generated_token_ids.size() == 8U);
    // One piece per token except the frames the presentation suppresses, and
    // every delivered piece is one byte of the final text.
    REQUIRE(other_pieces.load() >= 1);
    REQUIRE(other_pieces.load() <= 8);
    REQUIRE(finished.text.size() == static_cast<std::size_t>(other_pieces.load()));
    REQUIRE(scheduler.outstanding() == 0U);
}

TEST_CASE("Inkling2 batching reuses an exact extension and the prompt snapshot per slot") {
    FakeSlots runtime(1);
    BatchLimits limits{};
    limits.context = 64;
    limits.slots = 1;
    limits.snapshot_bytes_per_slot = 4096U;
    BatchScheduler<FakeSlots> scheduler(runtime, limits);

    std::string error;
    const TokenStreamCallback stream = [](std::uint32_t, std::string_view) { return true; };

    const auto first_prompt = tokens({1U, 2U, 3U});
    auto first = scheduler.submit(first_prompt, options_for(4), presentation(), error);
    REQUIRE(first != nullptr);
    const auto first_result = scheduler.pump(first, stream);
    REQUIRE(first_result.errors.empty());
    REQUIRE(first_result.metrics.reused_prompt_tokens.has_value());
    REQUIRE(*first_result.metrics.reused_prompt_tokens == 0U);
    REQUIRE(runtime.resets() >= 1);

    // A prompt that replays the first prompt and then diverges is not an
    // extension of what the slot consumed, so it restarts from that prompt's
    // snapshot instead of prefilling all of it.
    auto diverging = first_prompt;
    diverging.push_back(11U);
    const int resets_before = runtime.resets();
    auto second = scheduler.submit(diverging, options_for(2), presentation(), error);
    REQUIRE(second != nullptr);
    const auto second_result = scheduler.pump(second, stream);
    REQUIRE(second_result.errors.empty());
    REQUIRE(*second_result.metrics.reused_prompt_tokens == first_prompt.size());
    REQUIRE(second_result.metrics.prefill_tokens == 1U);
    REQUIRE(runtime.restores() >= 1);
    REQUIRE(runtime.resets() == resets_before);

    // The next prompt is everything the slot consumed plus one more token, so
    // the live sequence is kept and only that token is prefilled. The last
    // generated token was never consumed -- generate_sequence() and the
    // scheduler both stop before appending it -- so it is not part of the
    // sequence the slot holds.
    auto extension = diverging;
    const auto consumed_generated = second_result.generated_token_ids.empty()
                                        ? std::vector<std::uint32_t>{}
                                        : std::vector<std::uint32_t>(
                                              second_result.generated_token_ids.begin(),
                                              std::prev(second_result.generated_token_ids.end()));
    extension.insert(extension.end(), consumed_generated.begin(), consumed_generated.end());
    extension.push_back(9U);
    const int restores_before = runtime.restores();
    auto third = scheduler.submit(extension, options_for(2), presentation(), error);
    REQUIRE(third != nullptr);
    const auto third_result = scheduler.pump(third, stream);
    REQUIRE(third_result.errors.empty());
    REQUIRE(*third_result.metrics.reused_prompt_tokens == diverging.size() + consumed_generated.size());
    REQUIRE(third_result.metrics.prefill_tokens == 1U);
    REQUIRE(third_result.metrics.incremental_kv_continuation.has_value());
    REQUIRE(*third_result.metrics.incremental_kv_continuation);
    REQUIRE(runtime.restores() == restores_before);
}

TEST_CASE("Inkling2 batching prefills a prompt in slices, one per iteration") {
    const TokenStreamCallback stream = [](std::uint32_t, std::string_view) { return true; };
    const auto prompt = tokens({1U, 2U, 3U, 4U, 5U, 6U});

    // Alone on the device: one append of the whole prompt, whatever the slice.
    {
        FakeSlots runtime(2);
        BatchLimits limits{};
        limits.context = 64;
        limits.slots = 2;
        limits.prefill_slice_tokens = 2;
        BatchScheduler<FakeSlots> scheduler(runtime, limits);
        std::string error;
        auto alone = scheduler.submit(prompt, options_for(1), presentation(), error);
        REQUIRE(alone != nullptr);
        scheduler.pump(alone, stream);
        const auto appends = runtime.appends();
        REQUIRE(appends.size() == 1U);
        REQUIRE(appends.front().second == prompt.size());
    }

    // Shared device: three append calls of two tokens for the six-token prompt.
    std::vector<std::uint32_t> sliced_tokens;
    {
        FakeSlots runtime(2);
        BatchLimits limits{};
        limits.context = 64;
        limits.slots = 2;
        limits.prefill_slice_tokens = 2;
        BatchScheduler<FakeSlots> scheduler(runtime, limits);
        std::string error;
        // The short request goes in first and takes the first slot, so the long
        // one is never alone while it prefills: that is what makes the slice
        // decision deterministic here.
        auto short_request = scheduler.submit(tokens({2U, 3U}), options_for(3), presentation(), error);
        auto long_request = scheduler.submit(prompt, options_for(3), presentation(), error);
        REQUIRE(short_request != nullptr);
        REQUIRE(long_request != nullptr);
        sliced_tokens = scheduler.pump(long_request, stream).generated_token_ids;
        scheduler.pump(short_request, stream);
        const auto appends = runtime.appends();
        // The long request was sharing the device when its prefill started, so it
        // arrived in slices of at most two tokens.
        std::size_t long_calls = 0;
        std::size_t long_tokens = 0;
        for (const auto& [slot, size] : appends) {
            REQUIRE(size >= 1U);
            REQUIRE(size <= 2U);
            ++long_calls;
            long_tokens += size;
        }
        (void)long_calls;
        REQUIRE(long_calls >= 3U);
        REQUIRE(long_tokens == prompt.size() + 2U);
    }

    // Unsliced: one append call, and the same generation.
    {
        FakeSlots runtime(1);
        BatchLimits limits{};
        limits.context = 64;
        limits.slots = 1;
        limits.prefill_slice_tokens = 0;
        BatchScheduler<FakeSlots> scheduler(runtime, limits);
        std::string error;
        auto request = scheduler.submit(prompt, options_for(3), presentation(), error);
        REQUIRE(request != nullptr);
        const auto whole_tokens = scheduler.pump(request, stream).generated_token_ids;
        const auto appends = runtime.appends();
        REQUIRE(appends.size() == 1U);
        REQUIRE(appends.front().second == prompt.size());
        REQUIRE(whole_tokens == sliced_tokens);
    }
}
