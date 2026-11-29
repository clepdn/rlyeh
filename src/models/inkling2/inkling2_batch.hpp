#pragma once

// Continuous batching for the Inkling 2 executor: an admission queue, one
// generation thread, the slot table and per-request streaming.
//
// The runtime is duck-typed on the slot API of Inkling2Runtime -- slots(),
// reset(slot), append(slot, tokens), decode_batch(rows, tokens), logits(slot),
// position(slot) and the per-slot sequence_state_bytes/save_sequence/
// restore_sequence -- so tests/test_inkling2_batch_host.cpp runs every
// scheduling decision against a fake runtime with no GPU.
//
// One iteration of the generation thread:
//   1. admit queued requests into free slots,
//   2. prefill at most one admitted request (the whole prompt; the runtime
//      chunks it), then
//   3. sample and stream one token for every slot whose logits are fresh,
//   4. run ONE batched decode step for every slot that has a token to consume,
//   5. retire the requests that finished and free their slots.
// A request therefore advances one token per iteration, and the tokens of
// different requests travel through one device step: the attention launches and
// the expert reads are shared, which is the only reason to batch.
//
// Streaming stays per request and on the request's OWN thread: the worker
// pushes the pieces a request produces into that request's queue, and pump()
// replays them through the caller's on_token on the caller's thread. A token
// callback therefore never runs on the generation thread, and a slow or
// disconnected client cannot stall the batch -- a false return from on_token
// cancels that one request.

#include "inkling2_sequence.hpp"

#include "strata/engine/chat_protocol.hpp"
#include "strata/engine/model_executor.hpp"
#include "strata/engine/runtime_support.hpp"
#include "strata/engine/sampling.hpp"
#include "strata/platform/result.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strata::inkling2 {

// What one batched server runtime may do.
struct BatchLimits {
    // Tokens per slot: the runtime's context.
    std::uint32_t context{};
    // Sequences the runtime holds; one slot serves one request at a time.
    int slots{1};
    // Requests allowed to wait for a slot. Beyond this submit() refuses, which
    // the server reports as overload instead of letting the queue grow.
    std::size_t queue_limit{64};
    // Host budget for one slot's prompt-boundary snapshot; 0 disables them.
    std::size_t snapshot_bytes_per_slot{};
    // Exact-extension prompt reuse per slot (the executor's
    // enable_incremental_kv_continuation).
    bool continuation{true};
    // Tokens of a prompt prefilled per scheduler iteration *when the device is
    // shared*; a request that is alone when its prefill starts always takes the
    // whole prompt in the runtime's own pages, so a single client keeps the
    // single-sequence prefill speed and chunking. Slicing lets the requests that
    // are already decoding keep their one token per iteration while a long prompt
    // streams in, at the cost of a different prefill chunking (and therefore
    // different low bits) -- the same caveat as --prefill-page-tokens. 0 disables
    // slicing entirely.
    std::uint32_t prefill_slice_tokens{256};
};

template <class Runtime>
class BatchScheduler {
public:
    // One accepted request. The owner is the caller; the scheduler generates
    // its tokens and streams the pieces into it.
    class Ticket {
    public:
        Ticket() = default;
        Ticket(const Ticket&) = delete;
        Ticket& operator=(const Ticket&) = delete;
        ~Ticket() = default;

        // Asks the generation thread to stop after the token it is on.
        void cancel() noexcept { cancelled_.store(true, std::memory_order_relaxed); }
        [[nodiscard]] bool cancelled() const noexcept { return cancelled_.load(std::memory_order_relaxed); }

        // The text pieces produced so far, for a caller that wants to look
        // without pumping. Used by the host tests.
        [[nodiscard]] std::size_t pending_pieces() const {
            const std::lock_guard lock(mutex_);
            return pieces_.size();
        }

    private:
        friend class BatchScheduler;
        using Clock = std::chrono::steady_clock;
        struct Piece {
            std::uint32_t token{};
            std::string text;
        };

        // Generate one token. Returns true when the request continues and
        // `pending` must be consumed by the next batched step.
        bool next_token(Runtime& runtime, int slot);

        void push(std::uint32_t token, std::string_view text) {
            bool wake = false;
            {
                const std::lock_guard lock(mutex_);
                pieces_.push_back(Piece{token, std::string(text)});
                wake = true;
            }
            if (wake) ready_.notify_all();
        }
        // Every piece has been pushed; the request is over.
        void publish() {
            {
                const std::lock_guard lock(mutex_);
                finished_ = true;
            }
            ready_.notify_all();
        }

        // The request's input.
        std::vector<std::uint32_t> prompt;
        GenerationOptions options;
        SequencePresentation presentation;
        bool admitted_started{};
        Clock::time_point prefill_started{};
        Clock::time_point decode_started{};
        // Sampling state, exactly generate_sequence()'s.
        std::unique_ptr<StopSequenceBuffer> output;
        std::mt19937_64 random;
        std::vector<std::uint32_t> counts;
        bool thinking{};
        std::uint32_t pending{};
        // What the caller gets back.
        GenerationResult result;
        // Streaming and cancellation.
        mutable std::mutex mutex_;
        std::condition_variable ready_;
        std::deque<Piece> pieces_;
        bool finished_{};
        std::atomic<bool> cancelled_{};
    };

    using TicketPtr = std::shared_ptr<Ticket>;

    BatchScheduler(Runtime& runtime, BatchLimits limits)
        : runtime_(runtime), limits_(limits) {
        slots_.resize(static_cast<std::size_t>(std::max(1, limits_.slots)));
        for (auto& slot : slots_) slot.snapshot = PromptSnapshot(limits_.snapshot_bytes_per_slot);
        worker_ = std::thread([this] { run(); });
    }

    ~BatchScheduler() { shutdown(); }

    BatchScheduler(const BatchScheduler&) = delete;
    BatchScheduler& operator=(const BatchScheduler&) = delete;

    // Stops the generation thread after the request it is on. Requests still in
    // the queue are failed with an error, and the caller threads' pump() calls
    // return.
    void shutdown() {
        {
            const std::lock_guard lock(mutex_);
            if (stopping_) return;
            stopping_ = true;
            for (auto& ticket : queued_) {
                ticket->result.errors.push_back("Inkling 2: the server is shutting down");
                ticket->publish();
            }
            queued_.clear();
        }
        wake_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    // Accepts one rendered prompt. Returns nullptr and sets `error` when the
    // queue is full, the prompt cannot fit a slot, or the scheduler stopped.
    [[nodiscard]] TicketPtr submit(std::vector<std::uint32_t> prompt, GenerationOptions options,
                                   SequencePresentation presentation, std::string& error) {
        if (prompt.empty()) {
            error = "Inkling 2: the prompt is empty";
            return nullptr;
        }
        if (prompt.size() + options.maximum_new_tokens > limits_.context) {
            error = "Inkling 2: prompt and requested generation do not fit the context";
            return nullptr;
        }
        auto ticket = std::make_shared<Ticket>();
        ticket->prompt = std::move(prompt);
        ticket->options = std::move(options);
        ticket->presentation = std::move(presentation);
        ticket->random.seed(ticket->options.sampling.seed);
        ticket->counts.assign(ticket->presentation.vocabulary, 0U);
        ticket->result.prompt_token_ids = ticket->prompt;
        ticket->result.metrics.prompt_tokens = ticket->prompt.size();
        {
            const std::lock_guard lock(mutex_);
            if (stopping_) {
                error = "Inkling 2: the server is shutting down";
                return nullptr;
            }
            if (queued_.size() >= limits_.queue_limit) {
                error = "Inkling 2: the request queue is full";
                return nullptr;
            }
            queued_.push_back(ticket);
            outstanding_.fetch_add(1, std::memory_order_relaxed);
        }
        wake_.notify_all();
        return ticket;
    }

    // Blocks this thread until the request finishes, delivering its text pieces
    // to on_token here. A false return from on_token cancels the request, which
    // is what a disconnected client means.
    GenerationResult pump(const TicketPtr& ticket, const TokenStreamCallback& on_token) {
        for (;;) {
            std::deque<typename Ticket::Piece> ready;
            bool finished = false;
            {
                std::unique_lock lock(ticket->mutex_);
                ticket->ready_.wait(lock, [&] { return !ticket->pieces_.empty() || ticket->finished_; });
                ready.swap(ticket->pieces_);
                finished = ticket->finished_;
            }
            for (auto& piece : ready) {
                if (ticket->cancelled()) break;
                if (on_token && !on_token(piece.token, piece.text)) {
                    ticket->cancel();
                    break;
                }
            }
            if (finished) {
                // publish() happens after the last piece, so nothing can arrive
                // now; whatever is left was dropped by a cancellation.
                const std::lock_guard lock(ticket->mutex_);
                ticket->pieces_.clear();
                return ticket->result;
            }
        }
    }

    // Requests between submit() and the end of their generation.
    [[nodiscard]] std::size_t outstanding() const {
        return outstanding_.load(std::memory_order_relaxed);
    }

    // Batched steps with more than one row, for the host tests and the logs.
    [[nodiscard]] std::uint64_t batched_steps() const {
        return batched_steps_.load(std::memory_order_relaxed);
    }

private:
    struct Slot {
        enum class Phase { Idle, Prefill, Sample, Consume, Done };
        TicketPtr ticket;
        Phase phase{Phase::Idle};
        SequenceLedger ledger;
        PromptSnapshot snapshot;
        // Prefill progress: the reuse decision is made once, then the prompt is
        // appended in slices across iterations.
        bool prefill_started{};
        std::size_t prefill_offset{};
        std::size_t prefill_reused{};
        // Tokens appended per iteration for this request's prefill; 0 appends the
        // whole prompt. Decided once, when the prefill starts, from whether the
        // device is being shared at that moment: a lone request prefills exactly
        // as it did before batching, a shared one streams in slices.
        std::size_t prefill_slice{};
    };

    bool busy() const {
        for (const auto& slot : slots_) if (slot.ticket) return true;
        return false;
    }

    void run() {
        std::unique_lock lock(mutex_);
        for (;;) {
            wake_.wait(lock, [&] { return stopping_ || !queued_.empty() || busy(); });
            if (stopping_ && queued_.empty() && !busy()) return;
            admit();
            lock.unlock();
            step();
            lock.lock();
        }
    }

    // Moves queued requests into free slots. Called with the lock held.
    void admit() {
        for (auto& slot : slots_) {
            if (queued_.empty()) return;
            if (slot.ticket) continue;
            auto ticket = std::move(queued_.front());
            queued_.pop_front();
            if (ticket->cancelled()) {
                ticket->result.stopped = true;
                ticket->publish();
                outstanding_.fetch_sub(1, std::memory_order_relaxed);
                continue;
            }
            slot.ticket = std::move(ticket);
            slot.phase = Slot::Phase::Prefill;
            slot.prefill_started = false;
            slot.prefill_offset = 0U;
            slot.prefill_reused = 0U;
            slot.prefill_slice = 0U;
        }
    }

    void step() {
        // One prefill slice per iteration: a prompt streams in page by page while
        // the requests that are already decoding keep their token per iteration.
        for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
            if (slots_[static_cast<std::size_t>(i)].phase != Slot::Phase::Prefill) continue;
            prefill(i);
            break;
        }
        // Abandon cancelled requests before spending a step on them.
        for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
            auto& slot = slots_[static_cast<std::size_t>(i)];
            if (slot.ticket && slot.ticket->cancelled()) {
                slot.ticket->result.stopped = true;
                retire(i, true);
            }
        }
        // One token per request whose logits are fresh.
        for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
            auto& slot = slots_[static_cast<std::size_t>(i)];
            if (slot.phase != Slot::Phase::Sample || !slot.ticket) continue;
            if (slot.ticket->next_token(runtime_, i)) {
                // The token it just drew has to be consumed by the next batched
                // step before the slot can sample again.
                slot.phase = Slot::Phase::Consume;
            } else {
                retire(i, slot.ticket->cancelled());
            }
        }
        // The batched step: every slot that has a token to consume, one row each.
        std::vector<int> rows;
        std::vector<std::uint32_t> tokens;
        for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
            auto& slot = slots_[static_cast<std::size_t>(i)];
            if (slot.phase != Slot::Phase::Consume || !slot.ticket) continue;
            rows.push_back(i);
            tokens.push_back(slot.ticket->pending);
        }
        if (!rows.empty()) {
            const auto checked = runtime_.decode_batch(rows, tokens);
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const int row = rows[i];
                auto& slot = slots_[static_cast<std::size_t>(row)];
                if (!slot.ticket) continue;
                if (!checked.ok()) {
                    slot.ticket->result.errors.push_back(checked.errors.empty()
                                                             ? std::string("Inkling 2: batched decode failed")
                                                             : checked.errors.front());
                    // The slot's state is unknown now: never reuse it.
                    slot.ledger.invalidate();
                    slot.snapshot.clear();
                    retire(row, false);
                    continue;
                }
                slot.ledger.extend(tokens[i]);
                slot.phase = Slot::Phase::Sample;
            }
            if (checked.ok() && rows.size() > 1) batched_steps_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // One slice of an admitted request's prefill. The first call decides what may
    // be reused (the slot's live sequence, then its prompt snapshot), then every
    // call appends at most prefill_slice_tokens; the request starts sampling once
    // the whole prompt is consumed.
    void prefill(int index) {
        auto& slot = slots_[static_cast<std::size_t>(index)];
        if (!slot.ticket) return;
        auto& ticket = *slot.ticket;
        if (!slot.prefill_started) {
            slot.prefill_started = true;
            ticket.prefill_started = Ticket::Clock::now();
            // Alone on the device, prefill the whole prompt in the runtime's own
            // pages: that is the speed (and the chunking, hence the numerics) of
            // the single-sequence path. Sharing it, slice the prompt so the other
            // requests keep their one token per iteration.
            bool shared = false;
            for (int i = 0; i < static_cast<int>(slots_.size()) && !shared; ++i) {
                if (i == index) continue;
                const auto& other = slots_[static_cast<std::size_t>(i)];
                shared = other.ticket != nullptr;
            }
            slot.prefill_slice = shared ? static_cast<std::size_t>(limits_.prefill_slice_tokens) : 0U;
            std::size_t reused = 0;
            if (limits_.continuation) reused = slot.ledger.prefill_offset(ticket.prompt);
            ValidationResult checked;
            if (reused == 0U) {
                if (limits_.continuation) reused = slot.snapshot.reusable(ticket.prompt);
                if (reused == 0U || !slot.snapshot.restore_slot(runtime_, index)) {
                    reused = 0U;
                    slot.snapshot.clear();
                    slot.ledger.invalidate();
                    checked = runtime_.reset(index);
                }
            }
            if (!checked.ok()) {
                slot.ledger.invalidate();
                slot.snapshot.clear();
                ticket.result.errors = std::move(checked.errors);
                retire(index, false);
                return;
            }
            slot.prefill_reused = reused;
            slot.prefill_offset = reused;
            ticket.result.metrics.reused_prompt_tokens = reused;
            ticket.result.metrics.incremental_kv_continuation = reused != 0U;
        }
        const std::size_t remaining = ticket.prompt.size() - slot.prefill_offset;
        const std::size_t slice = slot.prefill_slice == 0U
                                      ? remaining
                                      : std::min<std::size_t>(remaining, slot.prefill_slice);
        std::string error;
        const auto checked = runtime_.append(index, std::span(ticket.prompt).subspan(slot.prefill_offset, slice));
        if (!checked.ok()) {
            slot.ledger.invalidate();
            slot.snapshot.clear();
            ticket.result.errors = std::move(checked.errors);
            retire(index, false);
            return;
        }
        slot.prefill_offset += slice;
        if (slot.prefill_offset < ticket.prompt.size()) return;  // more slices
        slot.ledger.restart(ticket.prompt);
        ticket.result.metrics.prefill_tokens = ticket.prompt.size() - slot.prefill_reused;
        ticket.result.metrics.prefill_seconds =
            std::chrono::duration<double>(Ticket::Clock::now() - ticket.prefill_started).count();
        // The end of this request's prompt is the boundary worth keeping.
        slot.snapshot.capture_slot(runtime_, index, ticket.prompt);
        ticket.decode_started = Ticket::Clock::now();
        ticket.output = std::make_unique<StopSequenceBuffer>(ticket.options.stop);
        if (ticket.options.maximum_new_tokens == 0) {
            // Mirror generate_sequence(): a zero budget returns the prompt's
            // metrics and generates nothing.
            retire(index, false);
            return;
        }
        slot.phase = Slot::Phase::Sample;
    }

    // Finish a request and free its slot. The slot keeps its ledger and
    // snapshot, because the next request on it may extend this one.
    void retire(int index, bool was_cancelled) {
        auto& slot = slots_[static_cast<std::size_t>(index)];
        if (!slot.ticket) {
            slot.phase = Slot::Phase::Idle;
            return;
        }
        auto& ticket = *slot.ticket;
        if (ticket.output) {
            ticket.output->finish([&ticket](std::uint32_t token, std::string_view text) {
                ticket.push(token, text);
                return !ticket.cancelled();
            });
            ticket.result.text = ticket.output->text();
            ticket.result.stopped = ticket.result.stopped || ticket.output->stopped();
        }
        if (was_cancelled) ticket.result.stopped = true;
        ticket.result.metrics.decode_tokens = ticket.result.generated_token_ids.size();
        if (ticket.decode_started.time_since_epoch().count() != 0) {
            ticket.result.metrics.decode_seconds =
                std::chrono::duration<double>(Ticket::Clock::now() - ticket.decode_started).count();
        }
        // Counted as finished before publish(), so a pump() that returns has
        // also left outstanding() consistent.
        outstanding_.fetch_sub(1, std::memory_order_relaxed);
        ticket.publish();
        slot.ticket.reset();
        slot.phase = Slot::Phase::Idle;
    }

    Runtime& runtime_;
    const BatchLimits limits_;
    std::vector<Slot> slots_;
    std::thread worker_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<TicketPtr> queued_;
    bool stopping_{};
    std::atomic<std::size_t> outstanding_{};
    std::atomic<std::uint64_t> batched_steps_{};
};

// The per-token step, moved out of generate_sequence()'s loop: sample from the
// fresh logits, then apply the presentation, the stop sequences and the frame
// suppression exactly as the single-sequence loop does.
template <class Runtime>
bool BatchScheduler<Runtime>::Ticket::next_token(Runtime& runtime, int slot) {
    const auto logits = runtime.logits(slot);
    auto sampled = sample_logits(logits, options.sampling, {counts, result.generated_token_ids}, random);
    if (!sampled.ok()) {
        result.errors = std::move(sampled.errors);
        return false;
    }
    const auto token = sampled.token;
    if (std::find(presentation.end_turn_tokens.begin(), presentation.end_turn_tokens.end(), token) !=
        presentation.end_turn_tokens.end()) {
        result.stopped = true;
        return false;
    }
    ++counts[token];
    result.generated_token_ids.push_back(token);
    if (options.sampling.return_logprobs) result.logprobs.push_back(std::move(sampled));
    const auto id = static_cast<std::int32_t>(token);
    if (presentation.keep_frames ||
        (id != presentation.model_tag && id != presentation.text_tag &&
         (id != presentation.end_tag || thinking))) {
        auto piece = presentation.decode(token);
        if (!piece.ok()) {
            result.errors = std::move(piece.errors);
            return false;
        }
        output->append(token, piece.value, [this](std::uint32_t streamed, std::string_view text) {
            push(streamed, text);
            return !cancelled();
        });
    }
    if (id == presentation.thinking_tag) thinking = true;
    if (id == presentation.end_tag) thinking = false;
    if (output->stopped() || output->cancelled()) {
        result.stopped = true;
        return false;
    }
    if (result.generated_token_ids.size() >= options.maximum_new_tokens) return false;
    pending = token;
    return true;
}

}  // namespace strata::inkling2
