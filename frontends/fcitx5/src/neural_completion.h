#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

namespace kotoha {

enum class NeuralCompletionStatus {
    Pending,
    Ready,
    Failed,
    Superseded,
    Consumed,
};

enum class NeuralCompletionTake {
    Pending,
    Ready,
    Failed,
    Superseded,
    Consumed,
    Timeout,
};

struct NeuralCompletionResult {
    NeuralCompletionTake taken = NeuralCompletionTake::Pending;
    std::string surface;

    bool ready() const { return taken == NeuralCompletionTake::Ready; }
};

/// Shared state for one prepared neural request. The worker publishes into
/// this object before queuing the UI callback, so a commit that wins the event
/// loop race can still consume exactly that worker result. A result can be
/// consumed only once; superseded or failed requests can never be resurrected
/// by a late worker reply.
class NeuralCompletion {
public:
    explicit NeuralCompletion(uint64_t revision) : revision_(revision) {}

    NeuralCompletion(const NeuralCompletion &) = delete;
    NeuralCompletion &operator=(const NeuralCompletion &) = delete;

    uint64_t revision() const { return revision_; }

    void publishReady(std::string surface) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (status_ != NeuralCompletionStatus::Pending) {
                return;
            }
            surface_ = std::move(surface);
            status_ = NeuralCompletionStatus::Ready;
        }
        changed_.notify_all();
    }

    void publishFailed() { publishTerminal(NeuralCompletionStatus::Failed); }
    void supersede() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (status_ == NeuralCompletionStatus::Pending ||
                status_ == NeuralCompletionStatus::Ready) {
                status_ = NeuralCompletionStatus::Superseded;
            } else {
                return;
            }
        }
        changed_.notify_all();
    }

    NeuralCompletionStatus status() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return status_;
    }

    NeuralCompletionResult consumeReady() {
        std::lock_guard<std::mutex> lock(mutex_);
        return consumeReadyLocked();
    }

    /// Waits only on this completion object's condition variable. In
    /// particular this never enters llama.cpp nor takes the model mutex.
    NeuralCompletionResult consumeReadyFor(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (status_ == NeuralCompletionStatus::Pending) {
            changed_.wait_for(lock, timeout, [this] {
                return status_ != NeuralCompletionStatus::Pending;
            });
        }
        if (status_ == NeuralCompletionStatus::Pending) {
            return {NeuralCompletionTake::Timeout, {}};
        }
        return consumeReadyLocked();
    }

private:
    void publishTerminal(NeuralCompletionStatus terminal) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (status_ != NeuralCompletionStatus::Pending) {
                return;
            }
            status_ = terminal;
        }
        changed_.notify_all();
    }

    NeuralCompletionResult consumeReadyLocked() {
        if (status_ != NeuralCompletionStatus::Ready) {
            return {takeFor(status_), {}};
        }
        status_ = NeuralCompletionStatus::Consumed;
        return {NeuralCompletionTake::Ready, std::move(surface_)};
    }

    static NeuralCompletionTake takeFor(NeuralCompletionStatus status) {
        switch (status) {
        case NeuralCompletionStatus::Ready:
            return NeuralCompletionTake::Ready;
        case NeuralCompletionStatus::Failed:
            return NeuralCompletionTake::Failed;
        case NeuralCompletionStatus::Superseded:
            return NeuralCompletionTake::Superseded;
        case NeuralCompletionStatus::Consumed:
            return NeuralCompletionTake::Consumed;
        case NeuralCompletionStatus::Pending:
            return NeuralCompletionTake::Pending;
        }
        return NeuralCompletionTake::Pending;
    }

    const uint64_t revision_;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    NeuralCompletionStatus status_ = NeuralCompletionStatus::Pending;
    std::string surface_;
};

using NeuralCompletionPtr = std::shared_ptr<NeuralCompletion>;

enum class NeuralCommitPolicy {
    Skip,
    ReadyOnly,
    BoundedWait,
};

/// Owns the completion object currently valid for one input-context state.
/// Callback application additionally requires object identity, so a queued
/// callback from an older job cannot cross into a newer composition or another
/// session even if their numeric request IDs happen to match.
class NeuralCompletionResolver {
public:
    void arm(NeuralCompletionPtr completion) {
        if (active_ && active_ != completion) {
            active_->supersede();
        }
        active_ = std::move(completion);
    }

    void invalidate() {
        if (active_) {
            active_->supersede();
            active_.reset();
        }
    }

    bool active(const NeuralCompletionPtr &completion) const { return active_ == completion; }
    NeuralCompletionPtr active() const { return active_; }

    /// Consumes a ready result for a commit. BoundedWait is capped by the
    /// caller-provided duration and remains independent of the model lock.
    template <typename Apply>
    bool applyForCommit(NeuralCommitPolicy policy, std::chrono::milliseconds boundedWait,
                        Apply &&apply) {
        const auto completion = active_;
        if (!completion || policy == NeuralCommitPolicy::Skip) {
            return false;
        }
        auto result = policy == NeuralCommitPolicy::BoundedWait
                          ? completion->consumeReadyFor(boundedWait)
                          : completion->consumeReady();
        if (!result.ready()) {
            return false;
        }
        clearIfActive(completion);
        return apply(completion->revision(), result.surface);
    }

    /// Consumes the result for the event-loop callback. If a commit already
    /// consumed it, or the state's job moved on, this is a no-op.
    template <typename Apply>
    bool applyFromCallback(const NeuralCompletionPtr &completion, Apply &&apply) {
        if (!completion || !active(completion)) {
            return false;
        }
        auto result = completion->consumeReady();
        if (!result.ready()) {
            return false;
        }
        clearIfActive(completion);
        return apply(completion->revision(), result.surface);
    }

private:
    void clearIfActive(const NeuralCompletionPtr &completion) {
        if (active_ == completion) {
            active_.reset();
        }
    }

    NeuralCompletionPtr active_;
};

} // namespace kotoha
