#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

#include "neural_completion.h"

namespace {
using namespace std::chrono_literals;

bool fail(const std::string &message) {
    std::cerr << "FAIL: " << message << '\n';
    return false;
}

struct ApplyLog {
    int calls = 0;
    uint64_t revision = 0;
    std::string surface;
    bool result = true;

    auto callback() {
        return [this](uint64_t revision, const std::string &surface) {
            ++calls;
            this->revision = revision;
            this->surface = surface;
            return result;
        };
    }
};

long long millisSince(const std::chrono::steady_clock::time_point &start) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - start)
        .count();
}
} // namespace

int main() {
    using kotoha::NeuralCommitPolicy;
    using kotoha::NeuralCompletion;
    using kotoha::NeuralCompletionResolver;
    using kotoha::NeuralCompletionStatus;
    using kotoha::NeuralCompletionTake;

    bool ok = true;

    // A completed worker result is available before the UI callback and can be
    // consumed by the commit path exactly once.
    {
        auto completion = std::make_shared<NeuralCompletion>(41);
        NeuralCompletionResolver resolver;
        resolver.arm(completion);
        completion->publishReady("今日は雨");
        ApplyLog commitApply;
        const auto started = std::chrono::steady_clock::now();
        ok &= resolver.applyForCommit(NeuralCommitPolicy::BoundedWait, 15ms,
                                      commitApply.callback()) ||
              fail("ready completion was not used by commit");
        ok &= millisSince(started) < 100 || fail("ready completion unexpectedly blocked commit");
        ok &= commitApply.calls == 1 && commitApply.revision == 41 &&
                  commitApply.surface == "今日は雨" ||
              fail("ready completion applied the wrong result");
        ApplyLog callbackApply;
        ok &= !resolver.applyFromCallback(completion, callbackApply.callback()) ||
              fail("main-loop callback applied a consumed result twice");
        ok &= callbackApply.calls == 0 || fail("duplicate callback still reached the FFI");
        ok &= completion->status() == NeuralCompletionStatus::Consumed ||
              fail("consumed completion did not remain terminal");
    }

    // An in-flight worker wakes the bounded commit wait as soon as it publishes.
    {
        auto completion = std::make_shared<NeuralCompletion>(42);
        NeuralCompletionResolver resolver;
        resolver.arm(completion);
        std::thread worker([&] {
            std::this_thread::sleep_for(5ms);
            completion->publishReady("橋で食べる");
        });
        ApplyLog apply;
        const auto started = std::chrono::steady_clock::now();
        ok &= resolver.applyForCommit(NeuralCommitPolicy::BoundedWait, 80ms, apply.callback()) ||
              fail("in-flight completion did not satisfy the bounded wait");
        const auto elapsed = millisSince(started);
        worker.join();
        ok &= elapsed < 200 || fail("in-flight completion wait was not bounded");
        ok &= apply.calls == 1 && apply.revision == 42 && apply.surface == "橋で食べる" ||
              fail("in-flight completion applied the wrong result");
    }

    // A still-running job falls back after the finite timeout and a late reply
    // cannot resurrect the superseded request.
    {
        auto completion = std::make_shared<NeuralCompletion>(43);
        NeuralCompletionResolver resolver;
        resolver.arm(completion);
        ApplyLog apply;
        const auto started = std::chrono::steady_clock::now();
        ok &= !resolver.applyForCommit(NeuralCommitPolicy::BoundedWait, 10ms, apply.callback()) ||
              fail("pending completion did not time out");
        const auto elapsed = millisSince(started);
        ok &= elapsed >= 5 && elapsed < 250 ||
              fail("timeout was not finite and short: " + std::to_string(elapsed));
        ok &= apply.calls == 0 || fail("timeout still applied a result");
        resolver.invalidate();
        completion->publishReady("遅い");
        ok &= completion->status() == NeuralCompletionStatus::Superseded ||
              fail("late publish resurrected a superseded completion");
        ok &= !resolver.applyFromCallback(completion, apply.callback()) ||
              fail("late callback applied after invalidation");
    }

    // Explicit selection and other revisions invalidate the state's slot, so
    // the commit policy does not even spend the bounded wait on them.
    {
        auto completion = std::make_shared<NeuralCompletion>(44);
        NeuralCompletionResolver resolver;
        resolver.arm(completion);
        resolver.invalidate(); // The frontend does this on explicit candidate selection.
        ApplyLog apply;
        const auto started = std::chrono::steady_clock::now();
        ok &= !resolver.applyForCommit(NeuralCommitPolicy::BoundedWait, 15ms, apply.callback()) ||
              fail("explicitly revised completion was applied");
        ok &= millisSince(started) < 100 ||
              fail("explicit selection waited for a stale completion");
        ok &= apply.calls == 0 || fail("explicit selection reached the FFI");
    }

    // Failure is terminal and wakes the waiter without waiting for the whole
    // timeout.
    {
        auto completion = std::make_shared<NeuralCompletion>(45);
        NeuralCompletionResolver resolver;
        resolver.arm(completion);
        std::thread worker([&] {
            std::this_thread::sleep_for(2ms);
            completion->publishFailed();
        });
        ApplyLog apply;
        const auto started = std::chrono::steady_clock::now();
        ok &= !resolver.applyForCommit(NeuralCommitPolicy::BoundedWait, 100ms, apply.callback()) ||
              fail("failed inference was applied");
        const auto elapsed = millisSince(started);
        worker.join();
        ok &= elapsed < 200 || fail("failed inference did not wake the waiter");
        ok &= apply.calls == 0 || fail("failed inference reached the FFI");
    }

    // Arming a newer job in the same state supersedes the older object. Its
    // late callback is identity-mismatched and cannot be applied.
    {
        auto older = std::make_shared<NeuralCompletion>(460);
        auto newer = std::make_shared<NeuralCompletion>(461);
        NeuralCompletionResolver resolver;
        resolver.arm(older);
        resolver.arm(newer);
        ok &= older->status() == NeuralCompletionStatus::Superseded ||
              fail("arming a newer job did not supersede the older completion");
        older->publishReady("古い");
        newer->publishReady("新しい");
        ApplyLog apply;
        ok &= !resolver.applyFromCallback(older, apply.callback()) ||
              fail("older job callback applied after replacement");
        ok &= resolver.applyFromCallback(newer, apply.callback()) ||
              fail("newer job callback did not apply");
        ok &= apply.calls == 1 && apply.revision == 461 && apply.surface == "新しい" ||
              fail("replacement applied the wrong job");
    }

    // Replacing a queued job supersedes its completion and prevents cross-job
    // or cross-session application even if numeric revisions collide.
    {
        auto first = std::make_shared<NeuralCompletion>(46);
        auto second = std::make_shared<NeuralCompletion>(46);
        NeuralCompletionResolver firstState;
        NeuralCompletionResolver secondState;
        firstState.arm(first);
        secondState.arm(second);
        first->publishReady("古い");
        second->publishReady("新しい");
        ApplyLog crossApply;
        ok &= !secondState.applyFromCallback(first, crossApply.callback()) ||
              fail("callback crossed into another state/job");
        ApplyLog apply;
        ok &= secondState.applyFromCallback(second, apply.callback()) ||
              fail("matching callback was rejected");
        ok &= apply.surface == "新しい" || fail("matching callback used the wrong completion");
        firstState.invalidate();
        ok &= first->status() == NeuralCompletionStatus::Superseded ||
              fail("invalidation did not supersede the older completion");
    }

    // ReadyOnly never sleeps: it consumes an already published result and
    // otherwise falls straight back to the lattice commit.
    {
        auto pending = std::make_shared<NeuralCompletion>(47);
        NeuralCompletionResolver resolver;
        resolver.arm(pending);
        ApplyLog apply;
        const auto started = std::chrono::steady_clock::now();
        ok &= !resolver.applyForCommit(NeuralCommitPolicy::ReadyOnly, 15ms, apply.callback()) ||
              fail("ReadyOnly waited for or applied pending work");
        ok &= millisSince(started) < 100 || fail("ReadyOnly policy blocked");
        ok &= apply.calls == 0 || fail("ReadyOnly pending result reached the FFI");
        const auto direct = pending->consumeReadyFor(1ms);
        ok &= direct.taken == NeuralCompletionTake::Timeout ||
              fail("pending consume did not report Timeout");
    }

    if (!ok) {
        return 1;
    }
    std::cout << "neural completion ok\n";
    return 0;
}
