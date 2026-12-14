#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace kotoha {

/// Small single-worker timer queue used for debounced IME updates. The newest
/// job never cancels an older one by itself; callers attach a generation and
/// discard stale callbacks on the main thread. This keeps the scheduler
/// independent from fcitx objects and cheap to unit-test.
class DelayedCallbackScheduler {
public:
    DelayedCallbackScheduler() : worker_([this] { run(); }) {}
    ~DelayedCallbackScheduler() { stop(); }

    DelayedCallbackScheduler(const DelayedCallbackScheduler &) = delete;
    DelayedCallbackScheduler &operator=(const DelayedCallbackScheduler &) = delete;

    void schedule(std::chrono::milliseconds delay, std::function<void()> callback) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopping_) {
                return;
            }
            jobs_.push_back(Job{
                Clock::now() + delay,
                next_sequence_++,
                std::move(callback),
            });
        }
        wake_.notify_one();
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopping_) {
                return;
            }
            stopping_ = true;
            jobs_.clear();
        }
        wake_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

private:
    using Clock = std::chrono::steady_clock;

    struct Job {
        Clock::time_point due;
        uint64_t sequence;
        std::function<void()> callback;
    };

    void run() {
        for (;;) {
            std::function<void()> callback;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                for (;;) {
                    if (stopping_) {
                        return;
                    }
                    if (jobs_.empty()) {
                        wake_.wait(lock);
                        continue;
                    }
                    auto next = std::min_element(jobs_.begin(), jobs_.end(),
                                                 [](const Job &left, const Job &right) {
                                                     if (left.due != right.due) {
                                                         return left.due < right.due;
                                                     }
                                                     return left.sequence < right.sequence;
                                                 });
                    const auto now = Clock::now();
                    const auto due = next->due;
                    if (due > now) {
                        wake_.wait_until(lock, due);
                        continue;
                    }
                    callback = std::move(next->callback);
                    jobs_.erase(next);
                    break;
                }
            }
            try {
                callback();
            } catch (...) {
                // A UI callback must never kill the scheduler thread.
            }
        }
    }

    std::mutex mutex_;
    std::condition_variable wake_;
    std::vector<Job> jobs_;
    uint64_t next_sequence_ = 1;
    bool stopping_ = false;
    std::thread worker_;
};

} // namespace kotoha
