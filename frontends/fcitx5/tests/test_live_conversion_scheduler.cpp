#include <atomic>
#include <chrono>
#include <iostream>
#include <string>
#include <thread>

#include "live_conversion_scheduler.h"

namespace {
using namespace std::chrono_literals;

bool fail(const std::string &message) {
    std::cerr << "FAIL: " << message << '\n';
    return false;
}

bool waitFor(const std::atomic<int> &value, int expected) {
    const auto deadline = std::chrono::steady_clock::now() + 500ms;
    while (std::chrono::steady_clock::now() < deadline) {
        if (value.load(std::memory_order_acquire) == expected) {
            return true;
        }
        std::this_thread::sleep_for(1ms);
    }
    return value.load(std::memory_order_acquire) == expected;
}
} // namespace

int main() {
    bool ok = true;
    std::atomic<int> generation{1};
    std::atomic<int> applied{0};
    std::atomic<int> stale{0};

    {
        kotoha::DelayedCallbackScheduler scheduler;
        scheduler.schedule(20ms, [&] {
            if (generation.load(std::memory_order_acquire) == 1) {
                stale.fetch_add(1, std::memory_order_acq_rel);
            }
        });
        generation.store(2, std::memory_order_release);
        scheduler.schedule(20ms, [&] {
            if (generation.load(std::memory_order_acquire) == 2) {
                applied.fetch_add(1, std::memory_order_acq_rel);
            }
        });

        ok &= waitFor(applied, 1) || fail("current delayed callback did not fire");
        std::this_thread::sleep_for(50ms);
        ok &= stale.load(std::memory_order_acquire) == 0 ||
              fail("stale generation reached the UI");
    }

    // Regression: vector growth while the worker is parked must not leave
    // condition_variable::wait_until reading the original element storage.
    {
        kotoha::DelayedCallbackScheduler scheduler;
        scheduler.schedule(200ms, [] {});
        std::this_thread::sleep_for(5ms);
        for (int i = 0; i < 64; ++i) {
            scheduler.schedule(250ms + std::chrono::milliseconds(i), [] {});
        }
        scheduler.stop();
    }

    // Regression: stop while the worker is parked must not leave wait_until
    // reading element storage invalidated by jobs_.clear().
    {
        kotoha::DelayedCallbackScheduler scheduler;
        scheduler.schedule(200ms, [] {});
        std::this_thread::sleep_for(5ms);
        scheduler.stop();
    }

    // Destructor/stop drops queued work without use-after-free or deadlock.
    {
        kotoha::DelayedCallbackScheduler scheduler;
        scheduler.schedule(500ms, [&] { applied.fetch_add(1, std::memory_order_acq_rel); });
        scheduler.stop();
        scheduler.stop();
    }
    std::this_thread::sleep_for(20ms);
    ok &= applied.load(std::memory_order_acquire) == 1 ||
          fail("stopped scheduler ran a queued callback");

    if (!ok) {
        return 1;
    }
    std::cout << "live conversion scheduler tests passed\n";
    return 0;
}
