#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <fcitx-utils/eventdispatcher.h>
#include <fcitx-utils/trackableobject.h>
#include <fcitx/addonfactory.h>
#include <fcitx/inputcontextproperty.h>
#include <fcitx/inputmethodengine.h>

extern "C" {
#include "kotoha.h"
}

#include "live_conversion_scheduler.h"
#include "neural_completion.h"

namespace fcitx {
class InputContext;
class Instance;
} // namespace fcitx

namespace kotoha {
struct SessionViewData;
}

class KotohaState;
class KotohaAddon;

namespace kotoha {

/// Lifetime bridge to the addon. A worker result is only applied when the
/// addon is still alive, which keeps a scheduled callback from touching a
/// destroyed object during shutdown.
struct AddonLifetime {
    std::atomic<KotohaAddon *> addon{nullptr};
};

/// Owns the FFI engine and the single background thread that runs the
/// speculative verifier, so typing never waits for llama.cpp.
///
/// Jobs are coalesced: at most one request is pending, and a newer request
/// replaces it. A job that is already running cannot be interrupted (llama.cpp
/// is not cancellable), but the session's pending-revision check drops its
/// result once the composition has moved on.
class KotohaEngine {
public:
    KotohaEngine(std::shared_ptr<AddonLifetime> lifetime, fcitx::EventDispatcher &dispatcher);
    ~KotohaEngine();

    KotohaEngine(const KotohaEngine &) = delete;
    KotohaEngine &operator=(const KotohaEngine &) = delete;

    /// The opened FFI engine, or nullptr when the dictionary is unusable.
    ::KotohaEngine *handle() const { return engine_.get(); }
    bool loaded() const { return engine_ != nullptr; }
    /// True when a GGUF model is loaded and the async split is usable.
    bool hasNeural() const { return hasNeural_; }
    /// One-line status for the user when the engine could not be opened.
    const std::string &failure() const { return failure_; }

    /// Queues a prepared request; a pending request is replaced, not stacked.
    /// Returns the per-request completion object owned by the submitting state,
    /// or nullptr when the request cannot be queued.
    kotoha::NeuralCompletionPtr submit(
        fcitx::TrackableObjectReference<fcitx::InputContext> ic, std::string request);
    /// Stops and joins the worker thread. Idempotent.
    void stop();

private:
    void run();

    struct NeuralJob {
        fcitx::TrackableObjectReference<fcitx::InputContext> focus;
        std::string request;
        kotoha::NeuralCompletionPtr completion;
    };

    using EnginePtr = std::unique_ptr<::KotohaEngine, decltype(&kotoha_engine_free)>;

    std::shared_ptr<AddonLifetime> lifetime_;
    fcitx::EventDispatcher &dispatcher_;
    EnginePtr engine_{nullptr, &kotoha_engine_free};
    bool hasNeural_ = false;
    std::string failure_;

    std::mutex mutex_;
    std::condition_variable wake_;
    std::optional<NeuralJob> pending_;
    bool stopping_ = false;
    std::thread thread_;
};

} // namespace kotoha

class KotohaAddon final : public fcitx::InputMethodEngineV2 {
public:
    explicit KotohaAddon(fcitx::Instance *instance);
    ~KotohaAddon() override;

    std::vector<fcitx::InputMethodEntry> listInputMethods() override;
    void keyEvent(const fcitx::InputMethodEntry &entry, fcitx::KeyEvent &keyEvent) override;
    void deactivate(const fcitx::InputMethodEntry &entry, fcitx::InputContextEvent &event) override;
    void reset(const fcitx::InputMethodEntry &entry, fcitx::InputContextEvent &event) override;
    void updateUI(fcitx::InputContext *ic, const kotoha::SessionViewData &view);

    /// Applies a candidate chosen by clicking it in the candidate list.
    void selectCandidate(fcitx::InputContext *ic, size_t index);
    /// Applies a worker result on the main thread; superseded, consumed, and
    /// stale revisions are ignored.
    void applyNeural(fcitx::InputContext *ic, kotoha::NeuralCompletionPtr completion);
    /// Repaints a composition after the live-conversion debounce when the
    /// generation still belongs to the text the user last typed.
    void fireDelayedLiveConversion(fcitx::InputContext *ic, uint64_t generation);
    /// Arms the debounce after a UI-visible composition mutation.
    void scheduleDelayedLiveConversion(fcitx::InputContext *ic, KotohaState *state);

private:
    void clearUI(fcitx::InputContext *ic);
    void finishContext(fcitx::InputContext *ic, bool allowCommit);
    bool commitSession(fcitx::InputContext *ic, KotohaState *state,
                       kotoha::NeuralCommitPolicy neuralPolicy);
    bool applyNeuralSurface(fcitx::InputContext *ic, KotohaState *state, uint64_t revision,
                            const std::string &surface);
    bool applyCandidateSelection(fcitx::InputContext *ic, KotohaState *state, size_t index);
    /// Hands the current composition to the background verifier, if enabled.
    void dispatchNeural(fcitx::InputContext *ic);
    /// Explains a missing dictionary once per focus instead of failing silently.
    void noteUnusableEngine(fcitx::InputContext *ic);

    fcitx::Instance *instance_ = nullptr;
    std::shared_ptr<kotoha::AddonLifetime> lifetime_;
    std::unique_ptr<kotoha::KotohaEngine> engine_;
    kotoha::DelayedCallbackScheduler liveConversionScheduler_;
    fcitx::FactoryFor<KotohaState> stateFactory_;
};

class KotohaEngineFactory final : public fcitx::AddonFactory {
public:
    fcitx::AddonInstance *create(fcitx::AddonManager *manager) override;
};
