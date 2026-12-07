#pragma once

#include <memory>
#include <vector>

#include <fcitx/addonfactory.h>
#include <fcitx/inputcontextproperty.h>
#include <fcitx/inputmethodengine.h>

extern "C" {
#include "kotoha.h"
}

namespace fcitx {
class Instance;
class InputContext;
} // namespace fcitx

namespace kotoha {
struct SessionViewData;
}

class KotohaState;

class KotohaAddon final : public fcitx::InputMethodEngineV2 {
public:
    explicit KotohaAddon(fcitx::Instance *instance);

    std::vector<fcitx::InputMethodEntry> listInputMethods() override;
    void keyEvent(const fcitx::InputMethodEntry &entry, fcitx::KeyEvent &keyEvent) override;
    void reset(const fcitx::InputMethodEntry &entry, fcitx::InputContextEvent &event) override;
    void updateUI(fcitx::InputContext *ic, const kotoha::SessionViewData &view);

private:
    using EnginePtr = std::unique_ptr<::KotohaEngine, decltype(&kotoha_engine_free)>;

    void clearUI(fcitx::InputContext *ic);

    EnginePtr engine_{nullptr, &kotoha_engine_free};
    fcitx::FactoryFor<KotohaState> stateFactory_;
};

class KotohaEngineFactory final : public fcitx::AddonFactory {
public:
    fcitx::AddonInstance *create(fcitx::AddonManager *manager) override;
};
