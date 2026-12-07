#include "kotoha_addon.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>

#include <fcitx-utils/capabilityflags.h>
#include <fcitx-utils/key.h>
#include <fcitx-utils/keysym.h>
#include <fcitx-utils/log.h>
#include <fcitx/addonmanager.h>
#include <fcitx/candidatelist.h>
#include <fcitx/event.h>
#include <fcitx/inputcontext.h>
#include <fcitx/inputmethodentry.h>
#include <fcitx/inputpanel.h>
#include <fcitx/instance.h>
#include <fcitx/surroundingtext.h>
#include <fcitx/text.h>
#include <fcitx/userinterface.h>

#include "json.h"

using FfiString = std::unique_ptr<char, decltype(&kotoha_string_free)>;

class KotohaState final : public fcitx::InputContextProperty {
public:
    explicit KotohaState(::KotohaEngine *engine)
        : session_(engine ? kotoha_session_new(engine) : nullptr, &kotoha_session_free) {}

    ::KotohaSession *session() const { return session_.get(); }
    bool selecting() const { return mode_ == "Selecting"; }
    void setMode(std::string mode) { mode_ = std::move(mode); }
private:
    using SessionPtr = std::unique_ptr<::KotohaSession, decltype(&kotoha_session_free)>;
    SessionPtr session_;
    std::string mode_ = "Direct";
};

namespace {

std::string resolveDictionaryPath() {
    if (const char *env = std::getenv("KOTOHA_DICT_PATH"); env && *env) {
        return env;
    }
    std::vector<std::filesystem::path> candidates;
    if (const char *xdg = std::getenv("XDG_DATA_HOME"); xdg && *xdg) {
        candidates.emplace_back(std::filesystem::path(xdg) / "kotoha" / "mozc.kdict");
    }
    if (const char *home = std::getenv("HOME"); home && *home) {
        candidates.emplace_back(std::filesystem::path(home) / ".local" / "share" / "kotoha" /
                                "mozc.kdict");
    }
    candidates.emplace_back("/usr/share/kotoha/mozc.kdict");
    for (const auto &path : candidates) {
        if (std::filesystem::exists(path)) {
            return path.string();
        }
    }
    return candidates.empty() ? std::string("/usr/share/kotoha/mozc.kdict")
                              : candidates.back().string();
}

size_t utf8Step(unsigned char lead) {
    if (lead < 0x80) {
        return 1;
    }
    if ((lead & 0xe0) == 0xc0) {
        return 2;
    }
    if ((lead & 0xf0) == 0xe0) {
        return 3;
    }
    if ((lead & 0xf8) == 0xf0) {
        return 4;
    }
    return 1;
}

std::string surroundingLeft(fcitx::InputContext *ic) {
    if (!ic || !ic->capabilityFlags().test(fcitx::CapabilityFlag::SurroundingText) ||
        !ic->surroundingText().isValid()) {
        return {};
    }
    const auto &text = ic->surroundingText().text();
    const unsigned int wanted = ic->surroundingText().cursor();
    size_t byte = 0;
    unsigned int characters = 0;
    while (byte < text.size() && characters < wanted) {
        byte += utf8Step(static_cast<unsigned char>(text[byte]));
        ++characters;
    }
    return text.substr(0, byte);
}

bool blockingModifier(const fcitx::Key &key) {
    const auto states = key.states();
    return states.testAny(fcitx::KeyState::Ctrl) || states.testAny(fcitx::KeyState::Alt) ||
           states.testAny(fcitx::KeyState::Super) || states.testAny(fcitx::KeyState::Super2) ||
           states.testAny(fcitx::KeyState::Hyper) || states.testAny(fcitx::KeyState::Hyper2) ||
           states.testAny(fcitx::KeyState::Meta);
}

bool plainPrintableAscii(const fcitx::Key &key, uint8_t *ch) {
    const auto sym = static_cast<uint32_t>(key.sym());
    if (sym < 0x21 || sym > 0x7e || blockingModifier(key)) {
        return false;
    }
    *ch = static_cast<uint8_t>(sym);
    return true;
}

} // namespace

KotohaAddon::KotohaAddon(fcitx::Instance *instance)
    : stateFactory_([this](fcitx::InputContext &) { return new KotohaState(engine_.get()); }) {
    // The engine must be open before the property is registered: fcitx builds a
    // KotohaState for every already-focused InputContext while registering, and
    // those sessions must never be created against a null engine.
    const std::string path = resolveDictionaryPath();
    char *error = nullptr;
    engine_.reset(kotoha_engine_new(path.c_str(), &error));
    if (!engine_) {
        FCITX_ERROR() << "kotoha: failed to open dictionary " << path << ": "
                      << (error ? error : "unknown error");
    }
    if (error) {
        kotoha_string_free(error);
    }
    instance->inputContextManager().registerProperty("kotoha", &stateFactory_);
}

std::vector<fcitx::InputMethodEntry> KotohaAddon::listInputMethods() {
    std::vector<fcitx::InputMethodEntry> entries;
    entries.emplace_back("kotoha", "Kotoha", "ja", "kotoha");
    entries.back().setNativeName("ことは").setIcon("fcitx-kotoha").setLabel("あ");
    return entries;
}

void KotohaAddon::clearUI(fcitx::InputContext *ic) {
    ic->inputPanel().reset();
    ic->updatePreedit();
    ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
}

void KotohaAddon::updateUI(fcitx::InputContext *ic, const kotoha::SessionViewData &view) {
    auto &panel = ic->inputPanel();
    panel.reset();
    if (!view.valid || view.displayText.empty() || view.passthrough) {
        clearUI(ic);
        return;
    }

    fcitx::Text preedit;
    bool anySegment = false;
    for (size_t index = 0; index < view.segments.size(); ++index) {
        const auto &segment = view.segments[index];
        if (segment.surface.empty()) {
            continue;
        }
        fcitx::TextFormatFlags flags(fcitx::TextFormatFlag::Underline);
        if (view.mode == "Selecting" && index == view.focusedSegment) {
            flags |= fcitx::TextFormatFlag::HighLight;
        }
        preedit.append(segment.surface, flags);
        anySegment = true;
    }
    if (!view.pendingRomaji.empty() || !anySegment) {
        preedit.append(view.pendingRomaji.empty() ? view.displayText : view.pendingRomaji,
                       fcitx::TextFormatFlags(fcitx::TextFormatFlag::Underline));
    }
    preedit.setCursor(static_cast<int>(preedit.textLength()));
    panel.setPreedit(preedit);
    panel.setClientPreedit(preedit);

    if (view.mode == "Selecting" && !view.candidates.empty()) {
        auto candidates = std::make_unique<fcitx::CommonCandidateList>();
        candidates->setPageSize(9);
        std::vector<std::string> labels;
        for (int i = 1; i <= 9; ++i) {
            labels.push_back(std::to_string(i) + ".");
        }
        candidates->setLabels(labels);
        for (const auto &candidate : view.candidates) {
            candidates->append<fcitx::DisplayOnlyCandidateWord>(fcitx::Text(candidate));
        }
        if (view.candidateIndex >= 0) {
            candidates->setGlobalCursorIndex(view.candidateIndex);
        }
        panel.setCandidateList(std::move(candidates));
    }

    ic->updatePreedit();
    ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
}

namespace {
bool finishView(KotohaAddon *addon, KotohaState *state, fcitx::KeyEvent &keyEvent,
                fcitx::InputContext *ic, FfiString json) {
    if (!json) {
        return false;
    }
    const auto view = kotoha::parseSessionView(json.get());
    if (!view.valid) {
        return false;
    }
    state->setMode(view.mode);
    addon->updateUI(ic, view);
    if (view.passthrough) {
        // updateUI cleared the preedit and candidates: the engine refused to
        // compose in this focus, so the key belongs to the application and
        // accepting it here would swallow it.
        return true;
    }
    keyEvent.filterAndAccept();
    return true;
}

std::string commitText(const char *json) {
    kotoha::JsonValue root;
    if (!kotoha::parseJson(json, root)) {
        return {};
    }
    return kotoha::jsonString(root, "text");
}
} // namespace

void KotohaAddon::keyEvent(const fcitx::InputMethodEntry &entry, fcitx::KeyEvent &keyEvent) {
    FCITX_UNUSED(entry);
    if (keyEvent.isRelease()) {
        return;
    }
    auto *ic = keyEvent.inputContext();
    auto *state = ic ? ic->propertyFor(&stateFactory_) : nullptr;
    if (!state || !state->session()) {
        return;
    }
    auto *session = state->session();
    // Neither password fields nor any other sensitive surface may be inspected:
    // surrounding text stays unread and the session is told to pass through.
    const bool sensitive =
        ic->capabilityFlags().testAny(fcitx::CapabilityFlag::PasswordOrSensitive);
    const std::string program = ic->program();
    const std::string left = sensitive ? std::string() : surroundingLeft(ic);
    kotoha_session_set_context(session, program.c_str(), left.c_str(), sensitive);
    if (sensitive) {
        state->setMode("Direct");
        clearUI(ic);
        return;
    }

    const auto key = keyEvent.key();
    const auto sym = key.sym();
    const bool composing = kotoha_session_is_composing(session);

    if ((sym == FcitxKey_Return || sym == FcitxKey_KP_Enter) && composing &&
        !blockingModifier(key)) {
        FfiString json(kotoha_session_commit(session), &kotoha_string_free);
        if (json) {
            const std::string text = commitText(json.get());
            if (!text.empty()) {
                ic->commitString(text);
            }
            state->setMode("Direct");
            clearUI(ic);
            keyEvent.filterAndAccept();
        }
        return;
    }
    if (sym == FcitxKey_Escape && composing && !blockingModifier(key)) {
        finishView(this, state, keyEvent, ic, FfiString(kotoha_session_reset(session), &kotoha_string_free));
        return;
    }
    if (sym == FcitxKey_BackSpace && composing && !blockingModifier(key)) {
        finishView(this, state, keyEvent, ic,
                   FfiString(kotoha_session_backspace(session), &kotoha_string_free));
        return;
    }

    uint8_t ascii = 0;
    if (plainPrintableAscii(key, &ascii)) {
        if (state->selecting() && ascii >= '1' && ascii <= '9') {
            FfiString selected(
                kotoha_session_select_candidate(session, static_cast<size_t>(ascii - '1')),
                &kotoha_string_free);
            finishView(this, state, keyEvent, ic, std::move(selected));
            return;
        }
        FfiString json(kotoha_session_key_ascii(session, ascii), &kotoha_string_free);
        finishView(this, state, keyEvent, ic, std::move(json));
        return;
    }

    if (sym == FcitxKey_space && composing && !blockingModifier(key)) {
        // In selecting mode convert() itself advances to the next candidate in kotoha-core.
        FfiString json(kotoha_session_convert(session), &kotoha_string_free);
        finishView(this, state, keyEvent, ic, std::move(json));
        return;
    }

    const bool shift = key.states().test(fcitx::KeyState::Shift);
    if (composing && !blockingModifier(key) && shift &&
        (sym == FcitxKey_Left || sym == FcitxKey_Right)) {
        const int32_t delta = sym == FcitxKey_Right ? 1 : -1;
        finishView(this, state, keyEvent, ic,
                   FfiString(kotoha_session_resize_segment(session, delta), &kotoha_string_free));
        return;
    }
    if (state->selecting() && !blockingModifier(key) && !shift &&
        (sym == FcitxKey_Left || sym == FcitxKey_Right)) {
        FfiString json(sym == FcitxKey_Right
                           ? kotoha_session_next_segment(session)
                           : kotoha_session_prev_segment(session),
                       &kotoha_string_free);
        finishView(this, state, keyEvent, ic, std::move(json));
        return;
    }
    if (state->selecting() && !blockingModifier(key) &&
        (sym == FcitxKey_Up || sym == FcitxKey_Down)) {
        FfiString json(sym == FcitxKey_Down
                           ? kotoha_session_next_candidate(session)
                           : kotoha_session_prev_candidate(session),
                       &kotoha_string_free);
        finishView(this, state, keyEvent, ic, std::move(json));
        return;
    }

    if (composing && !blockingModifier(key) && sym >= FcitxKey_F6 &&
        sym <= FcitxKey_F10) {
        const auto kind = static_cast<uint8_t>(static_cast<uint32_t>(sym) -
                                               static_cast<uint32_t>(FcitxKey_F6));
        finishView(this, state, keyEvent, ic,
                   FfiString(kotoha_session_convert_script(session, kind), &kotoha_string_free));
        return;
    }
}

void KotohaAddon::reset(const fcitx::InputMethodEntry &entry, fcitx::InputContextEvent &event) {
    FCITX_UNUSED(entry);
    auto *ic = event.inputContext();
    if (!ic) {
        return;
    }
    if (auto *state = ic->propertyFor(&stateFactory_); state && state->session()) {
        FfiString json(kotoha_session_reset(state->session()), &kotoha_string_free);
        state->setMode("Direct");
    }
    clearUI(ic);
}

fcitx::AddonInstance *KotohaEngineFactory::create(fcitx::AddonManager *manager) {
    return new KotohaAddon(manager->instance());
}

FCITX_ADDON_FACTORY(KotohaEngineFactory)
