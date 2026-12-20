#include "kotoha_addon.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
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

#include "candidate_page.h"
#include "json.h"
#include "sentence_commit.h"

using FfiString = std::unique_ptr<char, decltype(&kotoha_string_free)>;

class KotohaState final : public fcitx::InputContextProperty {
public:
    explicit KotohaState(::KotohaEngine *engine)
        : session_(engine ? kotoha_session_new(engine) : nullptr, &kotoha_session_free) {}

    ::KotohaSession *session() const { return session_.get(); }
    const std::string &mode() const { return mode_; }
    bool selecting() const { return mode_ == "Selecting"; }
    void setMode(std::string mode) { mode_ = std::move(mode); }

    /// Muhenkan alternates between hiragana and katakana.
    bool katakana() const { return katakana_; }
    void toggleKatakana() { katakana_ = !katakana_; }
    void setKatakana(bool katakana) { katakana_ = katakana; }
    void resetScript() { katakana_ = false; }

    /// Live runtime preferences mirrored from the FFI session view.
    bool autoCommitOnCandidatePick() const { return autoCommitOnCandidatePick_; }
    bool autoCommitOnSentenceEnd() const { return autoCommitOnSentenceEnd_; }
    bool autoCommitOnFocusOut() const { return autoCommitOnFocusOut_; }
    bool shiftSpaceFullwidth() const { return shiftSpaceFullwidth_; }
    void setRuntimePrefs(const kotoha::SessionViewData &view) {
        autoCommitOnCandidatePick_ = view.autoCommitOnCandidatePick;
        autoCommitOnSentenceEnd_ = view.autoCommitOnSentenceEnd;
        autoCommitOnFocusOut_ = view.autoCommitOnFocusOut;
        shiftSpaceFullwidth_ = view.shiftSpaceFullwidth;
    }

    /// Candidate state used by page-aware number keys and PageUp/PageDown.
    int lastCandidateIndex() const { return lastCandidateIndex_; }
    size_t lastCandidateCount() const { return lastCandidateCount_; }
    void setLastCandidates(int index, size_t count) {
        lastCandidateIndex_ = index;
        lastCandidateCount_ = count;
    }

    const std::string &lastDisplayText() const { return lastDisplayText_; }
    void setLastDisplayText(std::string text) { lastDisplayText_ = std::move(text); }
    bool cursorAtEnd() const { return cursorAtEnd_; }
    void setCursorAtEnd(bool atEnd) { cursorAtEnd_ = atEnd; }
    void clearLastDisplay() {
        lastDisplayText_.clear();
        cursorAtEnd_ = true;
    }

    /// The neural job currently valid for this input context. Object identity
    /// is part of the stale-result guard, so older queued callbacks cannot
    /// cross into a newer composition.
    kotoha::NeuralCompletionResolver &neuralResolver() { return neuralResolver_; }
    void invalidateNeuralCompletion() { neuralResolver_.invalidate(); }

    /// Main-thread-only generation for debounced live conversion callbacks.
    uint64_t armLiveConversion() { return ++liveConversionGeneration_; }
    uint64_t liveConversionGeneration() const { return liveConversionGeneration_; }

    /// The missing-dictionary notice is shown once per focus.
    bool notified() const { return notified_; }
    void markNotified() { notified_ = true; }
    void resetNotified() { notified_ = false; }

private:
    using SessionPtr = std::unique_ptr<::KotohaSession, decltype(&kotoha_session_free)>;
    SessionPtr session_;
    std::string mode_ = "Direct";
    std::string lastDisplayText_;
    bool cursorAtEnd_ = true;
    bool katakana_ = false;
    bool notified_ = false;
    int lastCandidateIndex_ = -1;
    size_t lastCandidateCount_ = 0;
    bool autoCommitOnCandidatePick_ = true;
    bool autoCommitOnSentenceEnd_ = true;
    bool autoCommitOnFocusOut_ = true;
    bool shiftSpaceFullwidth_ = true;
    uint64_t liveConversionGeneration_ = 0;
    kotoha::NeuralCompletionResolver neuralResolver_;
};

namespace {

constexpr auto kNeuralCommitWait = std::chrono::milliseconds(15);
// Matches LIVE_CONVERSION_DELAY in kotoha-ffi. The FFI remains authoritative:
// stale revisions, pending keys, particles, mixed input, and explicit script
// choices are all rechecked there when this timer fires.
constexpr auto kLiveConversionDelay = std::chrono::milliseconds(228);

std::string defaultDictionaryPath() {
    FfiString path(kotoha_default_dict_path(), &kotoha_string_free);
    if (!path) {
        return {};
    }
    return path.get();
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

/// The FFI accepts contextual verification for quiet short readings only when
/// they are pure hiragana. Mirroring that shape here avoids replacing an
/// already-running long-composition neural job with a duplicate at the timer.
bool isShortPureHiragana(const std::string &text) {
    size_t count = 0;
    for (size_t byte = 0; byte < text.size(); byte += 3) {
        if (byte + 2 >= text.size()) {
            return false;
        }
        const auto lead = static_cast<unsigned char>(text[byte]);
        const auto second = static_cast<unsigned char>(text[byte + 1]);
        const auto third = static_cast<unsigned char>(text[byte + 2]);
        if (lead != 0xE3 || (second & 0xC0) != 0x80 || (third & 0xC0) != 0x80) {
            return false;
        }
        const uint32_t codepoint =
            ((lead & 0x0F) << 12) | ((second & 0x3F) << 6) | (third & 0x3F);
        if (codepoint < 0x3041 || codepoint > 0x3096) {
            return false;
        }
        ++count;
    }
    return count >= 2 && count <= 3;
}

size_t utf8ByteOffsetForChars(const std::string &text, int charOffset) {
    if (charOffset < 0) {
        return text.size();
    }
    size_t byte = 0;
    int characters = 0;
    while (byte < text.size() && characters < charOffset) {
        byte += utf8Step(static_cast<unsigned char>(text[byte]));
        ++characters;
    }
    return std::min(byte, text.size());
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

bool endsWithSentenceTerminal(std::string_view text) {
    static constexpr std::string_view terminals[] = {"。", "、", "！", "？"};
    for (const auto terminal : terminals) {
        if (text.ends_with(terminal)) {
            return true;
        }
    }
    return false;
}

bool isKeypadDigitOrOperator(uint32_t sym) {
    return (sym >= FcitxKey_KP_0 && sym <= FcitxKey_KP_9) || sym == FcitxKey_KP_Add ||
           sym == FcitxKey_KP_Subtract || sym == FcitxKey_KP_Multiply ||
           sym == FcitxKey_KP_Divide || sym == FcitxKey_KP_Decimal ||
           sym == FcitxKey_KP_Equal || sym == FcitxKey_KP_Separator;
}

fcitx::Text withDontCommit(const fcitx::Text &text) {
    fcitx::Text out;
    for (size_t index = 0; index < text.size(); ++index) {
        out.append(text.stringAt(static_cast<int>(index)),
                   text.formatAt(static_cast<int>(index)) | fcitx::TextFormatFlag::DontCommit);
    }
    out.setCursor(text.cursor());
    return out.normalize();
}

bool sentenceContinuationAscii(uint8_t ascii) {
    switch (ascii) {
    case '.':
    case '!':
    case '?':
    case ',':
    case ']':
    case ')':
    case '"':
    case '\'':
        return true;
    default:
        return false;
    }
}

/// Returns the Mozc control-key letter, or 0 when this is not one of the small
/// set of control shortcuts the IM owns. In particular Ctrl+C/V/Space and any
/// Ctrl+Shift combination remain application shortcuts.
uint32_t mozcCtrlShortcut(const fcitx::Key &key) {
    const auto states = key.states();
    if (!states.test(fcitx::KeyState::Ctrl) || states.test(fcitx::KeyState::Shift) ||
        states.test(fcitx::KeyState::Alt) || states.test(fcitx::KeyState::Super) ||
        states.test(fcitx::KeyState::Super2) || states.test(fcitx::KeyState::Hyper) ||
        states.test(fcitx::KeyState::Hyper2) || states.test(fcitx::KeyState::Meta)) {
        return 0;
    }
    switch (key.sym()) {
    case FcitxKey_Tab:
        return 'i';
    case FcitxKey_BackSpace:
        return 'h';
    case FcitxKey_Return:
    case FcitxKey_KP_Enter:
        return 'm';
    case FcitxKey_Linefeed:
        return 'j';
    default:
        break;
    }
    const auto sym = static_cast<uint32_t>(key.sym());
    const auto lower = sym >= 'A' && sym <= 'Z' ? sym + ('a' - 'A') : sym;
    switch (lower) {
    case 'n':
    case 'p':
    case 'f':
    case 'b':
    case 'a':
    case 'e':
    case 'd':
    case 'h':
    case 'g':
    case 'm':
    case 'j':
    case 'l':
    case 'u':
    case 'k':
    case 'i':
    case 'o':
        return lower;
    default:
        return 0;
    }
}

/// A selectable candidate: clicking it applies that rank through the FFI and
/// repaints the preedit, instead of silently doing nothing.
class KotohaCandidateWord final : public fcitx::CandidateWord {
public:
    KotohaCandidateWord(KotohaAddon *addon, size_t index, const std::string &text)
        : CandidateWord(fcitx::Text(text)), addon_(addon), index_(index) {}

    void select(fcitx::InputContext *ic) const override { addon_->selectCandidate(ic, index_); }

private:
    KotohaAddon *addon_;
    size_t index_;
};

std::optional<kotoha::CandidatePage> displayedCandidatePage(const fcitx::InputContext &ic,
                                                            size_t count) {
    const auto list = ic.inputPanel().candidateList();
    const auto *pageable = list ? list->toPageable() : nullptr;
    // The panel's arrows and wheel can browse without changing the FFI cursor.
    const int page = pageable ? pageable->currentPage() : -1;
    if (page >= 0) {
        return kotoha::CandidatePage{count, static_cast<size_t>(page)};
    }
    return std::nullopt;
}

bool sameText(const fcitx::Text &left, const fcitx::Text &right) {
    if (left.cursor() != right.cursor() || left.size() != right.size()) {
        return false;
    }
    for (size_t index = 0; index < left.size(); ++index) {
        if (left.stringAt(index) != right.stringAt(index) ||
            left.formatAt(index) != right.formatAt(index)) {
            return false;
        }
    }
    return true;
}

bool sameCandidates(const fcitx::CandidateList *list,
                    const std::vector<std::string> &candidates) {
    const auto *bulk = list ? list->toBulk() : nullptr;
    if (!bulk || bulk->totalSize() != static_cast<int>(candidates.size())) {
        return false;
    }
    for (size_t index = 0; index < candidates.size(); ++index) {
        if (bulk->candidateFromAll(static_cast<int>(index)).text().toString() !=
            candidates[index]) {
            return false;
        }
    }
    return true;
}

bool syncPreedit(fcitx::InputPanel &panel, const fcitx::Text &preedit, bool useClientPreedit) {
    bool changed = false;
    if (useClientPreedit) {
        if (!sameText(panel.clientPreedit(), preedit)) {
            panel.setClientPreedit(preedit);
            changed = true;
        }
        if (!panel.preedit().empty()) {
            panel.setPreedit(fcitx::Text());
            changed = true;
        }
    } else {
        if (!sameText(panel.preedit(), preedit)) {
            panel.setPreedit(preedit);
            changed = true;
        }
        if (!panel.clientPreedit().empty()) {
            panel.setClientPreedit(fcitx::Text());
            changed = true;
        }
    }
    return changed;
}

bool hasNumericLabels(const fcitx::CandidateList *list) {
    if (!list || list->size() <= 0) {
        return false;
    }
    return list->label(0).toString() == "1. ";
}

bool syncCandidateList(fcitx::InputPanel &panel, KotohaAddon *addon,
                       const kotoha::SessionViewData &view) {
    if (!view.showsCandidatePopup()) {
        if (!panel.candidateList()) {
            return false;
        }
        panel.setCandidateList(nullptr);
        return true;
    }

    const bool isSelecting = view.mode == "Selecting";
    const auto page = kotoha::CandidatePage::containing(view.candidates.size(),
                                                       view.candidateIndex);
    const int wantedCursor = page.contains(static_cast<size_t>(view.candidateIndex))
                                 ? view.candidateIndex
                                 : -1;
    if (const auto existing = panel.candidateList();
        existing && existing->layoutHint() == fcitx::CandidateLayoutHint::Vertical &&
        hasNumericLabels(existing.get()) == isSelecting &&
        sameCandidates(existing.get(), view.candidates)) {
        auto *pageable = existing->toPageable();
        auto *bulkCursor = existing->toBulkCursor();
        if (pageable && bulkCursor) {
            bool changed = false;
            if (pageable->currentPage() != static_cast<int>(page.number)) {
                pageable->setPage(static_cast<int>(page.number));
                changed = true;
            }
            if (bulkCursor->globalCursorIndex() != wantedCursor) {
                bulkCursor->setGlobalCursorIndex(wantedCursor);
                changed = true;
            }
            return changed;
        }
    }

    auto candidates = std::make_unique<fcitx::CommonCandidateList>();
    candidates->setPageSize(static_cast<int>(kotoha::kCandidatePageSize));
    candidates->setLayoutHint(fcitx::CandidateLayoutHint::Vertical);
    if (isSelecting) {
        candidates->setLabels({"1. ", "2. ", "3. ", "4. ", "5. ", "6. ", "7. ", "8. ", "9. "});
    } else {
        candidates->setLabels({"", "", "", "", "", "", "", "", ""});
    }
    for (size_t index = 0; index < view.candidates.size(); ++index) {
        candidates->append<KotohaCandidateWord>(addon, index, view.candidates[index]);
    }
    candidates->setPage(static_cast<int>(page.number));
    candidates->setGlobalCursorIndex(wantedCursor);
    panel.setCandidateList(std::move(candidates));
    return true;
}

} // namespace

namespace kotoha {

KotohaEngine::KotohaEngine(std::shared_ptr<AddonLifetime> lifetime,
                           fcitx::EventDispatcher &dispatcher)
    : lifetime_(std::move(lifetime)), dispatcher_(dispatcher) {
    const std::string path = defaultDictionaryPath();
    const bool present = !path.empty() && std::filesystem::exists(path);
    if (!present) {
        failure_ = "[Kotoha: mozc.kdict not found]";
        FCITX_ERROR() << "kotoha: no dictionary at " << (path.empty() ? "(none)" : path)
                      << "; run `kotoha-cli compile` and install mozc.kdict";
        return;
    }
    char *error = nullptr;
    engine_.reset(kotoha_engine_new(path.c_str(), &error));
    if (!engine_) {
        failure_ = "[Kotoha: dictionary failed to load]";
        FCITX_ERROR() << "kotoha: failed to open dictionary " << path << ": "
                      << (error ? error : "unknown error");
    }
    if (error) {
        kotoha_string_free(error);
    }
    hasNeural_ = engine_ && kotoha_engine_has_neural(engine_.get());
    if (hasNeural_) {
        thread_ = std::thread([this] { run(); });
    }
}

KotohaEngine::~KotohaEngine() { stop(); }

void KotohaEngine::stop() {
    kotoha::NeuralCompletionPtr dropped;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) {
            return;
        }
        stopping_ = true;
        if (pending_) {
            dropped = std::move(pending_->completion);
            pending_.reset();
        }
    }
    if (dropped) {
        dropped->supersede();
    }
    wake_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
}

kotoha::NeuralCompletionPtr
KotohaEngine::submit(fcitx::TrackableObjectReference<fcitx::InputContext> ic,
                     std::string request) {
    if (!hasNeural_ || ic.isNull() || request.empty()) {
        return nullptr;
    }
    kotoha::JsonValue root;
    if (!kotoha::parseJson(request, root)) {
        return nullptr;
    }
    const auto *revisionField = root.get("revision");
    const auto *revision = revisionField ? revisionField->unsignedInteger() : nullptr;
    if (!revision) {
        return nullptr;
    }
    auto completion = std::make_shared<kotoha::NeuralCompletion>(*revision);
    kotoha::NeuralCompletionPtr replaced;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) {
            return nullptr;
        }
        // Coalescing: newer input supersedes pending work, so rapid typing never
        // builds a backlog. The displaced completion is terminal too, which
        // keeps a commit in its input context from waiting for a job that will
        // never start.
        if (pending_) {
            replaced = std::move(pending_->completion);
        }
        pending_.emplace(NeuralJob{std::move(ic), std::move(request), completion});
    }
    if (replaced) {
        replaced->supersede();
    }
    wake_.notify_one();
    return completion;
}

void KotohaEngine::run() {
    for (;;) {
        NeuralJob job;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [this] { return stopping_ || pending_.has_value(); });
            if (stopping_) {
                return;
            }
            job = std::move(*pending_);
            pending_.reset();
        }

        if (job.completion->status() != kotoha::NeuralCompletionStatus::Pending) {
            continue;
        }

        std::optional<std::string> surface;
        FfiString result(kotoha_engine_infer_neural(engine_.get(), job.request.c_str()),
                         &kotoha_string_free);
        if (result) {
            kotoha::JsonValue root;
            if (kotoha::parseJson(result.get(), root)) {
                const auto *revisionField = root.get("revision");
                const auto *revision = revisionField ? revisionField->unsignedInteger() : nullptr;
                const auto *surfaceField = root.get("surface");
                const auto *text = surfaceField ? surfaceField->string() : nullptr;
                if (revision && *revision == job.completion->revision() && text &&
                    !text->empty()) {
                    surface = *text;
                }
            }
        }
        if (!surface) {
            job.completion->publishFailed();
            continue;
        }

        // Publish before entering the event-loop queue. This is the handshake
        // that lets a commit already running on the main loop adopt exactly
        // this completed worker result instead of losing to callback latency.
        job.completion->publishReady(std::move(*surface));
        auto completion = job.completion;
        auto focus = std::move(job.focus);
        // EventDispatcher::schedule is thread-safe by contract (5.1.x). The focus
        // reference, completion identity, and addon pointer are all re-checked
        // on the main loop, so a closed window, superseded job, or shutdown is
        // a no-op.
        dispatcher_.schedule([lifetime = lifetime_, focus = std::move(focus),
                              completion = std::move(completion)] {
            auto *context = focus.get();
            auto *addon = lifetime->addon.load(std::memory_order_acquire);
            if (!context || !addon) {
                return;
            }
            addon->applyNeural(context, completion);
        });
    }
}

} // namespace kotoha

namespace {

bool finishView(KotohaAddon *addon, KotohaState *state, fcitx::KeyEvent &keyEvent,
                fcitx::InputContext *ic, FfiString json,
                kotoha::SessionViewData *outView = nullptr) {
    // Every caller has just mutated the session. Retire the prior job before
    // the FFI revision check would ever see a callback, so commit never waits
    // on a conversion the user already edited, cancelled, or explicitly chose.
    state->invalidateNeuralCompletion();
    if (!json) {
        return false;
    }
    const auto view = kotoha::parseSessionView(json.get());
    if (!view.valid) {
        return false;
    }
    if (outView) {
        *outView = view;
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
    if (view.mode == "LiveComposing") {
        addon->scheduleDelayedLiveConversion(ic, state);
    }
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

KotohaAddon::KotohaAddon(fcitx::Instance *instance)
    : instance_(instance),
      lifetime_(std::make_shared<kotoha::AddonLifetime>()),
      engine_(std::make_unique<kotoha::KotohaEngine>(lifetime_, instance->eventDispatcher())),
      stateFactory_([this](fcitx::InputContext &) { return new KotohaState(engine_->handle()); }) {
    lifetime_->addon.store(this, std::memory_order_release);
    if (!engine_->loaded()) {
        FCITX_ERROR() << "kotoha: " << engine_->failure();
    } else if (!engine_->hasNeural()) {
        FCITX_WARN() << "kotoha: no GGUF model configured; using Rust-Mozc conversion only";
    }
    // The engine must be open before the property is registered: fcitx builds a
    // KotohaState for every already-focused InputContext while registering, and
    // those sessions must never be created against a null engine.
    instance->inputContextManager().registerProperty("kotoha", &stateFactory_);
}

KotohaAddon::~KotohaAddon() {
    // Invalidate scheduled worker results before the callbacks can outlive us.
    lifetime_->addon.store(nullptr, std::memory_order_release);
    liveConversionScheduler_.stop();
    engine_->stop();
}

std::vector<fcitx::InputMethodEntry> KotohaAddon::listInputMethods() {
    std::vector<fcitx::InputMethodEntry> entries;
    entries.emplace_back("kotoha", "Kotoha", "ja", "kotoha");
    entries.back().setNativeName("ことは").setIcon("fcitx-kotoha").setLabel("あ");
    return entries;
}

void KotohaAddon::clearUI(fcitx::InputContext *ic) {
    if (auto *state = ic->propertyFor(&stateFactory_)) {
        state->setMode("Direct");
        state->resetScript();
        state->setLastCandidates(-1, 0);
        state->clearLastDisplay();
    }
    ic->inputPanel().reset();
    ic->updatePreedit();
    ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
}

void KotohaAddon::updateUI(fcitx::InputContext *ic, const kotoha::SessionViewData &view) {
    if (!view.valid || view.displayText.empty() || view.passthrough) {
        clearUI(ic);
        return;
    }
    if (auto *state = ic->propertyFor(&stateFactory_)) {
        state->setRuntimePrefs(view);
        state->setLastCandidates(view.candidateIndex, view.candidates.size());
        state->setLastDisplayText(view.displayText);
        state->setCursorAtEnd(kotoha::cursorAtEnd(view.displayText, view.cursorChar));
    }
    auto &panel = ic->inputPanel();

    fcitx::Text preedit;
    std::string preeditStr;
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
        preeditStr += segment.surface;
        anySegment = true;
    }
    if (!view.pendingRomaji.empty() || !anySegment) {
        const std::string &tail = view.pendingRomaji.empty() ? view.displayText : view.pendingRomaji;
        preedit.append(tail, fcitx::TextFormatFlags(fcitx::TextFormatFlag::Underline));
        preeditStr += tail;
    }
    // Pending keys can be inside the composition when editing before a suffix.
    // The FFI display already places them at the caret.
    if (preeditStr != view.displayText) {
        preedit = fcitx::Text(view.displayText, fcitx::TextFormatFlags(fcitx::TextFormatFlag::Underline));
        preeditStr = view.displayText;
    }
    const size_t cursor = view.cursorChar >= 0
                              ? utf8ByteOffsetForChars(preeditStr, view.cursorChar)
                              : preeditStr.size();
    preedit.setCursor(static_cast<int>(cursor));
    preedit = preedit.normalize();

    const bool useClientPreedit = ic->capabilityFlags().test(fcitx::CapabilityFlag::Preedit);
    // Mark client preedit DontCommit so Fcitx5's unfocus handler never commits
    // ahead of Kotoha's deactivate() commit policy.
    const fcitx::Text renderedPreedit = useClientPreedit ? withDontCommit(preedit) : preedit;
    const bool preeditChanged = syncPreedit(panel, renderedPreedit, useClientPreedit);
    const bool candidatesChanged = syncCandidateList(panel, this, view);

    fcitx::Text hint;
    if (const std::string formatted =
            kotoha::formatTabCompletionHint(view.displayText, view.tabCompletion);
        !formatted.empty()) {
        hint.append(formatted);
    }
    const bool hintChanged = !sameText(panel.auxDown(), hint);
    if (hintChanged) {
        panel.setAuxDown(hint);
    }
    if (preeditChanged) {
        ic->updatePreedit();
    }
    if (preeditChanged || candidatesChanged || hintChanged) {
        ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
    }
}

void KotohaAddon::noteUnusableEngine(fcitx::InputContext *ic) {
    if (!ic || ic->capabilityFlags().testAny(fcitx::CapabilityFlag::PasswordOrSensitive)) {
        return;
    }
    auto *state = ic->propertyFor(&stateFactory_);
    if (!state || state->notified()) {
        // Already explained once; the key reaches the application untouched.
        return;
    }
    state->markNotified();
    fcitx::Text notice(engine_->failure(), fcitx::TextFormatFlag::DontCommit);
    notice.setCursor(static_cast<int>(notice.textLength()));
    auto &panel = ic->inputPanel();
    panel.reset();
    // Keep the notice in the input panel so clients never embed or commit it.
    panel.setPreedit(notice);
    ic->updatePreedit();
    ic->updateUserInterface(fcitx::UserInterfaceComponent::InputPanel);
    // Not filtered: the application keeps receiving keys, the IME only explains
    // why it is doing nothing.
}

void KotohaAddon::scheduleDelayedLiveConversion(fcitx::InputContext *ic, KotohaState *state) {
    if (!ic || !state || !state->session() || state->mode() != "LiveComposing") {
        return;
    }
    const uint64_t generation = state->armLiveConversion();
    auto focus = ic->watch();
    liveConversionScheduler_.schedule(kLiveConversionDelay,
                                      [this, focus = std::move(focus), generation] {
        instance_->eventDispatcher().schedule(
            [lifetime = lifetime_, focus = std::move(focus), generation] {
                auto *context = focus.get();
                auto *addon = lifetime->addon.load(std::memory_order_acquire);
                if (!context || !addon) {
                    return;
                }
                addon->fireDelayedLiveConversion(context, generation);
            });
    });
}

void KotohaAddon::fireDelayedLiveConversion(fcitx::InputContext *ic, uint64_t generation) {
    if (!ic || !ic->hasFocus() || instance_->inputMethod(ic) != "kotoha" ||
        ic->capabilityFlags().testAny(fcitx::CapabilityFlag::PasswordOrSensitive)) {
        return;
    }
    auto *state = ic->propertyFor(&stateFactory_);
    if (!state || !state->session() || state->mode() != "LiveComposing" ||
        state->liveConversionGeneration() != generation) {
        return;
    }
    FfiString json(kotoha_session_reload_config(state->session()), &kotoha_string_free);
    if (!json) {
        return;
    }
    const auto view = kotoha::parseSessionView(json.get());
    if (!view.valid) {
        return;
    }
    state->setMode(view.mode);
    // Only short exact words can change at this deferred point. Longer live
    // compositions were already painted and already have their neural job, so
    // repainting them here would be pure flicker.
    if (!isShortPureHiragana(view.reading)) {
        return;
    }
    if (state->lastDisplayText() != view.displayText) {
        updateUI(ic, view);
    }
    // Context-aware verification becomes eligible only after this visible
    // conversion point; immediate typing never dispatches short readings.
    dispatchNeural(ic);
}

void KotohaAddon::dispatchNeural(fcitx::InputContext *ic) {
    if (!engine_->hasNeural()) {
        return;
    }
    auto *state = ic->propertyFor(&stateFactory_);
    if (!state || !state->session()) {
        return;
    }
    state->invalidateNeuralCompletion();
    FfiString request(kotoha_session_prepare_neural(state->session()), &kotoha_string_free);
    if (!request) {
        return;
    }
    if (auto completion = engine_->submit(ic->watch(), std::string(request.get()))) {
        state->neuralResolver().arm(std::move(completion));
    }
}

bool KotohaAddon::applyNeuralSurface(fcitx::InputContext *ic, KotohaState *state,
                                     uint64_t revision, const std::string &surface) {
    if (!ic || !state || !state->session()) {
        return false;
    }
    FfiString json(
        kotoha_session_apply_neural(state->session(), revision, surface.c_str()),
        &kotoha_string_free);
    if (!json) {
        return false;
    }
    const auto view = kotoha::parseSessionView(json.get());
    if (!view.valid) {
        return false;
    }
    state->setMode(view.mode);
    updateUI(ic, view);
    return true;
}

void KotohaAddon::applyNeural(fcitx::InputContext *ic,
                              kotoha::NeuralCompletionPtr completion) {
    if (!ic || !ic->hasFocus() || instance_->inputMethod(ic) != "kotoha" ||
        ic->capabilityFlags().testAny(fcitx::CapabilityFlag::PasswordOrSensitive)) {
        return;
    }
    auto *state = ic->propertyFor(&stateFactory_);
    if (!state || !state->session()) {
        return;
    }
    state->neuralResolver().applyFromCallback(
        completion, [this, ic, state](uint64_t revision, const std::string &surface) {
            return applyNeuralSurface(ic, state, revision, surface);
        });
}

static void refreshRuntimePrefs(KotohaState *state) {
    if (!state || !state->session()) {
        return;
    }
    FfiString json(kotoha_session_reload_config(state->session()), &kotoha_string_free);
    if (!json) {
        return;
    }
    const auto view = kotoha::parseSessionView(json.get());
    if (view.valid) {
        state->setRuntimePrefs(view);
    }
}

bool KotohaAddon::commitSession(fcitx::InputContext *ic, KotohaState *state,
                                kotoha::NeuralCommitPolicy neuralPolicy) {
    if (!ic || !state || !state->session()) {
        return false;
    }
    const bool sensitive =
        ic->capabilityFlags().testAny(fcitx::CapabilityFlag::PasswordOrSensitive);
    if (sensitive) {
        const std::string program = ic->program();
        kotoha_session_set_context(state->session(), program.c_str(), "", true);
        state->invalidateNeuralCompletion();
        FfiString json(kotoha_session_reset(state->session()), &kotoha_string_free);
        clearUI(ic);
        return false;
    }
    state->neuralResolver().applyForCommit(
        neuralPolicy, kNeuralCommitWait,
        [this, ic, state](uint64_t revision, const std::string &surface) {
            return applyNeuralSurface(ic, state, revision, surface);
        });
    FfiString json(kotoha_session_commit(state->session()), &kotoha_string_free);
    state->invalidateNeuralCompletion();
    if (!json) {
        return false;
    }
    const std::string text = commitText(json.get());
    if (!text.empty()) {
        ic->commitString(text);
    }
    clearUI(ic);
    return true;
}

bool KotohaAddon::applyCandidateSelection(fcitx::InputContext *ic, KotohaState *state,
                                          size_t index) {
    if (!ic || !state || !state->session()) {
        return false;
    }
    // Clicking or typing a candidate number is an explicit choice. Never let
    // the older whole-composition job override it or make the commit wait.
    state->invalidateNeuralCompletion();
    auto *session = state->session();
    FfiString json(kotoha_session_select_candidate(session, index), &kotoha_string_free);
    if (!json) {
        return false;
    }
    const auto view = kotoha::parseSessionView(json.get());
    if (!view.valid) {
        return false;
    }

    if (view.segments.size() <= 1 || view.focusedSegment + 1 >= view.segments.size()) {
        if (state->autoCommitOnCandidatePick()) {
            return commitSession(ic, state, kotoha::NeuralCommitPolicy::Skip);
        }
        state->setMode(view.mode);
        updateUI(ic, view);
        return true;
    }

    FfiString advanced(kotoha_session_next_segment(session), &kotoha_string_free);
    if (!advanced) {
        return false;
    }
    const auto nextView = kotoha::parseSessionView(advanced.get());
    if (!nextView.valid) {
        return false;
    }
    state->setMode(nextView.mode);
    updateUI(ic, nextView);
    return true;
}

void KotohaAddon::selectCandidate(fcitx::InputContext *ic, size_t index) {
    if (!ic || !ic->hasFocus() || instance_->inputMethod(ic) != "kotoha" ||
        ic->capabilityFlags().testAny(fcitx::CapabilityFlag::PasswordOrSensitive)) {
        return;
    }
    auto *state = ic->propertyFor(&stateFactory_);
    if (!state || !state->session() || state->lastCandidateCount() == 0) {
        return;
    }
    const auto page = displayedCandidatePage(*ic, state->lastCandidateCount());
    if (page && page->contains(index)) {
        applyCandidateSelection(ic, state, index);
    }
}

void KotohaAddon::keyEvent(const fcitx::InputMethodEntry &entry, fcitx::KeyEvent &keyEvent) {
    FCITX_UNUSED(entry);
    if (keyEvent.isRelease()) {
        return;
    }
    auto *ic = keyEvent.inputContext();
    if (!ic) {
        return;
    }
    if (!engine_->loaded()) {
        noteUnusableEngine(ic);
        return;
    }
    auto *state = ic->propertyFor(&stateFactory_);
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
        clearUI(ic);
        return;
    }

    const auto key = keyEvent.key();
    const auto sym = key.sym();
    const bool composing = kotoha_session_is_composing(session);
    const bool shift = key.states().test(fcitx::KeyState::Shift);

    auto commitComposition = [&]() {
        commitSession(ic, state, kotoha::NeuralCommitPolicy::BoundedWait);
        keyEvent.filterAndAccept();
    };

    // Enter Selecting consistently via convert_fast so Space, Down, and Up
    // share the same segmented conversion candidate list.
    auto cycleCandidate = [&](bool reverse) {
        const bool selecting = state->selecting();
        FfiString json(nullptr, &kotoha_string_free);
        if (selecting) {
            const auto page = displayedCandidatePage(*ic, state->lastCandidateCount());
            const auto landing =
                page ? page->stepFromDisplayedPage(state->lastCandidateIndex(), reverse)
                     : std::nullopt;
            if (landing) {
                json.reset(kotoha_session_select_candidate(session, *landing));
            } else {
                json.reset(reverse ? kotoha_session_prev_candidate(session)
                                   : kotoha_session_next_candidate(session));
            }
        } else {
            json.reset(kotoha_session_convert_fast(session));
            if (reverse && json) {
                FfiString previous(kotoha_session_prev_candidate(session), &kotoha_string_free);
                if (previous) {
                    json = std::move(previous);
                }
            }
        }
        if (finishView(this, state, keyEvent, ic, std::move(json)) && !selecting && !reverse &&
            state->selecting()) {
            dispatchNeural(ic);
        }
    };

    if (const uint32_t ctrl = mozcCtrlShortcut(key); ctrl && composing) {
        switch (ctrl) {
        case 'm':
            commitComposition();
            return;
        case 'g':
            finishView(this, state, keyEvent, ic,
                       FfiString(kotoha_session_escape(session), &kotoha_string_free));
            return;
        case 'h': {
            const bool wasSelecting = state->selecting();
            FfiString json(wasSelecting ? kotoha_session_escape(session)
                                        : kotoha_session_backspace(session),
                           &kotoha_string_free);
            if (finishView(this, state, keyEvent, ic, std::move(json)) && !wasSelecting) {
                dispatchNeural(ic);
            }
            return;
        }
        case 'n':
        case 'p':
            cycleCandidate(ctrl == 'p');
            return;
        case 'f':
        case 'b':
            if (state->selecting()) {
                FfiString json(ctrl == 'f' ? kotoha_session_next_segment(session)
                                           : kotoha_session_prev_segment(session),
                               &kotoha_string_free);
                finishView(this, state, keyEvent, ic, std::move(json));
            } else {
                FfiString json(kotoha_session_move_cursor(session, ctrl == 'f' ? 1 : -1),
                               &kotoha_string_free);
                finishView(this, state, keyEvent, ic, std::move(json));
            }
            return;
        case 'a':
        case 'e':
            if (!state->selecting()) {
                FfiString json(ctrl == 'a' ? kotoha_session_cursor_home(session)
                                           : kotoha_session_cursor_end(session),
                               &kotoha_string_free);
                finishView(this, state, keyEvent, ic, std::move(json));
            } else {
                keyEvent.filterAndAccept();
            }
            return;
        case 'd':
            if (!state->selecting()) {
                FfiString json(kotoha_session_delete(session), &kotoha_string_free);
                if (finishView(this, state, keyEvent, ic, std::move(json))) {
                    dispatchNeural(ic);
                }
            } else {
                keyEvent.filterAndAccept();
            }
            return;
        case 'i':
        case 'o':
            if (state->selecting()) {
                finishView(this, state, keyEvent, ic,
                           FfiString(kotoha_session_resize_segment(session, ctrl == 'o' ? 1 : -1),
                                     &kotoha_string_free));
            } else {
                keyEvent.filterAndAccept();
            }
            return;
        case 'j':
        case 'l':
        case 'u':
        case 'k': {
            const uint8_t kind = ctrl == 'l' ? 4 : ctrl == 'k' ? 1 : 0;
            state->setKatakana(kind == 1);
            finishView(this, state, keyEvent, ic,
                       FfiString(kotoha_session_convert_script(session, kind),
                                 &kotoha_string_free));
            return;
        }
        default:
            break;
        }
    }

    if ((sym == FcitxKey_Return || sym == FcitxKey_KP_Enter) && composing &&
        !blockingModifier(key)) {
        commitComposition();
        return;
    }

    // Mozc behaviour: Escape steps out of conversion into the preedit and only
    // the second Escape clears the composition.
    if (sym == FcitxKey_Escape && composing && !blockingModifier(key)) {
        finishView(this, state, keyEvent, ic,
                   FfiString(kotoha_session_escape(session), &kotoha_string_free));
        return;
    }

    if (sym == FcitxKey_BackSpace && composing && !blockingModifier(key)) {
        const bool wasSelecting = state->selecting();
        FfiString json(wasSelecting ? kotoha_session_escape(session)
                                    : kotoha_session_backspace(session),
                       &kotoha_string_free);
        const bool updated = finishView(this, state, keyEvent, ic, std::move(json));
        if (updated && !wasSelecting) {
            dispatchNeural(ic);
        }
        return;
    }

    if (!composing && !blockingModifier(key) && shift && sym == FcitxKey_space) {
        refreshRuntimePrefs(state);
        if (state->shiftSpaceFullwidth()) {
            ic->commitString("\xE3\x80\x80");
            keyEvent.filterAndAccept();
            return;
        }
    }

    if (composing && !blockingModifier(key)) {
        if (!state->selecting() && !shift &&
            (sym == FcitxKey_Left || sym == FcitxKey_Right)) {
            FfiString json(kotoha_session_move_cursor(session, sym == FcitxKey_Right ? 1 : -1),
                           &kotoha_string_free);
            finishView(this, state, keyEvent, ic, std::move(json));
            return;
        }
        if (sym == FcitxKey_Home || sym == FcitxKey_End) {
            if (!state->selecting()) {
                FfiString json(sym == FcitxKey_Home ? kotoha_session_cursor_home(session)
                                                    : kotoha_session_cursor_end(session),
                               &kotoha_string_free);
                finishView(this, state, keyEvent, ic, std::move(json));
            } else {
                keyEvent.filterAndAccept();
            }
            return;
        }
        if (sym == FcitxKey_Delete) {
            if (!state->selecting()) {
                FfiString json(kotoha_session_delete(session), &kotoha_string_free);
                if (finishView(this, state, keyEvent, ic, std::move(json))) {
                    dispatchNeural(ic);
                }
            } else {
                keyEvent.filterAndAccept();
            }
            return;
        }
        if (isKeypadDigitOrOperator(sym)) {
            keyEvent.filterAndAccept();
            return;
        }
    }

    uint8_t ascii = 0;
    if (plainPrintableAscii(key, &ascii)) {
        if (state->selecting() && ascii >= '1' && ascii <= '9') {
            if (const auto page = displayedCandidatePage(*ic, state->lastCandidateCount())) {
                const auto target = page->indexAt(ascii - '1');
                if (!target || applyCandidateSelection(ic, state, *target)) {
                    keyEvent.filterAndAccept();
                }
                return;
            }
        }
        if (state->selecting()) {
            // Mozc type-to-commit: the conversion is committed as-is and the
            // printable key starts a fresh composition.
            if (!commitSession(ic, state, kotoha::NeuralCommitPolicy::BoundedWait)) {
                return;
            }
        } else if (composing && state->cursorAtEnd() && state->autoCommitOnSentenceEnd() &&
                   endsWithSentenceTerminal(state->lastDisplayText()) &&
                   !kotoha::numericTerminalContinuation(state->lastDisplayText(), ascii) &&
                   !sentenceContinuationAscii(ascii)) {
            if (!commitSession(ic, state, kotoha::NeuralCommitPolicy::BoundedWait)) {
                return;
            }
        }
        FfiString json(kotoha_session_key_ascii(session, ascii), &kotoha_string_free);
        if (!json) {
            return;
        }
        const auto typedView = kotoha::parseSessionView(json.get());
        if (!typedView.valid) {
            return;
        }
        // 、 and 。 end the sentence immediately; skip repainting or starting a
        // neural job for a composition that is about to be committed.
        if (!typedView.passthrough && state->autoCommitOnSentenceEnd() &&
            kotoha::shouldAutoCommitOnPunctuation(typedView, ascii)) {
            state->invalidateNeuralCompletion();
            state->setMode(typedView.mode);
            keyEvent.filterAndAccept();
            commitSession(ic, state, kotoha::NeuralCommitPolicy::Skip);
            return;
        }
        if (finishView(this, state, keyEvent, ic, std::move(json))) {
            dispatchNeural(ic);
        }
        return;
    }

    if (sym == FcitxKey_space && state->selecting() && !blockingModifier(key)) {
        cycleCandidate(shift);
        return;
    }

    // Space and Henkan both convert. The conversion itself is synchronous (the
    // lattice is fast); only the neural preview is dispatched to the worker.
    auto convertComposition = [&]() {
        const bool wasSelecting = state->selecting();
        FfiString json(kotoha_session_convert_fast(session), &kotoha_string_free);
        if (finishView(this, state, keyEvent, ic, std::move(json)) && !wasSelecting &&
            state->selecting()) {
            dispatchNeural(ic);
        }
    };
    if ((sym == FcitxKey_space || sym == FcitxKey_Henkan) && composing &&
        !blockingModifier(key)) {
        convertComposition();
        return;
    }

    // Plain Tab accepts a continuation while composing or cycles candidates in
    // Selecting. Without a continuation, composing Tab passes through to the app.
    if (composing && sym == FcitxKey_Tab && !shift && !blockingModifier(key)) {
        if (state->selecting()) {
            cycleCandidate(false);
            return;
        }
        FfiString json(kotoha_session_tab_complete(session), &kotoha_string_free);
        if (json) {
            finishView(this, state, keyEvent, ic, std::move(json));
        }
        return;
    }

    if (composing && !blockingModifier(key) &&
        (sym == FcitxKey_Tab || sym == FcitxKey_ISO_Left_Tab ||
         sym == FcitxKey_Up || sym == FcitxKey_Down)) {
        cycleCandidate(sym == FcitxKey_Up || sym == FcitxKey_ISO_Left_Tab ||
                       (sym == FcitxKey_Tab && shift));
        return;
    }

    if (composing && !blockingModifier(key) &&
        (sym == FcitxKey_Page_Down || sym == FcitxKey_Page_Up)) {
        if (!state->selecting()) {
            kotoha::SessionViewData convertedView;
            FfiString converted(kotoha_session_convert_fast(session), &kotoha_string_free);
            if (!finishView(this, state, keyEvent, ic, std::move(converted), &convertedView)) {
                return;
            }
            if (sym == FcitxKey_Page_Down &&
                convertedView.candidates.size() > kotoha::kCandidatePageSize) {
                FfiString paged(
                    kotoha_session_select_candidate(session, kotoha::kCandidatePageSize),
                    &kotoha_string_free);
                finishView(this, state, keyEvent, ic, std::move(paged));
            }
            return;
        }
        const auto page = displayedCandidatePage(*ic, state->lastCandidateCount());
        if (!page) {
            return;
        }
        const auto target = page->adjacentIndex(state->lastCandidateIndex(),
                                                sym == FcitxKey_Page_Down);
        if (!target) {
            keyEvent.filterAndAccept();
            return;
        }
        FfiString json(kotoha_session_select_candidate(session, *target), &kotoha_string_free);
        finishView(this, state, keyEvent, ic, std::move(json));
        return;
    }

    // Muhenkan alternates hiragana and katakana, exactly like F6/F7.
    if (sym == FcitxKey_Muhenkan && composing && !blockingModifier(key)) {
        state->toggleKatakana();
        const auto kind = static_cast<uint8_t>(state->katakana() ? 1 : 0);
        finishView(this, state, keyEvent, ic,
                   FfiString(kotoha_session_convert_script(session, kind), &kotoha_string_free));
        return;
    }

    // Zenkaku_Hankaku belongs to the global fcitx trigger binding. While
    // composing it is consumed so it cannot reach the application, and the
    // composition is left untouched.
    if (sym == FcitxKey_Zenkaku_Hankaku) {
        if (composing && !blockingModifier(key)) {
            keyEvent.filterAndAccept();
        }
        return;
    }

    if (composing && !blockingModifier(key) && shift &&
        (sym == FcitxKey_Left || sym == FcitxKey_Right)) {
        const int32_t delta = sym == FcitxKey_Right ? 1 : -1;
        finishView(this, state, keyEvent, ic,
                   FfiString(kotoha_session_resize_segment(session, delta), &kotoha_string_free));
        return;
    }
    if (state->selecting() && !blockingModifier(key) && !shift &&
        (sym == FcitxKey_Left || sym == FcitxKey_Right)) {
        FfiString json(sym == FcitxKey_Right ? kotoha_session_next_segment(session)
                                             : kotoha_session_prev_segment(session),
                       &kotoha_string_free);
        finishView(this, state, keyEvent, ic, std::move(json));
        return;
    }
    if (composing && !blockingModifier(key) && sym >= FcitxKey_F6 && sym <= FcitxKey_F10) {
        const auto kind = static_cast<uint8_t>(static_cast<uint32_t>(sym) -
                                               static_cast<uint32_t>(FcitxKey_F6));
        state->setKatakana(kind == 1);
        finishView(this, state, keyEvent, ic,
                   FfiString(kotoha_session_convert_script(session, kind), &kotoha_string_free));
        return;
    }
}

void KotohaAddon::finishContext(fcitx::InputContext *ic, bool allowCommit) {
    if (!ic) {
        return;
    }
    if (auto *state = ic->propertyFor(&stateFactory_)) {
        state->resetNotified();
        if (state->session()) {
            const bool sensitive =
                ic->capabilityFlags().testAny(fcitx::CapabilityFlag::PasswordOrSensitive);
            const std::string program = ic->program();
            const std::string left = sensitive ? std::string() : surroundingLeft(ic);
            kotoha_session_set_context(state->session(), program.c_str(), left.c_str(), sensitive);
            const bool composing = kotoha_session_is_composing(state->session());
            if (!composing) {
                refreshRuntimePrefs(state);
            }
            const bool committed = allowCommit && !sensitive && composing &&
                                   state->autoCommitOnFocusOut() &&
                                   commitSession(ic, state, kotoha::NeuralCommitPolicy::ReadyOnly);
            // A focus-out commit clears the panel but still retains the old field's context.
            state->invalidateNeuralCompletion();
            FfiString json(kotoha_session_reset(state->session()), &kotoha_string_free);
            if (committed) {
                return;
            }
        }
    }
    clearUI(ic);
}

void KotohaAddon::deactivate(const fcitx::InputMethodEntry &entry,
                             fcitx::InputContextEvent &event) {
    FCITX_UNUSED(entry);
    finishContext(event.inputContext(), event.type() != fcitx::EventType::InputContextReset);
}

void KotohaAddon::reset(const fcitx::InputMethodEntry &entry, fcitx::InputContextEvent &event) {
    FCITX_UNUSED(entry);
    // App-issued InputContextReset cancels composition instead of committing it.
    finishContext(event.inputContext(), event.type() == fcitx::EventType::InputContextFocusOut);
}

fcitx::AddonInstance *KotohaEngineFactory::create(fcitx::AddonManager *manager) {
    return new KotohaAddon(manager->instance());
}

FCITX_ADDON_FACTORY(KotohaEngineFactory)
