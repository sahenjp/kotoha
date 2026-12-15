#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <inputscope.h>
#include <msctf.h>
#include <windows.h>

#include "candidate_window.h"
#include "configure.h"
#include "language_bar_item.h"
#include "kotoha.h"

#ifndef __ITfTextInputProcessorEx_INTERFACE_DEFINED__
#define KOTOHA_NEEDS_TEXTINPUTPROCESSOREX_DEFINITION 1
EXTERN_C const GUID IID_ITfTextInputProcessorEx;
class ITfTextInputProcessorEx : public ITfTextInputProcessor {
public:
    virtual HRESULT STDMETHODCALLTYPE ActivateEx(ITfThreadMgr *threadMgr,
                                                  TfClientId clientId,
                                                  DWORD flags) = 0;
};
#endif

// Some MinGW headers omit the layout sink declared in the Windows SDK.
#ifndef __ITfTextLayoutSink_INTERFACE_DEFINED__
enum TfLayoutCode { TF_LC_CREATE, TF_LC_CHANGE, TF_LC_DESTROY };
inline constexpr GUID IID_ITfTextLayoutSink = {
    0x2af2d06a, 0xdd5b, 0x4927, {0xa0, 0xb4, 0x54, 0xf1, 0x9c, 0x91, 0xfa, 0xde}};
class ITfTextLayoutSink : public IUnknown {
public:
    virtual HRESULT STDMETHODCALLTYPE OnLayoutChange(ITfContext *, TfLayoutCode,
                                                      ITfContextView *) = 0;
};
#endif

namespace kotoha {

void moduleAddRef();
void moduleRelease();

struct SessionViewData;

struct ContextProbe {
    bool sensitive = false;
    std::string program;
    std::string surroundingLeft;
};

struct NeuralResult {
    uint64_t revision = 0;
    std::string surface;
};

class KotohaTextService final : public ITfTextInputProcessorEx,
                                public ConfigureMixin,
                                public ITfThreadMgrEventSink,
                                public ITfKeyEventSink,
                                public ITfTextLayoutSink,
                                public ITfCompositionSink {
public:
    KotohaTextService();
    KotohaTextService(const KotohaTextService &) = delete;
    KotohaTextService &operator=(const KotohaTextService &) = delete;
    ~KotohaTextService();

    // IUnknown
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void **object) override;
    ULONG STDMETHODCALLTYPE AddRef() override;
    ULONG STDMETHODCALLTYPE Release() override;

    // ITfTextInputProcessor / ITfTextInputProcessorEx
    HRESULT STDMETHODCALLTYPE Activate(ITfThreadMgr *threadMgr, TfClientId clientId) override;
    HRESULT STDMETHODCALLTYPE ActivateEx(ITfThreadMgr *threadMgr, TfClientId clientId,
                                         DWORD flags) override;
    HRESULT STDMETHODCALLTYPE Deactivate() override;

    // ITfThreadMgrEventSink
    HRESULT STDMETHODCALLTYPE OnInitDocumentMgr(ITfDocumentMgr *documentMgr) override;
    HRESULT STDMETHODCALLTYPE OnUninitDocumentMgr(ITfDocumentMgr *documentMgr) override;
    HRESULT STDMETHODCALLTYPE OnSetFocus(ITfDocumentMgr *focus,
                                         ITfDocumentMgr *previousFocus) override;
    HRESULT STDMETHODCALLTYPE OnPushContext(ITfContext *context) override;
    HRESULT STDMETHODCALLTYPE OnPopContext(ITfContext *context) override;

    // ITfKeyEventSink
    HRESULT STDMETHODCALLTYPE OnSetFocus(BOOL foreground) override;
    HRESULT STDMETHODCALLTYPE OnTestKeyDown(ITfContext *context, WPARAM wParam, LPARAM lParam,
                                            BOOL *eaten) override;
    HRESULT STDMETHODCALLTYPE OnTestKeyUp(ITfContext *context, WPARAM wParam, LPARAM lParam,
                                          BOOL *eaten) override;
    HRESULT STDMETHODCALLTYPE OnKeyDown(ITfContext *context, WPARAM wParam, LPARAM lParam,
                                        BOOL *eaten) override;
    HRESULT STDMETHODCALLTYPE OnKeyUp(ITfContext *context, WPARAM wParam, LPARAM lParam,
                                      BOOL *eaten) override;
    HRESULT STDMETHODCALLTYPE OnPreservedKey(ITfContext *context, REFGUID guid,
                                             BOOL *eaten) override;

    // ITfTextLayoutSink
    HRESULT STDMETHODCALLTYPE OnLayoutChange(ITfContext *context, TfLayoutCode code,
                                              ITfContextView *view) override;

    // ITfCompositionSink
    HRESULT STDMETHODCALLTYPE OnCompositionTerminated(TfEditCookie writeCookie,
                                                      ITfComposition *composition) override;

    void OnCandidateClicked(size_t index);
    void OnNeuralResultMessage();

private:
    using FfiString = std::unique_ptr<char, decltype(&kotoha_string_free)>;
    using SessionPtr = std::unique_ptr<KotohaSession, decltype(&kotoha_session_free)>;

    HRESULT activateInternal(ITfThreadMgr *threadMgr, TfClientId clientId);
    bool adviseSinks();
    void unadviseSinks();
    void setDocument(ITfDocumentMgr *documentMgr);
    void clearDocument();
    void setContext(ITfContext *context);
    void clearCandidates();
    void refreshCandidates();
    void requestLayout();
    std::optional<RECT> readAnchor(TfEditCookie cookie, ITfContext *context,
                                   bool *offscreen = nullptr);
    void commitOnFocusLoss(bool async);

    bool ensureEngineAndSession();
    bool sensitiveContext(ITfContext *context);
    ContextProbe probeContext(ITfContext *context);
    std::string focusedProgramName(ITfContext *context) const;

    bool shouldEatKeyDown(ITfContext *context, WPARAM wParam, LPARAM lParam);
    bool handleKeyDown(ITfContext *context, WPARAM wParam, LPARAM lParam);
    const CandidatePage *visibleCandidatePage(ITfContext *context) const;
    std::optional<size_t> visibleCandidateIndex(ITfContext *context, uint8_t digit) const;
    uint32_t mozcCtrlShortcut(WPARAM wParam, LPARAM lParam) const;
    bool asciiFromKey(WPARAM wParam, LPARAM lParam, uint8_t *ascii, bool consume = false) const;
    bool modifiers(bool *shift, bool *ctrl, bool *alt) const;
    bool blockingModifier() const;

    bool finishView(ITfContext *context, FfiString json, bool *passthrough = nullptr);
    bool applyView(ITfContext *context, const std::string &json);
    bool commitSession(ITfContext *context, bool async = false);
    bool applyCandidateSelection(ITfContext *context, size_t index);
    void dispatchNeural();
    void applyNeural(uint64_t revision, const std::string &surface);
    void resetSessionState();
    void refreshRuntimePrefs();
    std::string commitText(const char *json) const;

    // TSF text access runs through ITfEditSession on the STA UI thread.
    HRESULT StartOrUpdateCompositionEditSession(TfEditCookie editCookie, ITfContext *context,
                                                const std::wstring &text, int caretUtf16);
    HRESULT CommitEditSession(TfEditCookie editCookie, ITfContext *context,
                              const std::wstring &text);
    HRESULT EndCompositionEditSession(TfEditCookie editCookie, ITfContext *context);
    HRESULT GetSurroundingEditSession(TfEditCookie editCookie, ITfContext *context,
                                      ContextProbe *probe);

    bool requestUpdateComposition(ITfContext *context, const std::wstring &text, int caretUtf16,
                                  std::optional<RECT> *anchor);
    bool requestCommitComposition(ITfContext *context, const std::wstring &text, bool sync);
    bool requestEndComposition(ITfContext *context, bool sync);
    bool finishDetachedComposition(ITfContext *context, const std::wstring &text);
    bool requestProbeContext(ITfContext *context, ContextProbe *probe);

    void releaseComposition();
    ITfContext *keyContext(ITfContext *context);

    void startNeuralWorker(HWND notifyWindow);
    void stopNeuralWorker();
    void neuralWorkerMain();
    void submitNeuralRequest(std::string request);

    static LRESULT CALLBACK messageWndProcThunk(HWND hwnd, UINT message, WPARAM wParam,
                                                LPARAM lParam);
    LRESULT messageWndProc(UINT message, WPARAM wParam, LPARAM lParam);
    bool createMessageWindow();
    void destroyMessageWindow();

    std::atomic<long> refs_{1};
    ITfThreadMgr *threadMgr_ = nullptr;
    TfClientId clientId_ = 0;
    DWORD threadMgrCookie_ = TF_INVALID_COOKIE;
    bool keySinkAdvised_ = false;
    ITfDocumentMgr *documentMgr_ = nullptr;
    ITfContext *context_ = nullptr;
    ITfComposition *composition_ = nullptr;
    ITfSource *layoutSource_ = nullptr;
    DWORD layoutCookie_ = TF_INVALID_COOKIE;
    uint64_t layoutGeneration_ = 0;
    bool layoutPending_ = false;
    std::optional<RECT> anchor_;
    std::vector<std::string> candidates_;
    int candidateIndex_ = -1;

    KotohaEngine *engine_ = nullptr;
    SessionPtr session_{nullptr, &kotoha_session_free};
    std::string mode_ = "Direct";
    std::string lastDisplayText_;
    bool katakana_ = false;
    bool hasSessionCandidates_ = false;
    bool autoCommitOnCandidatePick_ = true;
    bool autoCommitOnSentenceEnd_ = true;
    bool autoCommitOnFocusOut_ = true;
    bool shiftSpaceFullwidth_ = true;

    CandidateWindow candidateWindow_;
    InputModeLanguageBar inputModeLanguageBar_;
    HWND messageWindow_ = nullptr;
    HINSTANCE moduleInstance_ = nullptr;

    std::thread neuralThread_;
    mutable std::mutex neuralMutex_;
    std::condition_variable neuralWake_;
    bool neuralStopping_ = false;
    std::optional<std::string> neuralPending_;
    std::deque<NeuralResult> neuralResults_;
    HWND neuralNotifyWindow_ = nullptr;
};

} // namespace kotoha
