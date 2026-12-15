#include "text_service.h"

#include <algorithm>
#include <array>
#include <cwctype>
#include <filesystem>
#include <functional>
#include <string_view>
#include <utility>

#include "candidate_geometry.h"
#include "guid.h"
#include "json.h"
#include "utf_conv.h"

#ifdef __MINGW32__
// mingw-w64 declares the input-scope GUIDs in headers but some releases do
// not carry IID_ITfInputScope in libuuid.
extern "C" const GUID IID_ITfInputScope = {
    0xfde1eaee, 0x6924, 0x4cdf,
    {0x91, 0xe7, 0xda, 0x38, 0xcf, 0xf5, 0x55, 0x9d}};
#endif

#ifdef KOTOHA_NEEDS_TEXTINPUTPROCESSOREX_DEFINITION
extern "C" const GUID IID_ITfTextInputProcessorEx = {
    0x6e4e2102, 0xf9cd, 0x433d,
    {0xb4, 0x96, 0x30, 0x3c, 0xe0, 0x3a, 0x65, 0x07}};
#endif

namespace kotoha {
namespace {

constexpr GUID kGuidPropInputScope = {0x1713dd5a, 0x68e7, 0x4a5b,
    {0x9a, 0xf6, 0x59, 0x2a, 0x59, 0x5c, 0x77, 0x8d}};

constexpr wchar_t kMessageClassName[] = L"KotohaTextServiceMessageWindow";
constexpr UINT WM_KOTOHA_NEURAL_RESULT = WM_APP + 1;
constexpr size_t kSurroundingChars = 256;
const wchar_t kModuleAnchor = 0;

using FfiString = std::unique_ptr<char, decltype(&kotoha_string_free)>;

template <typename T> void releaseInterface(T *&ptr) {
    if (ptr) {
        ptr->Release();
        ptr = nullptr;
    }
}

KotohaEngine *sharedEngine() {
    struct EngineHolder {
        KotohaEngine *engine = nullptr;

        EngineHolder() {
            FfiString path(kotoha_default_dict_path(), &kotoha_string_free);
            if (!path || !*path) {
                return;
            }
            char *error = nullptr;
            engine = kotoha_engine_new(path.get(), &error);
            if (error) {
                kotoha_string_free(error);
            }
        }
        ~EngineHolder() {
            if (engine) {
                kotoha_engine_free(engine);
            }
        }
    };
    static EngineHolder holder;
    return holder.engine;
}

class LambdaEditSession final : public ITfEditSession {
public:
    using Callback = std::function<HRESULT(TfEditCookie)>;

    LambdaEditSession(KotohaTextService *owner, ITfContext *context, Callback callback)
        : owner_(owner), context_(context), callback_(std::move(callback)) {
        if (owner_) {
            owner_->AddRef();
        }
        if (context_) {
            context_->AddRef();
        }
    }

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void **object) override {
        if (!object) {
            return E_INVALIDARG;
        }
        if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_ITfEditSession)) {
            *object = static_cast<ITfEditSession *>(this);
            AddRef();
            return S_OK;
        }
        *object = nullptr;
        return E_NOINTERFACE;
    }

    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }

    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG refs = --refs_;
        if (refs == 0) {
            delete this;
        }
        return refs;
    }

    HRESULT STDMETHODCALLTYPE DoEditSession(TfEditCookie editCookie) override {
        return callback_(editCookie);
    }

    static HRESULT run(KotohaTextService *owner, ITfContext *context, TfClientId clientId,
                       DWORD flags, Callback callback, HRESULT *sessionResult) {
        if (!context || !sessionResult) {
            return E_INVALIDARG;
        }
        *sessionResult = E_FAIL;
        auto *session = new (std::nothrow)
            LambdaEditSession(owner, context, std::move(callback));
        if (!session) {
            return E_OUTOFMEMORY;
        }
        const HRESULT request = context->RequestEditSession(clientId, session, flags, sessionResult);
        session->Release();
        return request;
    }

private:
    ~LambdaEditSession() {
        releaseInterface(context_);
        if (owner_) {
            owner_->Release();
        }
    }

    std::atomic<long> refs_{1};
    KotohaTextService *owner_ = nullptr;
    ITfContext *context_ = nullptr;
    Callback callback_;
};

bool endsWithSentenceTerminal(std::string_view text) {
    static constexpr std::string_view terminals[] = {"。", "！", "？"};
    for (const auto terminal : terminals) {
        if (text.ends_with(terminal)) {
            return true;
        }
    }
    return false;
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

std::string composePreeditUtf8(const SessionViewData &view) {
    std::string utf8;
    bool anySegment = false;
    for (const auto &segment : view.segments) {
        if (!segment.surface.empty()) {
            utf8 += segment.surface;
            anySegment = true;
        }
    }
    if (!view.pendingRomaji.empty() || !anySegment) {
        utf8 += view.pendingRomaji.empty() ? view.displayText : view.pendingRomaji;
    }
    return utf8;
}

std::string baseNameUtf8(const std::wstring &path) {
    const size_t slash = path.find_last_of(L"\\/");
    return wideToUtf8(path.substr(slash == std::wstring::npos ? 0 : slash + 1));
}

bool inputScopeIsSensitive(InputScope scope) {
    return scope == IS_PASSWORD || scope == IS_NUMERIC_PASSWORD || scope == IS_NUMERIC_PIN ||
           scope == IS_ALPHANUMERIC_PIN || scope == IS_ALPHANUMERIC_PIN_SET ||
           scope == IS_PRIVATE;
}

} // namespace

KotohaTextService::KotohaTextService() {
    moduleAddRef();
    candidateWindow_.setClickCallback([this](size_t index) { OnCandidateClicked(index); });
}

KotohaTextService::~KotohaTextService() {
    stopNeuralWorker();
    destroyMessageWindow();
    clearDocument();
    releaseInterface(threadMgr_);
    moduleRelease();
}

HRESULT STDMETHODCALLTYPE KotohaTextService::QueryInterface(REFIID riid, void **object) {
    if (!object) {
        return E_INVALIDARG;
    }
    *object = nullptr;
    if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_ITfTextInputProcessor)) {
        *object = static_cast<ITfTextInputProcessor *>(this);
    } else if (IsEqualIID(riid, IID_ITfTextInputProcessorEx)) {
        *object = static_cast<ITfTextInputProcessorEx *>(this);
    } else if (IsEqualIID(riid, IID_ITfFunction)) {
        *object = static_cast<ITfFunction *>(static_cast<ConfigureMixin *>(this));
    } else if (IsEqualIID(riid, IID_ITfFnConfigure)) {
        *object = static_cast<ITfFnConfigure *>(static_cast<ConfigureMixin *>(this));
    } else if (IsEqualIID(riid, IID_ITfThreadMgrEventSink)) {
        *object = static_cast<ITfThreadMgrEventSink *>(this);
    } else if (IsEqualIID(riid, IID_ITfKeyEventSink)) {
        *object = static_cast<ITfKeyEventSink *>(this);
    } else if (IsEqualIID(riid, IID_ITfTextLayoutSink)) {
        *object = static_cast<ITfTextLayoutSink *>(this);
    } else if (IsEqualIID(riid, IID_ITfCompositionSink)) {
        *object = static_cast<ITfCompositionSink *>(this);
    }
    if (!*object) {
        return E_NOINTERFACE;
    }
    AddRef();
    return S_OK;
}

ULONG STDMETHODCALLTYPE KotohaTextService::AddRef() { return ++refs_; }

ULONG STDMETHODCALLTYPE KotohaTextService::Release() {
    const ULONG refs = --refs_;
    if (refs == 0) {
        delete this;
    }
    return refs;
}

HRESULT STDMETHODCALLTYPE KotohaTextService::Activate(ITfThreadMgr *threadMgr,
                                                       TfClientId clientId) {
    return activateInternal(threadMgr, clientId);
}

HRESULT STDMETHODCALLTYPE KotohaTextService::ActivateEx(ITfThreadMgr *threadMgr,
                                                         TfClientId clientId, DWORD flags) {
    (void)flags;
    return activateInternal(threadMgr, clientId);
}

HRESULT KotohaTextService::activateInternal(ITfThreadMgr *threadMgr, TfClientId clientId) {
    if (!threadMgr) {
        return E_INVALIDARG;
    }
    releaseInterface(threadMgr_);
    threadMgr_ = threadMgr;
    threadMgr_->AddRef();
    clientId_ = clientId;

    HMODULE module = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                               GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&kModuleAnchor), &module)) {
        moduleInstance_ = reinterpret_cast<HINSTANCE>(module);
    }
    if (!moduleInstance_) {
        moduleInstance_ = reinterpret_cast<HINSTANCE>(GetModuleHandleW(L"kotoha_tsf.dll"));
    }

    if (!adviseSinks()) {
        unadviseSinks();
        releaseInterface(threadMgr_);
        return E_FAIL;
    }
    ensureEngineAndSession();
    createMessageWindow();
    candidateWindow_.create(moduleInstance_);

    ITfDocumentMgr *focus = nullptr;
    if (SUCCEEDED(threadMgr_->GetFocus(&focus)) && focus) {
        setDocument(focus);
        focus->Release();
    }
    return S_OK;
}

HRESULT STDMETHODCALLTYPE KotohaTextService::Deactivate() {
    commitOnFocusLoss(false);
    stopNeuralWorker();
    candidateWindow_.destroy();
    destroyMessageWindow();
    clearDocument();
    unadviseSinks();
    releaseInterface(threadMgr_);
    session_.reset();
    return S_OK;
}

bool KotohaTextService::adviseSinks() {
    if (!threadMgr_) {
        return false;
    }
    ITfSource *source = nullptr;
    if (FAILED(threadMgr_->QueryInterface(IID_ITfSource, reinterpret_cast<void **>(&source)))) {
        return false;
    }
    const HRESULT advised = source->AdviseSink(IID_ITfThreadMgrEventSink,
                                               static_cast<ITfThreadMgrEventSink *>(this),
                                               &threadMgrCookie_);
    source->Release();
    if (FAILED(advised)) {
        return false;
    }

    ITfKeystrokeMgr *keystrokeMgr = nullptr;
    if (SUCCEEDED(threadMgr_->QueryInterface(IID_ITfKeystrokeMgr,
                                             reinterpret_cast<void **>(&keystrokeMgr)))) {
        keySinkAdvised_ = SUCCEEDED(keystrokeMgr->AdviseKeyEventSink(clientId_, this, TRUE));
        keystrokeMgr->Release();
    }
    if (keySinkAdvised_) {
        // The tray item is auxiliary UI: a shell/language-bar failure must not
        // prevent text input itself from activating.
        (void)inputModeLanguageBar_.advise(threadMgr_, moduleInstance_);
    }
    return keySinkAdvised_;
}

void KotohaTextService::unadviseSinks() {
    inputModeLanguageBar_.unadvise();
    if (threadMgr_ && threadMgrCookie_ != TF_INVALID_COOKIE) {
        ITfSource *source = nullptr;
        if (SUCCEEDED(threadMgr_->QueryInterface(IID_ITfSource, reinterpret_cast<void **>(&source)))) {
            source->UnadviseSink(threadMgrCookie_);
            source->Release();
        }
        threadMgrCookie_ = TF_INVALID_COOKIE;
    }
    if (threadMgr_ && keySinkAdvised_) {
        ITfKeystrokeMgr *keystrokeMgr = nullptr;
        if (SUCCEEDED(threadMgr_->QueryInterface(IID_ITfKeystrokeMgr,
                                                 reinterpret_cast<void **>(&keystrokeMgr)))) {
            keystrokeMgr->UnadviseKeyEventSink(clientId_);
            keystrokeMgr->Release();
        }
        keySinkAdvised_ = false;
    }
}

HRESULT STDMETHODCALLTYPE KotohaTextService::OnInitDocumentMgr(ITfDocumentMgr *) { return S_OK; }

HRESULT STDMETHODCALLTYPE KotohaTextService::OnUninitDocumentMgr(ITfDocumentMgr *documentMgr) {
    if (documentMgr && documentMgr == documentMgr_) {
        commitOnFocusLoss(true);
        clearDocument();
    }
    return S_OK;
}

HRESULT STDMETHODCALLTYPE KotohaTextService::OnSetFocus(ITfDocumentMgr *focus,
                                                         ITfDocumentMgr *previousFocus) {
    if (previousFocus == documentMgr_ || focus != documentMgr_) {
        commitOnFocusLoss(true);
    }
    setDocument(focus);
    return S_OK;
}

HRESULT STDMETHODCALLTYPE KotohaTextService::OnPushContext(ITfContext *context) {
    ITfDocumentMgr *document = nullptr;
    if (documentMgr_ && context && context != context_ &&
        SUCCEEDED(context->GetDocumentMgr(&document)) && document) {
        if (document == documentMgr_) {
            commitOnFocusLoss(true);
            setContext(context);
        }
        document->Release();
    }
    return S_OK;
}

HRESULT STDMETHODCALLTYPE KotohaTextService::OnPopContext(ITfContext *context) {
    if (context && context == context_) {
        commitOnFocusLoss(true);
        ITfContext *top = nullptr;
        if (documentMgr_) {
            documentMgr_->GetTop(&top);
        }
        setContext(top == context ? nullptr : top);
        releaseInterface(top);
    }
    return S_OK;
}

HRESULT STDMETHODCALLTYPE KotohaTextService::OnSetFocus(BOOL foreground) {
    if (!foreground) {
        commitOnFocusLoss(true);
    }
    return S_OK;
}

void KotohaTextService::setDocument(ITfDocumentMgr *documentMgr) {
    if (documentMgr && documentMgr == documentMgr_) {
        ITfContext *top = nullptr;
        if (SUCCEEDED(documentMgr->GetTop(&top)) && top != context_) {
            commitOnFocusLoss(true);
            setContext(top);
        }
        releaseInterface(top);
        return;
    }
    clearDocument();
    if (!documentMgr) {
        return;
    }
    documentMgr_ = documentMgr;
    documentMgr_->AddRef();
    ITfContext *top = nullptr;
    if (SUCCEEDED(documentMgr_->GetTop(&top)) && top) {
        setContext(top);
        top->Release();
    }
}

void KotohaTextService::clearDocument() {
    setContext(nullptr);
    releaseInterface(documentMgr_);
}

void KotohaTextService::setContext(ITfContext *context) {
    if (context == context_) {
        return;
    }
    ITfContext *old = std::exchange(context_, nullptr);
    releaseComposition();
    if (layoutSource_) {
        layoutSource_->UnadviseSink(layoutCookie_);
        releaseInterface(layoutSource_);
        layoutCookie_ = TF_INVALID_COOKIE;
    }
    releaseInterface(old);

    context_ = context;
    if (!context_) {
        return;
    }
    context_->AddRef();
    if (SUCCEEDED(context_->QueryInterface(IID_ITfSource,
                                            reinterpret_cast<void **>(&layoutSource_))) &&
        FAILED(layoutSource_->AdviseSink(IID_ITfTextLayoutSink,
                                         static_cast<ITfTextLayoutSink *>(this), &layoutCookie_))) {
        releaseInterface(layoutSource_);
        layoutCookie_ = TF_INVALID_COOKIE;
    }
}

void KotohaTextService::commitOnFocusLoss(bool async) {
    clearCandidates();
    anchor_.reset();
    if (!context_ || !session_ || !kotoha_session_is_composing(session_.get())) {
        return;
    }
    refreshRuntimePrefs();
    if (autoCommitOnFocusOut_ && commitSession(context_, async)) {
        return;
    }
    FfiString reset(kotoha_session_reset(session_.get()), &kotoha_string_free);
    requestEndComposition(context_, !async);
    resetSessionState();
}

void KotohaTextService::refreshRuntimePrefs() {
    if (!session_) {
        return;
    }
    FfiString json(kotoha_session_reload_config(session_.get()), &kotoha_string_free);
    if (!json) {
        return;
    }
    const auto view = parseSessionView(json.get());
    if (!view.valid) {
        return;
    }
    autoCommitOnCandidatePick_ = view.autoCommitOnCandidatePick;
    autoCommitOnSentenceEnd_ = view.autoCommitOnSentenceEnd;
    autoCommitOnFocusOut_ = view.autoCommitOnFocusOut;
    shiftSpaceFullwidth_ = view.shiftSpaceFullwidth;
}

void KotohaTextService::releaseComposition() {
    clearCandidates();
    anchor_.reset();
    releaseInterface(composition_);
}

ITfContext *KotohaTextService::keyContext(ITfContext *context) {
    if (!context) {
        return context_;
    }
    if (context_ != context) {
        commitOnFocusLoss(false);
        ITfDocumentMgr *document = nullptr;
        context->GetDocumentMgr(&document);
        releaseInterface(documentMgr_);
        documentMgr_ = document;
        setContext(context);
    }
    return context;
}

bool KotohaTextService::ensureEngineAndSession() {
    if (!engine_) {
        engine_ = sharedEngine();
    }
    if (!engine_) {
        return false;
    }
    if (!session_) {
        session_.reset(kotoha_session_new(engine_));
    }
    return session_ != nullptr;
}

std::string KotohaTextService::focusedProgramName(ITfContext *context) const {
    HWND hwnd = nullptr;
    if (context) {
        ITfContextView *view = nullptr;
        if (SUCCEEDED(context->GetActiveView(&view)) && view) {
            view->GetWnd(&hwnd);
            view->Release();
        }
    }
    if (!hwnd) {
        hwnd = GetForegroundWindow();
    }
    if (!hwnd) {
        return {};
    }

    DWORD processId = 0;
    GetWindowThreadProcessId(hwnd, &processId);
    if (!processId) {
        return {};
    }
    HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, processId);
    if (!process) {
        return {};
    }
    std::array<wchar_t, MAX_PATH> path{};
    DWORD length = static_cast<DWORD>(path.size());
    std::wstring image;
    if (QueryFullProcessImageNameW(process, 0, path.data(), &length)) {
        image.assign(path.data(), length);
    }
    CloseHandle(process);

    if (image.empty()) {
        std::array<wchar_t, MAX_PATH> own{};
        const DWORD ownLength = GetModuleFileNameW(nullptr, own.data(), static_cast<DWORD>(own.size()));
        if (ownLength) {
            image.assign(own.data(), ownLength);
        }
    }
    return baseNameUtf8(image);
}

bool KotohaTextService::sensitiveContext(ITfContext *context) {
    ContextProbe probe;
    if (!requestProbeContext(context, &probe)) {
        // Privacy is fail-closed: if the password/input-scope probe cannot run,
        // Kotoha must not compose or inspect surrounding text on that surface.
        return true;
    }
    return probe.sensitive;
}

ContextProbe KotohaTextService::probeContext(ITfContext *context) {
    ContextProbe probe;
    if (!requestProbeContext(context, &probe)) {
        probe.sensitive = true;
    }
    if (!probe.sensitive) {
        probe.program = focusedProgramName(context);
    }
    return probe;
}

bool KotohaTextService::requestProbeContext(ITfContext *context, ContextProbe *probe) {
    if (!context || !probe) {
        return false;
    }
    HRESULT sessionResult = E_FAIL;
    const HRESULT request = LambdaEditSession::run(
        this, context, clientId_, TF_ES_SYNC | TF_ES_READ,
        [this, context, probe](TfEditCookie cookie) {
            return GetSurroundingEditSession(cookie, context, probe);
        },
        &sessionResult);
    return SUCCEEDED(request) && SUCCEEDED(sessionResult);
}

HRESULT KotohaTextService::GetSurroundingEditSession(TfEditCookie editCookie,
                                                      ITfContext *context,
                                                      ContextProbe *probe) {
    if (!context || !probe) {
        return E_INVALIDARG;
    }

#ifdef TS_SS_PASSWORD
    TF_STATUS status{};
    if (SUCCEEDED(context->GetStatus(&status)) && (status.dwStaticFlags & TS_SS_PASSWORD)) {
        probe->sensitive = true;
    }
#endif

    ITfContextView *view = nullptr;
    if (SUCCEEDED(context->GetActiveView(&view)) && view) {
        HWND hwnd = nullptr;
        if (SUCCEEDED(view->GetWnd(&hwnd)) && hwnd) {
            const LONG_PTR style = GetWindowLongPtrW(hwnd, GWL_STYLE);
            if ((style & ES_PASSWORD) != 0) {
                // Style bits are class-specific. Preserve fail-closed behavior
                // if Windows cannot identify the underlying control.
                wchar_t name[256]{};
                if (!RealGetWindowClassW(hwnd, name, 256) || !_wcsicmp(name, L"Edit") ||
                    !_wcsnicmp(name, L"RichEdit", 8)) {
                    probe->sensitive = true;
                }
            }
        }
        view->Release();
    }

    ULONG fetched = 0;
    TF_SELECTION selection{};
    if (FAILED(context->GetSelection(editCookie, TF_DEFAULT_SELECTION, 1, &selection, &fetched)) ||
        fetched == 0 || !selection.range) {
        return probe->sensitive ? S_OK : E_FAIL;
    }

    ITfReadOnlyProperty *inputScopeProperty = nullptr;
    if (SUCCEEDED(context->GetAppProperty(kGuidPropInputScope, &inputScopeProperty)) &&
        inputScopeProperty) {
        VARIANT value;
        VariantInit(&value);
        if (SUCCEEDED(inputScopeProperty->GetValue(editCookie, selection.range, &value)) &&
            value.vt == VT_UNKNOWN && value.punkVal) {
            ITfInputScope *inputScope = nullptr;
            if (SUCCEEDED(value.punkVal->QueryInterface(IID_ITfInputScope,
                                                        reinterpret_cast<void **>(&inputScope))) &&
                inputScope) {
                InputScope *scopes = nullptr;
                UINT count = 0;
                if (SUCCEEDED(inputScope->GetInputScopes(&scopes, &count)) && scopes) {
                    for (UINT index = 0; index < count; ++index) {
                        if (inputScopeIsSensitive(scopes[index])) {
                            probe->sensitive = true;
                            break;
                        }
                    }
                    CoTaskMemFree(scopes);
                }
                inputScope->Release();
            }
        }
        VariantClear(&value);
        inputScopeProperty->Release();
    }

    if (!probe->sensitive) {
        ITfRange *left = nullptr;
        if (SUCCEEDED(selection.range->Clone(&left)) && left) {
            left->Collapse(editCookie, TF_ANCHOR_START);
            LONG moved = 0;
            left->ShiftStart(editCookie, -static_cast<LONG>(kSurroundingChars), &moved, nullptr);
            std::array<wchar_t, kSurroundingChars + 1> buffer{};
            ULONG length = 0;
            if (SUCCEEDED(left->GetText(editCookie, 0, buffer.data(),
                                        static_cast<ULONG>(buffer.size() - 1), &length)) &&
                length > 0) {
                probe->surroundingLeft = wideToUtf8(std::wstring_view(buffer.data(), length));
            }
            left->Release();
        }
    }

    selection.range->Release();
    return S_OK;
}

HRESULT KotohaTextService::StartOrUpdateCompositionEditSession(
    TfEditCookie editCookie, ITfContext *context, const std::wstring &text, int caretUtf16) {
    if (!context) {
        return E_INVALIDARG;
    }
    if (text.empty()) {
        return EndCompositionEditSession(editCookie, context);
    }

    if (!composition_) {
        ITfInsertAtSelection *insert = nullptr;
        if (FAILED(context->QueryInterface(IID_ITfInsertAtSelection,
                                           reinterpret_cast<void **>(&insert))) ||
            !insert) {
            return E_NOINTERFACE;
        }
        ITfRange *insertRange = nullptr;
        HRESULT insertResult = insert->InsertTextAtSelection(editCookie, TF_IAS_QUERYONLY,
                                                             L"", 0, &insertRange);
        insert->Release();
        if (FAILED(insertResult) || !insertRange) {
            return FAILED(insertResult) ? insertResult : E_FAIL;
        }

        ITfContextComposition *contextComposition = nullptr;
        HRESULT startResult = context->QueryInterface(
            IID_ITfContextComposition, reinterpret_cast<void **>(&contextComposition));
        if (SUCCEEDED(startResult) && contextComposition) {
            startResult = contextComposition->StartComposition(
                editCookie, insertRange, static_cast<ITfCompositionSink *>(this), &composition_);
            contextComposition->Release();
        }
        insertRange->Release();
        if (FAILED(startResult) || !composition_) {
            return FAILED(startResult) ? startResult : E_FAIL;
        }
    }

    ITfRange *range = nullptr;
    HRESULT result = composition_->GetRange(&range);
    if (FAILED(result) || !range) {
        return FAILED(result) ? result : E_FAIL;
    }
    result = range->SetText(editCookie, 0, text.c_str(), static_cast<LONG>(text.size()));
    if (FAILED(result)) {
        range->Release();
        return result;
    }

    caretUtf16 = std::clamp(caretUtf16, 0, static_cast<int>(text.size()));
    ITfRange *caretRange = nullptr;
    if (SUCCEEDED(range->Clone(&caretRange)) && caretRange) {
        if (caretUtf16 == static_cast<int>(text.size())) {
            caretRange->Collapse(editCookie, TF_ANCHOR_END);
        } else {
            caretRange->Collapse(editCookie, TF_ANCHOR_START);
            if (caretUtf16 > 0) {
                LONG moved = 0;
                caretRange->ShiftEnd(editCookie, caretUtf16, &moved, nullptr);
                caretRange->Collapse(editCookie, TF_ANCHOR_END);
            }
        }
        TF_SELECTION selection{};
        selection.range = caretRange;
        selection.style.ase = TF_AE_END;
        selection.style.fInterimChar = FALSE;
        context->SetSelection(editCookie, 1, &selection);
        caretRange->Release();
    }

    range->Release();
    return S_OK;
}

HRESULT KotohaTextService::CommitEditSession(TfEditCookie editCookie, ITfContext *context,
                                              const std::wstring &text) {
    if (!context) {
        return E_INVALIDARG;
    }

    ITfRange *range = nullptr;
    if (!composition_) {
        if (text.empty()) {
            return S_OK;
        }
        ITfInsertAtSelection *insert = nullptr;
        if (FAILED(context->QueryInterface(IID_ITfInsertAtSelection,
                                           reinterpret_cast<void **>(&insert))) ||
            !insert) {
            return E_NOINTERFACE;
        }
        const HRESULT result = insert->InsertTextAtSelection(
            editCookie, TF_IAS_NOQUERY, text.c_str(), static_cast<LONG>(text.size()), &range);
        insert->Release();
        if (FAILED(result)) {
            return result;
        }
    } else {
        auto *composition = composition_;
        HRESULT result = composition->GetRange(&range);
        if (FAILED(result) || !range) {
            return FAILED(result) ? result : E_FAIL;
        }
        if (!text.empty()) {
            result = range->SetText(editCookie, 0, text.c_str(), static_cast<LONG>(text.size()));
        } else {
            result = range->SetText(editCookie, 0, L"", 0);
        }
        if (FAILED(result)) {
            range->Release();
            return result;
        }
        if (SUCCEEDED(composition->EndComposition(editCookie)) && composition_ == composition) {
            releaseComposition();
        }
    }

    if (range) {
        range->Collapse(editCookie, TF_ANCHOR_END);
        TF_SELECTION selection{};
        selection.range = range;
        selection.style.ase = TF_AE_END;
        selection.style.fInterimChar = FALSE;
        context->SetSelection(editCookie, 1, &selection);
        range->Release();
    }
    return S_OK;
}

HRESULT KotohaTextService::EndCompositionEditSession(TfEditCookie editCookie,
                                                      ITfContext *context) {
    (void)context;
    if (!composition_) {
        return S_OK;
    }
    ITfRange *range = nullptr;
    if (SUCCEEDED(composition_->GetRange(&range)) && range) {
        range->SetText(editCookie, 0, L"", 0);
        range->Release();
    }
    const HRESULT result = composition_->EndComposition(editCookie);
    releaseComposition();
    return result;
}

std::optional<RECT> KotohaTextService::readAnchor(TfEditCookie cookie, ITfContext *context,
                                                  bool *offscreen) {
    if (!composition_ || context != context_) {
        return std::nullopt;
    }
    ITfRange *range = nullptr;
    if (FAILED(composition_->GetRange(&range)) || !range) {
        return std::nullopt;
    }
    ITfContextView *view = nullptr;
    if (FAILED(context->GetActiveView(&view)) || !view) {
        range->Release();
        return std::nullopt;
    }

    auto extent = [&](ITfRange *target) -> std::optional<RECT> {
        RECT rect{};
        BOOL clipped = FALSE;
        if (view->GetTextExt(cookie, target, &rect, &clipped) != S_OK) {
            return std::nullopt;
        }
        if (!validAnchor(rect) || !anchorMonitor(rect)) {
            if (offscreen) {
                *offscreen = true;
            }
            return std::nullopt;
        }
        return rect;
    };

    // Measure the selection only when it belongs to this composition.
    std::optional<RECT> anchor;
    TF_SELECTION selection{};
    ULONG fetched = 0;
    if (SUCCEEDED(context->GetSelection(cookie, TF_DEFAULT_SELECTION, 1, &selection, &fetched)) &&
        fetched && selection.range) {
        LONG start = 0;
        LONG end = 0;
        if (SUCCEEDED(selection.range->CompareStart(cookie, range, TF_ANCHOR_START, &start)) &&
            SUCCEEDED(selection.range->CompareEnd(cookie, range, TF_ANCHOR_END, &end)) &&
            start >= 0 && end <= 0) {
            anchor = extent(selection.range);
        }
        selection.range->Release();
    }
    if (const auto text = extent(range)) {
        if (!anchor) {
            anchor = text;
        } else if (anchorMonitor(*anchor) == anchorMonitor(*text)) {
            anchor = compositionAnchor(*anchor, *text);
        }
    }
    view->Release();
    range->Release();
    return anchor;
}

void KotohaTextService::clearCandidates() {
    ++layoutGeneration_;
    layoutPending_ = false;
    candidates_.clear();
    candidateIndex_ = -1;
    candidateWindow_.hide();
}

void KotohaTextService::refreshCandidates() {
    if (anchor_ && !candidates_.empty()) {
        candidateWindow_.show(candidates_, candidateIndex_, *anchor_);
    } else {
        candidateWindow_.hide();
    }
}

void KotohaTextService::requestLayout() {
    if (!context_ || !composition_ || candidates_.empty() || layoutPending_) {
        return;
    }
    layoutPending_ = true;
    const auto generation = layoutGeneration_;
    HRESULT result = E_FAIL;
    const HRESULT request = LambdaEditSession::run(
        this, context_, clientId_, TF_ES_ASYNC | TF_ES_READ,
        [this, context = context_, generation](TfEditCookie cookie) {
            if (context != context_ || generation != layoutGeneration_) {
                return S_OK;
            }
            bool offscreen = false;
            const auto anchor = readAnchor(cookie, context, &offscreen);
            if (context == context_ && generation == layoutGeneration_) {
                layoutPending_ = false;
                if (anchor || offscreen) {
                    anchor_ = anchor;
                    refreshCandidates();
                }
            }
            return S_OK;
        },
        &result);
    if ((FAILED(request) || FAILED(result)) && generation == layoutGeneration_) {
        layoutPending_ = false;
    }
}

HRESULT STDMETHODCALLTYPE KotohaTextService::OnLayoutChange(ITfContext *context, TfLayoutCode code,
                                                            ITfContextView *) {
    if (context == context_) {
        if (code == TF_LC_DESTROY) {
            ++layoutGeneration_;
            layoutPending_ = false;
            anchor_.reset();
            candidateWindow_.hide();
        } else {
            requestLayout();
        }
    }
    return S_OK;
}

bool KotohaTextService::requestUpdateComposition(ITfContext *context, const std::wstring &text,
                                                  int caretUtf16, std::optional<RECT> *anchor) {
    if (!context || context != context_) {
        return false;
    }
    HRESULT sessionResult = E_FAIL;
    const HRESULT request = LambdaEditSession::run(
        this, context, clientId_, TF_ES_SYNC | TF_ES_READWRITE,
        [this, context, &text, caretUtf16, anchor](TfEditCookie cookie) {
            HRESULT result = StartOrUpdateCompositionEditSession(cookie, context, text, caretUtf16);
            if (SUCCEEDED(result) && anchor) {
                *anchor = readAnchor(cookie, context);
            }
            return result;
        },
        &sessionResult);
    return SUCCEEDED(request) && SUCCEEDED(sessionResult);
}

bool KotohaTextService::finishDetachedComposition(ITfContext *context, const std::wstring &text) {
    if (!composition_ || context != context_) {
        return false;
    }
    // Transfer our COM reference to the edit. A later focus change or keystroke
    // can replace composition_ before the write lock is granted. Never insert
    // at the new selection or move it from this callback.
    std::shared_ptr<ITfComposition> target(std::exchange(composition_, nullptr),
                                           [](ITfComposition *p) { p->Release(); });
    clearCandidates();
    anchor_.reset();
    HRESULT result = E_FAIL;
    const HRESULT request = LambdaEditSession::run(
        this, context, clientId_, TF_ES_ASYNCDONTCARE | TF_ES_READWRITE,
        [target, text](TfEditCookie cookie) -> HRESULT {
            ITfRange *range = nullptr;
            HRESULT hr = target->GetRange(&range);
            if (FAILED(hr) || !range) {
                return FAILED(hr) ? hr : E_FAIL;
            }
            hr = range->SetText(cookie, 0, text.c_str(), static_cast<LONG>(text.size()));
            range->Release();
            const HRESULT ended = target->EndComposition(cookie);
            return FAILED(hr) ? hr : ended;
        },
        &result);
    return SUCCEEDED(request) && SUCCEEDED(result);
}

bool KotohaTextService::requestCommitComposition(ITfContext *context, const std::wstring &text,
                                                  bool sync) {
    if (!context) {
        return false;
    }
    if (!sync) {
        return finishDetachedComposition(context, text);
    }
    HRESULT sessionResult = E_FAIL;
    const HRESULT request = LambdaEditSession::run(
        this, context, clientId_, TF_ES_SYNC | TF_ES_READWRITE,
        [this, context, text](TfEditCookie cookie) {
            return CommitEditSession(cookie, context, text);
        },
        &sessionResult);
    return SUCCEEDED(request) && SUCCEEDED(sessionResult);
}

bool KotohaTextService::requestEndComposition(ITfContext *context, bool sync) {
    if (!context) {
        return false;
    }
    if (!sync) {
        return finishDetachedComposition(context, L"");
    }
    HRESULT sessionResult = E_FAIL;
    const HRESULT request = LambdaEditSession::run(
        this, context, clientId_, TF_ES_SYNC | TF_ES_READWRITE,
        [this, context](TfEditCookie cookie) {
            return EndCompositionEditSession(cookie, context);
        },
        &sessionResult);
    return SUCCEEDED(request) && SUCCEEDED(sessionResult);
}

HRESULT STDMETHODCALLTYPE KotohaTextService::OnCompositionTerminated(
    TfEditCookie writeCookie, ITfComposition *composition) {
    (void)writeCookie;
    if (composition && composition == composition_) {
        releaseComposition();
        FfiString reset(kotoha_session_reset(session_.get()), &kotoha_string_free);
        resetSessionState();
    }
    return S_OK;
}

std::string KotohaTextService::commitText(const char *json) const {
    JsonValue root;
    if (!json || !parseJson(json, root)) {
        return {};
    }
    return jsonString(root, "text");
}

bool KotohaTextService::finishView(ITfContext *context, FfiString json, bool *passthrough) {
    if (passthrough) {
        *passthrough = false;
    }
    if (!json) {
        return false;
    }
    return applyView(context, json.get());
}

bool KotohaTextService::applyView(ITfContext *context, const std::string &json) {
    SessionViewData view = parseSessionView(json);
    if (!view.valid) {
        clearCandidates();
        return false;
    }
    mode_ = view.mode;
    hasSessionCandidates_ = !view.candidates.empty();
    lastDisplayText_ = view.displayText;
    autoCommitOnCandidatePick_ = view.autoCommitOnCandidatePick;
    autoCommitOnSentenceEnd_ = view.autoCommitOnSentenceEnd;
    autoCommitOnFocusOut_ = view.autoCommitOnFocusOut;
    shiftSpaceFullwidth_ = view.shiftSpaceFullwidth;

    const bool showCandidates = context == context_ && view.showsCandidatePopup();
    if (!showCandidates) {
        clearCandidates();
    }
    if (view.passthrough) {
        requestEndComposition(context, true);
        return false;
    }

    const std::string preeditUtf8 = composePreeditUtf8(view);
    const std::wstring preedit = utf8ToWide(preeditUtf8);
    if (preedit.empty() || !view.composing) {
        clearCandidates();
        requestEndComposition(context, true);
        return true;
    }

    const int caretUtf16 = utf8CharOffsetToUtf16(preeditUtf8, view.cursorChar);
    const auto generation = layoutGeneration_;
    std::optional<RECT> anchor;
    if (!requestUpdateComposition(context, preedit, caretUtf16, showCandidates ? &anchor : nullptr)) {
        clearCandidates();
        return false;
    }

    if (showCandidates && context == context_ && composition_) {
        // The first layout notification can arrive inside the write session,
        // before we have candidates to refresh.
        const bool firstPage = candidates_.empty();
        candidates_ = std::move(view.candidates);
        candidateIndex_ = view.candidateIndex;
        if (generation != layoutGeneration_) {
            anchor.reset();
        }
        if (anchor) {
            anchor_ = anchor;
        }
        refreshCandidates();
        if (firstPage || !anchor) {
            requestLayout();
        }
    }
    return true;
}

bool KotohaTextService::commitSession(ITfContext *context, bool async) {
    if (!context || !session_) {
        return false;
    }
    FfiString json(kotoha_session_commit(session_.get()), &kotoha_string_free);
    if (!json) {
        return false;
    }
    const std::string text = commitText(json.get());
    const std::wstring wide = utf8ToWide(text);
    resetSessionState();
    bool committed = requestCommitComposition(context, wide, !async);
    if (!committed && !async) {
        committed = requestCommitComposition(context, wide, false);
    }
    return committed;
}

void KotohaTextService::resetSessionState() {
    mode_ = "Direct";
    katakana_ = false;
    lastDisplayText_.clear();
    hasSessionCandidates_ = false;
    clearCandidates();
}

bool KotohaTextService::applyCandidateSelection(ITfContext *context, size_t index) {
    if (!context || !session_) {
        return false;
    }
    auto *session = session_.get();
    FfiString json(kotoha_session_select_candidate(session, index), &kotoha_string_free);
    if (!json) {
        return false;
    }
    const auto view = parseSessionView(json.get());
    if (!view.valid) {
        return false;
    }

    if (view.segments.size() <= 1 || view.focusedSegment + 1 >= view.segments.size()) {
        if (autoCommitOnCandidatePick_) {
            return commitSession(context, false);
        }
        return finishView(context, std::move(json));
    }

    FfiString advanced(kotoha_session_next_segment(session), &kotoha_string_free);
    if (!advanced) {
        return false;
    }
    return finishView(context, std::move(advanced));
}

void KotohaTextService::OnCandidateClicked(size_t index) {
    const auto *page = visibleCandidatePage(context_);
    if (!session_ || !page || !page->contains(index)) {
        return;
    }
    applyCandidateSelection(context_, index);
}

void KotohaTextService::dispatchNeural() {
    if (!engine_ || !kotoha_engine_has_neural(engine_) || !session_) {
        return;
    }
    FfiString request(kotoha_session_prepare_neural(session_.get()), &kotoha_string_free);
    if (!request) {
        return;
    }
    submitNeuralRequest(request.get());
}

void KotohaTextService::applyNeural(uint64_t revision, const std::string &surface) {
    if (!context_ || !session_ || surface.empty()) {
        return;
    }
    FfiString json(kotoha_session_apply_neural(session_.get(), revision, surface.c_str()),
                   &kotoha_string_free);
    if (!json) {
        return;
    }
    applyView(context_, json.get());
}

void KotohaTextService::startNeuralWorker(HWND notifyWindow) {
    stopNeuralWorker();
    if (!engine_ || !kotoha_engine_has_neural(engine_) || !notifyWindow) {
        return;
    }
    neuralNotifyWindow_ = notifyWindow;
    {
        std::lock_guard<std::mutex> lock(neuralMutex_);
        neuralStopping_ = false;
        neuralPending_.reset();
        neuralResults_.clear();
    }
    neuralThread_ = std::thread([this] { neuralWorkerMain(); });
}

void KotohaTextService::stopNeuralWorker() {
    {
        std::lock_guard<std::mutex> lock(neuralMutex_);
        neuralStopping_ = true;
        neuralPending_.reset();
    }
    neuralWake_.notify_all();
    if (neuralThread_.joinable()) {
        neuralThread_.join();
    }
    std::lock_guard<std::mutex> lock(neuralMutex_);
    neuralResults_.clear();
    neuralNotifyWindow_ = nullptr;
}

void KotohaTextService::submitNeuralRequest(std::string request) {
    if (request.empty() || !neuralNotifyWindow_) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(neuralMutex_);
        if (neuralStopping_) {
            return;
        }
        // Coalescing by design: only the newest composition needs an expensive
        // neural inference, so fast typing can never build a backlog.
        neuralPending_ = std::move(request);
    }
    neuralWake_.notify_one();
}

void KotohaTextService::neuralWorkerMain() {
    for (;;) {
        std::string request;
        {
            std::unique_lock<std::mutex> lock(neuralMutex_);
            neuralWake_.wait(lock, [this] { return neuralStopping_ || neuralPending_.has_value(); });
            if (neuralStopping_) {
                return;
            }
            request = std::move(*neuralPending_);
            neuralPending_.reset();
        }

        FfiString result(kotoha_engine_infer_neural(engine_, request.c_str()),
                         &kotoha_string_free);
        if (!result) {
            continue;
        }
        JsonValue root;
        if (!parseJson(result.get(), root)) {
            continue;
        }
        const auto *revisionField = root.get("revision");
        const auto *revision = revisionField ? revisionField->unsignedInteger() : nullptr;
        const auto *surfaceField = root.get("surface");
        const auto *surface = surfaceField ? surfaceField->string() : nullptr;
        if (!revision || !surface || surface->empty()) {
            continue;
        }

        HWND notify = nullptr;
        {
            std::lock_guard<std::mutex> lock(neuralMutex_);
            if (neuralStopping_) {
                return;
            }
            neuralResults_.push_back(NeuralResult{*revision, *surface});
            notify = neuralNotifyWindow_;
        }
        if (notify) {
            PostMessageW(notify, WM_KOTOHA_NEURAL_RESULT, 0, 0);
        }
    }
}

void KotohaTextService::OnNeuralResultMessage() {
    for (;;) {
        NeuralResult result;
        {
            std::lock_guard<std::mutex> lock(neuralMutex_);
            if (neuralResults_.empty()) {
                return;
            }
            result = std::move(neuralResults_.front());
            neuralResults_.pop_front();
        }
        applyNeural(result.revision, result.surface);
    }
}

bool KotohaTextService::createMessageWindow() {
    if (messageWindow_ || !moduleInstance_) {
        return messageWindow_ != nullptr;
    }
    WNDCLASSEXW cls{};
    if (!GetClassInfoExW(moduleInstance_, kMessageClassName, &cls)) {
        cls.cbSize = sizeof(cls);
        cls.lpfnWndProc = &KotohaTextService::messageWndProcThunk;
        cls.hInstance = moduleInstance_;
        cls.lpszClassName = kMessageClassName;
        if (!RegisterClassExW(&cls)) {
            return false;
        }
    }
    messageWindow_ = CreateWindowExW(0, kMessageClassName, L"Kotoha Message Window", 0,
                                     0, 0, 0, 0, HWND_MESSAGE, nullptr, moduleInstance_, this);
    if (!messageWindow_) {
        return false;
    }
    startNeuralWorker(messageWindow_);
    return true;
}

void KotohaTextService::destroyMessageWindow() {
    stopNeuralWorker();
    if (messageWindow_) {
        DestroyWindow(messageWindow_);
        messageWindow_ = nullptr;
    }
}

LRESULT CALLBACK KotohaTextService::messageWndProcThunk(HWND hwnd, UINT message,
                                                         WPARAM wParam, LPARAM lParam) {
    KotohaTextService *self = nullptr;
    if (message == WM_NCCREATE) {
        const auto *create = reinterpret_cast<CREATESTRUCTW *>(lParam);
        self = static_cast<KotohaTextService *>(create->lpCreateParams);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        self->messageWindow_ = hwnd;
    } else {
        self = reinterpret_cast<KotohaTextService *>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }
    if (self) {
        return self->messageWndProc(message, wParam, lParam);
    }
    return DefWindowProcW(hwnd, message, wParam, lParam);
}

LRESULT KotohaTextService::messageWndProc(UINT message, WPARAM wParam, LPARAM lParam) {
    (void)wParam;
    (void)lParam;
    if (message == WM_KOTOHA_NEURAL_RESULT) {
        OnNeuralResultMessage();
        return 0;
    }
    return DefWindowProcW(messageWindow_, message, wParam, lParam);
}

bool KotohaTextService::modifiers(bool *shift, bool *ctrl, bool *alt) const {
    if (shift) {
        *shift = (GetKeyState(VK_SHIFT) & 0x8000) != 0;
    }
    if (ctrl) {
        *ctrl = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
    }
    if (alt) {
        *alt = (GetKeyState(VK_MENU) & 0x8000) != 0;
    }
    return true;
}

bool KotohaTextService::blockingModifier() const {
    bool shift = false;
    bool ctrl = false;
    bool alt = false;
    modifiers(&shift, &ctrl, &alt);
    (void)shift;
    return ctrl || alt || (GetKeyState(VK_LWIN) & 0x8000) != 0 ||
           (GetKeyState(VK_RWIN) & 0x8000) != 0;
}

bool KotohaTextService::asciiFromKey(WPARAM wParam, LPARAM lParam, uint8_t *ascii,
                                     bool consume) const {
    if (!ascii || blockingModifier()) {
        return false;
    }

    BYTE keyboard[256]{};
    if (!GetKeyboardState(keyboard)) {
        return false;
    }
    const UINT scan = static_cast<UINT>((static_cast<ULONG_PTR>(lParam) >> 16) & 0xff);
    std::array<wchar_t, 8> chars{};
    // Both key testing and handling probe the same event. Preserve pending
    // dead keys and leave non-ASCII translations to the host application.
    constexpr UINT preserveState = 1u << 2;
    const int count =
        ToUnicodeEx(static_cast<UINT>(wParam), scan, keyboard, chars.data(),
                    static_cast<int>(chars.size()), preserveState, GetKeyboardLayout(0));
    if (count == 1 && chars[0] >= 0x21 && chars[0] <= 0x7e) {
        *ascii = static_cast<uint8_t>(chars[0]);
        // A dead key followed by Space can yield an ASCII accent. Advance
        // keyboard state once, only when the host won't translate the key.
        if (consume && wParam == VK_SPACE) {
            ToUnicodeEx(static_cast<UINT>(wParam), scan, keyboard, chars.data(),
                        static_cast<int>(chars.size()), 0, GetKeyboardLayout(0));
        }
        return true;
    }

    return false;
}

uint32_t KotohaTextService::mozcCtrlShortcut(WPARAM wParam, LPARAM lParam) const {
    (void)lParam;
    bool shift = false;
    bool ctrl = false;
    bool alt = false;
    modifiers(&shift, &ctrl, &alt);
    if (!ctrl || shift || alt || (GetKeyState(VK_LWIN) & 0x8000) != 0 ||
        (GetKeyState(VK_RWIN) & 0x8000) != 0) {
        return 0;
    }
    switch (wParam) {
    case VK_TAB:
        return 'i';
    case VK_BACK:
        return 'h';
    case VK_RETURN:
        return 'm';
    default:
        break;
    }
    if (wParam >= 'A' && wParam <= 'Z') {
        const uint32_t lower = static_cast<uint32_t>(wParam - 'A' + 'a');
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
    return 0;
}

const CandidatePage *KotohaTextService::visibleCandidatePage(ITfContext *context) const {
    if (!context_ || (context && context != context_)) {
        return nullptr;
    }
    return candidateWindow_.visiblePage();
}

std::optional<size_t> KotohaTextService::visibleCandidateIndex(ITfContext *context,
                                                               uint8_t digit) const {
    const auto *page = visibleCandidatePage(context);
    return page ? page->indexAt(digit - '1') : std::nullopt;
}

bool KotohaTextService::shouldEatKeyDown(ITfContext *context, WPARAM wParam, LPARAM lParam) {
    if (!session_) {
        return false;
    }
    const bool composing = kotoha_session_is_composing(session_.get());
    const bool selecting = mode_ == "Selecting";
    bool shift = false;
    bool ctrl = false;
    bool alt = false;
    modifiers(&shift, &ctrl, &alt);
    const bool blocked = blockingModifier();

    if (const auto shortcut = mozcCtrlShortcut(wParam, lParam); composing && shortcut) {
        switch (shortcut) {
        case 'a':
        case 'e':
        case 'd':
            return !selecting;
        case 'i':
        case 'o':
            return selecting;
        default:
            return true;
        }
    }
    uint8_t ascii = 0;
    if (asciiFromKey(wParam, lParam, &ascii)) {
        if (selecting && ascii >= '1' && ascii <= '9') {
            return !blocked && visibleCandidateIndex(context, ascii).has_value();
        }
        return true;
    }
    if (!blocked && shift && wParam == VK_SPACE && !composing && shiftSpaceFullwidth_) {
        return true;
    }
    if (!composing) {
        return false;
    }
    if (!blocked &&
        (wParam == VK_RETURN || wParam == VK_ESCAPE || wParam == VK_BACK ||
         wParam == VK_SPACE || wParam == VK_TAB || wParam == VK_CONVERT ||
         wParam == VK_NONCONVERT || (wParam >= VK_F6 && wParam <= VK_F10))) {
        return true;
    }
    if (!blocked && !selecting &&
        (wParam == VK_DELETE || wParam == VK_HOME || wParam == VK_END)) {
        return true;
    }
    if (wParam == VK_PRIOR || wParam == VK_NEXT) {
        return !blocked && visibleCandidatePage(context);
    }
    if (!blocked && (wParam == VK_LEFT || wParam == VK_RIGHT || wParam == VK_UP ||
                     wParam == VK_DOWN)) {
        return true;
    }
    if (wParam == VK_KANJI) {
        return !blocked;
    }
    return false;
}

HRESULT STDMETHODCALLTYPE KotohaTextService::OnTestKeyDown(ITfContext *context, WPARAM wParam,
                                                            LPARAM lParam, BOOL *eaten) {
    if (!eaten) {
        return E_INVALIDARG;
    }
    *eaten = FALSE;
    if (!ensureEngineAndSession() || sensitiveContext(context)) {
        return S_OK;
    }
    *eaten = shouldEatKeyDown(context, wParam, lParam) ? TRUE : FALSE;
    return S_OK;
}

HRESULT STDMETHODCALLTYPE KotohaTextService::OnTestKeyUp(ITfContext *, WPARAM, LPARAM,
                                                          BOOL *eaten) {
    if (!eaten) {
        return E_INVALIDARG;
    }
    *eaten = FALSE;
    return S_OK;
}

HRESULT STDMETHODCALLTYPE KotohaTextService::OnKeyUp(ITfContext *, WPARAM, LPARAM,
                                                      BOOL *eaten) {
    if (!eaten) {
        return E_INVALIDARG;
    }
    *eaten = FALSE;
    return S_OK;
}

HRESULT STDMETHODCALLTYPE KotohaTextService::OnPreservedKey(ITfContext *, REFGUID,
                                                             BOOL *eaten) {
    if (!eaten) {
        return E_INVALIDARG;
    }
    *eaten = FALSE;
    return S_OK;
}

bool KotohaTextService::handleKeyDown(ITfContext *context, WPARAM wParam, LPARAM lParam) {
    context = keyContext(context);
    if (!context || !ensureEngineAndSession()) {
        return false;
    }
    auto *session = session_.get();

    ContextProbe probe = probeContext(context);
    kotoha_session_set_context(session, probe.program.c_str(), probe.surroundingLeft.c_str(),
                               probe.sensitive);
    if (probe.sensitive) {
        resetSessionState();
        FfiString reset(kotoha_session_reset(session), &kotoha_string_free);
        return false;
    }

    const bool selecting = mode_ == "Selecting";
    const bool composing = kotoha_session_is_composing(session);
    bool shift = false;
    bool ctrlDown = false;
    bool altDown = false;
    modifiers(&shift, &ctrlDown, &altDown);
    const bool blocked = blockingModifier();
    (void)ctrlDown;
    (void)altDown;

    auto finish = [this, context](FfiString json) {
        return finishView(context, std::move(json));
    };
    auto commitComposition = [this, context]() { return commitSession(context, false); };

    // Live suggestions start at the first or last entry. With no suggestions,
    // convert first so reverse navigation can wrap from the first candidate.
    auto cycleCandidate = [&](bool reverse) {
        FfiString json(nullptr, &kotoha_string_free);
        if (reverse) {
            json.reset(kotoha_session_prev_candidate(session));
        } else if (selecting) {
            json.reset(kotoha_session_next_candidate(session));
        } else if (hasSessionCandidates_) {
            json.reset(kotoha_session_select_candidate(session, 0));
        }
        if (!json && !selecting && !hasSessionCandidates_) {
            json.reset(kotoha_session_convert_fast(session));
            if (reverse && json) {
                FfiString previous(kotoha_session_prev_candidate(session), &kotoha_string_free);
                if (previous) {
                    json = std::move(previous);
                }
            }
        }
        const bool updated = finish(std::move(json));
        if (updated && !selecting && mode_ == "Selecting") {
            dispatchNeural();
        }
        return updated;
    };

    if (const uint32_t ctrl = mozcCtrlShortcut(wParam, lParam); ctrl && composing) {
        switch (ctrl) {
        case 'm':
            return commitComposition();
        case 'g':
            return finish(FfiString(kotoha_session_escape(session), &kotoha_string_free));
        case 'h': {
            FfiString json(selecting ? kotoha_session_escape(session)
                                     : kotoha_session_backspace(session),
                           &kotoha_string_free);
            const bool updated = finish(std::move(json));
            if (updated && mode_ != "Selecting") {
                dispatchNeural();
            }
            return updated;
        }
        case 'n':
        case 'p':
            return cycleCandidate(ctrl == 'p');
        case 'f':
        case 'b':
            if (selecting) {
                return finish(FfiString(ctrl == 'f' ? kotoha_session_next_segment(session)
                                                    : kotoha_session_prev_segment(session),
                                        &kotoha_string_free));
            }
            return finish(FfiString(kotoha_session_move_cursor(session, ctrl == 'f' ? 1 : -1),
                                    &kotoha_string_free));
        case 'a':
        case 'e':
            if (!selecting) {
                return finish(FfiString(ctrl == 'a' ? kotoha_session_cursor_home(session)
                                                    : kotoha_session_cursor_end(session),
                                        &kotoha_string_free));
            }
            return false;
        case 'd':
            if (!selecting) {
                const bool updated = finish(FfiString(kotoha_session_delete(session),
                                                      &kotoha_string_free));
                if (updated) {
                    dispatchNeural();
                }
                return updated;
            }
            return false;
        case 'i':
        case 'o':
            if (selecting) {
                return finish(FfiString(
                    kotoha_session_resize_segment(session, ctrl == 'o' ? 1 : -1),
                    &kotoha_string_free));
            }
            return false;
        case 'j':
        case 'l':
        case 'u':
        case 'k': {
            const uint8_t kind = ctrl == 'l' ? 4 : ctrl == 'k' ? 1 : 0;
            return finish(FfiString(kotoha_session_convert_script(session, kind),
                                    &kotoha_string_free));
        }
        default:
            break;
        }
    }

    if (wParam == VK_RETURN && composing && !blocked) {
        return commitComposition();
    }

    if (wParam == VK_ESCAPE && composing && !blocked) {
        return finish(FfiString(kotoha_session_escape(session), &kotoha_string_free));
    }

    if (wParam == VK_BACK && composing && !blocked) {
        FfiString json(selecting ? kotoha_session_escape(session)
                                 : kotoha_session_backspace(session),
                       &kotoha_string_free);
        const bool updated = finish(std::move(json));
        if (updated) {
            dispatchNeural();
        }
        return updated;
    }

    if (!composing && !blocked && shift && wParam == VK_SPACE && shiftSpaceFullwidth_) {
        // A direct-mode Shift+Space is the fullwidth ideographic space.
        const std::wstring fullwidthSpace = utf8ToWide("\xE3\x80\x80");
        return requestCommitComposition(context, fullwidthSpace, true);
    }

    if (composing && !selecting) {
        if (!blocked && !shift && (wParam == VK_LEFT || wParam == VK_RIGHT)) {
            return finish(FfiString(
                kotoha_session_move_cursor(session, wParam == VK_RIGHT ? 1 : -1),
                &kotoha_string_free));
        }
        if (!blocked && (wParam == VK_HOME || wParam == VK_END)) {
            return finish(FfiString(wParam == VK_HOME ? kotoha_session_cursor_home(session)
                                                      : kotoha_session_cursor_end(session),
                                    &kotoha_string_free));
        }
        if (!blocked && wParam == VK_DELETE) {
            const bool updated =
                finish(FfiString(kotoha_session_delete(session), &kotoha_string_free));
            if (updated) {
                dispatchNeural();
            }
            return updated;
        }
    }

    uint8_t ascii = 0;
    if (asciiFromKey(wParam, lParam, &ascii, true)) {
        if (selecting && ascii >= '1' && ascii <= '9') {
            const auto target = visibleCandidateIndex(context, ascii);
            return !blocked && target && applyCandidateSelection(context, *target);
        }
        if (selecting) {
            commitComposition();
        } else if (composing && autoCommitOnSentenceEnd_ &&
                   endsWithSentenceTerminal(lastDisplayText_) &&
                   !sentenceContinuationAscii(ascii)) {
            commitComposition();
        }
        const bool updated = finish(FfiString(kotoha_session_key_ascii(session, ascii),
                                              &kotoha_string_free));
        if (updated) {
            dispatchNeural();
        }
        return updated;
    }

    if (wParam == VK_SPACE && selecting && !blocked) {
        return cycleCandidate(shift);
    }

    if ((wParam == VK_SPACE || wParam == VK_CONVERT) && composing && !blocked) {
        const bool updated =
            finish(FfiString(kotoha_session_convert_fast(session), &kotoha_string_free));
        if (updated && !selecting && mode_ == "Selecting") {
            dispatchNeural();
        }
        return updated;
    }

    if (composing && !selecting && !blocked && wParam == VK_TAB && !shift) {
        FfiString prediction(kotoha_session_tab_complete(session), &kotoha_string_free);
        if (!prediction) {
            prediction.reset(kotoha_session_convert_fast(session));
        }
        const bool updated = finish(std::move(prediction));
        if (updated && mode_ == "Selecting") {
            dispatchNeural();
        }
        return updated;
    }

    if (composing && !blocked && (wParam == VK_TAB || wParam == VK_UP || wParam == VK_DOWN)) {
        return cycleCandidate(wParam == VK_UP || (wParam == VK_TAB && shift));
    }

    if (composing && !blocked && (wParam == VK_NEXT || wParam == VK_PRIOR)) {
        const auto *page = visibleCandidatePage(context);
        if (!page) {
            return false;
        }
        const auto target =
            page->adjacentIndex(candidateWindow_.selectedIndex(), wParam == VK_NEXT);
        if (!target) {
            return true;
        }
        return finish(FfiString(kotoha_session_select_candidate(session, *target),
                                &kotoha_string_free));
    }

    if (wParam == VK_NONCONVERT && composing && !blocked) {
        katakana_ = !katakana_;
        return finish(FfiString(kotoha_session_convert_script(session, katakana_ ? 1 : 0),
                                &kotoha_string_free));
    }

    if (wParam == VK_KANJI) {
        return composing && !blocked;
    }

    if (composing && !blocked && shift && (wParam == VK_LEFT || wParam == VK_RIGHT)) {
        return finish(FfiString(
            kotoha_session_resize_segment(session, wParam == VK_RIGHT ? 1 : -1),
            &kotoha_string_free));
    }
    if (selecting && !blocked && !shift && (wParam == VK_LEFT || wParam == VK_RIGHT)) {
        return finish(FfiString(wParam == VK_RIGHT ? kotoha_session_next_segment(session)
                                                   : kotoha_session_prev_segment(session),
                                &kotoha_string_free));
    }
    if (composing && !blocked && wParam >= VK_F6 && wParam <= VK_F10) {
        const auto kind = static_cast<uint8_t>(wParam - VK_F6);
        return finish(FfiString(kotoha_session_convert_script(session, kind),
                                &kotoha_string_free));
    }

    return false;
}

HRESULT STDMETHODCALLTYPE KotohaTextService::OnKeyDown(ITfContext *context, WPARAM wParam,
                                                        LPARAM lParam, BOOL *eaten) {
    if (!eaten) {
        return E_INVALIDARG;
    }
    *eaten = FALSE;
    if (!ensureEngineAndSession() || sensitiveContext(context) ||
        !shouldEatKeyDown(context, wParam, lParam)) {
        return S_OK;
    }
    *eaten = handleKeyDown(context, wParam, lParam) ? TRUE : FALSE;
    return S_OK;
}

} // namespace kotoha
