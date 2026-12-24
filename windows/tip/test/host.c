#include <initguid.h>
#include "server.h"
#include <wchar.h>

static WCHAR text[256] = L"hi";
static LONG cursor = 2, start, end;
static ITfCompositionSink *sink;
static bool async;
static int refs;

typedef struct Range {
    ITfRange iface;
    LONG a, b;
    struct Range *next;
} Range;

static Range *ranges;
static ITfRangeVtbl range_vt;

static ITfRange *range(LONG a, LONG b) {
    Range *r = malloc(sizeof(*r));
    assert(r);
    *r = (Range){{&range_vt}, a, b, ranges};
    ranges = r;
    refs++;
    return &r->iface;
}

static ULONG CALL drop(ITfRange *p) {
    Range **link = &ranges;
    while (*link != (Range *)p)
        link = &(*link)->next;
    *link = (*link)->next;
    free(p);
    refs--;
    return 0;
}

static HRESULT CALL copy_range(ITfRange *p, ITfRange **out) {
    Range *r = (Range *)p;
    *out = range(r->a, r->b);
    return S_OK;
}

static HRESULT CALL collapse(ITfRange *p, TfEditCookie ec, TfAnchor anchor) {
    Range *r = (Range *)p;
    if (anchor == TF_ANCHOR_START)
        r->b = r->a;
    else
        r->a = r->b;
    return S_OK;
}

static HRESULT CALL shift_start(ITfRange *p, TfEditCookie ec, LONG d, LONG *n,
                                const TF_HALTCOND *h) {
    Range *r = (Range *)p;
    *n = max(-r->a, min(d, r->b - r->a));
    r->a += *n;
    return S_OK;
}

static HRESULT CALL shift_end(ITfRange *p, TfEditCookie ec, LONG d, LONG *n, const TF_HALTCOND *h) {
    Range *r = (Range *)p;
    *n = min(d, (LONG)wcslen(text) - r->b);
    r->b += *n;
    return S_OK;
}

static HRESULT CALL align_start(ITfRange *p, TfEditCookie ec, ITfRange *other, TfAnchor a) {
    Range *r = (Range *)p;
    r->a = ((Range *)other)->a;
    r->b = max(r->a, r->b);
    return S_OK;
}

static HRESULT CALL get_text(ITfRange *p, TfEditCookie ec, DWORD flags, WCHAR *s, ULONG maxlen,
                             ULONG *n) {
    Range *r = (Range *)p;
    *n = min(maxlen, (ULONG)(r->b - r->a));
    wmemcpy(s, text + r->a, *n);
    return S_OK;
}

static HRESULT CALL set_text(ITfRange *p, TfEditCookie ec, DWORD flags, const WCHAR *s, LONG n) {
    Range *r = (Range *)p;
    assert(r->a >= 0 && r->a <= r->b && r->b <= (LONG)wcslen(text));
    if (!n)
        for (Range *other = ranges; other; other = other->next) {
            if (other != r && other->a >= r->b) {
                other->a -= r->b - r->a;
                other->b -= r->b - r->a;
            }
        }
    wmemmove(text + r->a + n, text + r->b, wcslen(text + r->b) + 1);
    wmemcpy(text + r->a, s, n);
    r->b = r->a + n;
    if (sink)
        end = r->b;
    return S_OK;
}

static ITfRangeVtbl range_vt = {.Release = drop,
                                .Clone = copy_range,
                                .Collapse = collapse,
                                .ShiftStart = shift_start,
                                .ShiftEnd = shift_end,
                                .ShiftStartToRange = align_start,
                                .GetText = get_text,
                                .SetText = set_text};

#define REFS(type, name)                                                                           \
    static ULONG CALL name##_add(type *p) {                                                        \
        return ++refs;                                                                             \
    }                                                                                              \
    static ULONG CALL name##_release(type *p) {                                                    \
        return --refs;                                                                             \
    }
REFS(ITfComposition, comp)
REFS(ITfContextComposition, cc)
REFS(ITfContext, ctx)
REFS(ITfThreadMgr, mgr)
REFS(ITfContextView, view)

static HRESULT CALL get_range(ITfComposition *p, ITfRange **out) {
    *out = range(start, end);
    return S_OK;
}

static HRESULT CALL finish(ITfComposition *p, TfEditCookie ec) {
    assert(sink);
    ITfCompositionSink_Release(sink);
    sink = NULL;
    return S_OK;
}

static ITfCompositionVtbl comp_vt = {
    .AddRef = comp_add, .Release = comp_release, .GetRange = get_range, .EndComposition = finish};
static ITfComposition comp = {&comp_vt};

static HRESULT CALL begin(ITfContextComposition *p, TfEditCookie ec, ITfRange *r,
                          ITfCompositionSink *s, ITfComposition **out) {
    assert(!sink);
    sink = s;
    ITfCompositionSink_AddRef(s);
    start = ((Range *)r)->a;
    end = ((Range *)r)->b;
    *out = &comp;
    comp_add(&comp);
    return S_OK;
}

static ITfContextCompositionVtbl cc_vt = {
    .AddRef = cc_add, .Release = cc_release, .StartComposition = begin};
static ITfContextComposition cc = {&cc_vt};

static HRESULT CALL ctx_query(ITfContext *p, REFIID iid, void **out) {
    *out = NULL;
    if (!SAME(iid, IID_ITfContextComposition))
        return E_NOINTERFACE;
    *out = &cc;
    cc_add(&cc);
    return S_OK;
}

static HRESULT CALL edit(ITfContext *p, TfClientId id, ITfEditSession *s, DWORD flags,
                         HRESULT *hr) {
    if (async && (flags & TF_ES_SYNC) && (flags & TF_ES_READWRITE) == TF_ES_READWRITE) {
        *hr = TF_E_SYNCHRONOUS;
        return S_OK;
    }
    if (flags & TF_ES_ASYNC)
        async = false;
    *hr = ITfEditSession_DoEditSession(s, 1);
    return S_OK;
}

static HRESULT CALL selection(ITfContext *p, TfEditCookie ec, ULONG i, ULONG count, TF_SELECTION *s,
                              ULONG *n) {
    *n = 1;
    s->range = range(cursor, cursor);
    return S_OK;
}

static HRESULT CALL select_range(ITfContext *p, TfEditCookie ec, ULONG count,
                                 const TF_SELECTION *s) {
    cursor = ((Range *)s->range)->a;
    return S_OK;
}

static HRESULT CALL property(ITfContext *p, REFGUID id, ITfProperty **out) {
    *out = NULL;
    return E_NOTIMPL;
}
REFS(ITfReadOnlyProperty, prop)
REFS(ITfInputScope, scope)
static InputScope hint;

static HRESULT CALL scope_query(ITfInputScope *p, REFIID id, void **out) {
    *out = NULL;
    if (!SAME(id, IID_ITfInputScope) && !SAME(id, IID_IUnknown))
        return E_NOINTERFACE;
    *out = p;
    scope_add(p);
    return S_OK;
}

static HRESULT CALL scopes(ITfInputScope *p, InputScope **out, UINT *n) {
    *out = CoTaskMemAlloc(sizeof(hint));
    assert(*out);
    **out = hint;
    *n = 1;
    return S_OK;
}

static ITfInputScopeVtbl scope_vt = {.QueryInterface = scope_query,
                                     .AddRef = scope_add,
                                     .Release = scope_release,
                                     .GetInputScopes = scopes};
static ITfInputScope scope = {&scope_vt};

static HRESULT CALL scope_value(ITfReadOnlyProperty *p, TfEditCookie ec, ITfRange *r, VARIANT *v) {
    v->vt = VT_UNKNOWN;
    v->punkVal = (IUnknown *)&scope;
    scope_add(&scope);
    return S_OK;
}

static ITfReadOnlyPropertyVtbl prop_vt = {
    .AddRef = prop_add, .Release = prop_release, .GetValue = scope_value};
static ITfReadOnlyProperty prop = {&prop_vt};

static HRESULT CALL app_property(ITfContext *p, REFGUID id, ITfReadOnlyProperty **out) {
    assert(SAME(id, GUID_PROP_INPUTSCOPE));
    *out = &prop;
    prop_add(&prop);
    return S_OK;
}

static HRESULT CALL extent(ITfContextView *p, TfEditCookie ec, ITfRange *r, RECT *rect,
                           BOOL *clipped) {
    assert(((Range *)r)->a == start);
    *rect = (RECT){10, 20, 11, 30};
    *clipped = FALSE;
    return S_OK;
}

static ITfContextViewVtbl view_vt = {
    .AddRef = view_add, .Release = view_release, .GetTextExt = extent};
static ITfContextView view = {&view_vt};

static HRESULT CALL active_view(ITfContext *p, ITfContextView **out) {
    *out = &view;
    view_add(&view);
    return S_OK;
}

static ITfContextVtbl ctx_vt = {.QueryInterface = ctx_query,
                                .AddRef = ctx_add,
                                .Release = ctx_release,
                                .RequestEditSession = edit,
                                .GetSelection = selection,
                                .SetSelection = select_range,
                                .GetProperty = property,
                                .GetAppProperty = app_property,
                                .GetActiveView = active_view};
static ITfContext ctx = {&ctx_vt};
REFS(ITfCompartment, mode)
REFS(ITfCompartmentMgr, cm)
static LONG opened;

static HRESULT CALL mode_set(ITfCompartment *p, TfClientId tid, const VARIANT *v) {
    assert(v->vt == VT_I4);
    opened = v->lVal;
    return S_OK;
}

static HRESULT CALL mode_get(ITfCompartment *p, VARIANT *v) {
    v->vt = VT_I4;
    v->lVal = opened;
    return S_OK;
}

static ITfCompartmentVtbl mode_vt = {
    .AddRef = mode_add, .Release = mode_release, .SetValue = mode_set, .GetValue = mode_get};
static ITfCompartment mode = {&mode_vt};

static HRESULT CALL compartment(ITfCompartmentMgr *p, REFGUID id, ITfCompartment **out) {
    assert(SAME(id, GUID_COMPARTMENT_KEYBOARD_OPENCLOSE));
    *out = &mode;
    mode_add(&mode);
    return S_OK;
}

static ITfCompartmentMgrVtbl cm_vt = {
    .AddRef = cm_add, .Release = cm_release, .GetCompartment = compartment};
static ITfCompartmentMgr cm = {&cm_vt};

static HRESULT CALL mgr_query(ITfThreadMgr *p, REFIID id, void **out) {
    *out = NULL;
    if (!SAME(id, IID_ITfCompartmentMgr))
        return E_NOINTERFACE;
    *out = &cm;
    cm_add(&cm);
    return S_OK;
}

static ITfThreadMgrVtbl mgr_vt = {
    .QueryInterface = mgr_query, .AddRef = mgr_add, .Release = mgr_release};
static ITfThreadMgr mgr = {&mgr_vt};
static ITfKeyEventSink *keys;

static BOOL press(UINT vk, bool test) {
    BOOL eaten = FALSE;
    HRESULT hr = test ? ITfKeyEventSink_OnTestKeyDown(keys, &ctx, vk, 0, &eaten)
                      : ITfKeyEventSink_OnKeyDown(keys, &ctx, vk, 0, &eaten);
    assert(hr == S_OK);
    return eaten;
}

int main(void) {
    assert(SUCCEEDED(CoInitialize(NULL)));
    HMODULE dll = LoadLibraryW(L"kotoha.dll");
    assert(dll);
    HRESULT(CALL * get)(REFCLSID, REFIID, void **) =
        (void *)GetProcAddress(dll, "DllGetClassObject");
    HRESULT(CALL * unload)(void) = (void *)GetProcAddress(dll, "DllCanUnloadNow");
    assert(get && unload && unload() == S_OK);
    IClassFactory *f = NULL;
    assert(get(&clsid, &IID_IClassFactory, (void **)&f) == S_OK);
    ITfTextInputProcessor *p = NULL;
    assert(IClassFactory_CreateInstance(f, NULL, &IID_ITfTextInputProcessorEx, (void **)&p) ==
           S_OK);
    IClassFactory_Release(f);
    Provider *provider = NULL;
    assert(ITfTextInputProcessor_QueryInterface(p, &IID_ITfDisplayAttributeProvider,
                                                (void **)&provider) == S_OK);
    IEnumTfDisplayAttributeInfo *iter = NULL;
    assert(provider->lpVtbl->EnumDisplayAttributeInfo(provider, &iter) == S_OK);
    provider->lpVtbl->Release(provider);
    for (int i = 0; i < 2; i++) {
        ITfDisplayAttributeInfo *info = NULL;
        TF_DISPLAYATTRIBUTE style;
        assert(IEnumTfDisplayAttributeInfo_Next(iter, 1, &info, NULL) == S_OK);
        assert(ITfDisplayAttributeInfo_GetAttributeInfo(info, &style) == S_OK &&
               style.lsStyle == TF_LS_SOLID && style.fBoldLine == i);
        ITfDisplayAttributeInfo_Release(info);
    }
    IEnumTfDisplayAttributeInfo_Release(iter);
    assert(ITfTextInputProcessor_QueryInterface(p, &IID_ITfKeyEventSink, (void **)&keys) == S_OK);
    assert(ITfTextInputProcessor_Activate(p, &mgr, 1) == S_OK);
    assert(press(VK_IME_ON, false) && !press('A', false));
    assert(ITfTextInputProcessor_Deactivate(p) == S_OK);
    opened = 0;
    ready = CreateEventW(NULL, TRUE, FALSE, NULL);
    HANDLE thread = CreateThread(NULL, 0, serve, NULL, 0, NULL);
    assert(WaitForSingleObject(ready, 3000) == WAIT_OBJECT_0);
    assert(ITfTextInputProcessor_Activate(p, &mgr, 1) == S_OK);
    assert(press('A', true) && press(VK_SPACE, true) && !press(VK_SHIFT, true) &&
           !press(VK_LEFT, true) && !counts[KT_KEY]);
    assert(opened == 1);
    hint = IS_PASSWORD;
    assert(!press('A', true) && !press('A', false));
    hint = IS_NUMERIC_PIN;
    assert(!press(VK_KANJI, false) && !counts[KT_KEY]);
    hint = IS_DEFAULT;
    async = true;
    assert(press('A', false) && !async && sink && cursor == 3 && !wcscmp(text, L"hiあ"));
    assert(press(VK_LEFT, true) && !press(VK_CONTROL, true));
    assert(target && PostMessageW(target, RegisterWindowMessageW(KT_NOTICE), 0, 0));
    MSG msg;
    while (PeekMessageW(&msg, NULL, 0, 0, PM_REMOVE))
        DispatchMessageW(&msg);
    assert(counts[KT_POLL] == 1 && !wcscmp(text, L"hi案"));
    assert(press('B', false) && sink && cursor == 4 && !wcscmp(text, L"hi亜び"));
    assert(press(VK_RETURN, false) && !sink && !wcscmp(text, L"hi亜美"));
    BYTE state[256] = {0};
    state[VK_CONTROL] = 128;
    assert(SetKeyboardState(state));
    assert(press(VK_BACK, true) && press(VK_BACK, false) && !wcscmp(text, L"hi亜"));
    state[VK_CONTROL] = 0;
    assert(SetKeyboardState(state));
    assert(press('C', false) && press(VK_KANJI, false) && !sink && !wcscmp(text, L"hi亜詩"));
    assert(!press('A', true) && press(0xf3, false) && press('A', true));
    assert(counts[KT_FLUSH] == 1 && counts[KT_BADGE] == 3 && counts[KT_PLACE] >= 4);
    hint = IS_PRIVATE;
    assert(!press('D', false));
    hint = IS_DEFAULT;
    assert(press('C', false) && sink);
    assert(ITfKeyEventSink_OnSetFocus(keys, FALSE) == S_OK && !sink && counts[KT_RESET] == 1);
    assert(!wcscmp(text, L"hi亜詩し"));
    ULONGLONG before = GetTickCount64();
    assert(!press('Z', false));
    ULONGLONG elapsed = GetTickCount64() - before;
    assert(elapsed >= 900 && elapsed < 1450);
    assert(WaitForSingleObject(thread, 3000) == WAIT_OBJECT_0);
    CloseHandle(thread);
    CloseHandle(ready);
    assert(ITfTextInputProcessor_Deactivate(p) == S_OK);
    ITfKeyEventSink_Release(keys);
    assert(ITfTextInputProcessor_Release(p) == 0 && refs == 0 && unload() == S_OK);
    FreeLibrary(dll);
    CoUninitialize();
    printf("PASS (timeout %llu ms)\n", elapsed);
    return 0;
}
