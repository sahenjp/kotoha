#include <initguid.h>
#include "tip.h"

HINSTANCE module;
LONG objects;

BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, void *reserved) {
    if (reason == DLL_PROCESS_ATTACH)
        module = instance;
    return TRUE;
}

HRESULT CALL query(ITfTextInputProcessor *p, REFIID iid, void **out) {
    if (!out)
        return E_POINTER;
    Tip *t = OWNER(p, Tip, processor);
    *out = NULL;
    if (SAME(iid, IID_IUnknown) || SAME(iid, IID_ITfTextInputProcessor) ||
        SAME(iid, IID_ITfTextInputProcessorEx))
        *out = p;
    else if (SAME(iid, IID_ITfKeyEventSink))
        *out = &t->keys;
    else if (SAME(iid, IID_ITfThreadMgrEventSink))
        *out = &t->events;
    else if (SAME(iid, IID_ITfCompositionSink))
        *out = &t->sink;
    else if (SAME(iid, IID_ITfDisplayAttributeProvider))
        *out = &t->provider;
    else
        return E_NOINTERFACE;
    retain(p);
    return S_OK;
}

ULONG CALL retain(ITfTextInputProcessor *p) {
    return InterlockedIncrement(&OWNER(p, Tip, processor)->refs);
}

ULONG CALL release(ITfTextInputProcessor *p) {
    Tip *t = OWNER(p, Tip, processor);
    ULONG n = InterlockedDecrement(&t->refs);
    if (!n) {
        free(t);
        InterlockedDecrement(&objects);
    }
    return n;
}

static bool open_mode(Tip *t) {
    VARIANT v = {0};
    bool on = t->open;
    if (t->mode && SUCCEEDED(ITfCompartment_GetValue(t->mode, &v)) && v.vt == VT_I4)
        on = v.lVal != 0;
    VariantClear(&v);
    return on;
}

static void change_mode(Tip *t, bool on) {
    if (t->mode) {
        VARIANT v = {.vt = VT_I4, .lVal = on};
        if (FAILED(ITfCompartment_SetValue(t->mode, t->id, &v)))
            return;
    }
    t->open = on;
    KtReply r;
    request(t, &(KtRequest){.op = KT_BADGE, .value = on}, &r);
}

static int symbol(WPARAM vk, LPARAM lp, unsigned *mods) {
    BYTE state[256] = {0};
    GetKeyboardState(state);
    *mods = ((state[VK_SHIFT] >> 7) | ((state[VK_CONTROL] & 128) >> 5) |
             ((state[VK_MENU] & 128) >> 4) | (((state[VK_LWIN] | state[VK_RWIN]) & 128) >> 1));
    switch (vk) {
    case VK_SPACE:
        return 32;
    case VK_BACK:
        return 0xff08;
    case VK_TAB:
        return 0xff09;
    case VK_RETURN:
        return 0xff0d;
    case VK_ESCAPE:
        return 0xff1b;
    case VK_NONCONVERT:
        return 0xff22;
    case VK_CONVERT:
        return 0xff23;
    case VK_HOME:
        return 0xff50;
    case VK_PRIOR:
        return 0xff55;
    case VK_NEXT:
        return 0xff56;
    case VK_END:
        return 0xff57;
    case VK_DELETE:
        return 0xffff;
    }
    if (vk >= VK_LEFT && vk <= VK_DOWN)
        return 0xff51 + vk - VK_LEFT;
    if (vk >= VK_F1 && vk <= VK_F24)
        return 0xffbe + vk - VK_F1;
    state[VK_CONTROL] = state[VK_LCONTROL] = state[VK_RCONTROL] = 0;
    WCHAR w[8];
    int n = ToUnicodeEx(vk, (lp >> 16) & 255, state, w, 8, 4, GetKeyboardLayout(0));
    if (n < 1 || w[0] < 32 || w[0] == 127)
        return 0;
    if (n == 2 && IS_HIGH_SURROGATE(w[0]) && IS_LOW_SURROGATE(w[1]))
        return 0x1010000 + ((w[0] - 0xd800) << 10) + w[1] - 0xdc00;
    return w[0] < 256 ? w[0] : 0x1000000 | w[0];
}

INTERFACE_METHODS(key, ITfKeyEventSink, keys)

static HRESULT key_event(ITfKeyEventSink *p, ITfContext *c, WPARAM vk, LPARAM lp, BOOL *eaten,
                         bool test) {
    Tip *t = OWNER(p, Tip, keys);
    if (!eaten)
        return E_POINTER;
    *eaten = FALSE;
    if (!t->mgr || !c || vk == VK_LWIN || vk == VK_RWIN || vk == VK_CAPITAL || vk == VK_NUMLOCK ||
        vk == VK_SCROLL || (vk >= VK_SHIFT && vk <= VK_MENU) || (vk >= VK_LSHIFT && vk <= VK_RMENU))
        return S_OK;
    KtRequest q = {.op = KT_KEY};
    q.sym = symbol(vk, lp, &q.mods);
    bool toggle = vk == VK_KANJI || vk == 0xf3 || vk == 0xf4 || vk == VK_IME_ON ||
                  vk == VK_IME_OFF || (vk == VK_SPACE && q.mods == 4);
    bool on = open_mode(t);
    bool printable = q.sym >= 32 && (q.sym < 256 || q.sym >= 0x1000000);
    bool predict = toggle || (on && (t->composing || (printable && !(q.mods & ~1u)) ||
                                     (vk == VK_BACK && q.mods == 4 && t->committed)));
    if (!predict) {
        if (!test)
            t->committed = false;
        return S_OK;
    }
    if (!inspect(t, c, test || toggle || (t->composing && t->context == c) ? NULL : &q))
        return S_OK;
    if (test) {
        *eaten = TRUE;
        return S_OK;
    }
    if (t->context && t->context != c)
        reset(t);
    KtReply r;
    if (toggle) {
        bool next = vk == VK_IME_ON || (vk != VK_IME_OFF && !on);
        if (!next && t->composing) {
            if (!request(t, &(KtRequest){.op = KT_FLUSH}, &r)) {
                reset(t);
                return S_OK;
            }
            apply(t, c, &r);
        }
        if (next != on)
            change_mode(t, next);
        *eaten = TRUE;
        return S_OK;
    }
    if (!request(t, &q, &r)) {
        reset(t);
        return S_OK;
    }
    *eaten = !!(r.flags & KT_USED);
    t->committed = false;
    if (*eaten || r.commit || r.erase || (r.flags & KT_COMPOSING))
        apply(t, c, &r);
    return S_OK;
}

static HRESULT CALL down(ITfKeyEventSink *p, ITfContext *c, WPARAM k, LPARAM l, BOOL *e) {
    return key_event(p, c, k, l, e, false);
}

static HRESULT CALL test_down(ITfKeyEventSink *p, ITfContext *c, WPARAM k, LPARAM l, BOOL *e) {
    return key_event(p, c, k, l, e, true);
}

static HRESULT CALL up(ITfKeyEventSink *p, ITfContext *c, WPARAM k, LPARAM l, BOOL *e) {
    if (e)
        *e = FALSE;
    return S_OK;
}

static HRESULT CALL preserved(ITfKeyEventSink *p, ITfContext *c, REFGUID g, BOOL *e) {
    return up(p, c, 0, 0, e);
}

static HRESULT CALL foreground(ITfKeyEventSink *p, BOOL f) {
    if (!f)
        reset(OWNER(p, Tip, keys));
    return S_OK;
}

static ITfKeyEventSinkVtbl key_vt = {key_query, key_add, key_release, foreground, test_down,
                                     up,        down,    up,          preserved};

INTERFACE_METHODS(event, ITfThreadMgrEventSink, events)

static HRESULT CALL doc(ITfThreadMgrEventSink *p, ITfDocumentMgr *d) {
    return S_OK;
}

static HRESULT CALL focus(ITfThreadMgrEventSink *p, ITfDocumentMgr *d, ITfDocumentMgr *prev) {
    if (d != prev)
        reset(OWNER(p, Tip, events));
    return S_OK;
}

static HRESULT CALL stack_change(ITfThreadMgrEventSink *p, ITfContext *c) {
    reset(OWNER(p, Tip, events));
    return S_OK;
}

static ITfThreadMgrEventSinkVtbl events_vt = {event_query, event_add, event_release, doc,
                                              doc,         focus,     stack_change,  stack_change};
INTERFACE_METHODS(comp, ITfCompositionSink, sink)

static HRESULT CALL terminated(ITfCompositionSink *p, TfEditCookie ec, ITfComposition *c) {
    Tip *t = OWNER(p, Tip, sink);
    if (t->composition == c) {
        t->composition = NULL;
        ITfComposition_Release(c);
        reset(t);
    }
    return S_OK;
}

static ITfCompositionSinkVtbl sink_vt = {comp_query, comp_add, comp_release, terminated};

static LRESULT CALLBACK message(HWND w, UINT msg, WPARAM wp, LPARAM lp) {
    Tip *t = (Tip *)GetWindowLongPtrW(w, GWLP_USERDATA);
    if (t && msg == t->notice && t->context && t->composing && t->pipe) {
        KtReply r;
        if (request(t, &(KtRequest){.op = KT_POLL}, &r))
            apply(t, t->context, &r);
        else
            reset(t);
        return 0;
    }
    return DefWindowProcW(w, msg, wp, lp);
}

static HRESULT CALL deactivate(ITfTextInputProcessor *p) {
    Tip *t = OWNER(p, Tip, processor);
    if (!t->mgr)
        return S_OK;
    if (t->window) {
        SetWindowLongPtrW(t->window, GWLP_USERDATA, 0);
        DestroyWindow(t->window);
        t->window = NULL;
    }
    reset(t);
    disconnect(t);
    if (t->keyboard) {
        ITfKeystrokeMgr_UnadviseKeyEventSink(t->keyboard, t->id);
        ITfKeystrokeMgr_Release(t->keyboard);
        t->keyboard = NULL;
    }
    if (t->source) {
        ITfSource_UnadviseSink(t->source, t->cookie);
        ITfSource_Release(t->source);
        t->source = NULL;
    }
    if (t->mode) {
        ITfCompartment_Release(t->mode);
        t->mode = NULL;
    }
    ITfThreadMgr_Release(t->mgr);
    t->mgr = NULL;
    t->open = false;
    return S_OK;
}

static HRESULT CALL activate(ITfTextInputProcessor *p, ITfThreadMgr *m, TfClientId id) {
    Tip *t = OWNER(p, Tip, processor);
    if (!m || t->mgr)
        return E_INVALIDARG;
    t->mgr = m;
    t->id = id;
    ITfThreadMgr_AddRef(m);
    ITfCompartmentMgr *cm = NULL;
    if (SUCCEEDED(ITfThreadMgr_QueryInterface(m, &IID_ITfCompartmentMgr, (void **)&cm)) && cm) {
        ITfCompartmentMgr_GetCompartment(cm, &GUID_COMPARTMENT_KEYBOARD_OPENCLOSE, &t->mode);
        ITfCompartmentMgr_Release(cm);
    }
    ITfCategoryMgr *cat = NULL;
    if (SUCCEEDED(CoCreateInstance(&CLSID_TF_CategoryMgr, NULL, CLSCTX_INPROC_SERVER,
                                   &IID_ITfCategoryMgr, (void **)&cat)) &&
        cat) {
        for (int i = 0; i < 2; i++)
            ITfCategoryMgr_RegisterGUID(cat, &attrs[i], &t->atom[i]);
        ITfCategoryMgr_Release(cat);
    }
    if (SUCCEEDED(ITfThreadMgr_QueryInterface(m, &IID_ITfSource, (void **)&t->source)) &&
        t->source &&
        FAILED(ITfSource_AdviseSink(t->source, &IID_ITfThreadMgrEventSink, (IUnknown *)&t->events,
                                    &t->cookie))) {
        ITfSource_Release(t->source);
        t->source = NULL;
    }
    if (SUCCEEDED(ITfThreadMgr_QueryInterface(m, &IID_ITfKeystrokeMgr, (void **)&t->keyboard)) &&
        t->keyboard &&
        FAILED(ITfKeystrokeMgr_AdviseKeyEventSink(t->keyboard, id, &t->keys, TRUE))) {
        ITfKeystrokeMgr_Release(t->keyboard);
        t->keyboard = NULL;
    }
    t->notice = RegisterWindowMessageW(KT_NOTICE);
    t->window = CreateWindowExW(0, L"STATIC", L"", 0, 0, 0, 0, 0, HWND_MESSAGE, NULL, module, NULL);
    if (t->window && t->notice) {
        SetWindowLongPtrW(t->window, GWLP_USERDATA, (LONG_PTR)t);
        SetWindowLongPtrW(t->window, GWLP_WNDPROC, (LONG_PTR)message);
        ChangeWindowMessageFilterEx(t->window, t->notice, MSGFLT_ALLOW, NULL);
    }
    KtReply r;
    if (request(t, &(KtRequest){.op = KT_HELLO, .value = KT_WIRE_VERSION}, &r) &&
        (r.flags & KT_OPEN) && !open_mode(t))
        change_mode(t, true);
    return S_OK;
}

static HRESULT CALL activate_ex(ITfTextInputProcessor *p, ITfThreadMgr *m, TfClientId id,
                                DWORD flags) {
    return activate(p, m, id);
}

static ITfTextInputProcessorExVtbl processor_vt = {{query, retain, release, activate, deactivate},
                                                   activate_ex};

static LONG factory_refs;

static ULONG CALL factory_add(IClassFactory *p) {
    InterlockedIncrement(&objects);
    return InterlockedIncrement(&factory_refs);
}

static ULONG CALL factory_release(IClassFactory *p) {
    ULONG n = InterlockedDecrement(&factory_refs);
    InterlockedDecrement(&objects);
    return n;
}

static HRESULT CALL factory_query(IClassFactory *p, REFIID iid, void **out) {
    if (!out)
        return E_POINTER;
    *out = NULL;
    if (!SAME(iid, IID_IUnknown) && !SAME(iid, IID_IClassFactory))
        return E_NOINTERFACE;
    *out = p;
    factory_add(p);
    return S_OK;
}

static HRESULT CALL create(IClassFactory *p, IUnknown *outer, REFIID iid, void **out) {
    if (!out)
        return E_POINTER;
    *out = NULL;
    if (outer)
        return CLASS_E_NOAGGREGATION;
    Tip *t = calloc(1, sizeof(*t));
    if (!t)
        return E_OUTOFMEMORY;
    InterlockedIncrement(&objects);
    t->refs = 1;
    t->processor.lpVtbl = &processor_vt.base;
    t->keys.lpVtbl = &key_vt;
    t->events.lpVtbl = &events_vt;
    t->sink.lpVtbl = &sink_vt;
    t->provider.lpVtbl = &provider_vt;
    HRESULT hr = query(&t->processor, iid, out);
    release(&t->processor);
    return hr;
}

static HRESULT CALL lock_server(IClassFactory *p, BOOL lock) {
    if (lock)
        InterlockedIncrement(&objects);
    else
        InterlockedDecrement(&objects);
    return S_OK;
}

static IClassFactoryVtbl factory_vt = {factory_query, factory_add, factory_release, create,
                                       lock_server};

HRESULT CALL DllGetClassObject(REFCLSID id, REFIID iid, void **out) {
    static IClassFactory factory = {&factory_vt};
    if (!out)
        return E_POINTER;
    *out = NULL;
    if (!SAME(id, clsid))
        return CLASS_E_CLASSNOTAVAILABLE;
    return factory_query(&factory, iid, out);
}

HRESULT CALL DllCanUnloadNow(void) {
    return InterlockedCompareExchange(&objects, 0, 0) ? S_FALSE : S_OK;
}
