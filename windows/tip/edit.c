#include "tip.h"

typedef struct {
    ITfEditSession iface;
    LONG refs;
    Tip *tip;
    ITfContext *context;
    unsigned generation;
    bool read, allowed, ran;
    KtRequest input;
    ITfComposition *finish;
    KtReply reply;
} Edit;

static HRESULT CALL edit_query(ITfEditSession *p, REFIID id, void **out) {
    if (!out)
        return E_POINTER;
    *out = NULL;
    if (!SAME(id, IID_IUnknown) && !SAME(id, IID_ITfEditSession))
        return E_NOINTERFACE;
    *out = p;
    ITfEditSession_AddRef(p);
    return S_OK;
}

static ULONG CALL edit_add(ITfEditSession *p) {
    return InterlockedIncrement(&OWNER(p, Edit, iface)->refs);
}

static ULONG CALL edit_release(ITfEditSession *p) {
    Edit *e = OWNER(p, Edit, iface);
    ULONG n = InterlockedDecrement(&e->refs);
    if (!n) {
        if (e->finish)
            ITfComposition_Release(e->finish);
        ITfContext_Release(e->context);
        release(&e->tip->processor);
        free(e);
    }
    return n;
}

static void read_input(Edit *e, TfEditCookie ec, ITfRange *r) {
    ITfReadOnlyProperty *prop = NULL;
    e->allowed = true;
    if (SUCCEEDED(ITfContext_GetAppProperty(e->context, &GUID_PROP_INPUTSCOPE, &prop)) && prop) {
        VARIANT v = {0};
        if (SUCCEEDED(ITfReadOnlyProperty_GetValue(prop, ec, r, &v)) && v.vt == VT_UNKNOWN &&
            v.punkVal) {
            ITfInputScope *s = NULL;
            if (SUCCEEDED(IUnknown_QueryInterface(v.punkVal, &IID_ITfInputScope, (void **)&s)) &&
                s) {
                InputScope *values = NULL;
                UINT n = 0;
                if (SUCCEEDED(ITfInputScope_GetInputScopes(s, &values, &n)) && values) {
                    for (UINT i = 0; i < n; i++) {
                        InputScope a = values[i];
                        if (a == IS_PASSWORD ||
                            (a >= IS_NUMERIC_PASSWORD && a <= IS_ALPHANUMERIC_PIN_SET))
                            e->allowed = false;
                        if (a == IS_PRIVATE || a == IS_EMAILNAME_OR_ADDRESS ||
                            a == IS_EMAIL_SMTPEMAILADDRESS || a == IS_LOGINNAME)
                            e->input.flags |= KT_PRIVATE;
                    }
                }
                CoTaskMemFree(values);
                ITfInputScope_Release(s);
            }
        }
        VariantClear(&v);
        ITfReadOnlyProperty_Release(prop);
    }
    if (!e->allowed || !e->input.op || e->input.flags)
        return;
    LONG moved;
    WCHAR buf[120];
    ULONG n = 0;
    if (FAILED(ITfRange_Collapse(r, ec, TF_ANCHOR_START)) ||
        FAILED(ITfRange_ShiftStart(r, ec, -120, &moved, NULL)) ||
        FAILED(ITfRange_GetText(r, ec, 0, buf, 120, &n)) || n > 120)
        return;
    unsigned first = n;
    for (int i = 0; i < 60 && first; i++) {
        first--;
        if (IS_LOW_SURROGATE(buf[first]) && first && IS_HIGH_SURROGATE(buf[first - 1]))
            first--;
    }
    if (first < n && IS_LOW_SURROGATE(buf[first]))
        first++;
    if (first == n || WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, buf + first, n - first,
                                          e->input.text, 255, NULL, NULL) > 0)
        e->input.flags = KT_HAS_CONTEXT;
}

static void attributes(Edit *e, TfEditCookie ec, ITfRange *r, bool paint) {
    ITfProperty *prop = NULL;
    if (FAILED(ITfContext_GetProperty(e->context, &GUID_PROP_ATTRIBUTE, &prop)) || !prop)
        return;
    ITfProperty_Clear(prop, ec, r);
    LONG offset = 0;
    for (int i = 0; paint && i < e->reply.spans; i++) {
        LONG length = e->reply.span[i].length, moved;
        TfGuidAtom atom = e->tip->atom[!!e->reply.span[i].focus];
        ITfRange *part = NULL;
        if (atom && length && SUCCEEDED(ITfRange_Clone(r, &part)) && part) {
            VARIANT v = {.vt = VT_I4, .lVal = (LONG)atom};
            if (SUCCEEDED(ITfRange_Collapse(part, ec, TF_ANCHOR_START)) &&
                SUCCEEDED(ITfRange_ShiftEnd(part, ec, offset + length, &moved, NULL)) &&
                moved == offset + length &&
                SUCCEEDED(ITfRange_ShiftStart(part, ec, offset, &moved, NULL)) && moved == offset)
                ITfProperty_SetValue(prop, ec, part, &v);
            ITfRange_Release(part);
        }
        offset += length;
    }
    ITfProperty_Release(prop);
}

static void place(Edit *e, TfEditCookie ec, ITfRange *r) {
    ITfContextView *v = NULL;
    if (FAILED(ITfContext_GetActiveView(e->context, &v)) || !v)
        return;
    RECT rect = {0};
    BOOL clipped;
    if (SUCCEEDED(ITfContextView_GetTextExt(v, ec, r, &rect, &clipped)) ||
        SUCCEEDED(ITfContextView_GetScreenExt(v, &rect))) {
        KtReply reply;
        if (e->tip->pipe)
            request(e->tip,
                    &(KtRequest){
                        .op = KT_PLACE, .left = rect.left, .top = rect.top, .bottom = rect.bottom},
                    &reply);
    }
    ITfContextView_Release(v);
}

static HRESULT finish(Edit *e, TfEditCookie ec, ITfComposition *comp) {
    ITfRange *r = NULL;
    if (SUCCEEDED(ITfComposition_GetRange(comp, &r)) && r) {
        attributes(e, ec, r, false);
        ITfRange_Release(r);
    }
    return ITfComposition_EndComposition(comp, ec);
}

static HRESULT write_view(Edit *e, TfEditCookie ec, ITfRange *r) {
    KtReply *v = &e->reply;
    Tip *t = e->tip;
    LONG moved;
    int length = 0;
    for (int i = 0; i < v->spans; i++)
        length += v->span[i].length;
    if (v->erase) {
        ITfRange *before = NULL;
        if (FAILED(ITfRange_Clone(r, &before)) || !before)
            return E_FAIL;
        bool ok = SUCCEEDED(ITfRange_Collapse(before, ec, TF_ANCHOR_START)) &&
                  SUCCEEDED(ITfRange_ShiftStart(before, ec, -v->erase, &moved, NULL)) &&
                  moved == -v->erase && SUCCEEDED(ITfRange_SetText(before, ec, 0, L"", 0));
        ITfRange_Release(before);
        if (!ok)
            return E_FAIL;
    }
    if (v->commit || !(v->flags & KT_COMPOSING)) {
        if ((v->commit || t->composition) && FAILED(ITfRange_SetText(r, ec, 0, v->text, v->commit)))
            return E_FAIL;
        if (t->composition) {
            ITfComposition *old = t->composition;
            t->composition = NULL;
            HRESULT hr = finish(e, ec, old);
            ITfComposition_Release(old);
            if (FAILED(hr))
                return hr;
        }
        if (FAILED(ITfRange_Collapse(r, ec, TF_ANCHOR_END)))
            return E_FAIL;
    }
    if (v->flags & KT_COMPOSING) {
        if (!t->composition) {
            ITfContextComposition *cc = NULL;
            if (FAILED(ITfContext_QueryInterface(e->context, &IID_ITfContextComposition,
                                                 (void **)&cc)) ||
                !cc)
                return E_NOINTERFACE;
            HRESULT hr =
                ITfContextComposition_StartComposition(cc, ec, r, &t->sink, &t->composition);
            ITfContextComposition_Release(cc);
            if (FAILED(hr) || !t->composition)
                return E_FAIL;
        }
        ITfRange *span = NULL;
        if (FAILED(ITfComposition_GetRange(t->composition, &span)) || !span)
            return E_FAIL;
        HRESULT hr = ITfRange_SetText(span, ec, 0, v->text + v->commit, length);
        if (SUCCEEDED(hr)) {
            attributes(e, ec, span, true);
            hr = ITfRange_ShiftStartToRange(r, ec, span, TF_ANCHOR_START);
        }
        ITfRange_Release(span);
        if (FAILED(hr) || FAILED(ITfRange_Collapse(r, ec, TF_ANCHOR_START)))
            return E_FAIL;
        if (v->caret && (FAILED(ITfRange_ShiftEnd(r, ec, v->caret, &moved, NULL)) ||
                         moved != v->caret || FAILED(ITfRange_Collapse(r, ec, TF_ANCHOR_END))))
            return E_FAIL;
    }
    TF_SELECTION selection = {.range = r, .style = {TF_AE_NONE, FALSE}};
    HRESULT hr = ITfContext_SetSelection(e->context, ec, 1, &selection);
    if (t->composition && SUCCEEDED(ITfRange_Collapse(r, ec, TF_ANCHOR_START)) &&
        SUCCEEDED(ITfRange_ShiftStart(r, ec, -v->caret, &moved, NULL)) &&
        SUCCEEDED(ITfRange_Collapse(r, ec, TF_ANCHOR_START)))
        place(e, ec, r);
    return hr;
}

static HRESULT CALL run_edit(ITfEditSession *p, TfEditCookie ec) {
    Edit *e = OWNER(p, Edit, iface);
    e->ran = true;
    if (e->finish)
        return finish(e, ec, e->finish);
    if (e->generation != e->tip->generation)
        return S_FALSE;
    ITfRange *r = NULL;
    if (!e->read && e->tip->composition) {
        if (FAILED(ITfComposition_GetRange(e->tip->composition, &r)))
            return E_FAIL;
    } else {
        TF_SELECTION sel = {0};
        ULONG n = 0;
        if (FAILED(ITfContext_GetSelection(e->context, ec, TF_DEFAULT_SELECTION, 1, &sel, &n)) ||
            !n)
            return E_FAIL;
        r = sel.range;
    }
    if (!r)
        return E_FAIL;
    HRESULT hr = S_OK;
    if (e->read)
        read_input(e, ec, r);
    else
        hr = write_view(e, ec, r);
    ITfRange_Release(r);
    return hr;
}

static ITfEditSessionVtbl edit_vt = {edit_query, edit_add, edit_release, run_edit};

static Edit *new_edit(Tip *t, ITfContext *c) {
    Edit *e = calloc(1, sizeof(*e));
    if (!e)
        return NULL;
    e->iface.lpVtbl = &edit_vt;
    e->refs = 1;
    e->generation = t->generation;
    e->context = c;
    ITfContext_AddRef(c);
    e->tip = t;
    retain(&t->processor);
    return e;
}

static void submit(Edit *e) {
    HRESULT result = E_FAIL;
    HRESULT hr = ITfContext_RequestEditSession(e->context, e->tip->id, &e->iface,
                                               TF_ES_SYNC | TF_ES_READWRITE, &result);
    if (!e->ran && (FAILED(hr) || FAILED(result)))
        ITfContext_RequestEditSession(e->context, e->tip->id, &e->iface,
                                      TF_ES_ASYNC | TF_ES_READWRITE, &result);
    edit_release(&e->iface);
}

bool inspect(Tip *t, ITfContext *c, KtRequest *q) {
    Edit *e = new_edit(t, c);
    if (!e)
        return false;
    e->read = true;
    if (q)
        e->input = *q;
    HRESULT result = E_FAIL;
    HRESULT hr =
        ITfContext_RequestEditSession(c, t->id, &e->iface, TF_ES_SYNC | TF_ES_READ, &result);
    bool allowed = SUCCEEDED(hr) && result == S_OK && e->allowed;
    if (q)
        *q = e->input;
    edit_release(&e->iface);
    return allowed;
}

void apply(Tip *t, ITfContext *c, KtReply *v) {
    Edit *e = new_edit(t, c);
    if (!e)
        return;
    if (!t->context) {
        t->context = c;
        ITfContext_AddRef(c);
    }
    t->composing = !!(v->flags & KT_COMPOSING);
    t->committed = v->commit > 0;
    e->reply = *v;
    submit(e);
}

void reset(Tip *t) {
    t->generation++;
    t->committed = t->composing = false;
    ITfContext *c = t->context;
    t->context = NULL;
    ITfComposition *old = t->composition;
    t->composition = NULL;
    if (t->pipe) {
        KtReply r;
        request(t, &(KtRequest){.op = KT_RESET}, &r);
    }
    if (old) {
        Edit *e = c ? new_edit(t, c) : NULL;
        if (e) {
            e->finish = old;
            submit(e);
        } else
            ITfComposition_Release(old);
    }
    if (c)
        ITfContext_Release(c);
}
