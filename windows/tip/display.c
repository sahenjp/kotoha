#include "tip.h"

typedef struct {
    ITfDisplayAttributeInfo info;
    IEnumTfDisplayAttributeInfo iter;
    LONG refs;
    unsigned index;
    TF_DISPLAYATTRIBUTE style;
} Attr;

#define ATTR_METHODS(prefix, type, field)                                                          \
    static HRESULT CALL prefix##_query(type *p, REFIID id, void **out) {                           \
        if (!out)                                                                                  \
            return E_POINTER;                                                                      \
        *out = NULL;                                                                               \
        if (!SAME(id, IID_IUnknown) && !SAME(id, IID_##type))                                      \
            return E_NOINTERFACE;                                                                  \
        *out = p;                                                                                  \
        InterlockedIncrement(&OWNER(p, Attr, field)->refs);                                        \
        return S_OK;                                                                               \
    }                                                                                              \
    static ULONG CALL prefix##_add(type *p) {                                                      \
        return InterlockedIncrement(&OWNER(p, Attr, field)->refs);                                 \
    }                                                                                              \
    static ULONG CALL prefix##_release(type *p) {                                                  \
        Attr *a = OWNER(p, Attr, field);                                                           \
        ULONG n = InterlockedDecrement(&a->refs);                                                  \
        if (!n) {                                                                                  \
            free(a);                                                                               \
            InterlockedDecrement(&objects);                                                        \
        }                                                                                          \
        return n;                                                                                  \
    }

ATTR_METHODS(info, ITfDisplayAttributeInfo, info)
ATTR_METHODS(iter, IEnumTfDisplayAttributeInfo, iter)

static HRESULT CALL guid(ITfDisplayAttributeInfo *p, GUID *g) {
    if (!g)
        return E_POINTER;
    *g = attrs[OWNER(p, Attr, info)->index];
    return S_OK;
}

static HRESULT CALL description(ITfDisplayAttributeInfo *p, BSTR *s) {
    if (!s)
        return E_POINTER;
    *s = SysAllocString(OWNER(p, Attr, info)->index ? L"Kotoha focused" : L"Kotoha input");
    return *s ? S_OK : E_OUTOFMEMORY;
}

static HRESULT CALL get(ITfDisplayAttributeInfo *p, TF_DISPLAYATTRIBUTE *s) {
    if (!s)
        return E_POINTER;
    *s = OWNER(p, Attr, info)->style;
    return S_OK;
}

static HRESULT CALL set(ITfDisplayAttributeInfo *p, const TF_DISPLAYATTRIBUTE *s) {
    if (!s)
        return E_POINTER;
    OWNER(p, Attr, info)->style = *s;
    return S_OK;
}

static HRESULT CALL defaults(ITfDisplayAttributeInfo *p) {
    Attr *a = OWNER(p, Attr, info);
    a->style = (TF_DISPLAYATTRIBUTE){.lsStyle = TF_LS_SOLID,
                                     .fBoldLine = a->index,
                                     .bAttr = a->index ? TF_ATTR_TARGET_CONVERTED : TF_ATTR_INPUT};
    return S_OK;
}

static ITfDisplayAttributeInfoVtbl info_vt = {info_query,  info_add, info_release, guid,
                                              description, get,      set,          defaults};

INTERFACE_METHODS(provider, Provider, provider)

static HRESULT CALL lookup(Provider *p, REFGUID id, ITfDisplayAttributeInfo **out) {
    if (!out)
        return E_POINTER;
    *out = NULL;
    if (!id || (!SAME(id, attrs[0]) && !SAME(id, attrs[1])))
        return E_INVALIDARG;
    Attr *a = calloc(1, sizeof(*a));
    if (!a)
        return E_OUTOFMEMORY;
    InterlockedIncrement(&objects);
    a->refs = 1;
    a->index = SAME(id, attrs[1]);
    a->info.lpVtbl = &info_vt;
    *out = &a->info;
    return defaults(*out);
}

static HRESULT CALL enumerate(Provider *, IEnumTfDisplayAttributeInfo **);

static HRESULT CALL clone(IEnumTfDisplayAttributeInfo *p, IEnumTfDisplayAttributeInfo **out) {
    HRESULT hr = enumerate(NULL, out);
    if (SUCCEEDED(hr))
        OWNER(*out, Attr, iter)->index = OWNER(p, Attr, iter)->index;
    return hr;
}

static HRESULT CALL next(IEnumTfDisplayAttributeInfo *p, ULONG count, ITfDisplayAttributeInfo **out,
                         ULONG *fetched) {
    if (!out || (!fetched && count != 1))
        return E_POINTER;
    Attr *a = OWNER(p, Attr, iter);
    ULONG n = 0;
    while (n < count && a->index < 2) {
        HRESULT hr = lookup(NULL, &attrs[a->index], out + n);
        if (FAILED(hr)) {
            while (n) {
                n--;
                ITfDisplayAttributeInfo_Release(out[n]);
            }
            return hr;
        }
        n++;
        a->index++;
    }
    if (fetched)
        *fetched = n;
    return n == count ? S_OK : S_FALSE;
}

static HRESULT CALL rewind_iter(IEnumTfDisplayAttributeInfo *p) {
    OWNER(p, Attr, iter)->index = 0;
    return S_OK;
}

static HRESULT CALL skip(IEnumTfDisplayAttributeInfo *p, ULONG n) {
    Attr *a = OWNER(p, Attr, iter);
    if (n > 2 - a->index) {
        a->index = 2;
        return S_FALSE;
    }
    a->index += n;
    return S_OK;
}

static IEnumTfDisplayAttributeInfoVtbl iter_vt = {iter_query, iter_add,    iter_release, clone,
                                                  next,       rewind_iter, skip};

static HRESULT CALL enumerate(Provider *p, IEnumTfDisplayAttributeInfo **out) {
    if (!out)
        return E_POINTER;
    *out = NULL;
    Attr *a = calloc(1, sizeof(*a));
    if (!a)
        return E_OUTOFMEMORY;
    InterlockedIncrement(&objects);
    a->refs = 1;
    a->iter.lpVtbl = &iter_vt;
    *out = &a->iter;
    return S_OK;
}

ProviderVtbl provider_vt = {provider_query, provider_add, provider_release, enumerate, lookup};
