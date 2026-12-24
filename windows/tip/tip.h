#pragma once
#define COBJMACROS
#define UNICODE
#include <windows.h>
#include <msctf.h>
#include <inputscope.h>
#include <stdbool.h>
#include "guids.h"
#include "../wire.h"

#define CALL STDMETHODCALLTYPE
#define OWNER(p, type, field) CONTAINING_RECORD(p, type, field)
#define SAME(a, b) IsEqualGUID(a, &(b))

// MinGW lacks these two TSF interfaces.
static const GUID IID_ITfTextInputProcessorEx = {
    0x6e4e2102, 0xf9cd, 0x433d, {0xb4, 0x96, 0x30, 0x3c, 0xe0, 0x3a, 0x65, 0x07}};
static const GUID IID_ITfDisplayAttributeProvider = {
    0xfee47777, 0x163c, 0x4769, {0x99, 0x6a, 0x6e, 0x9c, 0x50, 0xad, 0x8f, 0x54}};

typedef struct ITfTextInputProcessorExVtbl {
    ITfTextInputProcessorVtbl base;
    HRESULT(CALL *ActivateEx)(ITfTextInputProcessor *, ITfThreadMgr *, TfClientId, DWORD);
} ITfTextInputProcessorExVtbl;
typedef struct ITfDisplayAttributeProvider Provider;

typedef struct {
    HRESULT(CALL *QueryInterface)(Provider *, REFIID, void **);
    ULONG(CALL *AddRef)(Provider *);
    ULONG(CALL *Release)(Provider *);
    HRESULT(CALL *EnumDisplayAttributeInfo)(Provider *, IEnumTfDisplayAttributeInfo **);
    HRESULT(CALL *GetDisplayAttributeInfo)(Provider *, REFGUID, ITfDisplayAttributeInfo **);
} ProviderVtbl;

struct ITfDisplayAttributeProvider {
    ProviderVtbl *lpVtbl;
};

typedef struct {
    ITfTextInputProcessor processor;
    ITfThreadMgrEventSink events;
    ITfKeyEventSink keys;
    ITfCompositionSink sink;
    Provider provider;
    LONG refs;
    ITfThreadMgr *mgr;
    ITfCompartment *mode;
    ITfSource *source;
    ITfKeystrokeMgr *keyboard;
    DWORD cookie;
    TfClientId id;
    TfGuidAtom atom[2];
    ITfContext *context;
    ITfComposition *composition;
    bool open, committed, composing;
    unsigned generation;
    HANDLE pipe;
    HWND window;
    UINT notice;
} Tip;

extern HINSTANCE module;
extern LONG objects;
extern ProviderVtbl provider_vt;
bool request(Tip *, KtRequest *, KtReply *);
void disconnect(Tip *);
void reset(Tip *);
bool inspect(Tip *, ITfContext *, KtRequest *);
void apply(Tip *, ITfContext *, KtReply *);
HRESULT CALL query(ITfTextInputProcessor *, REFIID, void **);
ULONG CALL retain(ITfTextInputProcessor *);
ULONG CALL release(ITfTextInputProcessor *);
#define INTERFACE_METHODS(name, type, field)                                                       \
    static HRESULT CALL name##_query(type *p, REFIID iid, void **out) {                            \
        return query(&OWNER(p, Tip, field)->processor, iid, out);                                  \
    }                                                                                              \
    static ULONG CALL name##_add(type *p) {                                                        \
        return retain(&OWNER(p, Tip, field)->processor);                                           \
    }                                                                                              \
    static ULONG CALL name##_release(type *p) {                                                    \
        return release(&OWNER(p, Tip, field)->processor);                                          \
    }
