#pragma once
#include "../tip.h"
#include <stdio.h>
#include <assert.h>

static HANDLE ready;
static LONG counts[KT_BADGE + 1];
static HWND target;

static void preedit(KtReply *r, const WCHAR *s) {
    r->flags |= KT_COMPOSING;
    r->spans = 1;
    r->span[0].length = r->caret = wcslen(s);
    memcpy(r->text + r->commit, s, r->caret * sizeof(WCHAR));
}

static DWORD WINAPI serve(void *unused) {
    DWORD session, n;
    WCHAR path[80];
    assert(ProcessIdToSessionId(GetCurrentProcessId(), &session));
    swprintf(path, 80, KT_PIPE_FORMAT, session);
    HANDLE pipe = CreateNamedPipeW(path, PIPE_ACCESS_DUPLEX,
                                   PIPE_TYPE_MESSAGE | PIPE_READMODE_MESSAGE | PIPE_WAIT, 1, 16384,
                                   16384, 0, NULL);
    assert(pipe != INVALID_HANDLE_VALUE);
    SetEvent(ready);
    assert(ConnectNamedPipe(pipe, NULL) || GetLastError() == ERROR_PIPE_CONNECTED);
    KtRequest q;
    while (ReadFile(pipe, &q, sizeof(q), &n, NULL)) {
        assert(n == sizeof(q) && q.op <= KT_BADGE);
        InterlockedIncrement(&counts[q.op]);
        KtReply r = {0};
        switch (q.op) {
        case KT_HELLO:
            assert(q.value == KT_WIRE_VERSION);
            target = (HWND)(UINT_PTR)q.window;
            r.flags = KT_OPEN;
            break;
        case KT_KEY:
            r.flags = KT_USED;
            switch (q.sym) {
            case 'a':
                assert((q.flags & KT_HAS_CONTEXT) && !strcmp(q.text, "hi"));
                preedit(&r, L"あ");
                break;
            case 'b':
                assert(!(q.flags & KT_HAS_CONTEXT));
                r.commit = 1;
                r.text[0] = L'亜';
                preedit(&r, L"び");
                break;
            case 0xff0d:
                r.commit = 1;
                r.text[0] = L'美';
                break;
            case 0xff08:
                assert(q.mods == 4);
                r.erase = 1;
                break;
            case 'c':
                preedit(&r, L"し");
                break;
            case 'd':
                assert(q.flags == KT_PRIVATE && !q.text[0]);
                r.flags = 0;
                break;
            case 'z':
                Sleep(1500);
                CloseHandle(pipe);
                return 0;
            default:
                r.flags = 0;
            }
            break;
        case KT_POLL:
            preedit(&r, L"案");
            break;
        case KT_FLUSH:
            r.commit = 1;
            r.text[0] = L'詩';
            break;
        case KT_PLACE:
            assert(q.left == 10 && q.top == 20 && q.bottom == 30);
            break;
        }
        if (!WriteFile(pipe, &r, sizeof(r), &n, NULL))
            break;
    }
    CloseHandle(pipe);
    return 0;
}
