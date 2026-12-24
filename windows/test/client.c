// Types into a running kotoha-ime.exe over its pipe, as the text service does.
// usage: client ITEM...   An item is text, <cr> <sp> <tab> <esc> <bs>, or waitMS.
// Prints the committed text after each item, and the preedit in brackets.
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <windows.h>

#include "wire.h"

static HANDLE channel;
static KtReply reply;
static HWND window;
static UINT notice;

static bool ask(KtRequest q) {
    DWORD n;
    q.window = (uintptr_t)window;
    return WriteFile(channel, &q, sizeof q, &n, NULL) && ReadFile(channel, &reply, sizeof reply, &n, NULL);
}

static void print(void) {
    char out[8192];
    int total = 0;
    for (int i = 0; i < reply.spans; i++) total += reply.span[i].length;
    int n = WideCharToMultiByte(CP_UTF8, 0, reply.text, reply.commit, out, sizeof out, NULL, NULL);
    printf("%.*s", n, out);
    n = WideCharToMultiByte(CP_UTF8, 0, reply.text + reply.commit, total, out, sizeof out, NULL, NULL);
    if (n) printf("[%.*s]", n, out);
    puts("");
    fflush(stdout);
}

// Handles late changes for `ms` milliseconds.
static void settle(DWORD ms) {
    DWORD end = GetTickCount() + ms;
    for (int left; (left = (int)(end - GetTickCount())) > 0;) {
        MsgWaitForMultipleObjects(0, NULL, FALSE, left, QS_ALLINPUT);
        MSG m;
        while (PeekMessageW(&m, NULL, 0, 0, PM_REMOVE))
            if (m.message == notice) ask((KtRequest){.op = KT_POLL});
    }
}

static void key(uint32_t sym) {
    ask((KtRequest){.op = KT_KEY, .sym = sym});
    KtReply kept = reply;
    ask((KtRequest){.op = KT_PLACE, .left = 200, .top = 100, .bottom = 124});
    reply = kept;
}

int main(int argc, char **argv) {
    WCHAR name[64];
    DWORD session = 0;
    ProcessIdToSessionId(GetCurrentProcessId(), &session);
    swprintf(name, 64, KT_PIPE_FORMAT, session);
    for (int i = 0; i < 100; i++) {
        channel = CreateFileW(name, GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_EXISTING,
                              SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION, NULL);
        if (channel != INVALID_HANDLE_VALUE) break;
        Sleep(100);
    }
    if (channel == INVALID_HANDLE_VALUE) return puts("no server"), 1;
    DWORD mode = PIPE_READMODE_MESSAGE;
    SetNamedPipeHandleState(channel, &mode, NULL, NULL);
    notice = RegisterWindowMessageW(KT_NOTICE);
    window = CreateWindowExW(0, L"STATIC", L"", 0, 0, 0, 0, 0, HWND_MESSAGE, NULL, NULL, NULL);
    if (!ask((KtRequest){.op = KT_HELLO, .value = KT_WIRE_VERSION})) return puts("no answer"), 1;
    static const struct {
        const char *name;
        uint32_t sym;
    } names[] = {{"<cr>", 0xff0d}, {"<sp>", 0x20}, {"<tab>", 0xff09}, {"<esc>", 0xff1b}, {"<bs>", 0xff08}};
    for (int i = 1; i < argc; i++) {
        uint32_t sym = 0;
        for (int k = 0; k < 5; k++)
            if (!strcmp(argv[i], names[k].name)) sym = names[k].sym;
        unsigned ms;
        if (sscanf(argv[i], "wait%u", &ms) == 1) {
            settle(ms);
            continue;
        }
        if (sym) {
            key(sym);
        } else {
            for (char *c = argv[i]; *c; c++) {
                key((unsigned char)*c);
                settle(15);
            }
        }
        if (!reply.commit) settle(400);
        print();
    }
    return 0;
}
