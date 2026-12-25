#define COBJMACROS
#define UNICODE
#include <windows.h>
#include <msctf.h>
#include <stdio.h>
#include "../tip/guids.h"
#include "../wire.h"

static HWND frame, edit;

static void pump(DWORD ms) {
    ULONGLONG end = GetTickCount64() + ms;
    do {
        MSG msg;
        while (PeekMessageW(&msg, NULL, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        Sleep(5);
    } while (GetTickCount64() < end);
}

static int capture(void) {
    RECT r;
    GetClientRect(frame, &r);
    HDC dc = GetDC(frame), mem = CreateCompatibleDC(dc);
    BITMAPINFO info = {.bmiHeader = {sizeof(BITMAPINFOHEADER), r.right, -r.bottom, 1, 32, BI_RGB, 0, 0, 0, 0, 0}};
    DWORD size = r.right * r.bottom * 4;
    BITMAPFILEHEADER header = {0x4d42, 54 + size, 0, 0, 54};
    void *pixels = NULL;
    HBITMAP bitmap = CreateDIBSection(dc, &info, DIB_RGB_COLORS, &pixels, NULL, 0);
    if (!bitmap) return 0;
    HGDIOBJ old = SelectObject(mem, bitmap);
    int ok = BitBlt(mem, 0, 0, r.right, r.bottom, dc, 0, 0, SRCCOPY);
    GdiFlush();
    FILE *f = fopen(sizeof(void *) == 8 ? "desktop64.bmp" : "desktop32.bmp", "wb");
    ok = ok && f && fwrite(&header, sizeof header, 1, f) &&
         fwrite(&info.bmiHeader, sizeof info.bmiHeader, 1, f) && fwrite(pixels, size, 1, f);
    if (f && fclose(f)) ok = 0;
    SelectObject(mem, old);
    DeleteObject(bitmap);
    DeleteDC(mem);
    ReleaseDC(frame, dc);
    return ok;
}

static void type_keys(const char *keys) {
    for (; *keys; keys++) {
        WORD vk = *keys == '^' ? VK_SPACE : *keys >= 'a' ? *keys - 'a' + 'A' : *keys;
        INPUT input[4] = {0};
        int n = *keys == '^' ? 4 : 2;
        for (int i = 0; i < n; i++) {
            input[i].type = INPUT_KEYBOARD;
            input[i].ki.wVk = n == 4 && (i == 0 || i == 3) ? VK_CONTROL : vk;
            input[i].ki.dwFlags = i >= n / 2 ? KEYEVENTF_KEYUP : 0;
        }
        if (GetForegroundWindow() != frame || GetFocus() != edit ||
            SendInput(n, input, sizeof(INPUT)) != (UINT)n) {
            fprintf(stderr, "Focus or SendInput failure at %u\n", vk);
            exit(2);
        }
        pump(100);
    }
    pump(400);
}

static int check(const char *keys, const WCHAR *expected) {
    WCHAR value[256] = {0};
    char utf8[1024] = {0};
    SetWindowTextW(edit, L"");
    type_keys(keys);
    GetWindowTextW(edit, value, ARRAYSIZE(value));
    WideCharToMultiByte(CP_UTF8, 0, value, -1, utf8, sizeof utf8, NULL, NULL);
    printf("EDIT [%s]\n", utf8);
    if (wcscmp(value, expected)) {
        capture();
        return 0;
    }
    return 1;
}

static int second_candidate(void) {
    WCHAR first[64], second[64];
    // A standard EDIT exposes only committed text through WM_GETTEXT.
    SetWindowTextW(edit, L"");
    type_keys("hashi \r");
    GetWindowTextW(edit, first, ARRAYSIZE(first));
    SetWindowTextW(edit, L"");
    type_keys("hashi  \r");
    GetWindowTextW(edit, second, ARRAYSIZE(second));
    printf("Candidates U+%04X -> U+%04X\n", first[0], second[0]);
    return first[0] && wcscmp(first, second) &&
           (!wcscmp(second, L"橋") || !wcscmp(second, L"箸") || !wcscmp(second, L"端"));
}

static int wait_for_server(DWORD timeout_ms) {
    DWORD session;
    WCHAR path[80];
    if (!ProcessIdToSessionId(GetCurrentProcessId(), &session)) return 0;
    swprintf(path, ARRAYSIZE(path), KT_PIPE_FORMAT, session);
    ULONGLONG deadline = GetTickCount64() + timeout_ms;
    while (GetTickCount64() < deadline) {
        if (WaitNamedPipeW(path, 200)) return 1;
        Sleep(100);
    }
    fprintf(stderr, "Server pipe not ready after %lu ms\n", (unsigned long)timeout_ms);
    return 0;
}

#define TRY(call) do { HRESULT hr_ = (call); if (FAILED(hr_)) { \
    fprintf(stderr, "%s failed: %08lx\n", #call, (unsigned long)hr_); return 1; } } while (0)

int main(void) {
    if (!wait_for_server(30000)) return 1;
    ITfThreadMgr *tm;
    ITfInputProcessorProfileMgr *profiles;
    ITfCompartmentMgr *cm;
    ITfCompartment *mode;
    TfClientId id;
    TRY(CoInitialize(NULL));
    TRY(CoCreateInstance(&CLSID_TF_ThreadMgr, NULL, CLSCTX_INPROC_SERVER,
                         &IID_ITfThreadMgr, (void **)&tm));
    TRY(ITfThreadMgr_Activate(tm, &id));
    frame = CreateWindowW(L"STATIC", L"Kotoha", WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                          50, 50, 680, 160, NULL, NULL, NULL, NULL);
    edit = CreateWindowW(L"EDIT", NULL, WS_CHILD | WS_VISIBLE | WS_BORDER | ES_AUTOHSCROLL,
                         20, 30, 620, 52, frame, NULL, NULL, NULL);
    if (!frame || !edit) return 1;
    HFONT font = CreateFontW(-28, 0, 0, 0, FW_NORMAL, 0, 0, 0, SHIFTJIS_CHARSET,
                             0, 0, 0, 0, L"Meiryo");
    SendMessageW(edit, WM_SETFONT, (WPARAM)font, TRUE);
    SetForegroundWindow(frame);
    SetFocus(edit);
    pump(500);
    TRY(CoCreateInstance(&CLSID_TF_InputProcessorProfiles, NULL, CLSCTX_INPROC_SERVER,
                         &IID_ITfInputProcessorProfileMgr, (void **)&profiles));
    // Allow switching languages and enabling a newly registered profile.
    TRY(ITfInputProcessorProfileMgr_ActivateProfile(profiles, TF_PROFILETYPE_INPUTPROCESSOR,
                                                   KT_LANG, &clsid, &profile, NULL, 0x10000005));
    pump(500);
    TRY(ITfThreadMgr_QueryInterface(tm, &IID_ITfCompartmentMgr, (void **)&cm));
    TRY(ITfCompartmentMgr_GetCompartment(cm, &GUID_COMPARTMENT_KEYBOARD_OPENCLOSE, &mode));
    VARIANT v = {.vt = VT_I4};
    v.lVal = 1;
    TRY(ITfCompartment_SetValue(mode, id, &v));
    pump(300);
    int ok = check("kyouhaiitenkidesune\r", L"今日はいい天気ですね") && capture() &&
             second_candidate() && check("ax\b\r", L"あ") && check("^abc", L"abc");
    ITfCompartment_Release(mode);
    ITfCompartmentMgr_Release(cm);
    ITfInputProcessorProfileMgr_Release(profiles);
    DestroyWindow(frame);
    DeleteObject(font);
    ITfThreadMgr_Deactivate(tm);
    ITfThreadMgr_Release(tm);
    CoUninitialize();
    return !ok;
}
