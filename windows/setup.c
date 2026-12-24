// Installer built into kotoha-ime.exe.
#define WIN32_LEAN_AND_MEAN
#include "setup.h"

#include <stdbool.h>
#include <stdio.h>
#include <windows.h>

#include <shellapi.h>
#include <shlobj.h>

#define RUN L"Software\\Microsoft\\Windows\\CurrentVersion\\Run"
#define ENTRY L"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Kotoha"

static void tell(const WCHAR *text, UINT icon) { MessageBoxW(NULL, text, L"Kotoha", icon | MB_SETFOREGROUND); }

static bool elevated(void) {
    HANDLE token;
    TOKEN_ELEVATION e = {0};
    DWORD n;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return false;
    GetTokenInformation(token, TokenElevation, &e, sizeof e, &n);
    CloseHandle(token);
    return e.TokenIsElevated;
}

// Runs a program and returns its exit code, or -1.
static int run(const WCHAR *file, const WCHAR *args, const WCHAR *verb) {
    SHELLEXECUTEINFOW s = {.cbSize = sizeof s, .fMask = SEE_MASK_NOCLOSEPROCESS, .lpVerb = verb, .lpFile = file,
                           .lpParameters = args, .nShow = SW_HIDE};
    DWORD code = (DWORD)-1;
    if (!ShellExecuteExW(&s) || !s.hProcess) return -1;
    WaitForSingleObject(s.hProcess, INFINITE);
    GetExitCodeProcess(s.hProcess, &code);
    CloseHandle(s.hProcess);
    return (int)code;
}

static void self(WCHAR *path, WCHAR *dir) {
    GetModuleFileNameW(NULL, path, MAX_PATH);
    wcscpy(dir, path);
    *wcsrchr(dir, L'\\') = 0;
}

static void target(WCHAR *dir) {
    PWSTR base = NULL;
    SHGetKnownFolderPath(&FOLDERID_ProgramFilesX64, 0, NULL, &base);
    swprintf(dir, MAX_PATH, L"%ls\\Kotoha", base ? base : L"C:\\Program Files");
    CoTaskMemFree(base);
}

static void stop_server(void) {
    HWND h = FindWindowW(KT_WINDOW, NULL);
    DWORD pid = 0;
    if (!h) return;
    GetWindowThreadProcessId(h, &pid);
    HANDLE p = OpenProcess(SYNCHRONIZE, FALSE, pid);
    PostMessageW(h, WM_CLOSE, 0, 0);
    if (p) {
        WaitForSingleObject(p, 5000);
        CloseHandle(p);
    }
}

// Running applications keep the DLL loaded, but Windows lets it be renamed.
static void set_aside(const WCHAR *path) {
    WCHAR old[MAX_PATH];
    if (DeleteFileW(path) || GetLastError() == ERROR_FILE_NOT_FOUND) return;
    swprintf(old, MAX_PATH, L"%ls.%lu.old", path, GetTickCount());
    if (MoveFileW(path, old)) MoveFileExW(old, NULL, MOVEFILE_DELAY_UNTIL_REBOOT);
}

static bool each_file(const WCHAR *from, const WCHAR *to) {
    WCHAR pattern[MAX_PATH], a[MAX_PATH], b[MAX_PATH];
    WIN32_FIND_DATAW f;
    bool ok = true;
    swprintf(pattern, MAX_PATH, L"%ls\\*", from);
    HANDLE h = FindFirstFileW(pattern, &f);
    if (h == INVALID_HANDLE_VALUE) return false;
    do {
        if (f.cFileName[0] == L'.') continue;
        swprintf(a, MAX_PATH, L"%ls\\%ls", from, f.cFileName);
        if (f.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            swprintf(b, MAX_PATH, L"%ls\\%ls", to ? to : L"", f.cFileName);
            if (to) CreateDirectoryW(b, NULL);
            ok = each_file(a, to ? b : NULL) && ok;
            if (!to) RemoveDirectoryW(a);
            continue;
        }
        if (!to) {
            set_aside(a);
            continue;
        }
        swprintf(b, MAX_PATH, L"%ls\\%ls", to, f.cFileName);
        set_aside(b);
        ok = CopyFileW(a, b, FALSE) && ok;
    } while (FindNextFileW(h, &f));
    FindClose(h);
    return ok;
}

// The 32-bit DLL needs the 32-bit tool, which writes to the 32-bit registry.
static bool registration(const WCHAR *dir, bool on) {
    WCHAR tool[MAX_PATH], args[MAX_PATH + 32];
    bool ok = true;
    for (int wow = 0; wow < 2; wow++) {
        if (!(wow ? GetSystemWow64DirectoryW(tool, MAX_PATH) : GetSystemDirectoryW(tool, MAX_PATH))) continue;
        wcscat(tool, L"\\regsvr32.exe");
        swprintf(args, MAX_PATH + 32, L"/s %ls\"%ls\\%ls\"", on ? L"" : L"/u ", dir, wow ? L"kotoha32.dll" : L"kotoha.dll");
        ok = run(tool, args, NULL) == 0 && ok;
    }
    return ok;
}

static void text_value(HKEY key, const WCHAR *name, const WCHAR *value) {
    RegSetValueExW(key, name, 0, REG_SZ, (const BYTE *)value, (DWORD)((wcslen(value) + 1) * sizeof *value));
}

static int install(void) {
    WCHAR me[MAX_PATH], from[MAX_PATH], to[MAX_PATH], line[MAX_PATH + 32];
    self(me, from);
    target(to);
    stop_server();
    CreateDirectoryW(to, NULL);
    if (_wcsicmp(from, to) && !each_file(from, to)) return 1;
    if (!registration(to, true)) return 2;
    HKEY key;
    swprintf(line, MAX_PATH + 32, L"\"%ls\\kotoha-ime.exe\"", to);
    if (!RegCreateKeyExW(HKEY_LOCAL_MACHINE, RUN, 0, NULL, 0, KEY_SET_VALUE | KEY_WOW64_64KEY, NULL, &key, NULL)) {
        text_value(key, L"Kotoha", line);
        RegCloseKey(key);
    }
    if (!RegCreateKeyExW(HKEY_LOCAL_MACHINE, ENTRY, 0, NULL, 0, KEY_SET_VALUE | KEY_WOW64_64KEY, NULL, &key, NULL)) {
        text_value(key, L"DisplayName", L"Kotoha 日本語入力");
        text_value(key, L"DisplayVersion", KT_VERSION);
        text_value(key, L"Publisher", L"Kotoha");
        text_value(key, L"InstallLocation", to);
        wcscat(line, L" --uninstall");
        text_value(key, L"UninstallString", line);
        RegCloseKey(key);
    }
    return 0;
}

static int uninstall(void) {
    WCHAR dir[MAX_PATH];
    target(dir);
    stop_server();
    registration(dir, false);
    HKEY key;
    if (!RegOpenKeyExW(HKEY_LOCAL_MACHINE, RUN, 0, KEY_SET_VALUE | KEY_WOW64_64KEY, &key)) {
        RegDeleteValueW(key, L"Kotoha");
        RegCloseKey(key);
    }
    RegDeleteKeyExW(HKEY_LOCAL_MACHINE, ENTRY, KEY_WOW64_64KEY, 0);
    each_file(dir, NULL);
    if (!RemoveDirectoryW(dir)) MoveFileExW(dir, NULL, MOVEFILE_DELAY_UNTIL_REBOOT);
    return 0;
}

int setup_install(void) {
    if (elevated()) return install();
    WCHAR me[MAX_PATH], dir[MAX_PATH], server[MAX_PATH + 32];
    self(me, dir);
    int code = run(me, L"--install", L"runas");
    if (code == -1) return 1;
    if (code) {
        tell(code == 1 ? L"ファイルをコピーできませんでした。" : L"入力方式を登録できませんでした。", MB_ICONERROR);
        return code;
    }
    // Started without administrator rights, so that every application can reach it.
    target(dir);
    swprintf(server, MAX_PATH + 32, L"%ls\\kotoha-ime.exe", dir);
    ShellExecuteW(NULL, NULL, server, NULL, dir, SW_SHOWNORMAL);
    tell(L"インストールしました。\n\nWindows キー＋スペースで「Kotoha」に切り替え、半角/全角キーか "
         L"Ctrl＋スペースで日本語入力をオンにしてください。\n\n起動中のアプリは、開き直すと使えます。",
         MB_ICONINFORMATION);
    return 0;
}

int setup_uninstall(void) {
    if (elevated()) return uninstall();
    WCHAR me[MAX_PATH], dir[MAX_PATH];
    self(me, dir);
    if (run(me, L"--uninstall", L"runas") == 0)
        tell(L"アンインストールしました。使用中だったファイルは次の再起動で消えます。", MB_ICONINFORMATION);
    return 0;
}
