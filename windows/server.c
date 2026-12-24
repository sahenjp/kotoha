// kotoha-ime.exe: holds the engine and the candidate window for all applications.
#define WIN32_LEAN_AND_MEAN
#include "canvas_gdip.h"

#include <dwmapi.h>
#include <sddl.h>
#include <shellscalingapi.h>
#include <shlobj.h>
#include <windowsx.h>

#include "settings.h"
#include "setup.h"
#include "wire.h"

#define WM_SHOW (WM_APP + 1)
#define BADGE_MS 650

typedef struct Client {
    struct Client *next;
    HANDLE pipe;
    HWND notify;
    KtSession *session;
    const KtView *view;  // Valid until the next view of the same session.
    ULONGLONG tick_at;
    RECT anchor;
    bool placed;
    int undo_units;  // UTF-16 length of the last commit, which undo deletes.
} Client;

static struct {
    CRITICAL_SECTION lock;  // Guards everything below.
    KtEngine *engine;
    Client *clients, *front;
    ULONGLONG badge_until;
    bool badge_on;
} app;

static Settings settings;
static PanelMotion motion;
static HWND window;
static UINT notice;
static int shown_total;

static bool dark_mode(void) {
    DWORD light = 1, size = sizeof light;
    RegGetValueW(HKEY_CURRENT_USER, L"Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize",
                 L"AppsUseLightTheme", RRF_RT_REG_DWORD, NULL, &light, &size);
    return !light;
}

// Window

static const KtView *badge_view(void) {
    static KtCand cand = {.note = ""};
    static const KtView view = {.commit = "", .cands = &cand, .n_cands = 1, .pick = -1, .total = 1};
    cand.text = app.badge_on ? "あ" : "A";
    return &view;
}

// What to show now, or NULL. Call with the lock held.
static const KtView *current(PanelStyle *style) {
    *style = settings_style(&settings, dark_mode());
    if (!app.front || !app.front->placed) return NULL;
    if (app.badge_until) return badge_view();
    return panel_wanted(app.front->view, style) ? app.front->view : NULL;
}

// Draws one frame. Returns whether another one is needed.
static bool draw(double dt) {
    PanelStyle style;
    EnterCriticalSection(&app.lock);
    const KtView *v = current(&style);
    if (!v) {
        LeaveCriticalSection(&app.lock);
        motion = (PanelMotion){0};
        ShowWindow(window, SW_HIDE);
        return false;
    }
    RECT anchor = app.front->anchor;
    HMONITOR monitor = MonitorFromPoint((POINT){anchor.left, anchor.bottom}, MONITOR_DEFAULTTONEAREST);
    MONITORINFO info = {.cbSize = sizeof info};
    GetMonitorInfoW(monitor, &info);
    UINT dpi = 96, dpi_y;
    GetDpiForMonitor(monitor, MDT_EFFECTIVE_DPI, &dpi, &dpi_y);
    double scale = dpi / 96.0;

    if (v->total != shown_total && v->offset == 0 && v->pick <= 0) motion.live = false;
    shown_total = v->total;
    panel_motion_aim(&motion, v, style.motion);
    bool moving = panel_motion_step(&motion, dt);
    int lw, lh;
    panel_measure(v, &style, &lw, &lh);
    SIZE size = {(LONG)ceil(lw * scale), (LONG)ceil(lh * scale)};
    int margin = (int)(PANEL_MARGIN * scale);
    POINT at = {anchor.left - margin, anchor.bottom};
    // Flip above the line when there is no room below it.
    if (at.y + size.cy > info.rcWork.bottom && anchor.top - size.cy >= info.rcWork.top) at.y = anchor.top - size.cy;
    if (at.x + size.cx > info.rcWork.right) at.x = info.rcWork.right - size.cx;
    if (at.x < info.rcWork.left - margin) at.x = info.rcWork.left - margin;

    HDC screen = GetDC(NULL), dc = CreateCompatibleDC(screen);
    BITMAPINFO format = {.bmiHeader = {.biSize = sizeof(BITMAPINFOHEADER), .biWidth = size.cx, .biHeight = -size.cy,
                                       .biPlanes = 1, .biBitCount = 32}};
    void *bits;
    HBITMAP bitmap = CreateDIBSection(dc, &format, DIB_RGB_COLORS, &bits, NULL, 0);
    HGDIOBJ old = SelectObject(dc, bitmap);
    Canvas *c = bitmap ? canvas_open(dc, scale) : NULL;
    if (c) {
        panel_draw(c, v, &style, &motion);
        canvas_close(c);
        GdiFlush();
    }
    LeaveCriticalSection(&app.lock);
    if (c) {
        BLENDFUNCTION blend = {AC_SRC_OVER, 0, 255, AC_SRC_ALPHA};
        UpdateLayeredWindow(window, screen, &at, &size, dc, &(POINT){0, 0}, 0, &blend, ULW_ALPHA);
        SetWindowPos(window, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW);
    }
    SelectObject(dc, old);
    DeleteObject(bitmap);
    DeleteDC(dc);
    ReleaseDC(NULL, screen);
    return moving && c;
}

static void arm(Client *c) {
    int wait = kt_session_wait(c->session);
    c->tick_at = wait > 0 ? GetTickCount64() + wait : 0;
}

static void click(int x, int y) {
    EnterCriticalSection(&app.lock);
    PanelStyle style;
    const KtView *v = current(&style);
    if (v && !app.badge_until) {
        double scale = GetDpiForWindow(window) / 96.0;
        int row = panel_row_at(v, &style, x / scale, y / scale);
        if (row >= 0) {
            kt_session_pick(app.engine, app.front->session, row);
            PostMessageW(app.front->notify, notice, 0, 0);
        }
    }
    LeaveCriticalSection(&app.lock);
}

static LRESULT CALLBACK on_message(HWND h, UINT m, WPARAM w, LPARAM l) {
    switch (m) {
        case WM_MOUSEACTIVATE:
            return MA_NOACTIVATE;
        case WM_LBUTTONDOWN:
            click(GET_X_LPARAM(l), GET_Y_LPARAM(l));
            return 0;
        case WM_CLOSE:
            DestroyWindow(h);
            return 0;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
        default:
            return DefWindowProcW(h, m, w, l);
    }
}

// Requests

static int widen(const char *s, wchar_t *out, int cap) {
    int n = cap > 0 ? MultiByteToWideChar(CP_UTF8, 0, s, -1, out, cap) : 0;
    return n > 0 ? n - 1 : 0;
}

static void fill(Client *c, KtReply *r) {
    const KtView *v = c->view = kt_session_view(app.engine, c->session);
    const int cap = sizeof r->text / sizeof *r->text;
    if (v->delete_before > 0) r->erase = c->undo_units;
    r->commit = widen(v->commit, r->text, cap);
    if (r->commit) c->undo_units = r->commit;
    int at = r->commit, bytes = 0;
    r->caret = 0;
    for (int i = 0; i < v->n_spans && r->spans < KT_MAX_SPANS; i++) {
        const char *t = v->spans[i].text;
        int len = (int)strlen(t), n = widen(t, r->text + at, cap - at);
        int inside = v->caret - bytes;
        if (inside >= len) r->caret += n;
        else if (inside > 0) r->caret += MultiByteToWideChar(CP_UTF8, 0, t, inside, NULL, 0);
        r->span[r->spans].length = n;
        r->span[r->spans++].focus = v->spans[i].style == KT_FOCUS;
        at += n;
        bytes += len;
    }
    if (kt_session_active(c->session)) r->flags |= KT_COMPOSING;
    else c->placed = false;
}

static void handle(Client *c, KtRequest *q, KtReply *r) {
    q->text[sizeof q->text - 1] = 0;
    EnterCriticalSection(&app.lock);
    KtEngine *e = app.engine;
    switch (q->op) {
        case KT_HELLO:
            c->notify = (HWND)(uintptr_t)q->window;
            kt_session_context(c->session, NULL);
            if (settings.active) r->flags |= KT_OPEN;
            break;
        case KT_KEY:
            app.front = c;
            app.badge_until = 0;
            if (!kt_session_active(c->session)) {
                kt_session_private(c->session, q->flags & KT_PRIVATE);
                if (q->flags & KT_HAS_CONTEXT) kt_session_context(c->session, q->text);
            }
            if (kt_session_key(e, c->session, q->sym, q->mods)) r->flags |= KT_USED;
            arm(c);
            fill(c, r);
            break;
        case KT_POLL:
            fill(c, r);
            break;
        case KT_PLACE:
            app.front = c;
            c->anchor = (RECT){q->left, q->top, q->left, q->bottom};
            c->placed = true;
            break;
        case KT_FLUSH:
            kt_session_flush(e, c->session);
            c->tick_at = 0;
            fill(c, r);
            break;
        case KT_RESET:
            kt_session_reset(c->session);
            kt_session_context(c->session, NULL);
            c->tick_at = 0;
            c->view = NULL;
            c->placed = false;
            break;
        case KT_BADGE:
            app.front = c;
            c->placed = c->anchor.bottom != 0;
            app.badge_on = q->value;
            app.badge_until = GetTickCount64() + BADGE_MS;
            break;
        default:
            break;
    }
    LeaveCriticalSection(&app.lock);
    PostMessageW(window, WM_SHOW, 0, 0);
}

static DWORD WINAPI serve(void *data) {
    Client *c = data;
    KtRequest q;
    KtReply *r = malloc(sizeof *r);
    DWORD n;
    while (r && ReadFile(c->pipe, &q, sizeof q, &n, NULL) && n == sizeof q) {
        if (q.op == KT_HELLO && q.value != KT_WIRE_VERSION) break;
        memset(r, 0, sizeof *r);
        handle(c, &q, r);
        if (!WriteFile(c->pipe, r, sizeof *r, &n, NULL)) break;
    }
    free(r);
    EnterCriticalSection(&app.lock);
    for (Client **p = &app.clients; *p; p = &(*p)->next)
        if (*p == c) {
            *p = c->next;
            break;
        }
    if (app.front == c) app.front = NULL;
    kt_session_free(c->session);
    LeaveCriticalSection(&app.lock);
    PostMessageW(window, WM_SHOW, 0, 0);
    CloseHandle(c->pipe);
    free(c);
    return 0;
}

// The user, sandboxed store apps and low-integrity browser processes may connect.
static SECURITY_ATTRIBUTES *access(void) {
    static SECURITY_ATTRIBUTES a = {.nLength = sizeof a};
    HANDLE token;
    BYTE user[256];
    DWORD n;
    LPWSTR sid;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return NULL;
    bool ok = GetTokenInformation(token, TokenUser, user, sizeof user, &n) &&
              ConvertSidToStringSidW(((TOKEN_USER *)user)->User.Sid, &sid);
    CloseHandle(token);
    if (!ok) return NULL;
    WCHAR rule[512];
    swprintf(rule, 512, L"D:(A;;GA;;;%ls)(A;;GRGW;;;AC)S:(ML;;NW;;;LW)", sid);
    LocalFree(sid);
    ok = ConvertStringSecurityDescriptorToSecurityDescriptorW(rule, SDDL_REVISION_1, &a.lpSecurityDescriptor, NULL);
    return ok ? &a : NULL;
}

static DWORD WINAPI listen_for_clients(void *data) {
    WCHAR name[64];
    DWORD session = 0, flags = FILE_FLAG_FIRST_PIPE_INSTANCE;
    ProcessIdToSessionId(GetCurrentProcessId(), &session);
    swprintf(name, 64, KT_PIPE_FORMAT, session);
    SECURITY_ATTRIBUTES *a = access();
    for (;;) {
        HANDLE pipe = CreateNamedPipeW(name, PIPE_ACCESS_DUPLEX | flags,
                                       PIPE_TYPE_MESSAGE | PIPE_READMODE_MESSAGE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                                       PIPE_UNLIMITED_INSTANCES, sizeof(KtReply), sizeof(KtRequest), 0, a);
        // Without the first instance someone else owns the name, so give up.
        if (pipe == INVALID_HANDLE_VALUE) {
            if (flags) {
                PostMessageW(window, WM_CLOSE, 0, 0);
                return 1;
            }
            Sleep(200);
            continue;
        }
        flags = 0;
        if (!ConnectNamedPipe(pipe, NULL) && GetLastError() != ERROR_PIPE_CONNECTED) {
            CloseHandle(pipe);
            continue;
        }
        Client *c = calloc(1, sizeof *c);
        if (!c) {
            CloseHandle(pipe);
            continue;
        }
        c->pipe = pipe;
        EnterCriticalSection(&app.lock);
        c->session = kt_session_new();
        c->next = app.clients;
        app.clients = c;
        LeaveCriticalSection(&app.lock);
        HANDLE thread = CreateThread(NULL, 0, serve, c, 0, NULL);
        if (thread) CloseHandle(thread);
    }
}

// Engine

static void folder(const KNOWNFOLDERID *id, char *out, size_t cap) {
    PWSTR path = NULL;
    *out = 0;
    if (SUCCEEDED(SHGetKnownFolderPath(id, 0, NULL, &path)))
        WideCharToMultiByte(CP_UTF8, 0, path, -1, out, (int)cap, NULL, NULL);
    CoTaskMemFree(path);
}

static bool open_engine(void) {
    char here[600], roaming[600], local[600], path[700], dict[700], model[700], memory[700], program[700];
    WCHAR self[600];
    GetModuleFileNameW(NULL, self, 600);
    WideCharToMultiByte(CP_UTF8, 0, self, -1, here, sizeof here, NULL, NULL);
    *strrchr(here, '\\') = 0;
    folder(&FOLDERID_RoamingAppData, roaming, sizeof roaming);
    folder(&FOLDERID_LocalAppData, local, sizeof local);

    snprintf(settings.font, sizeof settings.font, "Yu Gothic UI");
    snprintf(path, sizeof path, "%s\\Kotoha\\kotoha.conf", roaming);
    settings_load(&settings, path);
    snprintf(path, sizeof path, "%s\\Kotoha", local);
    CreateDirectoryA(path, NULL);
    snprintf(memory, sizeof memory, "%s\\memory.tsv", path);
    snprintf(dict, sizeof dict, "%s\\kotoha.dict", here);
    snprintf(program, sizeof program, "%s\\kotoha.exe", here);
    bool found = false;
    static const char *const names[] = {"kotoha-ultra-90m-v1-Q8_0.gguf", "kotoha-ultra-90m-v1-Q4_K_M.gguf"};
    for (int i = 0; i < 2 && !found; i++) {
        snprintf(model, sizeof model, "%s\\%s", here, names[i]);
        found = GetFileAttributesA(model) != INVALID_FILE_ATTRIBUTES;
    }
    found = found && settings.engine.neural && GetFileAttributesA(program) != INVALID_FILE_ATTRIBUTES;
    app.engine = kt_engine_new(dict, memory, program, found ? model : NULL, settings.gpu);
    if (app.engine) kt_engine_config(app.engine, &settings.engine);
    return app.engine;
}

// Lets sessions react to model replies and typing pauses.
static void advance(bool reply) {
    EnterCriticalSection(&app.lock);
    ULONGLONG now = GetTickCount64();
    if (reply) kt_engine_drain(app.engine);
    for (Client *c = app.clients; c; c = c->next) {
        bool changed = reply && kt_session_poll(app.engine, c->session);
        if (c->tick_at && now >= c->tick_at) {
            c->tick_at = 0;
            changed |= kt_session_tick(app.engine, c->session);
        }
        if (changed) PostMessageW(c->notify, notice, 0, 0);
    }
    LeaveCriticalSection(&app.lock);
}

// Milliseconds until something is due.
static DWORD due(void) {
    ULONGLONG now = GetTickCount64(), at = 0;
    EnterCriticalSection(&app.lock);
    if (app.badge_until) at = app.badge_until;
    for (Client *c = app.clients; c; c = c->next)
        if (c->tick_at && (!at || c->tick_at < at)) at = c->tick_at;
    LeaveCriticalSection(&app.lock);
    return !at ? INFINITE : at <= now ? 0 : (DWORD)(at - now);
}

static int run(void) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    HANDLE once = CreateMutexW(NULL, FALSE, L"Local\\KotohaIme");
    if (GetLastError() == ERROR_ALREADY_EXISTS) return 0;
    InitializeCriticalSection(&app.lock);
    ULONG_PTR token;
    GdiplusStartup(&token, &(GdiplusStartupInput){.GdiplusVersion = 1}, NULL);
    notice = RegisterWindowMessageW(KT_NOTICE);
    if (!open_engine()) {
        MessageBoxW(NULL, L"kotoha.dict を読み込めません。インストールし直してください。", L"Kotoha", MB_ICONERROR);
        return 1;
    }
    WNDCLASSW class = {.lpfnWndProc = on_message, .hInstance = GetModuleHandleW(NULL),
                       .hCursor = LoadCursorW(NULL, (LPCWSTR)IDC_ARROW), .lpszClassName = KT_WINDOW};
    RegisterClassW(&class);
    window = CreateWindowExW(WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW, KT_WINDOW, L"Kotoha",
                             WS_POPUP, 0, 0, 1, 1, NULL, NULL, class.hInstance, NULL);
    CloseHandle(CreateThread(NULL, 0, listen_for_clients, NULL, 0, NULL));

    HANDLE reply = (HANDLE)kt_engine_event(app.engine);
    LARGE_INTEGER tick, last = {0};
    QueryPerformanceFrequency(&tick);
    bool moving = false;
    for (;;) {
        DWORD r = MsgWaitForMultipleObjects(1, &reply, FALSE, moving ? 0 : due(), QS_ALLINPUT);
        advance(r == WAIT_OBJECT_0);
        bool redraw = moving;
        MSG m;
        while (PeekMessageW(&m, NULL, 0, 0, PM_REMOVE)) {
            if (m.message == WM_QUIT) {
                kt_engine_free(app.engine);
                CloseHandle(once);
                return 0;
            }
            if (m.message == WM_SHOW) redraw = true;
            else DispatchMessageW(&m);
        }
        EnterCriticalSection(&app.lock);
        if (app.badge_until && GetTickCount64() >= app.badge_until) {
            app.badge_until = 0;
            redraw = true;
        }
        LeaveCriticalSection(&app.lock);
        if (!redraw) continue;
        LARGE_INTEGER now;
        QueryPerformanceCounter(&now);
        double dt = moving ? (double)(now.QuadPart - last.QuadPart) / tick.QuadPart : 1.0 / 120;
        last = now;
        moving = draw(dt);
        // Paces the motion to the display.
        if (moving && FAILED(DwmFlush())) Sleep(8);
    }
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, PWSTR line, int show) {
    if (wcsstr(line, L"--install")) return setup_install();
    if (wcsstr(line, L"--uninstall")) return setup_uninstall();
    return run();
}
