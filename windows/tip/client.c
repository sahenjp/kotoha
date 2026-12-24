#include "tip.h"
#include <stdio.h>

static void launch(void) {
    static SRWLOCK lock = SRWLOCK_INIT;
    static ULONGLONG next;
    ULONGLONG now = GetTickCount64();
    AcquireSRWLockExclusive(&lock);
    bool start = now >= next;
    if (start)
        next = now + 5000;
    ReleaseSRWLockExclusive(&lock);
    if (!start)
        return;
    WCHAR path[MAX_PATH];
    DWORD n = GetModuleFileNameW(module, path, MAX_PATH);
    if (!n || n >= MAX_PATH)
        return;
    WCHAR *base = wcsrchr(path, L'\\');
    if (!base || base - path + 1 + ARRAYSIZE(L"kotoha-ime.exe") > MAX_PATH)
        return;
    wcscpy(base + 1, L"kotoha-ime.exe");
    STARTUPINFOW si = {.cb = sizeof(si)};
    PROCESS_INFORMATION pi;
    if (CreateProcessW(path, NULL, NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi)) {
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }
}

void disconnect(Tip *t) {
    if (t->pipe)
        CloseHandle(t->pipe);
    t->pipe = NULL;
}

static bool transfer(HANDLE pipe, bool write, void *buf, DWORD len, ULONGLONG deadline) {
    OVERLAPPED ov = {.hEvent = CreateEventW(NULL, TRUE, FALSE, NULL)};
    if (!ov.hEvent)
        return false;
    DWORD n = 0;
    BOOL ok = write ? WriteFile(pipe, buf, len, &n, &ov) : ReadFile(pipe, buf, len, &n, &ov);
    if (!ok && GetLastError() == ERROR_IO_PENDING) {
        ULONGLONG now = GetTickCount64();
        if (WaitForSingleObject(ov.hEvent, now < deadline ? (DWORD)(deadline - now) : 0) !=
            WAIT_OBJECT_0) {
            CancelIoEx(pipe, &ov);
            // The kernel owns the stack buffers until cancellation completes.
            GetOverlappedResult(pipe, &ov, &n, TRUE);
        } else
            ok = GetOverlappedResult(pipe, &ov, &n, FALSE);
    }
    CloseHandle(ov.hEvent);
    return ok && n == len;
}

static bool exchange(Tip *t, KtRequest *q, KtReply *r, ULONGLONG deadline) {
    q->window = (UINT_PTR)t->window;
    if (transfer(t->pipe, true, q, sizeof(*q), deadline) &&
        transfer(t->pipe, false, r, sizeof(*r), deadline)) {
        if ((unsigned)r->commit <= 4096 && (unsigned)r->spans <= KT_MAX_SPANS && r->erase >= 0) {
            int left = 4096 - r->commit;
            for (int i = 0; i < r->spans; i++) {
                if ((unsigned)r->span[i].length > (unsigned)left)
                    goto fail;
                left -= r->span[i].length;
            }
            if ((unsigned)r->caret <= (unsigned)(4096 - r->commit - left))
                return true;
        }
    }
fail:
    disconnect(t);
    return false;
}

bool request(Tip *t, KtRequest *q, KtReply *r) {
    ULONGLONG deadline = GetTickCount64() + 1000;
    if (!t->pipe) {
        DWORD session, mode = PIPE_READMODE_MESSAGE;
        WCHAR path[80];
        if (!ProcessIdToSessionId(GetCurrentProcessId(), &session))
            return false;
        swprintf(path, 80, KT_PIPE_FORMAT, session);
        HANDLE pipe = CreateFileW(
            path, GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_EXISTING,
            FILE_FLAG_OVERLAPPED | SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION, NULL);
        if (pipe == INVALID_HANDLE_VALUE) {
            if (GetLastError() == ERROR_FILE_NOT_FOUND)
                launch();
            return false;
        }
        if (!SetNamedPipeHandleState(pipe, &mode, NULL, NULL)) {
            CloseHandle(pipe);
            return false;
        }
        t->pipe = pipe;
        if (q->op != KT_HELLO &&
            !exchange(t, &(KtRequest){.op = KT_HELLO, .value = KT_WIRE_VERSION}, r, deadline))
            return false;
    }
    return exchange(t, q, r, deadline);
}
