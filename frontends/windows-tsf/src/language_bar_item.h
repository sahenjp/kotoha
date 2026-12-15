#pragma once

#include <atomic>
#include <cwchar>
#include <string>
#include <new>

#include <ctfutb.h>
#include <msctf.h>
#include <oleauto.h>
#include <windows.h>

#include "guid.h"
#include "settings_launcher.h"

#ifndef CONNECT_E_NOCONNECTION
#define CONNECT_E_NOCONNECTION ((HRESULT)0x80040200L)
#endif
#ifndef CONNECT_E_ADVISELIMIT
#define CONNECT_E_ADVISELIMIT ((HRESULT)0x80040201L)
#endif
#ifndef CONNECT_E_CANNOTCONNECT
#define CONNECT_E_CANNOTCONNECT ((HRESULT)0x80040202L)
#endif

#ifndef TF_LBI_STATUS_HIDDEN
#define TF_LBI_STATUS_HIDDEN 0x00000001
#endif
#ifndef TF_LBI_STATUS
#define TF_LBI_STATUS 0x00010000
#endif
#ifndef TF_LBI_STYLE_SHOWNINTRAY
#define TF_LBI_STYLE_SHOWNINTRAY 0x00000002
#endif
#ifndef TF_LBI_STYLE_BTN_BUTTON
#define TF_LBI_STYLE_BTN_BUTTON 0x00010000
#endif
#ifndef TF_LBI_STYLE_BTN_MENU
#define TF_LBI_STYLE_BTN_MENU 0x00020000
#endif

#ifndef __ITfMenu_INTERFACE_DEFINED__
#define __ITfMenu_INTERFACE_DEFINED__
inline constexpr IID IID_ITfMenu = {
    0x6f8a98e4, 0xaaa0, 0x4f15,
    {0x8c, 0x5b, 0x07, 0xe0, 0xdf, 0x0a, 0x3d, 0xd8}};

class ITfMenu : public IUnknown {
public:
    virtual HRESULT STDMETHODCALLTYPE AddMenuItem(UINT uId, DWORD dwFlags, HBITMAP hbmp,
                                                  HBITMAP hbmpMask, const WCHAR *pch, ULONG cch,
                                                  ITfMenu **ppMenu) = 0;
};
#endif

#ifndef __ITfLangBarItemButton_INTERFACE_DEFINED__
#define __ITfLangBarItemButton_INTERFACE_DEFINED__
typedef enum {
    TF_LBI_CLK_RIGHT = 1,
    TF_LBI_CLK_LEFT = 2
} TfLBIClick;

inline constexpr IID IID_ITfLangBarItemButton = {
    0x28c7f1d0, 0xde25, 0x11d2,
    {0xaf, 0xdd, 0x00, 0x10, 0x5a, 0x27, 0x99, 0xb5}};

class ITfLangBarItemButton : public ITfLangBarItem {
public:
    virtual HRESULT STDMETHODCALLTYPE OnClick(TfLBIClick click, POINT pt,
                                              const RECT *prcArea) = 0;
    virtual HRESULT STDMETHODCALLTYPE InitMenu(ITfMenu *pMenu) = 0;
    virtual HRESULT STDMETHODCALLTYPE OnMenuSelect(UINT wID) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetIcon(HICON *phIcon) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetText(BSTR *pbstrText) = 0;
};
#endif

namespace kotoha {

void moduleAddRef();
void moduleRelease();

inline constexpr GUID kGuidInputModeLanguageBarItem = {
    0x2c77a81e, 0x41cc, 0x4178,
    {0xa3, 0xa7, 0x5f, 0x8a, 0x98, 0x75, 0x68, 0xe6}};

namespace detail {

// TrackPopupMenu requires an owner in the caller's application. The owner is
// needed only for the synchronous menu tracking call, so create and destroy a
// hidden zero-size window locally instead of borrowing a foreground window
// that may belong to another process. The system STATIC class avoids registering
// a window class whose procedure could outlive this COM DLL.
class TemporaryMenuOwner {
public:
    TemporaryMenuOwner() {
        hwnd_ = CreateWindowExW(WS_EX_TOOLWINDOW, L"STATIC", L"KotohaMenuOwner",
                                WS_POPUP, 0, 0, 0, 0, nullptr, nullptr, nullptr, nullptr);
    }

    TemporaryMenuOwner(const TemporaryMenuOwner &) = delete;
    TemporaryMenuOwner &operator=(const TemporaryMenuOwner &) = delete;

    ~TemporaryMenuOwner() {
        if (hwnd_) {
            DestroyWindow(hwnd_);
        }
    }

    HWND get() const { return hwnd_; }

private:
    HWND hwnd_ = nullptr;
};

} // namespace detail

// Self-contained input-mode language bar item. It deliberately stores no raw
// pointer back to KotohaTextService: the shell can retain a COM reference after
// TSF deactivation, and the object must remain safe for that whole lifetime.
class InputModeItem final : public ITfLangBarItemButton, public ITfSource {
public:
    explicit InputModeItem(HINSTANCE instance) : instance_(instance) {
        if (!instance_) {
            instance_ = currentModuleInstance();
        }
        moduleAddRef();
    }

    InputModeItem(const InputModeItem &) = delete;
    InputModeItem &operator=(const InputModeItem &) = delete;

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void **object) override {
        if (!object) {
            return E_INVALIDARG;
        }
        *object = nullptr;
        if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_ITfLangBarItem) ||
            IsEqualIID(riid, IID_ITfLangBarItemButton)) {
            *object = static_cast<ITfLangBarItemButton *>(this);
        } else if (IsEqualIID(riid, IID_ITfSource)) {
            *object = static_cast<ITfSource *>(this);
        }
        if (!*object) {
            return E_NOINTERFACE;
        }
        AddRef();
        return S_OK;
    }

    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }

    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG refs = --refs_;
        if (refs == 0) {
            delete this;
        }
        return refs;
    }

    HRESULT STDMETHODCALLTYPE GetInfo(TF_LANGBARITEMINFO *info) override {
        if (!info) {
            return E_INVALIDARG;
        }
        *info = TF_LANGBARITEMINFO{};
        info->clsidService = CLSID_KotohaTextService;
        info->guidItem = kGuidInputModeLanguageBarItem;
        info->dwStyle = TF_LBI_STYLE_BTN_BUTTON | TF_LBI_STYLE_BTN_MENU |
                        TF_LBI_STYLE_SHOWNINTRAY;
        info->ulSort = 0;
        constexpr wchar_t description[] = L"Kotoha input mode";
        constexpr size_t descriptionLength = std::char_traits<wchar_t>::length(description);
        static_assert(descriptionLength < TF_LBI_DESC_MAXLEN);
        wmemcpy(info->szDescription, description, descriptionLength + 1);
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE GetStatus(DWORD *status) override {
        if (!status) {
            return E_INVALIDARG;
        }
        *status = status_;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE Show(BOOL show) override {
        if (show) {
            status_ &= ~TF_LBI_STATUS_HIDDEN;
        } else {
            status_ |= TF_LBI_STATUS_HIDDEN;
        }
        notifyUpdate(TF_LBI_STATUS);
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE GetTooltipString(BSTR *tooltip) override {
        if (!tooltip) {
            return E_INVALIDARG;
        }
        *tooltip = SysAllocString(L"Kotoha input mode\nRight-click for settings");
        return *tooltip ? S_OK : E_OUTOFMEMORY;
    }

    HRESULT STDMETHODCALLTYPE OnClick(TfLBIClick click, POINT point,
                                      const RECT *area) override {
        if (click == TF_LBI_CLK_RIGHT) {
            return showSettingsMenu(point, area);
        }
        // Left-click mode switching belongs to the input-mode state work. The
        // menu path is intentionally limited to an actual shell click callback.
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE InitMenu(ITfMenu *menu) override {
        if (!menu) {
            return E_INVALIDARG;
        }
        constexpr wchar_t label[] = L"Kotoha Settings";
        return menu->AddMenuItem(kMenuCommandSettings, 0, nullptr, nullptr, label,
                                 static_cast<ULONG>(wcslen(label)), nullptr);
    }

    HRESULT STDMETHODCALLTYPE OnMenuSelect(UINT id) override {
        if (id == kMenuCommandSettings) {
            return launchKotohaSettings(instance_);
        }
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE GetIcon(HICON *icon) override {
        if (!icon) {
            return E_INVALIDARG;
        }
        *icon = nullptr;
        HICON source = instance_ ? LoadIconW(instance_, MAKEINTRESOURCEW(1)) : nullptr;
        if (!source) {
            source = LoadIconW(nullptr, IDI_APPLICATION);
        }
        if (source) {
            *icon = CopyIcon(source);
        }
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE GetText(BSTR *text) override {
        if (!text) {
            return E_INVALIDARG;
        }
        *text = SysAllocString(L"Kotoha");
        return *text ? S_OK : E_OUTOFMEMORY;
    }

    HRESULT STDMETHODCALLTYPE AdviseSink(REFIID riid, IUnknown *object,
                                         DWORD *cookie) override {
        if (!cookie) {
            return E_INVALIDARG;
        }
        if (!IsEqualIID(riid, IID_ITfLangBarItemSink)) {
            return CONNECT_E_CANNOTCONNECT;
        }
        if (!object) {
            return E_INVALIDARG;
        }
        if (sink_) {
            return CONNECT_E_ADVISELIMIT;
        }
        ITfLangBarItemSink *sink = nullptr;
        const HRESULT result = object->QueryInterface(IID_ITfLangBarItemSink,
                                                       reinterpret_cast<void **>(&sink));
        if (FAILED(result) || !sink) {
            return FAILED(result) ? result : E_NOINTERFACE;
        }
        sink_ = sink;
        *cookie = kSinkCookie;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE UnadviseSink(DWORD cookie) override {
        if (cookie != kSinkCookie || !sink_) {
            return CONNECT_E_NOCONNECTION;
        }
        sink_->Release();
        sink_ = nullptr;
        return S_OK;
    }

private:
    static constexpr UINT kMenuCommandSettings = 0x1001;
    static constexpr DWORD kSinkCookie = 0x4b4f5448; // "KOTH"

    ~InputModeItem() {
        if (sink_) {
            sink_->Release();
            sink_ = nullptr;
        }
        moduleRelease();
    }

    void notifyUpdate(DWORD flags) {
        ITfLangBarItemSink *sink = sink_;
        if (!sink) {
            return;
        }
        sink->AddRef();
        sink->OnUpdate(flags);
        sink->Release();
    }

    static UINT verticalMenuAlignment(POINT point) {
        HMONITOR monitor = MonitorFromPoint(point, MONITOR_DEFAULTTONEAREST);
        MONITORINFO info{};
        info.cbSize = sizeof(info);
        if (!GetMonitorInfoW(monitor, &info)) {
            return TPM_TOPALIGN;
        }
        const LONG middle = info.rcWork.top + (info.rcWork.bottom - info.rcWork.top) / 2;
        return point.y >= middle ? TPM_BOTTOMALIGN : TPM_TOPALIGN;
    }

    HRESULT showSettingsMenu(POINT point, const RECT *area) {
        if ((point.x == 0 && point.y == 0) && area) {
            point.x = area->left + (area->right - area->left) / 2;
            point.y = area->top + (area->bottom - area->top) / 2;
        }
        if (point.x == 0 && point.y == 0) {
            GetCursorPos(&point);
        }

        HMENU menu = CreatePopupMenu();
        if (!menu) {
            return HRESULT_FROM_WIN32(GetLastError());
        }
        constexpr wchar_t label[] = L"Kotoha Settings";
        if (!AppendMenuW(menu, MF_STRING, kMenuCommandSettings, label)) {
            const DWORD error = GetLastError();
            DestroyMenu(menu);
            return HRESULT_FROM_WIN32(error);
        }

        HWND owner = nullptr;
        {
            detail::TemporaryMenuOwner temporaryOwner;
            owner = temporaryOwner.get();
            if (!owner) {
                owner = GetFocus();
            }
            if (!owner) {
                owner = GetActiveWindow();
            }
            if (!owner) {
                DestroyMenu(menu);
                return HRESULT_FROM_WIN32(ERROR_INVALID_WINDOW_HANDLE);
            }

            const UINT alignment = TPM_LEFTALIGN | verticalMenuAlignment(point);
            const UINT command = TrackPopupMenuEx(
                menu, alignment | TPM_RIGHTBUTTON | TPM_RETURNCMD | TPM_NONOTIFY, point.x,
                point.y, owner, nullptr);
            DestroyMenu(menu);
            if (command == kMenuCommandSettings) {
                return launchKotohaSettings(instance_);
            }
            return S_OK;
        }
    }

    std::atomic<long> refs_{1};
    HINSTANCE instance_ = nullptr;
    DWORD status_ = 0;
    ITfLangBarItemSink *sink_ = nullptr;
};

// Owner for the process-local COM item and the thread's item manager. The
// initial item reference is held here; TSF may independently retain its own
// references until after RemoveItem returns.
class InputModeLanguageBar final {
public:
    InputModeLanguageBar() = default;
    InputModeLanguageBar(const InputModeLanguageBar &) = delete;
    InputModeLanguageBar &operator=(const InputModeLanguageBar &) = delete;
    ~InputModeLanguageBar() { unadvise(); }

    bool advise(ITfThreadMgr *threadMgr, HINSTANCE instance) {
        if (!threadMgr || item_) {
            return item_ != nullptr;
        }
        ITfLangBarItemMgr *manager = nullptr;
        if (FAILED(threadMgr->QueryInterface(IID_ITfLangBarItemMgr,
                                             reinterpret_cast<void **>(&manager))) ||
            !manager) {
            return false;
        }

        auto *item = new (std::nothrow) InputModeItem(instance);
        if (!item) {
            manager->Release();
            return false;
        }
        const HRESULT added = manager->AddItem(item);
        if (FAILED(added)) {
            item->Release();
            manager->Release();
            return false;
        }
        item_ = item;
        manager_ = manager;
        added_ = true;
        item_->Show(TRUE);
        return true;
    }

    void unadvise() {
        if (manager_ && item_ && added_) {
            manager_->RemoveItem(item_);
            added_ = false;
        }
        if (item_) {
            item_->Release();
            item_ = nullptr;
        }
        if (manager_) {
            manager_->Release();
            manager_ = nullptr;
        }
        added_ = false;
    }

private:
    ITfLangBarItemMgr *manager_ = nullptr;
    InputModeItem *item_ = nullptr;
    bool added_ = false;
};

} // namespace kotoha
