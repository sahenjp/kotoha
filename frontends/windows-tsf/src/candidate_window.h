#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

#include <windows.h>

#include "candidate_page.h"

namespace kotoha {

inline HMONITOR anchorMonitor(RECT rect) {
    if (rect.right == rect.left && rect.right < LONG_MAX) {
        ++rect.right;
    }
    return MonitorFromRect(&rect, MONITOR_DEFAULTTONULL);
}

// Native GDI candidate popup. The window is owned by the text-service STA UI
// thread and deliberately uses WS_EX_NOACTIVATE so it cannot steal focus.
class CandidateWindow final {
public:
    using ClickCallback = std::function<void(size_t)>;

    CandidateWindow() = default;
    CandidateWindow(const CandidateWindow &) = delete;
    CandidateWindow &operator=(const CandidateWindow &) = delete;
    ~CandidateWindow();

    bool create(HINSTANCE instance);
    void destroy();
    void hide();
    void setClickCallback(ClickCallback callback);

    void show(const std::vector<std::string> &candidatesUtf8, int selectedIndex,
              RECT anchor);

    const CandidatePage *visiblePage() const;
    int selectedIndex() const { return selectedIndex_; }
    HWND hwnd() const { return hwnd_; }

private:
    static LRESULT CALLBACK wndProcThunk(HWND hwnd, UINT message, WPARAM wParam,
                                         LPARAM lParam);
    LRESULT wndProc(UINT message, WPARAM wParam, LPARAM lParam);

    bool ensureFont();
    void releaseFont();
    void updateMetrics();
    void layoutAndShow();
    void paint(HDC target);
    int rowAtPoint(POINT point) const;

    HINSTANCE instance_ = nullptr;
    HWND hwnd_ = nullptr;
    HFONT font_ = nullptr;
    UINT dpi_ = 96;
    UINT layoutDpi_ = 0;
    int rowHeight_ = 26;
    int paddingX_ = 10;
    int paddingY_ = 6;
    int numberWidth_ = 28;
    int footerHeight_ = 0;
    int width_ = 260;
    int height_ = 26;
    CandidatePage page_;
    RECT anchor_{};
    int selectedIndex_ = -1;
    bool dark_ = false;
    std::vector<std::wstring> rows_;
    ClickCallback clickCallback_;
};

} // namespace kotoha
