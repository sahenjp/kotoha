#include "candidate_window.h"

#include <algorithm>
#include <memory>
#include <utility>

#include <dwmapi.h>
#include <windowsx.h>

#include "candidate_geometry.h"
#include "utf_conv.h"

namespace kotoha {
namespace {

constexpr UINT kRelayout = WM_APP + 1;
constexpr wchar_t kCandidateClassName[] = L"KotohaCandidateWindow";
struct Palette {
    COLORREF paper, footer, border, ink, muted, selection, accent;
};

constexpr Palette kLight{
    RGB(0xfc, 0xfb, 0xf8), RGB(0xf7, 0xf6, 0xf3), RGB(0xd9, 0xd6, 0xce),
    RGB(0x1a, 0x19, 0x17), RGB(0x69, 0x67, 0x62), RGB(0xe8, 0xee, 0xf5),
    RGB(0x2c, 0x4a, 0x6e)};
constexpr Palette kDark{
    RGB(0x1c, 0x1e, 0x24), RGB(0x20, 0x23, 0x2b), RGB(0x2e, 0x32, 0x3d),
    RGB(0xe6, 0xe8, 0xee), RGB(0xab, 0xb1, 0xc0), RGB(0x2b, 0x44, 0x66),
    RGB(0xbb, 0xd7, 0xff)};
bool appsUseDarkTheme() {
    DWORD light = 1;
    DWORD size = sizeof(light);
    return RegGetValueW(HKEY_CURRENT_USER,
                        L"Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize",
                        L"AppsUseLightTheme", RRF_RT_REG_DWORD, nullptr, &light, &size) ==
               ERROR_SUCCESS && light == 0;
}

using BrushHandle = std::unique_ptr<std::remove_pointer_t<HBRUSH>, decltype(&DeleteObject)>;
using PenHandle = std::unique_ptr<std::remove_pointer_t<HPEN>, decltype(&DeleteObject)>;
using BitmapHandle = std::unique_ptr<std::remove_pointer_t<HBITMAP>, decltype(&DeleteObject)>;
using DcHandle = std::unique_ptr<std::remove_pointer_t<HDC>, decltype(&DeleteDC)>;

int scaled(int value, UINT dpi) {
    return MulDiv(value, static_cast<int>(dpi), 96);
}

int textWidth(HDC dc, const std::wstring &text) {
    SIZE size{};
    GetTextExtentPoint32W(dc, text.c_str(), static_cast<int>(text.size()), &size);
    return size.cx;
}

void fillRect(HDC dc, const RECT &rect, COLORREF color) {
    BrushHandle brush(CreateSolidBrush(color), &DeleteObject);
    if (brush) {
        FillRect(dc, &rect, brush.get());
    }
}

} // namespace

CandidateWindow::~CandidateWindow() { destroy(); }

bool CandidateWindow::create(HINSTANCE instance) {
    if (hwnd_) {
        return true;
    }
    instance_ = instance;

    WNDCLASSEXW cls{};
    HICON existing = nullptr;
    if (GetClassInfoExW(instance, kCandidateClassName, &cls)) {
        existing = cls.hIcon;
    } else {
        cls.cbSize = sizeof(cls);
        cls.style = CS_HREDRAW | CS_VREDRAW;
        cls.lpfnWndProc = &CandidateWindow::wndProcThunk;
        cls.hInstance = instance;
        cls.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        cls.hbrBackground = nullptr;
        cls.lpszClassName = kCandidateClassName;
        if (!RegisterClassExW(&cls)) {
            return false;
        }
    }
    (void)existing;

    hwnd_ = CreateWindowExW(WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                            kCandidateClassName, L"Kotoha Candidates",
                            WS_POPUP, 0, 0, width_, height_, nullptr, nullptr,
                            instance, this);
    if (!hwnd_) {
        return false;
    }
    // Use the ABI values for SDKs predating Windows 11. Older systems ignore the request.
    constexpr DWORD cornerPreference = 33; // DWMWA_WINDOW_CORNER_PREFERENCE
    constexpr DWORD roundSmall = 3;       // DWMWCP_ROUNDSMALL
    DwmSetWindowAttribute(hwnd_, cornerPreference, &roundSmall, sizeof(roundSmall));
    dpi_ = GetDpiForWindow(hwnd_);
    updateMetrics();
    return true;
}

void CandidateWindow::destroy() {
    hide();
    if (hwnd_) {
        DestroyWindow(hwnd_);
        hwnd_ = nullptr;
    }
    releaseFont();
}

void CandidateWindow::hide() {
    rows_.clear();
    page_ = {};
    selectedIndex_ = -1;
    if (hwnd_ && IsWindowVisible(hwnd_)) {
        ShowWindow(hwnd_, SW_HIDE);
    }
}

const CandidatePage *CandidateWindow::visiblePage() const {
    return !rows_.empty() && hwnd_ && IsWindowVisible(hwnd_) ? &page_ : nullptr;
}

void CandidateWindow::setClickCallback(ClickCallback callback) {
    clickCallback_ = std::move(callback);
}

void CandidateWindow::show(const std::vector<std::string> &candidatesUtf8, int selectedIndex,
                           RECT anchor) {
    if (!hwnd_ || candidatesUtf8.empty() || !validAnchor(anchor)) {
        hide();
        return;
    }
    const auto page = CandidatePage::containing(candidatesUtf8.size(), selectedIndex);
    std::vector<std::wstring> rows;
    rows.reserve(page.size());
    for (size_t row = 0; row < page.size(); ++row) {
        rows.push_back(utf8ToWide(candidatesUtf8[page.first() + row]));
    }
    const bool visible = IsWindowVisible(hwnd_);
    const bool unchanged = visible && page_.number == page.number &&
                           page_.totalPages() == page.totalPages() && rows_ == rows &&
                           selectedIndex_ == selectedIndex && EqualRect(&anchor_, &anchor) &&
                           layoutDpi_ == dpi_;
    page_ = page;
    if (unchanged) {
        return;
    }
    if (!visible) {
        dark_ = appsUseDarkTheme();
    }
    rows_ = std::move(rows);
    selectedIndex_ = selectedIndex;
    anchor_ = anchor;
    layoutAndShow();
}

LRESULT CALLBACK CandidateWindow::wndProcThunk(HWND hwnd, UINT message, WPARAM wParam,
                                                LPARAM lParam) {
    CandidateWindow *self = nullptr;
    if (message == WM_NCCREATE) {
        const auto *create = reinterpret_cast<CREATESTRUCTW *>(lParam);
        self = static_cast<CandidateWindow *>(create->lpCreateParams);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        self->hwnd_ = hwnd;
    } else {
        self = reinterpret_cast<CandidateWindow *>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }
    if (self) {
        return self->wndProc(message, wParam, lParam);
    }
    return DefWindowProcW(hwnd, message, wParam, lParam);
}

LRESULT CandidateWindow::wndProc(UINT message, WPARAM wParam, LPARAM lParam) {
    switch (message) {
    case WM_PAINT: {
        PAINTSTRUCT paintStruct{};
        HDC dc = BeginPaint(hwnd_, &paintStruct);
        paint(dc);
        EndPaint(hwnd_, &paintStruct);
        return 0;
    }
    case WM_ERASEBKGND:
        return 1;
    case WM_LBUTTONDOWN: {
        POINT point{GET_X_LPARAM(lParam), GET_Y_LPARAM(lParam)};
        const auto index = page_.indexAt(static_cast<size_t>(rowAtPoint(point)));
        if (index && clickCallback_) {
            clickCallback_(*index);
        }
        return 0;
    }
    case WM_SETTINGCHANGE:
    case WM_THEMECHANGED:
        dark_ = appsUseDarkTheme();
        InvalidateRect(hwnd_, nullptr, FALSE);
        return 0;
    case WM_DPICHANGED: {
        dpi_ = LOWORD(wParam);
        releaseFont();
        ensureFont();
        updateMetrics();
        // SetWindowPos can deliver WM_DPICHANGED synchronously. Measure again
        // after the move, using the screen-space caret and the new font.
        PostMessageW(hwnd_, kRelayout, 0, 0);
        return 0;
    }
    case kRelayout:
        if (!rows_.empty() && layoutDpi_ != dpi_) {
            layoutAndShow();
        }
        return 0;
    case WM_DESTROY:
        releaseFont();
        return 0;
    default:
        return DefWindowProcW(hwnd_, message, wParam, lParam);
    }
}

bool CandidateWindow::ensureFont() {
    if (font_) {
        return true;
    }
    const int height = -MulDiv(10, static_cast<int>(dpi_), 72);
    font_ = CreateFontW(height, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                        OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                        DEFAULT_PITCH | FF_DONTCARE, L"Yu Gothic UI");
    if (!font_) {
        font_ = CreateFontW(height, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                            OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                            DEFAULT_PITCH | FF_DONTCARE, L"Meiryo UI");
    }
    if (!font_) {
        font_ = static_cast<HFONT>(GetStockObject(DEFAULT_GUI_FONT));
    }
    return font_ != nullptr;
}

void CandidateWindow::releaseFont() {
    if (font_) {
        HFONT stock = static_cast<HFONT>(GetStockObject(DEFAULT_GUI_FONT));
        if (font_ != stock) {
            DeleteObject(font_);
        }
        font_ = nullptr;
    }
}

void CandidateWindow::updateMetrics() {
    paddingX_ = scaled(12, dpi_);
    paddingY_ = scaled(6, dpi_);
    rowHeight_ = scaled(32, dpi_);
    numberWidth_ = scaled(24, dpi_);
}

void CandidateWindow::layoutAndShow() {
    const HMONITOR monitor = anchorMonitor(anchor_);
    MONITORINFO info{};
    info.cbSize = sizeof(info);
    if (!monitor || !GetMonitorInfoW(monitor, &info)) {
        hide();
        return;
    }
    // Measure on the destination monitor even if the old page is too tall to fit.
    if (MonitorFromWindow(hwnd_, MONITOR_DEFAULTTONULL) != monitor) {
        SetWindowPos(hwnd_, nullptr, info.rcWork.left, info.rcWork.top, 1, 1,
                     SWP_HIDEWINDOW | SWP_NOACTIVATE | SWP_NOZORDER);
        const UINT dpi = GetDpiForWindow(hwnd_);
        if (dpi && dpi != dpi_) {
            dpi_ = dpi;
            releaseFont();
            updateMetrics();
        }
    }
    if (!ensureFont()) {
        hide();
        return;
    }
    HDC screen = GetDC(hwnd_);
    if (!screen) {
        hide();
        return;
    }
    HDC dc = CreateCompatibleDC(screen);
    ReleaseDC(hwnd_, screen);
    if (!dc) {
        hide();
        return;
    }
    DcHandle dcGuard(dc, &DeleteDC);
    HGDIOBJ oldFont = SelectObject(dc, font_);

    int widest = 0;
    for (const auto &row : rows_) {
        widest = std::max(widest, textWidth(dc, row));
    }
    SelectObject(dc, oldFont);

    footerHeight_ = page_.totalPages() > 1 ? scaled(24, dpi_) : 0;
    width_ = widest + numberWidth_ + paddingX_ * 2 + 2;
    width_ = std::clamp(width_, scaled(210, dpi_), scaled(560, dpi_));
    height_ = static_cast<int>(rows_.size()) * rowHeight_ + paddingY_ * 2 + footerHeight_;
    layoutDpi_ = dpi_;

    width_ = std::min(width_, static_cast<int>(info.rcWork.right - info.rcWork.left));
    const auto point = popupPosition(anchor_, info.rcWork, width_, height_, scaled(4, dpi_));
    if (point && SetWindowPos(hwnd_, HWND_TOPMOST, point->x, point->y, width_, height_,
                              SWP_NOACTIVATE | SWP_SHOWWINDOW) && IsWindowVisible(hwnd_)) {
        InvalidateRect(hwnd_, nullptr, FALSE);
    } else {
        hide();
    }
}

void CandidateWindow::paint(HDC target) {
    const Palette &colors = dark_ ? kDark : kLight;
    RECT client{};
    GetClientRect(hwnd_, &client);
    const int w = client.right - client.left;
    const int h = client.bottom - client.top;

    HDC memory = CreateCompatibleDC(target);
    if (!memory) {
        fillRect(target, client, colors.paper);
        return;
    }
    DcHandle memoryGuard(memory, &DeleteDC);
    BitmapHandle bitmap(CreateCompatibleBitmap(target, w, h), &DeleteObject);
    if (!bitmap) {
        fillRect(target, client, colors.paper);
        return;
    }
    HGDIOBJ oldBitmap = SelectObject(memory, bitmap.get());
    HGDIOBJ oldFont = SelectObject(memory, font_);
    SetBkMode(memory, TRANSPARENT);

    RECT all{0, 0, w, h};
    fillRect(memory, all, colors.paper);

    for (int local = 0; local < static_cast<int>(rows_.size()); ++local) {
        const auto rowIndex = static_cast<size_t>(local);
        const bool selected = page_.first() + rowIndex == static_cast<size_t>(selectedIndex_);
        RECT row{1, paddingY_ + local * rowHeight_, w - 1,
                 paddingY_ + (local + 1) * rowHeight_};
        if (selected) {
            fillRect(memory, row, colors.selection);
        }

        const wchar_t label[]{static_cast<wchar_t>(L'1' + local), L'.', L' ', L'\0'};
        const int left = row.left + paddingX_;
        RECT labelRect{left, row.top, left + numberWidth_, row.bottom};
        SetTextColor(memory, selected ? colors.accent : colors.muted);
        DrawTextW(memory, label, -1, &labelRect,
                  DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);

        RECT textRect{labelRect.right, row.top, row.right - paddingX_, row.bottom};
        SetTextColor(memory, colors.ink);
        DrawTextW(memory, rows_[rowIndex].c_str(), -1, &textRect,
                  DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
    }

    if (footerHeight_ > 0) {
        RECT footer{1, h - footerHeight_, w - 1, h - 1};
        fillRect(memory, footer, colors.footer);
        wchar_t pageText[32]{};
        wsprintfW(pageText, L"%d/%d", static_cast<int>(page_.number + 1),
                  static_cast<int>(page_.totalPages()));
        SetTextColor(memory, colors.muted);
        DrawTextW(memory, pageText, -1, &footer,
                  DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
    }

    PenHandle pen(CreatePen(PS_SOLID, 1, colors.border), &DeleteObject);
    if (pen) {
        HGDIOBJ oldPen = SelectObject(memory, pen.get());
        HGDIOBJ oldBrush = SelectObject(memory, GetStockObject(HOLLOW_BRUSH));
        Rectangle(memory, 0, 0, w, h);
        SelectObject(memory, oldBrush);
        SelectObject(memory, oldPen);
    }

    BitBlt(target, 0, 0, w, h, memory, 0, 0, SRCCOPY);
    SelectObject(memory, oldFont);
    SelectObject(memory, oldBitmap);
}

int CandidateWindow::rowAtPoint(POINT point) const {
    if (point.x < 0 || point.x >= width_ || point.y < paddingY_) {
        return -1;
    }
    return (point.y - paddingY_) / rowHeight_;
}

} // namespace kotoha
