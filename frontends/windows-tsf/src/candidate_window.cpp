#include "candidate_window.h"

#include <algorithm>
#include <memory>

#include <windowsx.h>

#include "utf_conv.h"

namespace kotoha {
namespace {

constexpr wchar_t kCandidateClassName[] = L"KotohaCandidateWindow";
constexpr COLORREF kPaper = RGB(0xff, 0xff, 0xff);
constexpr COLORREF kPaperWarm = RGB(0xf7, 0xf6, 0xf3);
constexpr COLORREF kHairline = RGB(0xd9, 0xd6, 0xce);
constexpr COLORREF kInk = RGB(0x1a, 0x19, 0x17);
constexpr COLORREF kMutedInk = RGB(0x69, 0x67, 0x62);
constexpr COLORREF kSelection = RGB(0xe8, 0xee, 0xf5);
constexpr COLORREF kAccent = RGB(0x2c, 0x4a, 0x6e);
constexpr int kPageSize = 9;
constexpr int kHorizontalExtra = 22;

using FontHandle = std::unique_ptr<std::remove_pointer_t<HFONT>, decltype(&DeleteObject)>;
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
                            WS_POPUP | WS_BORDER, 0, 0, width_, height_, nullptr, nullptr,
                            instance, this);
    if (!hwnd_) {
        return false;
    }
    dpi_ = GetDpiForWindow(hwnd_);
    updateMetrics();
    return true;
}

void CandidateWindow::destroy() {
    if (hwnd_) {
        DestroyWindow(hwnd_);
        hwnd_ = nullptr;
    }
    releaseFont();
}

void CandidateWindow::hide() {
    if (hwnd_ && IsWindowVisible(hwnd_)) {
        ShowWindow(hwnd_, SW_HIDE);
    }
    candidates_.clear();
    selectedIndex_ = -1;
}

void CandidateWindow::setClickCallback(ClickCallback callback) {
    clickCallback_ = std::move(callback);
}

void CandidateWindow::show(const std::vector<std::string> &candidatesUtf8, int selectedIndex,
                           bool selecting, POINT anchor) {
    if (!hwnd_ || candidatesUtf8.empty()) {
        hide();
        return;
    }
    candidates_.clear();
    candidates_.reserve(candidatesUtf8.size());
    for (const auto &candidate : candidatesUtf8) {
        candidates_.push_back(utf8ToWide(candidate));
    }
    selectedIndex_ = selectedIndex;
    selecting_ = selecting;
    page_ = selectedIndex >= 0 ? selectedIndex / kPageSize : 0;
    pageCount_ = static_cast<int>((candidates_.size() + kPageSize - 1) / kPageSize);
    layoutAndShow(anchor);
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
        const int row = rowAtPoint(point);
        const int index = page_ * kPageSize + row;
        if (row >= 0 && index < static_cast<int>(candidates_.size()) && clickCallback_) {
            clickCallback_(static_cast<size_t>(index));
        }
        return 0;
    }
    case WM_DPICHANGED: {
        dpi_ = LOWORD(wParam);
        releaseFont();
        updateMetrics();
        const auto *suggested = reinterpret_cast<const RECT *>(lParam);
        if (suggested) {
            SetWindowPos(hwnd_, nullptr, suggested->left, suggested->top,
                         suggested->right - suggested->left, suggested->bottom - suggested->top,
                         SWP_NOZORDER | SWP_NOACTIVATE);
        }
        InvalidateRect(hwnd_, nullptr, TRUE);
        return 0;
    }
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
    paddingX_ = scaled(10, dpi_);
    paddingY_ = scaled(5, dpi_);
    rowHeight_ = scaled(25, dpi_);
    numberWidth_ = scaled(28, dpi_);
}

void CandidateWindow::layoutAndShow(POINT anchor) {
    if (!ensureFont()) {
        return;
    }
    HDC screen = GetDC(hwnd_);
    if (!screen) {
        return;
    }
    HDC dc = CreateCompatibleDC(screen);
    ReleaseDC(hwnd_, screen);
    if (!dc) {
        return;
    }
    DcHandle dcGuard(dc, &DeleteDC);
    HGDIOBJ oldFont = SelectObject(dc, font_);

    int widest = scaled(180, dpi_);
    const int first = page_ * kPageSize;
    const int last = std::min(first + kPageSize, static_cast<int>(candidates_.size()));
    for (int index = first; index < last; ++index) {
        widest = std::max(widest, textWidth(dc, candidates_[static_cast<size_t>(index)]));
    }
    if (selecting_) {
        widest += numberWidth_;
    }
    SelectObject(dc, oldFont);

    footerHeight_ = pageCount_ > 1 ? scaled(20, dpi_) : 0;
    width_ = widest + paddingX_ * 2 + kHorizontalExtra;
    width_ = std::clamp(width_, scaled(210, dpi_), scaled(560, dpi_));
    height_ = (last - first) * rowHeight_ + paddingY_ * 2 + footerHeight_;

    POINT point = anchor;
    HMONITOR monitor = MonitorFromPoint(point, MONITOR_DEFAULTTONEAREST);
    MONITORINFO monitorInfo{};
    monitorInfo.cbSize = sizeof(monitorInfo);
    if (GetMonitorInfoW(monitor, &monitorInfo)) {
        const RECT &work = monitorInfo.rcWork;
        if (point.x + width_ > work.right) {
            point.x = work.right - width_;
        }
        if (point.y + height_ > work.bottom) {
            point.y = anchor.y - height_ - scaled(8, dpi_);
        }
        point.x = std::clamp<long>(point.x, work.left, std::max<long>(work.left, work.right - width_));
        point.y = std::clamp<long>(point.y, work.top, std::max<long>(work.top, work.bottom - height_));
    }

    SetWindowPos(hwnd_, HWND_TOPMOST, point.x, point.y, width_, height_,
                 SWP_NOACTIVATE | SWP_SHOWWINDOW);
    InvalidateRect(hwnd_, nullptr, TRUE);
}

void CandidateWindow::paint(HDC target) {
    RECT client{};
    GetClientRect(hwnd_, &client);
    const int w = client.right - client.left;
    const int h = client.bottom - client.top;

    HDC memory = CreateCompatibleDC(target);
    if (!memory) {
        fillRect(target, client, kPaper);
        return;
    }
    DcHandle memoryGuard(memory, &DeleteDC);
    BitmapHandle bitmap(CreateCompatibleBitmap(target, w, h), &DeleteObject);
    if (!bitmap) {
        fillRect(target, client, kPaper);
        return;
    }
    HGDIOBJ oldBitmap = SelectObject(memory, bitmap.get());
    HGDIOBJ oldFont = SelectObject(memory, font_);
    SetBkMode(memory, TRANSPARENT);

    RECT all{0, 0, w, h};
    fillRect(memory, all, kPaper);

    const int first = page_ * kPageSize;
    const int last = std::min(first + kPageSize, static_cast<int>(candidates_.size()));
    for (int index = first; index < last; ++index) {
        const int local = index - first;
        RECT row{1, paddingY_ + local * rowHeight_, w - 1,
                 paddingY_ + (local + 1) * rowHeight_};
        if (index == selectedIndex_) {
            fillRect(memory, row, kSelection);
        }

        int textLeft = paddingX_;
        if (selecting_) {
            wchar_t label[8]{};
            wsprintfW(label, L"%d.", local + 1);
            RECT labelRect{row.left + paddingX_, row.top, row.left + paddingX_ + numberWidth_,
                           row.bottom};
            SetTextColor(memory, kAccent);
            DrawTextW(memory, label, -1, &labelRect,
                      DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
            textLeft += numberWidth_;
        }

        RECT textRect{row.left + textLeft, row.top, row.right - paddingX_, row.bottom};
        SetTextColor(memory, kInk);
        DrawTextW(memory, candidates_[static_cast<size_t>(index)].c_str(), -1, &textRect,
                  DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
    }

    if (footerHeight_ > 0) {
        RECT footer{1, h - footerHeight_, w - 1, h - 1};
        fillRect(memory, footer, kPaperWarm);
        wchar_t pageText[32]{};
        wsprintfW(pageText, L"%d/%d", page_ + 1, pageCount_);
        SetTextColor(memory, kMutedInk);
        DrawTextW(memory, pageText, -1, &footer,
                  DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
    }

    PenHandle pen(CreatePen(PS_SOLID, 1, kHairline), &DeleteObject);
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
    const int rows = std::min(kPageSize, static_cast<int>(candidates_.size()) - page_ * kPageSize);
    if (point.x < 0 || point.x >= width_ || point.y < paddingY_ || rows <= 0) {
        return -1;
    }
    const int row = (point.y - paddingY_) / rowHeight_;
    return row >= 0 && row < rows ? row : -1;
}

} // namespace kotoha
