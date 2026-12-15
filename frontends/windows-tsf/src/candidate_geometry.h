#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>

namespace kotoha {

// A collapsed TSF caret can be zero pixels wide. Empty rectangles and
// placeholder carets at the desktop origin are not usable anchors.
template <class Rect> constexpr bool validAnchor(const Rect &rect) {
    return rect.bottom > rect.top && rect.right >= rect.left &&
           (rect.left != 0 || rect.top != 0);
}

struct PopupPosition {
    long x;
    long y;
};

template <class Rect>
constexpr std::optional<PopupPosition> popupPosition(const Rect &anchor, const Rect &work,
                                                      int width, int height, int gap) {
    using Coord = std::int64_t;
    const Coord maxX = Coord(work.right) - width;
    const Coord maxY = Coord(work.bottom) - height;
    if (!validAnchor(anchor) || width <= 0 || height <= 0 || gap < 0 ||
        maxX < work.left || maxY < work.top || anchor.right < work.left ||
        anchor.left >= work.right || anchor.bottom <= work.top || anchor.top >= work.bottom) {
        return std::nullopt;
    }
    Coord x = std::clamp<Coord>(anchor.left, work.left, maxX);
    Coord y = Coord(anchor.bottom) + gap;
    if (y > maxY) {
        y = Coord(anchor.top) - gap - height;
        if (y < work.top) {
            // On short screens keep the whole page visible beside the text.
            y = std::clamp<Coord>(anchor.top, work.top, maxY);
            x = Coord(anchor.right) + gap;
            if (x > maxX) {
                x = Coord(anchor.left) - gap - width;
                if (x < work.left) {
                    return std::nullopt;
                }
            }
        }
    }
    return PopupPosition{static_cast<long>(x), static_cast<long>(y)};
}

} // namespace kotoha
