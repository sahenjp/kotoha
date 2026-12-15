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

// A store may report only a short insertion bar inside a taller text line.
// Protect the full line even when the popup has to go beside the composition.
template <class Rect> constexpr Rect compositionAnchor(Rect caret, Rect text) {
    using Coord = std::int64_t;
    if (!validAnchor(text) || caret.right < text.left || text.right < caret.left ||
        caret.bottom <= text.top || text.bottom <= caret.top) {
        return caret;
    }
    const Rect bounds{std::min(caret.left, text.left), std::min(caret.top, text.top),
                      std::max(caret.right, text.right), std::max(caret.bottom, text.bottom)};
    // Allow line padding and a 30 px line with a short caret. Larger spans
    // usually cover wrapped lines, where the caret is the better anchor.
    const Coord caretHeight = Coord(caret.bottom) - caret.top;
    if (Coord(bounds.bottom) - bounds.top > std::max<Coord>(32, caretHeight * 3 / 2) ||
        !validAnchor(bounds)) {
        return caret;
    }
    return bounds;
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
