#include "../src/candidate_geometry.h"

#include <cassert>
#include <cstdint>
#include <iostream>

struct Rect {
    std::int32_t left, top, right, bottom;
};

int main() {
    using namespace kotoha;
    constexpr Rect work{0, 0, 1920, 1040};
    static_assert(!validAnchor(Rect{}));
    static_assert(!validAnchor(Rect{0, 0, 1, 20}));
    static_assert(!validAnchor(Rect{30, 50, 30, 50}));
    static_assert(!validAnchor(Rect{30, 50, 20, 70}));
    static_assert(!validAnchor(Rect{30, 50, 30, 40}));
    static_assert(validAnchor(Rect{0, 50, 0, 70}));
    static_assert(validAnchor(Rect{-500, 0, -500, 20}));

    auto below = popupPosition(Rect{200, 800, 200, 836}, work, 300, 200, 4);
    assert(below && below->x == 200 && below->y == 840);
    auto above = popupPosition(Rect{1870, 990, 1890, 1020}, work, 420, 480, 8);
    assert(above && above->x == 1500 && above->y + 480 == 982);
    auto second = popupPosition(Rect{-10, -80, -10, -60}, Rect{-1920, -1080, 0, 0}, 300, 300, 6);
    assert(second && second->x == -300 && second->y == -386);
    auto beside = popupPosition(Rect{70, 200, 80, 230}, Rect{0, 40, 500, 440}, 300, 360, 4);
    assert(beside && beside->x == 84 && beside->y == 80);
    auto left = popupPosition(Rect{420, 200, 430, 230}, Rect{0, 40, 500, 440}, 300, 360, 4);
    assert(left && left->x == 116 && left->y == 80);
    assert(!popupPosition(Rect{}, work, 300, 200, 4));
    assert(!popupPosition(Rect{20, 30, 40, 50}, work, 300, 1800, 4));
    assert(!popupPosition(Rect{0, 200, 500, 230}, Rect{0, 40, 500, 440}, 300, 360, 4));
    assert(!popupPosition(Rect{-600, 200, -600, 230}, work, 300, 200, 4));
    // Reported three-row popup including its footer, at the bottom of Discord.
    constexpr Rect caret{400, 1020, 400, 1030};
    constexpr Rect line{260, 1010, 400, 1040};
    constexpr auto full = compositionAnchor(caret, line);
    constexpr auto footer = popupPosition(full, work, 210, 134, 4);
    static_assert(footer && footer->y + 134 == line.top - 4);
    static_assert(full.bottom == line.bottom);
    constexpr auto wrapped = compositionAnchor(caret, Rect{20, 980, 900, 1040});
    static_assert(wrapped.left == caret.left && wrapped.top == caret.top);
    static_assert(compositionAnchor(caret, Rect{20, 1010, 150, 1040}).left == caret.left);
    static_assert(compositionAnchor(caret, Rect{260, 990, 400, 1020}).top == caret.top);

    constexpr Rect shortWork{0, 0, 500, 200};
    constexpr auto sideAnchor = compositionAnchor(Rect{280, 95, 280, 105}, Rect{230, 85, 330, 115});
    constexpr auto side = popupPosition(sideAnchor, shortWork, 210, 134, 4);
    static_assert(side && side->x + 210 == 230 - 4 && side->y + 134 == shortWork.bottom);
    constexpr auto clipped = compositionAnchor(Rect{280, 95, 280, 105}, Rect{-10, 85, 330, 115});
    static_assert(!popupPosition(clipped, shortWork, 210, 134, 4));

    int checked = 0;
    for (int dpi : {96, 120, 144, 192}) {
        const int width = 300 * dpi / 96;
        const int height = 324 * dpi / 96;
        const int gap = 4 * dpi / 96;
        for (int x : {0, 100, 950, 1919}) {
            for (int y = 1; y <= work.bottom - 24; ++y) {
                const Rect caret{x, y, x, y + 24};
                const auto pos = popupPosition(caret, work, width, height, gap);
                assert(pos && pos->x >= work.left && pos->x + width <= work.right);
                assert(pos->y >= work.top && pos->y + height <= work.bottom);
                assert(pos->y >= caret.bottom + gap || pos->y + height <= caret.top - gap ||
                       pos->x >= caret.right + gap || pos->x + width <= caret.left - gap);
                ++checked;
            }
        }
    }
    std::cout << "Candidate geometry passed (" << checked << " placements)\n";
}
