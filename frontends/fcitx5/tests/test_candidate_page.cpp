#include <iostream>
#include <string>

#include <fcitx/candidatelist.h>
#include <fcitx/text.h>

#include "candidate_page.h"

int main() {
    using kotoha::CandidatePage;

    const auto first = CandidatePage::containing(23, 8);
    const auto second = CandidatePage::containing(23, 13);
    const auto last = CandidatePage::containing(23, 22);
    if (first.size() != 9 || first.totalPages() != 3 || first.indexAt(4) != 4 ||
        first.indexAt(8) != 8 || first.indexAt(9) || second.number != 1 ||
        second.size() != 9 || second.indexAt(0) != 9 || second.indexAt(4) != 13 ||
        second.indexAt(8) != 17 || last.number != 2 || last.size() != 5 ||
        last.indexAt(0) != 18 || last.indexAt(4) != 22 || last.indexAt(5) ||
        !last.contains(22) || last.contains(17)) {
        std::cerr << "Candidate rows did not map to the visible page\n";
        return 1;
    }

    if (first.adjacentIndex(8, true) != 17 || first.adjacentIndex(8, false) ||
        second.adjacentIndex(17, true) != 22 || last.adjacentIndex(22, false) != 13 ||
        last.adjacentIndex(22, true) || second.adjacentIndex(0, true) != 18) {
        std::cerr << "Candidate paging did not preserve or clamp the row\n";
        return 1;
    }

    const auto empty = CandidatePage::containing(0, -1);
    const auto unselected = CandidatePage::containing(27, -1);
    if (empty.totalPages() != 0 || empty.indexAt(0) || empty.adjacentIndex(-1, true) ||
        unselected.number != 0 || unselected.totalPages() != 3 ||
        unselected.adjacentIndex(-1, true) != 9) {
        std::cerr << "Candidate paging failed without a selection\n";
        return 1;
    }

    fcitx::CommonCandidateList list;
    list.setPageSize(static_cast<int>(kotoha::kCandidatePageSize));
    list.setLabels({"1. ", "2. ", "3. ", "4. ", "5. ", "6. ", "7. ", "8. ", "9. "});
    for (int index = 0; index < 23; ++index) {
        list.append<fcitx::DisplayOnlyCandidateWord>(fcitx::Text(std::to_string(index)));
    }
    list.setPage(static_cast<int>(second.number));
    list.setGlobalCursorIndex(13);
    if (list.size() != 9 || list.cursorIndex() != 4 || list.totalSize() != 23 ||
        list.label(4).toString() != "5. " || list.candidate(4).text().toString() != "13" ||
        list.label(8).toString() != "9. " || list.candidate(8).text().toString() != "17") {
        std::cerr << "Fcitx did not show numeric 5 and 9 rows on the second page\n";
        return 1;
    }

    list.next();
    const CandidatePage visible{23, static_cast<std::size_t>(list.currentPage())};
    if (list.size() != 5 || list.hasNext() || visible.indexAt(0) != 18 ||
        visible.indexAt(4) != 22 || visible.indexAt(5) ||
        list.label(4).toString() != "5. " || list.candidate(4).text().toString() != "22") {
        std::cerr << "Fcitx rows did not match the last partial page after browsing\n";
        return 1;
    }

    if (second.stepFromDisplayedPage(0, false) != 9 ||
        second.stepFromDisplayedPage(0, true) != 17 ||
        second.stepFromDisplayedPage(13, false) ||
        second.stepFromDisplayedPage(13, true) ||
        visible.stepFromDisplayedPage(0, false) != 18 ||
        visible.stepFromDisplayedPage(0, true) != 22 ||
        empty.stepFromDisplayedPage(-1, false)) {
        std::cerr << "Stepping from a wheel-browsed page did not land on the displayed page\n";
        return 1;
    }

    fcitx::Text preedit;
    preedit.append("か", fcitx::TextFormatFlags(fcitx::TextFormatFlag::Underline) |
                             fcitx::TextFormatFlag::DontCommit);
    preedit.append("n", fcitx::TextFormatFlags(fcitx::TextFormatFlag::Underline) |
                            fcitx::TextFormatFlag::DontCommit);
    preedit = preedit.normalize();
    if (preedit.toString() != "かn" || !preedit.toStringForCommit().empty()) {
        std::cerr << "DontCommit preedit leaked text to toStringForCommit()\n";
        return 1;
    }
}
