#include <iostream>
#include <string>

#include <fcitx/candidatelist.h>

#include "candidate_page.h"

int main() {
    using kotoha::CandidatePage;

    const auto first = CandidatePage::containing(8, 2);
    const auto second = CandidatePage::containing(8, 5);
    const auto last = CandidatePage::containing(8, 7);
    if (first.size() != 3 || first.totalPages() != 3 || first.indexAt(2) != 2 ||
        first.indexAt(3) || second.number != 1 || second.size() != 3 ||
        second.indexAt(0) != 3 || second.indexAt(2) != 5 ||
        last.number != 2 || last.size() != 2 || last.indexAt(0) != 6 ||
        last.indexAt(1) != 7 || last.indexAt(2) || !last.contains(7) || last.contains(5)) {
        std::cerr << "Candidate rows did not map to the visible page\n";
        return 1;
    }

    if (first.adjacentIndex(2, true) != 5 || first.adjacentIndex(2, false) ||
        second.adjacentIndex(5, true) != 7 || last.adjacentIndex(7, false) != 4 ||
        last.adjacentIndex(7, true) || second.adjacentIndex(0, true) != 6) {
        std::cerr << "Candidate paging did not preserve or clamp the row\n";
        return 1;
    }

    const auto empty = CandidatePage::containing(0, -1);
    const auto unselected = CandidatePage::containing(18, -1);
    if (empty.totalPages() != 0 || empty.indexAt(0) || empty.adjacentIndex(-1, true) ||
        unselected.number != 0 || unselected.totalPages() != 6 ||
        unselected.adjacentIndex(-1, true) != 3) {
        std::cerr << "Candidate paging failed without a selection\n";
        return 1;
    }

    fcitx::CommonCandidateList list;
    list.setPageSize(static_cast<int>(kotoha::kCandidatePageSize));
    list.setLabels({"1. ", "2. ", "3. "});
    for (int index = 0; index < 8; ++index) {
        list.append<fcitx::DisplayOnlyCandidateWord>(fcitx::Text(std::to_string(index)));
    }
    list.setPage(static_cast<int>(second.number));
    list.setGlobalCursorIndex(5);
    if (list.size() != 3 || list.cursorIndex() != 2 || list.totalSize() != 8 ||
        list.label(2).toString() != "3. " || list.candidate(2).text().toString() != "5") {
        std::cerr << "Fcitx did not show the selected row on the second page\n";
        return 1;
    }

    list.next();
    const CandidatePage visible{8, static_cast<std::size_t>(list.currentPage())};
    if (list.size() != 2 || list.hasNext() || visible.indexAt(0) != 6 ||
        visible.indexAt(1) != 7 || visible.indexAt(2) ||
        list.label(0).toString() != "1. " || list.candidate(1).text().toString() != "7") {
        std::cerr << "Fcitx rows did not match the last partial page after browsing\n";
        return 1;
    }
}
