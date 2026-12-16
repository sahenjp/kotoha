#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>

namespace kotoha {

inline constexpr std::size_t kCandidatePageSize = 9;

struct CandidatePage {
    std::size_t count = 0;
    std::size_t number = 0;

    static constexpr CandidatePage containing(std::size_t count, int index) {
        if (index < 0) {
            return {count, 0};
        }
        const auto selected = static_cast<std::size_t>(index);
        return {count, selected < count ? selected / kCandidatePageSize : 0};
    }

    constexpr std::size_t first() const { return number * kCandidatePageSize; }
    constexpr std::size_t size() const {
        return first() < count ? std::min(count - first(), kCandidatePageSize) : 0;
    }
    constexpr std::size_t totalPages() const {
        return (count + kCandidatePageSize - 1) / kCandidatePageSize;
    }

    constexpr bool contains(std::size_t index) const {
        return index >= first() && index - first() < size();
    }

    constexpr std::optional<std::size_t> indexAt(std::size_t row) const {
        if (row >= size()) {
            return std::nullopt;
        }
        return first() + row;
    }

    constexpr std::optional<std::size_t> adjacentIndex(int index, bool forward) const {
        if (count == 0 || (forward ? number + 1 >= totalPages() : number == 0)) {
            return std::nullopt;
        }
        const auto row = (index >= 0 && contains(static_cast<std::size_t>(index)))
                             ? static_cast<std::size_t>(index) - first()
                             : 0;
        const CandidatePage next{count, forward ? number + 1 : number - 1};
        return next.first() + std::min(row, next.size() - 1);
    }
};

} // namespace kotoha
