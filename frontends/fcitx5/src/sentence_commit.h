#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "json.h"

namespace kotoha {

/// True when every byte of `text` is 7-bit ASCII.
inline bool isPureAscii(std::string_view text) {
    for (const unsigned char byte : text) {
        if (byte >= 0x80) {
            return false;
        }
    }
    return true;
}

/// True when the final byte of `text` is an ASCII digit.
inline bool endsWithAsciiDigit(std::string_view text) {
    return !text.empty() && text.back() >= '0' && text.back() <= '9';
}

/// True when the final byte of `text` is an ASCII letter.
inline bool endsWithAsciiLetter(std::string_view text) {
    if (text.empty()) {
        return false;
    }
    const auto last = static_cast<unsigned char>(text.back());
    return (last >= 'a' && last <= 'z') || (last >= 'A' && last <= 'Z');
}

/// The Japanese terminal the engine renders for the ASCII key that ends a
/// sentence, or an empty view for keys this frontend never commits on.
inline std::string_view sentenceTerminalForAscii(uint8_t ascii) {
    switch (ascii) {
    case ',':
        return "\xE3\x80\x81"; // 、
    case '.':
        return "\xE3\x80\x82"; // 。
    default:
        return {};
    }
}

/// The text before the trailing `terminal`, or an empty view when `text` does
/// not end with it. A text that is exactly `terminal` yields an empty prefix.
inline std::string_view textBeforeTerminal(std::string_view text,
                                           std::string_view terminal) {
    if (terminal.empty() || !text.ends_with(terminal)) {
        return {};
    }
    return text.substr(0, text.size() - terminal.size());
}

inline bool isAsciiDigit(uint8_t ascii) {
    return ascii >= '0' && ascii <= '9';
}

inline std::size_t utf8CharCount(std::string_view text) {
    std::size_t count = 0;
    for (const unsigned char byte : text) {
        if ((byte & 0xC0) != 0x80) {
            ++count;
        }
    }
    return count;
}

/// True when `cursorChar` is negative (implicit end) or at/past the end of `displayText`.
inline bool cursorAtEnd(std::string_view displayText, int cursorChar) {
    return cursorChar < 0 || static_cast<std::size_t>(cursorChar) >= utf8CharCount(displayText);
}

/// True when `displayText` ends with 、 or 。 closing a numeric literal, so the
/// following key extends the number (3.14, 1,000) instead of committing it.
inline bool numericTerminalContinuation(std::string_view displayText) {
    for (const std::string_view terminal : {"\xE3\x80\x81", "\xE3\x80\x82"}) {
        if (displayText.ends_with(terminal)) {
            return endsWithAsciiDigit(textBeforeTerminal(displayText, terminal));
        }
    }
    return false;
}

/// True when `displayText` ends with a numeric terminal and `nextAscii` continues it.
inline bool numericTerminalContinuation(std::string_view displayText, uint8_t nextAscii) {
    return isAsciiDigit(nextAscii) && numericTerminalContinuation(displayText);
}

/// True when the `、` / `。` the current key produced should be committed right
/// away, without waiting for the next keystroke.
///
/// A standalone 、 or 。 always commits, and so does any terminal after Japanese
/// text (今日は、 / 天気です。 / APIのURL。). Two families must stay in the
/// preedit so the engine can still complete them: numbers (3.14, 1,000) and
/// pure-ASCII identifiers (github.com, v1.).
inline bool shouldAutoCommitOnPunctuation(const SessionViewData &view, uint8_t ascii) {
    const auto terminal = sentenceTerminalForAscii(ascii);
    if (terminal.empty()) {
        return false;
    }
    if (view.passthrough || !view.valid || !view.pendingRomaji.empty() ||
        !cursorAtEnd(view.displayText, view.cursorChar)) {
        return false;
    }
    if (!view.displayText.ends_with(terminal)) {
        return false;
    }
    const auto prefix = textBeforeTerminal(view.displayText, terminal);
    if (prefix.empty()) {
        return true;
    }
    if (endsWithAsciiDigit(prefix)) {
        return false;
    }
    if (endsWithAsciiLetter(prefix) && isPureAscii(prefix)) {
        return false;
    }
    return true;
}

/// Formats the AuxDown hint for a tab completion without repeating its prefix.
inline std::string formatTabCompletionHint(std::string_view displayText,
                                           std::string_view tabCompletion) {
    if (tabCompletion.empty()) {
        return {};
    }
    if (!displayText.empty() && tabCompletion.size() > displayText.size() &&
        tabCompletion.starts_with(displayText)) {
        return "Tab \xE2\x86\x92 \xE2\x80\xA6" +
               std::string(tabCompletion.substr(displayText.size()));
    }
    return "Tab \xE2\x86\x92 " + std::string(tabCompletion);
}

} // namespace kotoha
