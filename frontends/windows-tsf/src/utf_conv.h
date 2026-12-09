#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include <windows.h>

namespace kotoha {

inline std::wstring utf8ToWide(std::string_view text) {
    if (text.empty()) {
        return {};
    }
    const int bytes = static_cast<int>(text.size());
    const int wide = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), bytes,
                                         nullptr, 0);
    if (wide <= 0) {
        return {};
    }
    std::wstring out(static_cast<size_t>(wide), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), bytes, out.data(), wide);
    return out;
}

inline std::string wideToUtf8(std::wstring_view text) {
    if (text.empty()) {
        return {};
    }
    const int wide = static_cast<int>(text.size());
    const int bytes = WideCharToMultiByte(CP_UTF8, 0, text.data(), wide, nullptr, 0,
                                          nullptr, nullptr);
    if (bytes <= 0) {
        return {};
    }
    std::string out(static_cast<size_t>(bytes), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.data(), wide, out.data(), bytes, nullptr, nullptr);
    return out;
}

inline size_t utf8Step(unsigned char lead) {
    if (lead < 0x80) {
        return 1;
    }
    if ((lead & 0xe0) == 0xc0) {
        return 2;
    }
    if ((lead & 0xf0) == 0xe0) {
        return 3;
    }
    if ((lead & 0xf8) == 0xf0) {
        return 4;
    }
    return 1;
}

inline size_t utf8ByteOffsetForChars(std::string_view text, int charOffset) {
    if (charOffset < 0) {
        return text.size();
    }
    size_t byte = 0;
    int characters = 0;
    while (byte < text.size() && characters < charOffset) {
        byte += utf8Step(static_cast<unsigned char>(text[byte]));
        ++characters;
    }
    return byte < text.size() ? byte : text.size();
}

// SessionView cursor positions are Unicode scalar-value offsets. TSF selection
// positions are UTF-16 code-unit offsets, so supplementary-plane characters
// count as two units here.
inline int utf8CharOffsetToUtf16(std::string_view text, int charOffset) {
    if (charOffset < 0) {
        const std::wstring wide = utf8ToWide(text);
        return static_cast<int>(wide.size());
    }
    const size_t byte = utf8ByteOffsetForChars(text, charOffset);
    const std::wstring wide = utf8ToWide(text.substr(0, byte));
    return static_cast<int>(wide.size());
}

} // namespace kotoha
