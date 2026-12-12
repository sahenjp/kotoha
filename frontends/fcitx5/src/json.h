#pragma once

#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace kotoha {

struct JsonValue {
    using Array = std::vector<JsonValue>;
    using Object = std::map<std::string, JsonValue>;
    using Data = std::variant<std::nullptr_t, bool, uint64_t, double, std::string, Array, Object>;
    Data data = nullptr;

    const JsonValue *get(std::string_view key) const {
        const auto *object = std::get_if<Object>(&data);
        if (!object) {
            return nullptr;
        }
        auto it = object->find(std::string(key));
        return it == object->end() ? nullptr : &it->second;
    }
    const std::string *string() const { return std::get_if<std::string>(&data); }
    const Array *array() const { return std::get_if<Array>(&data); }
    const uint64_t *unsignedInteger() const { return std::get_if<uint64_t>(&data); }
    bool boolean(bool fallback = false) const {
        if (const auto *value = std::get_if<bool>(&data)) {
            return *value;
        }
        return fallback;
    }
    double number(double fallback = 0) const {
        if (const auto *value = unsignedInteger()) {
            return static_cast<double>(*value);
        }
        if (const auto *value = std::get_if<double>(&data)) {
            return *value;
        }
        return fallback;
    }
};

namespace detail {
inline void appendUtf8(std::string &out, uint32_t cp) {
    if (cp <= 0x7f) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7ff) {
        out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
        out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
        out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
}

class JsonParser {
public:
    explicit JsonParser(std::string_view input) : input_(input) {}

    bool parse(JsonValue &out) {
        skipSpace();
        if (!value(out)) {
            return false;
        }
        skipSpace();
        return pos_ == input_.size();
    }

private:
    bool value(JsonValue &out) {
        if (consume('{')) {
            JsonValue::Object object;
            skipSpace();
            if (consume('}')) {
                out.data = std::move(object);
                return true;
            }
            while (true) {
                skipSpace();
                std::string key;
                if (!stringValue(key)) {
                    return false;
                }
                skipSpace();
                if (!consume(':')) {
                    return false;
                }
                skipSpace();
                if (!value(object[key])) {
                    return false;
                }
                skipSpace();
                if (consume('}')) {
                    out.data = std::move(object);
                    return true;
                }
                if (!consume(',')) {
                    return false;
                }
            }
        }
        if (consume('[')) {
            JsonValue::Array array;
            skipSpace();
            if (consume(']')) {
                out.data = std::move(array);
                return true;
            }
            while (true) {
                skipSpace();
                array.emplace_back();
                if (!value(array.back())) {
                    return false;
                }
                skipSpace();
                if (consume(']')) {
                    out.data = std::move(array);
                    return true;
                }
                if (!consume(',')) {
                    return false;
                }
            }
        }
        if (peek() == '"') {
            std::string result;
            if (!stringValue(result)) {
                return false;
            }
            out.data = std::move(result);
            return true;
        }
        if (consumeLiteral("true")) {
            out.data = true;
            return true;
        }
        if (consumeLiteral("false")) {
            out.data = false;
            return true;
        }
        if (consumeLiteral("null")) {
            out.data = nullptr;
            return true;
        }
        return numberValue(out);
    }

    bool stringValue(std::string &out) {
        if (!consume('"')) {
            return false;
        }
        while (pos_ < input_.size()) {
            char ch = input_[pos_++];
            if (ch == '"') {
                return true;
            }
            if (ch != '\\') {
                out.push_back(ch);
                continue;
            }
            if (pos_ >= input_.size()) {
                return false;
            }
            char escape = input_[pos_++];
            switch (escape) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                uint32_t cp = hex4();
                if (cp == UINT32_MAX) {
                    return false;
                }
                if (cp >= 0xd800 && cp <= 0xdbff && pos_ + 6 <= input_.size() &&
                    input_[pos_] == '\\' && input_[pos_ + 1] == 'u') {
                    pos_ += 2;
                    uint32_t low = hex4();
                    if (low >= 0xdc00 && low <= 0xdfff) {
                        cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
                    } else {
                        return false;
                    }
                }
                appendUtf8(out, cp);
                break;
            }
            default:
                return false;
            }
        }
        return false;
    }

    uint32_t hex4() {
        if (pos_ + 4 > input_.size()) {
            return UINT32_MAX;
        }
        uint32_t result = 0;
        for (int i = 0; i < 4; ++i) {
            char ch = input_[pos_++];
            result <<= 4;
            if (ch >= '0' && ch <= '9') {
                result += static_cast<uint32_t>(ch - '0');
            } else if (ch >= 'a' && ch <= 'f') {
                result += static_cast<uint32_t>(ch - 'a' + 10);
            } else if (ch >= 'A' && ch <= 'F') {
                result += static_cast<uint32_t>(ch - 'A' + 10);
            } else {
                return UINT32_MAX;
            }
        }
        return result;
    }

    bool numberValue(JsonValue &out) {
        size_t start = pos_;
        if (peek() == '-') {
            ++pos_;
        }
        while (pos_ < input_.size() &&
               (std::isdigit(static_cast<unsigned char>(input_[pos_])) || input_[pos_] == '.' ||
                input_[pos_] == 'e' || input_[pos_] == 'E' || input_[pos_] == '+' ||
                input_[pos_] == '-')) {
            ++pos_;
        }
        if (start == pos_) {
            return false;
        }
        const auto token = input_.substr(start, pos_ - start);
        uint64_t integer = 0;
        const auto end = token.data() + token.size();
        const auto parsed = std::from_chars(token.data(), end, integer);
        if (parsed.ec == std::errc{} && parsed.ptr == end) {
            out.data = integer;
            return true;
        }
        try {
            out.data = std::stod(std::string(token));
            return true;
        } catch (...) {
            return false;
        }
    }

    char peek() const { return pos_ < input_.size() ? input_[pos_] : '\0'; }
    bool consume(char expected) {
        if (peek() != expected) {
            return false;
        }
        ++pos_;
        return true;
    }
    bool consumeLiteral(std::string_view literal) {
        if (input_.substr(pos_, literal.size()) != literal) {
            return false;
        }
        pos_ += literal.size();
        return true;
    }
    void skipSpace() {
        while (pos_ < input_.size() &&
               std::isspace(static_cast<unsigned char>(input_[pos_]))) {
            ++pos_;
        }
    }

    std::string_view input_;
    size_t pos_ = 0;
};
} // namespace detail

inline bool parseJson(std::string_view input, JsonValue &out) {
    return detail::JsonParser(input).parse(out);
}

inline std::string jsonString(const JsonValue &root, std::string_view key) {
    if (const auto *value = root.get(key)) {
        if (const auto *string = value->string()) {
            return *string;
        }
    }
    return {};
}

struct SessionSegmentView {
    int start = 0;
    int end = 0;
    std::string reading;
    std::string surface;
};

struct SessionViewData {
    bool valid = false;
    bool passthrough = false;
    bool composing = false;
    bool isPassword = false;
    int candidateIndex = -1;
    int cursorChar = -1;
    size_t focusedSegment = 0;
    std::string mode;
    std::string rawAscii;
    std::string reading;
    std::string pendingRomaji;
    std::string displayText;
    std::string tabCompletion;
    std::vector<SessionSegmentView> segments;
    std::vector<std::string> candidates;
    bool autoCommitOnCandidatePick = true;
    bool autoCommitOnSentenceEnd = true;
    bool autoCommitOnFocusOut = true;
    bool shiftSpaceFullwidth = true;
    size_t maxCandidates = 9;

    bool showsCandidatePopup() const {
        return valid && composing && !passthrough &&
               (mode == "LiveComposing" || mode == "Composing" || mode == "Selecting") &&
               !displayText.empty() && !candidates.empty();
    }
};

inline SessionViewData parseSessionView(std::string_view json) {
    JsonValue root;
    SessionViewData out;
    if (!parseJson(json, root)) {
        return out;
    }
    out.valid = true;
    out.mode = jsonString(root, "mode");
    out.rawAscii = jsonString(root, "raw_ascii");
    out.reading = jsonString(root, "reading");
    out.pendingRomaji = jsonString(root, "pending_romaji");
    out.displayText = jsonString(root, "display_text");
    out.tabCompletion = jsonString(root, "tab_completion");
    if (const auto *value = root.get("passthrough")) {
        out.passthrough = value->boolean();
    }
    if (const auto *value = root.get("composing")) {
        out.composing = value->boolean();
    }
    if (const auto *value = root.get("is_password_field")) {
        out.isPassword = value->boolean();
    }
    if (const auto *value = root.get("candidate_index")) {
        out.candidateIndex = static_cast<int>(value->number(-1));
    }
    if (const auto *value = root.get("cursor_char")) {
        out.cursorChar = static_cast<int>(value->number(-1));
    }
    if (const auto *value = root.get("focused_segment")) {
        out.focusedSegment = static_cast<size_t>(value->number(0));
    }
    if (const auto *segments = root.get("segments")) {
        if (const auto *array = segments->array()) {
            for (const auto &item : *array) {
                SessionSegmentView segment;
                if (const auto *value = item.get("start")) {
                    segment.start = static_cast<int>(value->number());
                }
                if (const auto *value = item.get("end")) {
                    segment.end = static_cast<int>(value->number());
                }
                segment.reading = jsonString(item, "reading");
                segment.surface = jsonString(item, "surface");
                out.segments.push_back(std::move(segment));
            }
        }
    }
    if (const auto *prefs = root.get("runtime_prefs")) {
        if (const auto *value = prefs->get("auto_commit_on_candidate_pick")) {
            out.autoCommitOnCandidatePick = value->boolean(true);
        }
        if (const auto *value = prefs->get("auto_commit_on_sentence_end")) {
            out.autoCommitOnSentenceEnd = value->boolean(true);
        }
        if (const auto *value = prefs->get("auto_commit_on_focus_out")) {
            out.autoCommitOnFocusOut = value->boolean(true);
        }
        if (const auto *value = prefs->get("shift_space_fullwidth")) {
            out.shiftSpaceFullwidth = value->boolean(true);
        }
        if (const auto *value = prefs->get("max_candidates")) {
            const auto parsed = static_cast<int>(value->number(9));
            out.maxCandidates = static_cast<size_t>(parsed < 3 ? 3 : (parsed > 18 ? 18 : parsed));
        }
    }
    if (const auto *candidates = root.get("candidates")) {
        if (const auto *array = candidates->array()) {
            for (const auto &item : *array) {
                if (const auto *string = item.string()) {
                    out.candidates.push_back(*string);
                }
            }
        }
    }
    return out;
}

} // namespace kotoha
