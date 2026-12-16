// End-to-end history poisoning regression against a real compiled dictionary.
//
// Learning one short correction (ほう -> 砲) must not let the remembered
// surface hijack every longer reading that merely contains it: ひほう must
// keep 悲報, 秘宝 and 秘法 on the first candidate page, じょうほう must keep
// 情報 reachable, and ほうほう must keep 方法 reachable.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

extern "C" {
#include "kotoha.h"
}

#include "candidate_page.h"
#include "json.h"

namespace {
using FfiString = std::unique_ptr<char, decltype(&kotoha_string_free)>;

bool fail(const std::string &message) {
    std::cerr << "FAIL: " << message << '\n';
    return false;
}

kotoha::SessionViewData viewFrom(char *json) {
    if (!json) {
        return {};
    }
    FfiString owned(json, &kotoha_string_free);
    return kotoha::parseSessionView(owned.get());
}

kotoha::SessionViewData typeAscii(KotohaSession *session, const std::string &text) {
    kotoha::SessionViewData view;
    for (unsigned char ch : text) {
        view = viewFrom(kotoha_session_key_ascii(session, ch));
    }
    return view;
}

struct CommitResult {
    std::string text;
    bool wasCorrected = false;
};

CommitResult commitResult(char *json) {
    if (!json) {
        return {};
    }
    FfiString owned(json, &kotoha_string_free);
    kotoha::JsonValue root;
    CommitResult out;
    if (kotoha::parseJson(owned.get(), root)) {
        out.text = kotoha::jsonString(root, "text");
        if (const auto *value = root.get("was_corrected")) {
            out.wasCorrected = value->boolean();
        }
    }
    return out;
}

struct RemoveFileAtExit {
    explicit RemoveFileAtExit(std::string path) : path(std::move(path)) {}
    ~RemoveFileAtExit() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }
    std::string path;
};

std::string joinCandidates(const std::vector<std::string> &candidates) {
    std::string out;
    for (const auto &candidate : candidates) {
        if (!out.empty()) {
            out.push_back(' ');
        }
        out += candidate;
    }
    return out;
}

bool pageContains(const kotoha::SessionViewData &view, const std::string &surface,
                  const std::string &reading) {
    const auto pageEnd =
        view.candidates.begin() +
        static_cast<std::ptrdiff_t>(std::min(view.candidates.size(), kotoha::kCandidatePageSize));
    const bool present = std::find(view.candidates.begin(), pageEnd, surface) != pageEnd;
    if (!present) {
        std::cerr << "FAIL: " << surface << " is not on the first candidate page for " << reading
                  << ": " << joinCandidates(view.candidates) << '\n';
    }
    return present;
}
} // namespace

int main(int argc, char **argv) {
    std::string dict;
    if (argc > 1 && argv[1] && *argv[1]) {
        dict = argv[1];
    }
    if (dict.empty()) {
        if (const char *value = std::getenv("KOTOHA_TEST_KDICT"); value && *value) {
            dict = value;
        }
    }
    if (dict.empty() && argc > 2) {
        dict = argv[2];
    }
    if (dict.empty() || !std::filesystem::is_regular_file(dict)) {
        std::cout << "SKIP history poisoning regression: real dictionary is unavailable\n";
        return 77;
    }

    // Isolated throwaway config and history database: the test never touches a
    // real user profile, and the only learned entry is the synthetic 砲 one.
    const std::string configFile =
        (std::filesystem::current_path() / "test_history_poisoning.config.json").string();
    const std::string historyDb =
        (std::filesystem::current_path() / "test_history_poisoning.history.db").string();
    {
        std::ofstream out(configFile);
        out << R"({"auto_fetch_ai_models": false, "enable_neural": false,)"
            << R"("enable_history": true,)"
            << R"("model_path": "test_history_poisoning.config.json/missing.gguf"})";
    }
    RemoveFileAtExit cleanupConfig(configFile);
    RemoveFileAtExit cleanupDb(historyDb);
    RemoveFileAtExit cleanupDbWal(historyDb + "-wal");
    RemoveFileAtExit cleanupDbShm(historyDb + "-shm");
    setenv("KOTOHA_CONFIG_PATH", configFile.c_str(), 1);
    setenv("KOTOHA_HISTORY_DB", historyDb.c_str(), 1);
    setenv("KOTOHA_COMPOSITION_STYLE", "mozc", 1);
    unsetenv("KOTOHA_MODEL_PATH");

    char *error = nullptr;
    KotohaEngine *engine = kotoha_engine_new(dict.c_str(), &error);
    if (!engine) {
        const std::string message = error ? error : "unknown";
        kotoha_string_free(error);
        std::cerr << "FAIL: kotoha_engine_new: " << message << '\n';
        return 1;
    }

    // Phase 1: learn ほう -> 砲 through the public FFI by selecting the
    // candidate explicitly, exactly like a user correcting the IME.
    KotohaSession *session = kotoha_session_new(engine);
    if (!session) {
        kotoha_engine_free(engine);
        std::cerr << "FAIL: kotoha_session_new returned null\n";
        return 1;
    }
    kotoha_session_set_context(session, "kotoha-history-test", "", false);
    auto view = typeAscii(session, "hou");
    view = viewFrom(kotoha_session_convert(session));
    bool ok = view.mode == "Selecting" ||
              fail("converting ほう did not open the candidate list: " + view.mode);
    const auto hou = std::find(view.candidates.begin(), view.candidates.end(), "砲");
    ok &= hou != view.candidates.end() ||
          fail("ほう candidates do not offer 砲: " + joinCandidates(view.candidates));
    if (hou != view.candidates.end()) {
        view = viewFrom(kotoha_session_select_candidate(
            session, static_cast<size_t>(hou - view.candidates.begin())));
        ok &= (view.displayText == "砲") ||
              fail("selecting 砲 changed the display: " + view.displayText);
    }
    const CommitResult learned = commitResult(kotoha_session_commit(session));
    ok &= (learned.text == "砲") || fail("commit of the selected 砲 produced: " + learned.text);
    ok &= learned.wasCorrected ||
          fail("the explicit 砲 selection was not recorded as a correction");
    std::cout << "learned commit: " << learned.text << '\n';
    kotoha_session_free(session);

    // Phase 2: a fresh session proves the learning landed and stays confined
    // to the exact reading instead of poisoning every longer reading.
    session = kotoha_session_new(engine);
    if (!session) {
        kotoha_engine_free(engine);
        std::cerr << "FAIL: second kotoha_session_new returned null\n";
        return 1;
    }
    kotoha_session_set_context(session, "kotoha-history-test", "", false);

    view = typeAscii(session, "hou");
    view = viewFrom(kotoha_session_convert(session));
    ok &= (view.displayText == "砲") ||
          fail("the learned correction did not surface first for ほう: " + view.displayText);

    struct ReadingCase {
        const char *input;
        const char *label;
        std::vector<std::string> required;
    };
    const ReadingCase cases[] = {
        {"hihou", "ひほう", {"悲報", "秘宝", "秘法"}},
        {"jouhou", "じょうほう", {"情報"}},
        {"houhou", "ほうほう", {"方法"}},
    };
    for (const ReadingCase &testCase : cases) {
        view = viewFrom(kotoha_session_reset(session));
        view = typeAscii(session, testCase.input);
        view = viewFrom(kotoha_session_convert(session));
        ok &= view.mode == "Selecting" ||
              fail(std::string("converting ") + testCase.label + " did not open candidates");
        bool allPresent = true;
        for (const auto &surface : testCase.required) {
            allPresent &= pageContains(view, surface, testCase.label);
        }
        std::cout << testCase.label << " first page: " << joinCandidates(view.candidates) << '\n';
        ok &= allPresent;
    }

    kotoha_session_free(session);
    kotoha_engine_free(engine);
    if (!ok) {
        return 1;
    }
    std::cout << "history poisoning regression ok\n";
    return 0;
}
