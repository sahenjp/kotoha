#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

extern "C" {
#include "kotoha.h"
}

#include "json.h"
#include "sentence_commit.h"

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

std::string commitText(char *json) {
    if (!json) {
        return {};
    }
    FfiString owned(json, &kotoha_string_free);
    kotoha::JsonValue root;
    if (!kotoha::parseJson(owned.get(), root)) {
        return {};
    }
    return kotoha::jsonString(root, "text");
}
} // namespace

int main(int argc, char **argv) {
    setenv("KOTOHA_HISTORY_DB", ":memory:", 1);
    setenv("KOTOHA_COMPOSITION_STYLE", "mozc", 1);
    unsetenv("KOTOHA_MODEL_PATH");
    if (kotoha_abi_version() != KOTOHA_FFI_ABI_VERSION) {
        return fail("ABI version mismatch") ? 0 : 1;
    }
    const char *envPath = std::getenv("KOTOHA_TEST_KDICT");
    std::string path = envPath && *envPath ? envPath : (argc > 1 ? argv[1] : "");
    if (path.empty()) {
        return fail("missing test dictionary path") ? 0 : 1;
    }
    const std::string configFile = (std::filesystem::current_path() / "test_ffi_bridge.config.json").string();
    {
        std::ofstream out(configFile);
        // Disabling downloads still allows system model discovery. The config
        // is a regular file, so a model beneath it cannot exist.
        out << R"({"auto_fetch_ai_models": false, "model_path": "test_ffi_bridge.config.json/missing.gguf"})";
    }
    setenv("KOTOHA_CONFIG_PATH", configFile.c_str(), 1);

    char *error = nullptr;
    KotohaEngine *engine = kotoha_engine_new(path.c_str(), &error);
    if (!engine) {
        std::string message = error ? error : "unknown";
        kotoha_string_free(error);
        return fail("kotoha_engine_new: " + message) ? 0 : 1;
    }

    KotohaSession *session = kotoha_session_new(engine);
    if (!session) {
        kotoha_engine_free(engine);
        return fail("kotoha_session_new returned null") ? 0 : 1;
    }

    bool ok = true;
    auto view = typeAscii(session, "kyou");
    ok &= view.valid || fail("typing did not produce valid JSON");
    ok &= view.displayText == "きょう" || fail("Mozc live preedit is not きょう: " + view.displayText);
    ok &= std::find(view.candidates.begin(), view.candidates.end(), "今日") != view.candidates.end() ||
          fail("Mozc live suggestions do not contain 今日");
    ok &= view.showsCandidatePopup() || fail("live suggestions did not open the candidate popup");
    ok &= view.cursorChar == 3 || fail("initial cursor is not at the end");
    ok &= view.autoCommitOnCandidatePick && view.autoCommitOnSentenceEnd &&
              view.autoCommitOnFocusOut && view.shiftSpaceFullwidth ||
          fail("runtime preferences do not default to true");
    ok &= view.maxCandidates == 9 || fail("runtime candidate limit does not default to 9");

    view = viewFrom(kotoha_session_move_cursor(session, -1));
    ok &= view.cursorChar == 2 || fail("move_cursor(-1) did not move the caret left");
    view = viewFrom(kotoha_session_delete(session));
    ok &= view.reading == "きょ" || fail("delete_forward did not delete う: " + view.reading);
    ok &= view.cursorChar == 2 || fail("delete_forward moved the caret unexpectedly");
    view = viewFrom(kotoha_session_cursor_home(session));
    ok &= view.cursorChar == 0 || fail("cursor_home did not move the caret to 0");
    view = viewFrom(kotoha_session_cursor_end(session));
    ok &= view.cursorChar == 2 || fail("cursor_end did not move the caret to the end");

    view = viewFrom(kotoha_session_reset(session));
    view = typeAscii(session, "kyou");
    view = viewFrom(kotoha_session_convert(session));
    ok &= view.showsCandidatePopup() || fail("convert did not open the candidate popup");
    view = viewFrom(kotoha_session_next_candidate(session));
    ok &= view.displayText == "京" || fail("space/next candidate did not select 京: " + view.displayText);

    view = viewFrom(kotoha_session_reset(session));
    view = typeAscii(session, "kyouhaame");
    view = viewFrom(kotoha_session_convert(session));
    const int beforeEnd = view.segments.empty() ? 0 : view.segments[0].end;
    view = viewFrom(kotoha_session_resize_segment(session, 1));
    const int afterEnd = view.segments.empty() ? 0 : view.segments[0].end;
    ok &= afterEnd > beforeEnd || fail("Shift+Right resize did not expand the focused segment");

    view = viewFrom(kotoha_session_reset(session));
    view = typeAscii(session, "kyou");
    view = viewFrom(kotoha_session_convert(session));
    view = viewFrom(kotoha_session_convert_script(session, 1));
    ok &= view.displayText == "キョウ" || fail("F7 did not convert to katakana: " + view.displayText);
    const std::string committed = commitText(kotoha_session_commit(session));
    ok &= committed == "キョウ" || fail("commit after F7 is not キョウ: " + committed);

    view = typeAscii(session, "ame");
    view = viewFrom(kotoha_session_convert_fast(session));
    ok &= view.displayText == "雨" || fail("previous commit leaked into the new conversion");
    ok &= std::none_of(view.candidates.begin(), view.candidates.end(), [](const auto &candidate) {
        return candidate.find("キョウ") != std::string::npos;
    }) || fail("previous script conversion leaked into candidates");
    view = viewFrom(kotoha_session_reset(session));
    ok &= (view.valid && view.mode == "Direct" && view.displayText.empty() &&
           view.candidates.empty() && view.segments.empty() && view.pendingRomaji.empty()) ||
          fail("reset retained conversion state");

    // Quiet defaults: dictionary alternatives remain visible, but sentence
    // fragments and Tab continuation stay out of the popup unless opted in.
    view = typeAscii(session, "yoroshi");
    ok &= std::find(view.candidates.begin(), view.candidates.end(),
                    "よろしくお願いします") == view.candidates.end() ||
          fail("default popup contains an intrusive sentence completion");
    ok &= view.tabCompletion.empty() || fail("default popup contains a Tab continuation");
    {
        FfiString inert(kotoha_session_tab_complete(session), &kotoha_string_free);
        ok &= !inert || fail("default Tab completion was not inert");
    }
    view = viewFrom(kotoha_session_reset(session));

    // Explicit opt-in keeps the legacy completion behavior available.
    {
        std::ofstream out(configFile);
        out << R"({
            "auto_fetch_ai_models": false,
            "model_path": "test_ffi_bridge.config.json/missing.gguf",
            "enable_predictions": true,
            "enable_embedding_prediction": true,
            "enable_tab_completion": true,
            "enable_datetime_candidates": true,
            "enable_convenience_conversions": true
        })";
    }
    view = viewFrom(kotoha_session_reload_config(session));
    ok &= view.valid || fail("explicit interaction opt-in did not reload");

    // Mozc live prediction: picking a sentence completion adopts the complete
    // surface rather than the typed prefix.
    view = typeAscii(session, "yoroshi");
    const auto prediction = std::find(view.candidates.begin(), view.candidates.end(),
                                      "よろしくお願いします");
    ok &= prediction != view.candidates.end() || fail("predictive sentence completion is missing");
    if (prediction != view.candidates.end()) {
        const size_t predictionIndex = static_cast<size_t>(prediction - view.candidates.begin());
        view = viewFrom(kotoha_session_select_candidate(session, predictionIndex));
        ok &= view.mode == "Selecting" || fail("prediction selection did not enter Selecting");
        ok &= view.displayText == "よろしくお願いします" ||
              fail("prediction selection display mismatch: " + view.displayText);
        const std::string predictionCommit = commitText(kotoha_session_commit(session));
        ok &= predictionCommit == "よろしくお願いします" ||
              fail("prediction commit mismatch: " + predictionCommit);
    }

    view = viewFrom(kotoha_session_reset(session));
    view = typeAscii(session, "kyou");
    if (view.tabCompletion.empty()) {
        FfiString unused(kotoha_session_tab_complete(session), &kotoha_string_free);
        ok &= !unused || fail("Tab without a hint must pass through");
    }
    const auto tabCandidates = view.candidates;
    ok &= tabCandidates.size() >= 2 || fail("Tab test requires at least two candidates");
    view = viewFrom(kotoha_session_prev_candidate(session));
    for (size_t i = 0; i < 2 * tabCandidates.size(); ++i) {
        view = viewFrom(kotoha_session_tab_complete(session));
        ok &= view.showsCandidatePopup() && view.candidates == tabCandidates &&
                  view.displayText == tabCandidates[i % tabCandidates.size()] ||
              fail("Tab did not select the next candidate: " + view.displayText);
    }
    if (tabCandidates.size() >= 2) {
        view = viewFrom(kotoha_session_prev_candidate(session));
        ok &= view.displayText == tabCandidates[tabCandidates.size() - 2] ||
              fail("Reverse Tab did not select the previous candidate: " + view.displayText);
        view = viewFrom(kotoha_session_tab_complete(session));
        view = viewFrom(kotoha_session_tab_complete(session));
        ok &= view.displayText == tabCandidates.front() ||
              fail("Tab did not wrap to the first candidate: " + view.displayText);
        ok &= commitText(kotoha_session_commit(session)) == view.displayText ||
              fail("Tab-selected candidate did not commit");
        view = viewFrom(kotoha_session_reload_config(session));
        ok &= view.mode == "Direct" && !view.showsCandidatePopup() ||
              fail("commit left the candidate popup open");
    }

    // The default style provides inline conversion and offers alternatives on request.
    unsetenv("KOTOHA_COMPOSITION_STYLE");
    KotohaEngine *liveEngine = kotoha_engine_new(path.c_str(), &error);
    if (!liveEngine) {
        std::string message = error ? error : "unknown";
        kotoha_string_free(error);
        kotoha_session_free(session);
        kotoha_engine_free(engine);
        return fail("live kotoha_engine_new: " + message) ? 0 : 1;
    }
    KotohaSession *liveSession = kotoha_session_new(liveEngine);
    if (!liveSession) {
        kotoha_engine_free(liveEngine);
        kotoha_session_free(session);
        kotoha_engine_free(engine);
        return fail("live kotoha_session_new returned null") ? 0 : 1;
    }
    view = typeAscii(liveSession, "kyou");
    ok &= view.displayText == "きょう" ||
          fail("default live preedit is not きょう: " + view.displayText);
    ok &= std::find(view.candidates.begin(), view.candidates.end(), "今日") !=
              view.candidates.end() ||
          fail("default live suggestions do not contain 今日");
    ok &= view.showsCandidatePopup() || fail("default live conversion did not open the popup");
    if (!view.candidates.empty()) {
        const auto lastCandidate = view.candidates.back();
        view = viewFrom(kotoha_session_prev_candidate(liveSession));
        ok &= view.showsCandidatePopup() && view.displayText == lastCandidate ||
              fail("Shift+Tab did not open the popup on the last candidate");
    }
    view = viewFrom(kotoha_session_reset(liveSession));
    ok &= view.mode == "Direct" && !view.showsCandidatePopup() ||
          fail("reset left the candidate popup open");
    view = typeAscii(liveSession, "ohayou");
    ok &= view.tabCompletion == "おはようございます" || fail("missing Tab hint");
    view = viewFrom(kotoha_session_tab_complete(liveSession));
    ok &= view.mode == "Selecting" && view.displayText == "おはようございます" &&
              view.tabCompletion.empty() || fail("Tab did not adopt the hint");
    view = viewFrom(kotoha_session_escape(liveSession));
    ok &= view.mode == "LiveComposing" && view.reading == "おはよう" &&
              view.displayText == "おはよう" ||
          fail("Escape did not restore the typed reading");
    {
        FfiString rejected(kotoha_session_tab_complete(liveSession), &kotoha_string_free);
        ok &= !rejected || fail("Escape re-offered the rejected completion");
    }
    view = viewFrom(kotoha_session_backspace(liveSession));
    view = typeAscii(liveSession, "u");
    ok &= view.tabCompletion == "おはようございます" ||
          fail("editing did not restore the explicit Tab hint");
    view = viewFrom(kotoha_session_tab_complete(liveSession));
    ok &= commitText(kotoha_session_commit(liveSession)) == "おはようございます" ||
          fail("Tab completion did not commit");
    view = typeAscii(liveSession, "yoroshi");
    const auto livePrediction = std::find(view.candidates.begin(), view.candidates.end(),
                                          "よろしくお願いします");
    ok &= livePrediction != view.candidates.end() ||
          fail("opt-in live predictive sentence completion is missing");
    if (livePrediction != view.candidates.end()) {
        const size_t predictionIndex =
            static_cast<size_t>(livePrediction - view.candidates.begin());
        view = viewFrom(kotoha_session_select_candidate(liveSession, predictionIndex));
        ok &= view.mode == "Selecting" || fail("default live prediction did not enter Selecting");
        ok &= view.displayText == "よろしくお願いします" ||
              fail("default live prediction display mismatch: " + view.displayText);
        const std::string predictionCommit = commitText(kotoha_session_commit(liveSession));
        ok &= predictionCommit == "よろしくお願いします" ||
              fail("default live prediction commit mismatch: " + predictionCommit);
    }
    kotoha_session_free(liveSession);
    kotoha_engine_free(liveEngine);
    setenv("KOTOHA_COMPOSITION_STYLE", "mozc", 1);

    // The cycling test committed きょう. Start with fresh in-memory history
    // so that the dictionary ranking below is independent of that choice.
    kotoha_session_free(session);
    session = kotoha_session_new(engine);
    if (!session) {
        kotoha_engine_free(engine);
        return fail("could not reset session history") ? 0 : 1;
    }

    // Async neural split: the fixture engine has no model, so the split must
    // report that instead of handing a request to a worker.
    view = viewFrom(kotoha_session_reset(session));
    view = typeAscii(session, "kyou");
    ok &= !kotoha_engine_has_neural(engine) || fail("engine reports a model it never loaded");
    {
        FfiString request(kotoha_session_prepare_neural(session), &kotoha_string_free);
        ok &= !request || fail("prepare_neural produced a request without a model");
    }

    view = viewFrom(kotoha_session_convert_fast(session));
    ok &= view.showsCandidatePopup() || fail("convert_fast did not open the candidate popup");
    ok &= view.displayText == "今日" || fail("convert_fast display is not 今日: " + view.displayText);

    {
        FfiString stale(kotoha_session_apply_neural(session, 424242, "よみ"), &kotoha_string_free);
        ok &= !stale || fail("apply_neural returned a view for an unrequested result");
    }

    // Mozc-style Escape: back to the preedit first, clear only on the second.
    view = viewFrom(kotoha_session_escape(session));
    ok &= view.mode == "LiveComposing" && view.showsCandidatePopup() ||
          fail("Escape did not return to live composition with live candidates");
    ok &= view.displayText == "きょう" || fail("Escape dropped the typed text: " + view.displayText);
    view = viewFrom(kotoha_session_escape(session));
    ok &= view.mode == "Direct" || fail("the second Escape did not clear the composition");
    {
        FfiString empty(kotoha_session_apply_neural(session, 0, ""), &kotoha_string_free);
        ok &= !empty || fail("apply_neural returned a view for an empty result");
    }

    // Worker replies use the full unsigned range for request IDs.
    kotoha::JsonValue result;
    const bool parsed = kotoha::parseJson(R"({"revision":18446744073709551615})", result);
    const auto *revision = parsed ? result.get("revision") : nullptr;
    const auto *id = revision ? revision->unsignedInteger() : nullptr;
    ok &= (id && *id == UINT64_MAX) || fail("request ID lost precision in JSON");

    {
        FfiString dict(kotoha_default_dict_path(), &kotoha_string_free);
        ok &= static_cast<bool>(dict) || fail("kotoha_default_dict_path returned null");
        if (dict) {
            const std::string resolved = dict.get();
            const bool absolute = !resolved.empty() && resolved.front() == '/';
            const bool named = resolved.size() > 10 &&
                               resolved.compare(resolved.size() - 10, 10, "mozc.kdict") == 0;
            ok &= (absolute && named) ||
                  fail("default dictionary is not an absolute mozc.kdict path: " + resolved);
        }
    }

    // Additive live-reload ABI: a forced reload adopts runtime preferences
    // from config.json and the frontend parser preserves their safe defaults.
    {
        FfiString configPath(kotoha_default_config_path(), &kotoha_string_free);
        ok &= static_cast<bool>(configPath) || fail("kotoha_default_config_path returned null");
        if (configPath) {
            ok &= std::string(configPath.get()) == configFile ||
                  fail("unexpected default config path: " + std::string(configPath.get()));
            {
                std::ofstream out(configPath.get());
                out << R"({
                    "auto_fetch_ai_models": false,
                    "model_path": "test_ffi_bridge.config.json/missing.gguf",
                    "auto_commit_on_candidate_pick": false,
                    "auto_commit_on_sentence_end": false,
                    "auto_commit_on_focus_out": false,
                    "shift_space_fullwidth": false,
                    "max_candidates": 12
                })";
            }
            view = viewFrom(kotoha_session_reload_config(session));
            ok &= view.valid || fail("reload_config did not return a valid session view");
            ok &= !view.autoCommitOnCandidatePick ||
                  fail("reload_config did not adopt auto_commit_on_candidate_pick=false");
            ok &= !view.autoCommitOnSentenceEnd ||
                  fail("reload_config did not adopt auto_commit_on_sentence_end=false");
            ok &= !view.autoCommitOnFocusOut ||
                  fail("reload_config did not adopt auto_commit_on_focus_out=false");
            ok &= !view.shiftSpaceFullwidth ||
                  fail("reload_config did not adopt shift_space_fullwidth=false");
            ok &= view.maxCandidates == 12 ||
                  fail("reload_config did not adopt max_candidates=12");
            std::remove(configPath.get());
        }
    }

    // 、 and 。 commit the sentence the moment they are typed. The frontend used
    // to wait for the next key, which left 今日は、 sitting in the preedit when
    // the user paused or pressed Enter.
    {
        auto typedWith = [&](const std::string &prefix, uint8_t ascii,
                             kotoha::SessionViewData *out) {
            kotoha_session_reset(session);
            if (!prefix.empty()) {
                typeAscii(session, prefix);
            }
            FfiString json(kotoha_session_key_ascii(session, ascii), &kotoha_string_free);
            *out = json ? kotoha::parseSessionView(json.get()) : kotoha::SessionViewData{};
            return kotoha::shouldAutoCommitOnPunctuation(*out, ascii);
        };

        kotoha::SessionViewData typed;
        ok &= typedWith("kyouha", ',', &typed) || fail("、 did not auto-commit: " + typed.displayText);
        ok &= typed.displayText == "きょうは、" || fail("、 did not stay in the reading: " + typed.displayText);
        ok &= typedWith("kyouha", '.', &typed) || fail("。 did not auto-commit: " + typed.displayText);
        ok &= typed.displayText == "きょうは。" || fail("。 did not stay in the reading: " + typed.displayText);
        ok &= (typedWith("", ',', &typed) && typed.displayText == "、") ||
              fail("a standalone 、 does not auto-commit");
        ok &= (typedWith("", '.', &typed) && typed.displayText == "。") ||
              fail("a standalone 。 does not auto-commit");
        ok &= typedWith("tenkidesu", '.', &typed) && typedWith("imeeji", '.', &typed) ||
              fail("a Japanese sentence end does not auto-commit");
        // z, and z. are not sentence terminals: they keep composing.
        ok &= !typedWith("z", '.', &typed) && typed.displayText == "…" ||
              fail("z. committed a vertical ellipsis: " + typed.displayText);
        ok &= !typedWith("z", ',', &typed) ||
              fail("z, committed a Japanese quotation mark: " + typed.displayText);
        // Numbers keep their punctuation until the figure is finished.
        ok &= !typedWith("3", '.', &typed) || fail("3. auto-committed a decimal point");
        ok &= typed.displayText == "3。" || fail("3. is not 3。: " + typed.displayText);
        ok &= kotoha::numericTerminalContinuation(typed.displayText) ||
              fail("3。 is not protected on the next-key fallback");
        ok &= !typedWith("1", ',', &typed) || fail("1, auto-committed a thousands separator");
        // Pure-ASCII identifiers keep their punctuation.
        ok &= !typedWith("v1", '.', &typed) || fail("v1. auto-committed an identifier");
        ok &= !typedWith("github", '.', &typed) || fail("github. auto-committed a domain");
        ok &= typed.displayText == "github." || fail("github. is not github.: " + typed.displayText);

        // The commit the frontend performs at that moment carries the terminal
        // instead of dropping it from the sentence.
        typedWith("kyouha", ',', &typed);
        ok &= commitText(kotoha_session_commit(session)) == "きょうは、" ||
              fail("、 commit dropped the punctuation");

        // 3.14 and 1,000 survive: the digit extends the number instead of the
        // punctuation splitting it.
        kotoha_session_reset(session);
        typeAscii(session, "3");
        kotoha::SessionViewData decimal;
        for (const char ch : std::string(".14")) {
            FfiString json(kotoha_session_key_ascii(session, static_cast<uint8_t>(ch)),
                           &kotoha_string_free);
            decimal = json ? kotoha::parseSessionView(json.get()) : kotoha::SessionViewData{};
        }
        ok &= decimal.displayText == "3.14" || fail("3.14 lost its fraction: " + decimal.displayText);
        kotoha_session_reset(session);
        typeAscii(session, "1");
        for (const char ch : std::string(",000")) {
            FfiString json(kotoha_session_key_ascii(session, static_cast<uint8_t>(ch)),
                           &kotoha_string_free);
            decimal = json ? kotoha::parseSessionView(json.get()) : kotoha::SessionViewData{};
        }
        ok &= decimal.displayText == "1,000" || fail("1,000 lost its separator: " + decimal.displayText);

        // Japanese mixed with ASCII still ends a sentence even though the
        // reading finishes with a Latin letter.
        kotoha::SessionViewData mixed;
        mixed.valid = true;
        mixed.displayText = "APIのURL。";
        ok &= kotoha::shouldAutoCommitOnPunctuation(mixed, '.') ||
              fail("APIのURL。 did not auto-commit");
        mixed.pendingRomaji = "k";
        ok &= !kotoha::shouldAutoCommitOnPunctuation(mixed, '.') ||
              fail("a half-typed syllable auto-committed");
        mixed.pendingRomaji.clear();
        mixed.passthrough = true;
        ok &= !kotoha::shouldAutoCommitOnPunctuation(mixed, '.') ||
              fail("a passthrough focus auto-committed");
        mixed.passthrough = false;
        ok &= !kotoha::shouldAutoCommitOnPunctuation(mixed, '!') ||
              fail("a key that yields no terminal auto-committed");
        kotoha::SessionViewData direct;
        direct.valid = true;
        ok &= !kotoha::shouldAutoCommitOnPunctuation(direct, '.') ||
              fail("an empty preedit auto-committed");

        // Numeric continuation only applies when the next key is an ASCII digit.
        ok &= kotoha::numericTerminalContinuation("3。", '1') ||
              fail("digit after 3。 did not continue the numeric literal");
        ok &= !kotoha::numericTerminalContinuation("3。", 'k') ||
              fail("non-digit after 3。 stayed in numeric continuation");
        ok &= kotoha::numericTerminalContinuation("1、", '0') ||
              fail("digit after 1、 did not continue the numeric literal");
        ok &= !kotoha::numericTerminalContinuation("1、", 'a') ||
              fail("non-digit after 1、 stayed in numeric continuation");

        // Caret before the end must not trigger sentence-end auto-commit.
        ok &= !kotoha::cursorAtEnd("か！", 0) ||
              fail("cursorAtEnd treated Home caret as end of composition");
        ok &= kotoha::cursorAtEnd("か！", 2) && kotoha::cursorAtEnd("か！", -1) ||
              fail("cursorAtEnd rejected end caret");
        kotoha::SessionViewData midCaret;
        midCaret.valid = true;
        midCaret.displayText = "きょうは。";
        midCaret.cursorChar = 0;
        ok &= !kotoha::shouldAutoCommitOnPunctuation(midCaret, '.') ||
              fail("punctuation auto-committed while caret was not at the end");

        // Tab completion hint avoids repeating the displayed prefix.
        ok &= kotoha::formatTabCompletionHint("おはよう", "おはようございます") ==
                  "Tab \xE2\x86\x92 \xE2\x80\xA6ございます" ||
              fail("tab completion hint did not shorten matching prefix");
        ok &= kotoha::formatTabCompletionHint("きょう", "今日は晴れ") ==
                  "Tab \xE2\x86\x92 今日は晴れ" ||
              fail("tab completion hint did not preserve non-prefix completion");
        ok &= kotoha::formatTabCompletionHint("おはよう", "").empty() ||
              fail("empty tab completion produced a hint");
    }

    kotoha_session_set_context(session, "test-app", "secret", true);
    view = typeAscii(session, "x");
    ok &= view.passthrough || fail("password field did not request passthrough");
    ok &= view.displayText.empty() || fail("password field retained composing text");
    ok &= !kotoha_session_is_composing(session) || fail("password session still composing");

    kotoha_session_free(session);
    kotoha_engine_free(engine);
    if (!ok) {
        return 1;
    }
    std::cout << "ffi bridge ok\n";
    return 0;
}
