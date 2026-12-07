#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>

extern "C" {
#include "kotoha.h"
}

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
    if (kotoha_abi_version() != KOTOHA_FFI_ABI_VERSION) {
        return fail("ABI version mismatch") ? 0 : 1;
    }
    const char *envPath = std::getenv("KOTOHA_TEST_KDICT");
    std::string path = envPath && *envPath ? envPath : (argc > 1 ? argv[1] : "");
    if (path.empty()) {
        return fail("missing test dictionary path") ? 0 : 1;
    }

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
    ok &= view.displayText == "今日" || fail("live conversion display is not 今日: " + view.displayText);

    view = viewFrom(kotoha_session_convert(session));
    ok &= view.mode == "Selecting" || fail("convert did not enter Selecting");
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
