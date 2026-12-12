#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>

extern "C" {
#include "kotoha.h"
}

#include "json.h"
#include "neural_completion.h"

namespace {
using namespace std::chrono_literals;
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

std::optional<uint64_t> requestRevision(const char *json) {
    kotoha::JsonValue root;
    if (!json || !kotoha::parseJson(json, root)) {
        return std::nullopt;
    }
    const auto *field = root.get("revision");
    const auto *revision = field ? field->unsignedInteger() : nullptr;
    if (!revision) {
        return std::nullopt;
    }
    return *revision;
}

std::optional<std::pair<uint64_t, std::string>> workerResult(const char *json) {
    kotoha::JsonValue root;
    if (!json || !kotoha::parseJson(json, root)) {
        return std::nullopt;
    }
    const auto *revisionField = root.get("revision");
    const auto *revision = revisionField ? revisionField->unsignedInteger() : nullptr;
    const auto *surfaceField = root.get("surface");
    const auto *surface = surfaceField ? surfaceField->string() : nullptr;
    if (!revision || !surface || surface->empty()) {
        return std::nullopt;
    }
    return std::make_pair(*revision, *surface);
}

struct RemoveFileAtExit {
    explicit RemoveFileAtExit(std::string path) : path(std::move(path)) {}
    ~RemoveFileAtExit() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }
    std::string path;
};

std::string argumentOrEnv(int argc, char **argv, int index, const char *envName) {
    if (argc > index && argv[index] && *argv[index]) {
        return argv[index];
    }
    if (const char *value = std::getenv(envName); value && *value) {
        return value;
    }
    return {};
}
} // namespace

int main(int argc, char **argv) {
    std::string dict = argumentOrEnv(argc, argv, 1, "KOTOHA_TEST_KDICT");
    std::string model = argumentOrEnv(argc, argv, 2, "KOTOHA_TEST_GGUF");
    if (model.empty()) {
        if (const char *home = std::getenv("HOME"); home && *home) {
            const auto candidate = std::filesystem::path(home) / "models" /
                                   "kotoha-ultra-310m-v1-s3-Q8_0.gguf";
            if (std::filesystem::is_regular_file(candidate)) {
                model = candidate.string();
            }
        }
    }
    if (dict.empty() || model.empty() || !std::filesystem::is_regular_file(dict) ||
        !std::filesystem::is_regular_file(model)) {
        std::cout << "SKIP neural worker smoke: real dictionary or GGUF is unavailable\n";
        return 0;
    }

    const std::string configFile =
        (std::filesystem::current_path() / "test_neural_worker.config.json").string();
    {
        std::ofstream out(configFile);
        out << R"({
            "auto_fetch_ai_models": false,
            "enable_history": false,
            "enable_clipboard_rag": false,
            "enable_neural": true,
            "ngl": 0,
            "threads": 4
        })";
    }
    RemoveFileAtExit cleanupConfig(configFile);
    setenv("KOTOHA_CONFIG_PATH", configFile.c_str(), 1);
    setenv("KOTOHA_MODEL_PATH", model.c_str(), 1);
    setenv("KOTOHA_NGL", "0", 1);
    setenv("KOTOHA_THREADS", "4", 1);
    setenv("KOTOHA_HISTORY_DB", ":memory:", 1);
    setenv("KOTOHA_COMPOSITION_STYLE", "mozc", 1);

    char *error = nullptr;
    KotohaEngine *engine = kotoha_engine_new(dict.c_str(), &error);
    if (!engine) {
        std::string message = error ? error : "unknown";
        kotoha_string_free(error);
        return fail("kotoha_engine_new with real assets: " + message) ? 0 : 1;
    }
    if (!kotoha_engine_has_neural(engine)) {
        kotoha_engine_free(engine);
        std::cout << "SKIP neural worker smoke: this libkotoha_ffi did not load neural inference\n";
        return 0;
    }
    bool ok = true;

    KotohaSession *session = kotoha_session_new(engine);
    ok &= session != nullptr || fail("kotoha_session_new returned null");
    if (!session) {
        kotoha_engine_free(engine);
        return 1;
    }
    kotoha_session_set_context(session, "neural-worker-smoke", "", false);

    auto view = typeAscii(session, "kyouhaame");
    view = viewFrom(kotoha_session_convert_fast(session));
    ok &= view.valid && view.mode == "Selecting" ||
          fail("convert_fast did not enter selection for the smoke input");
    FfiString request(kotoha_session_prepare_neural(session), &kotoha_string_free);
    ok &= static_cast<bool>(request) || fail("prepare_neural returned null with a real model");
    const auto revision = requestRevision(request ? request.get() : nullptr);
    ok &= revision.has_value() || fail("prepare_neural request had no integer revision");

    auto completion = std::make_shared<kotoha::NeuralCompletion>(revision.value_or(0));
    kotoha::NeuralCompletionResolver resolver;
    resolver.arm(completion);
    std::thread worker([&] {
        const auto started = std::chrono::steady_clock::now();
        FfiString result(kotoha_engine_infer_neural(engine, request.get()), &kotoha_string_free);
        const auto inferenceMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now() - started)
                                     .count();
        const auto parsed = workerResult(result ? result.get() : nullptr);
        if (parsed && parsed->first == completion->revision()) {
            completion->publishReady(parsed->second);
            std::cout << "worker inference ms=" << inferenceMs << " surface=" << parsed->second
                      << '\n';
        } else {
            completion->publishFailed();
        }
    });
    // The join is only test synchronization: it proves the result already
    // exists before commit. No UI callback is run, reproducing the fast-commit
    // race this object is designed to win.
    worker.join();
    ok &= completion->status() == kotoha::NeuralCompletionStatus::Ready ||
          fail("real FFI worker did not publish a matching result");

    kotoha::SessionViewData appliedView;
    int applyCalls = 0;
    const auto applyStarted = std::chrono::steady_clock::now();
    const bool applied = resolver.applyForCommit(
        kotoha::NeuralCommitPolicy::BoundedWait, 15ms,
        [&](uint64_t id, const std::string &surface) {
            ++applyCalls;
            FfiString json(kotoha_session_apply_neural(session, id, surface.c_str()),
                           &kotoha_string_free);
            if (!json) {
                return false;
            }
            appliedView = kotoha::parseSessionView(json.get());
            return appliedView.valid;
        });
    const auto applyMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - applyStarted)
                             .count();
    ok &= applied || fail("commit-side resolver did not adopt the completed FFI worker result");
    ok &= applyCalls == 1 || fail("commit-side resolver did not apply exactly once");
    ok &= applyMs < 100 ||
          fail("completed result adoption was unexpectedly slow: " + std::to_string(applyMs));

    int duplicateCalls = 0;
    ok &= !resolver.applyFromCallback(
              completion, [&](uint64_t, const std::string &) {
                  ++duplicateCalls;
                  return true;
              }) ||
          fail("late main-loop callback applied a consumed worker result twice");
    ok &= duplicateCalls == 0 || fail("duplicate callback reached the FFI");

    const std::string committed = commitText(kotoha_session_commit(session));
    ok &= !committed.empty() || fail("commit after neural adoption was empty");
    ok &= committed == appliedView.displayText ||
          fail("commit text differed from the adopted neural view: " + committed + " vs " +
               appliedView.displayText);
    std::cout << "fast commit apply ms=" << applyMs << " committed=" << committed << '\n';
    kotoha_session_free(session);

    // Explicit candidate selection invalidates the pending request in the FFI;
    // even a numerically matching late result is rejected instead of replacing
    // the user's chosen candidate.
    KotohaSession *selectionSession = kotoha_session_new(engine);
    ok &= selectionSession != nullptr || fail("selection smoke session was null");
    if (selectionSession) {
        kotoha_session_set_context(selectionSession, "neural-worker-smoke", "", false);
        view = typeAscii(selectionSession, "kyouhaame");
        view = viewFrom(kotoha_session_convert_fast(selectionSession));
        FfiString selectionRequest(kotoha_session_prepare_neural(selectionSession),
                                   &kotoha_string_free);
        const auto selectionRevision =
            requestRevision(selectionRequest ? selectionRequest.get() : nullptr);
        ok &= selectionRevision.has_value() ||
              fail("selection smoke did not produce a pending request");
        view = viewFrom(kotoha_session_next_candidate(selectionSession));
        FfiString stale(
            kotoha_session_apply_neural(selectionSession, selectionRevision.value_or(0),
                                        committed.c_str()),
            &kotoha_string_free);
        ok &= !stale || fail("explicit selection accepted a stale worker result");
        kotoha_session_free(selectionSession);
    }

    kotoha_engine_free(engine);
    if (!ok) {
        return 1;
    }
    std::cout << "neural worker smoke ok\n";
    return 0;
}
