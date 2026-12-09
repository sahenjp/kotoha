#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

#include <windows.h>
#include <shellapi.h>

namespace {

constexpr std::string_view kDefaultConfig = R"json({
  "dict_path": "~/kotoha/mozc.kdict",
  "model_path": null,
  "prompt_format": "auto",
  "ngl": 99,
  "threads": 4,
  "enable_neural": false,
  "enable_clipboard_rag": false,
  "history_db_path": null,
  "composition_style": "live"
}
)json";

std::filesystem::path configPath() {
    const wchar_t *appdata = _wgetenv(L"APPDATA");
    if (!appdata || !*appdata) {
        throw std::runtime_error("APPDATA is not set");
    }
    return std::filesystem::path(appdata) / L"kotoha" / L"config.json";
}

} // namespace

int run(int argc, wchar_t **argv) {
    try {
        const std::filesystem::path path = configPath();
        if (argc > 1 && std::wstring_view(argv[1]) == L"--print-path") {
            std::wcout << path.native() << L'\n';
            return 0;
        }

        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            throw std::runtime_error("failed to create the configuration directory");
        }
        if (!std::filesystem::exists(path, ec)) {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            if (!out) {
                throw std::runtime_error("failed to create config.json");
            }
            out << kDefaultConfig;
        }

        if (argc <= 1 || std::wstring_view(argv[1]) == L"--open") {
            const HINSTANCE result = ShellExecuteW(nullptr, L"open", L"notepad.exe",
                                                   path.c_str(), nullptr, SW_SHOWNORMAL);
            if (reinterpret_cast<INT_PTR>(result) <= 32) {
                throw std::runtime_error("failed to open config.json in Notepad");
            }
        }
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "kotoha-settings: " << error.what() << '\n';
        return 1;
    }
}

int main() {
    int argc = 0;
    wchar_t **argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv) {
        return run(0, nullptr);
    }
    const int result = run(argc, argv);
    LocalFree(argv);
    return result;
}
