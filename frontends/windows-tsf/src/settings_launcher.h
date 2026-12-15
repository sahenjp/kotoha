#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <windows.h>

namespace kotoha {

inline HINSTANCE currentModuleInstance() {
    static const wchar_t moduleAnchor = 0;
    HMODULE module = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                               GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&moduleAnchor), &module)) {
        return reinterpret_cast<HINSTANCE>(module);
    }
    return nullptr;
}

inline std::wstring moduleFileName(HINSTANCE instance) {
    if (!instance) {
        instance = currentModuleInstance();
    }
    if (!instance) {
        return {};
    }

    std::vector<wchar_t> buffer(MAX_PATH);
    for (;;) {
        const DWORD length = GetModuleFileNameW(instance, buffer.data(),
                                                static_cast<DWORD>(buffer.size()));
        if (length == 0) {
            return {};
        }
        if (length < buffer.size()) {
            return std::wstring(buffer.data(), length);
        }
        if (buffer.size() >= 32768) {
            return {};
        }
        buffer.resize(buffer.size() * 2);
    }
}

inline std::filesystem::path settingsExecutablePath(HINSTANCE instance = nullptr) {
    const std::wstring modulePath = moduleFileName(instance);
    if (modulePath.empty()) {
        return {};
    }
    return std::filesystem::path(modulePath).parent_path() / L"kotoha-settings.exe";
}

inline HRESULT launchKotohaSettings(HINSTANCE instance = nullptr) noexcept {
    try {
        const std::filesystem::path settings = settingsExecutablePath(instance);
        if (settings.empty()) {
            return HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND);
        }
        const DWORD attributes = GetFileAttributesW(settings.c_str());
        if (attributes == INVALID_FILE_ATTRIBUTES ||
            (attributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
            return HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND);
        }

        const std::wstring application = settings.native();
        const std::filesystem::path parent = settings.parent_path();
        const std::wstring workingDirectory = parent.native();
        std::wstring commandLine = L"\"" + application + L"\"";

        STARTUPINFOW startup{};
        startup.cb = sizeof(startup);
        PROCESS_INFORMATION process{};
        if (!CreateProcessW(application.c_str(), commandLine.data(), nullptr, nullptr, FALSE,
                            CREATE_UNICODE_ENVIRONMENT, nullptr, workingDirectory.c_str(),
                            &startup, &process)) {
            return HRESULT_FROM_WIN32(GetLastError());
        }
        CloseHandle(process.hThread);
        CloseHandle(process.hProcess);
        return S_OK;
    } catch (...) {
        return E_FAIL;
    }
}

} // namespace kotoha
