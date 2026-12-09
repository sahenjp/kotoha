#include <atomic>
#include <new>

#include <msctf.h>
#include <objbase.h>
#include <windows.h>

#include "guid.h"
#include "text_service.h"

namespace {

HINSTANCE g_instance = nullptr;
std::atomic<long> g_moduleRefs = 0;

class KotohaClassFactory final : public IClassFactory {
public:
    KotohaClassFactory() { kotoha::moduleAddRef(); }

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void **object) override {
        if (!object) {
            return E_INVALIDARG;
        }
        if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_IClassFactory)) {
            *object = static_cast<IClassFactory *>(this);
            AddRef();
            return S_OK;
        }
        *object = nullptr;
        return E_NOINTERFACE;
    }

    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }

    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG refs = --refs_;
        if (refs == 0) {
            delete this;
        }
        return refs;
    }

    HRESULT STDMETHODCALLTYPE CreateInstance(IUnknown *outer, REFIID riid,
                                             void **object) override {
        if (!object) {
            return E_INVALIDARG;
        }
        *object = nullptr;
        if (outer) {
            return CLASS_E_NOAGGREGATION;
        }
        auto *service = new (std::nothrow) kotoha::KotohaTextService();
        if (!service) {
            return E_OUTOFMEMORY;
        }
        const HRESULT result = service->QueryInterface(riid, object);
        service->Release();
        return result;
    }

    HRESULT STDMETHODCALLTYPE LockServer(BOOL lock) override {
        if (lock) {
            kotoha::moduleAddRef();
        } else {
            kotoha::moduleRelease();
        }
        return S_OK;
    }

private:
    ~KotohaClassFactory() { kotoha::moduleRelease(); }

    std::atomic<long> refs_{1};
};

std::wstring guidString(REFGUID guid) {
    LPOLESTR text = nullptr;
    if (FAILED(StringFromCLSID(guid, &text)) || !text) {
        return {};
    }
    std::wstring out(text);
    CoTaskMemFree(text);
    return out;
}

bool writeComServerRegistration(HINSTANCE instance) {
    const std::wstring clsid = guidString(kotoha::CLSID_KotohaTextService);
    if (clsid.empty()) {
        return false;
    }
    wchar_t path[MAX_PATH]{};
    if (!GetModuleFileNameW(instance, path, ARRAYSIZE(path))) {
        return false;
    }

    const std::wstring serviceKey = L"CLSID\\" + clsid;
    HKEY key = nullptr;
    if (RegCreateKeyExW(HKEY_CLASSES_ROOT, serviceKey.c_str(), 0, nullptr, 0, KEY_WRITE,
                        nullptr, &key, nullptr) != ERROR_SUCCESS) {
        return false;
    }
    RegSetValueExW(key, nullptr, 0, REG_SZ,
                   reinterpret_cast<const BYTE *>(kotoha::kDisplayName),
                   static_cast<DWORD>((wcslen(kotoha::kDisplayName) + 1) * sizeof(wchar_t)));
    RegCloseKey(key);

    const std::wstring serverKey = serviceKey + L"\\InprocServer32";
    if (RegCreateKeyExW(HKEY_CLASSES_ROOT, serverKey.c_str(), 0, nullptr, 0, KEY_WRITE,
                        nullptr, &key, nullptr) != ERROR_SUCCESS) {
        return false;
    }
    RegSetValueExW(key, nullptr, 0, REG_SZ, reinterpret_cast<const BYTE *>(path),
                   static_cast<DWORD>((wcslen(path) + 1) * sizeof(wchar_t)));
    constexpr wchar_t threadingModel[] = L"Apartment";
    RegSetValueExW(key, L"ThreadingModel", 0, REG_SZ,
                   reinterpret_cast<const BYTE *>(threadingModel),
                   static_cast<DWORD>((wcslen(threadingModel) + 1) * sizeof(wchar_t)));
    RegCloseKey(key);
    return true;
}

void removeComServerRegistration() {
    const std::wstring clsid = guidString(kotoha::CLSID_KotohaTextService);
    if (!clsid.empty()) {
        RegDeleteTreeW(HKEY_CLASSES_ROOT, (L"CLSID\\" + clsid).c_str());
    }
}

HRESULT forEachCategory(bool registerCategories) {
    ITfCategoryMgr *categories = nullptr;
    HRESULT result = CoCreateInstance(CLSID_TF_CategoryMgr, nullptr, CLSCTX_INPROC_SERVER,
                                      IID_ITfCategoryMgr,
                                      reinterpret_cast<void **>(&categories));
    if (FAILED(result) || !categories) {
        return FAILED(result) ? result : E_FAIL;
    }

    const GUID categoryList[] = {
        GUID_TFCAT_TIP_KEYBOARD,
        kotoha::GUID_KOTOHACAT_UIELEMENTENABLED,
        kotoha::GUID_KOTOHACAT_IMMERSIVESUPPORT,
        kotoha::GUID_KOTOHACAT_SYSTRAYSUPPORT,
    };
    result = S_OK;
    for (const GUID &category : categoryList) {
        const HRESULT one = registerCategories
                                ? categories->RegisterCategory(
                                      kotoha::CLSID_KotohaTextService, category,
                                      kotoha::CLSID_KotohaTextService)
                                : categories->UnregisterCategory(
                                      kotoha::CLSID_KotohaTextService, category,
                                      kotoha::CLSID_KotohaTextService);
        if (FAILED(one)) {
            result = one;
        }
    }
    categories->Release();
    return result;
}

HRESULT registerTsfProfile(HINSTANCE instance, bool registerProfile) {
    wchar_t path[MAX_PATH]{};
    if (!GetModuleFileNameW(instance, path, ARRAYSIZE(path))) {
        return HRESULT_FROM_WIN32(GetLastError());
    }

    ITfInputProcessorProfileMgr *profiles = nullptr;
    HRESULT result = CoCreateInstance(CLSID_TF_InputProcessorProfiles, nullptr,
                                      CLSCTX_INPROC_SERVER, IID_ITfInputProcessorProfileMgr,
                                      reinterpret_cast<void **>(&profiles));
    if (FAILED(result) || !profiles) {
        return FAILED(result) ? result : E_FAIL;
    }

    if (registerProfile) {
        result = profiles->RegisterProfile(
            kotoha::CLSID_KotohaTextService, kotoha::KotohaJapaneseLangid,
            kotoha::GUID_KotohaJapaneseProfile, kotoha::kProfileDescription,
            static_cast<ULONG>(wcslen(kotoha::kProfileDescription)), path,
            static_cast<ULONG>(wcslen(path)), 0, nullptr, 0, TRUE, 0);
    } else {
        result = profiles->UnregisterProfile(kotoha::CLSID_KotohaTextService,
                                             kotoha::KotohaJapaneseLangid,
                                             kotoha::GUID_KotohaJapaneseProfile, 0);
    }
    profiles->Release();
    return result;
}

} // namespace

namespace kotoha {
void moduleAddRef() { ++g_moduleRefs; }
void moduleRelease() { --g_moduleRefs; }
} // namespace kotoha

BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, void *) {
    if (reason == DLL_PROCESS_ATTACH) {
        g_instance = instance;
        DisableThreadLibraryCalls(instance);
    }
    return TRUE;
}

extern "C" HRESULT WINAPI DllGetClassObject(REFCLSID clsid, REFIID riid, void **object) {
    if (!object) {
        return E_INVALIDARG;
    }
    *object = nullptr;
    if (!IsEqualCLSID(clsid, kotoha::CLSID_KotohaTextService)) {
        return CLASS_E_CLASSNOTAVAILABLE;
    }
    auto *factory = new (std::nothrow) KotohaClassFactory();
    if (!factory) {
        return E_OUTOFMEMORY;
    }
    const HRESULT result = factory->QueryInterface(riid, object);
    factory->Release();
    return result;
}

extern "C" HRESULT WINAPI DllCanUnloadNow() {
    return g_moduleRefs.load() == 0 ? S_OK : S_FALSE;
}

extern "C" HRESULT WINAPI DllRegisterServer() {
    const HRESULT com = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    if (FAILED(com)) {
        return com;
    }
    HRESULT result = writeComServerRegistration(g_instance) ? S_OK : E_FAIL;
    if (SUCCEEDED(result)) {
        result = registerTsfProfile(g_instance, true);
    }
    if (SUCCEEDED(result)) {
        result = forEachCategory(true);
    }
    if (FAILED(result)) {
        forEachCategory(false);
        registerTsfProfile(g_instance, false);
        removeComServerRegistration();
    }
    CoUninitialize();
    return result;
}

extern "C" HRESULT WINAPI DllUnregisterServer() {
    const HRESULT com = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    if (FAILED(com)) {
        return com;
    }
    HRESULT result = forEachCategory(false);
    const HRESULT profile = registerTsfProfile(g_instance, false);
    if (SUCCEEDED(result)) {
        result = profile;
    }
    removeComServerRegistration();
    CoUninitialize();
    return result;
}
