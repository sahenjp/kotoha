#include "tip.h"
#include <stdio.h>

static const GUID categories[] = {
    {0x34745c63, 0xb2f0, 0x4784, {0x8b, 0x67, 0x5e, 0x12, 0xc8, 0x70, 0x1a, 0x31}},
    {0x046b8c80, 0x1647, 0x40f7, {0x9b, 0x21, 0xb9, 0x3b, 0x81, 0xaa, 0xbc, 0x1b}},
    {0x13a016df, 0x560b, 0x46cd, {0x94, 0x7a, 0x4c, 0x3a, 0xf1, 0xe0, 0xe3, 0x5d}},
    {0x25504fb4, 0x7bab, 0x4bc1, {0x9c, 0x69, 0xcf, 0x81, 0x89, 0x0f, 0x0e, 0xf5}},
    {0x49d2f9cf, 0x1f5e, 0x11d7, {0xa6, 0xd3, 0, 6, 0x5b, 0x84, 0x43, 0x5c}},
    {0xccf05dd7, 0x4a87, 0x11d7, {0xa6, 0xe2, 0, 6, 0x5b, 0x84, 0x43, 0x5c}},
    {0x364215d9, 0x75bc, 0x11d7, {0xa6, 0xef, 0, 6, 0x5b, 0x84, 0x43, 0x5c}}};

static HRESULT registry(bool add, WCHAR *path) {
    WCHAR key[128], id[40];
    if (!StringFromGUID2(&clsid, id, 40))
        return E_FAIL;
    swprintf(key, 128, L"Software\\Classes\\CLSID\\%ls", id);
    if (!add) {
        LONG err = RegDeleteTreeW(HKEY_LOCAL_MACHINE, key);
        return err == ERROR_FILE_NOT_FOUND ? S_OK : HRESULT_FROM_WIN32(err);
    }
    DWORD n = GetModuleFileNameW(module, path, MAX_PATH);
    if (!n || n >= MAX_PATH)
        return E_FAIL;
    LONG err = RegSetKeyValueW(HKEY_LOCAL_MACHINE, key, NULL, REG_SZ, KT_NAME, sizeof(KT_NAME));
    wcscat(key, L"\\InprocServer32");
    if (!err)
        err = RegSetKeyValueW(HKEY_LOCAL_MACHINE, key, NULL, REG_SZ, path, (n + 1) * sizeof(WCHAR));
    if (!err)
        err = RegSetKeyValueW(HKEY_LOCAL_MACHINE, key, L"ThreadingModel", REG_SZ, L"Apartment",
                              sizeof(L"Apartment"));
    return HRESULT_FROM_WIN32(err);
}

static HRESULT registration(bool add) {
    HRESULT init = CoInitializeEx(NULL, COINIT_APARTMENTTHREADED);
    if (FAILED(init) && init != RPC_E_CHANGED_MODE)
        return init;
    WCHAR path[MAX_PATH];
    HRESULT result = add ? registry(true, path) : S_OK;
    ITfInputProcessorProfileMgr *m = NULL;
    HRESULT hr = CoCreateInstance(&CLSID_TF_InputProcessorProfiles, NULL, CLSCTX_INPROC_SERVER,
                                  &IID_ITfInputProcessorProfileMgr, (void **)&m);
    if (SUCCEEDED(hr) && m) {
        if (add && SUCCEEDED(result))
            hr = ITfInputProcessorProfileMgr_RegisterProfile(m, &clsid, KT_LANG, &profile, KT_NAME,
                                                             ARRAYSIZE(KT_NAME) - 1, path,
                                                             wcslen(path), 0, NULL, 0, TRUE, 0);
        else if (!add)
            hr = ITfInputProcessorProfileMgr_UnregisterProfile(m, &clsid, KT_LANG, &profile, 0);
        ITfInputProcessorProfileMgr_Release(m);
    }
    if (FAILED(hr))
        result = hr;
    ITfCategoryMgr *cat = NULL;
    hr = CoCreateInstance(&CLSID_TF_CategoryMgr, NULL, CLSCTX_INPROC_SERVER, &IID_ITfCategoryMgr,
                          (void **)&cat);
    if (SUCCEEDED(hr) && cat) {
        for (unsigned i = 0; i < ARRAYSIZE(categories); i++) {
            if (add && FAILED(result))
                break;
            hr = add ? ITfCategoryMgr_RegisterCategory(cat, &clsid, &categories[i], &clsid)
                     : ITfCategoryMgr_UnregisterCategory(cat, &clsid, &categories[i], &clsid);
            if (FAILED(hr))
                result = hr;
        }
        ITfCategoryMgr_Release(cat);
    }
    if (FAILED(hr))
        result = hr;
    if (!add) {
        hr = registry(false, NULL);
        if (FAILED(hr))
            result = hr;
    }
    if (SUCCEEDED(init))
        CoUninitialize();
    return result;
}

HRESULT CALL DllRegisterServer(void) {
    HRESULT hr = registration(true);
    if (FAILED(hr))
        registration(false);
    return hr;
}

HRESULT CALL DllUnregisterServer(void) {
    return registration(false);
}
