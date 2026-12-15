#pragma once

#include <ctffunc.h>
#include <msctf.h>
#include <oleauto.h>
#include <windows.h>

#include "settings_launcher.h"

#ifndef __ITfFnConfigure_INTERFACE_DEFINED__
#define __ITfFnConfigure_INTERFACE_DEFINED__
inline constexpr IID IID_ITfFnConfigure = {
    0x88f567c6, 0x1757, 0x49f8,
    {0xa1, 0xb2, 0x89, 0x23, 0x4c, 0x1e, 0xef, 0xf9}};

class ITfFnConfigure : public ITfFunction {
public:
    virtual HRESULT STDMETHODCALLTYPE Show(HWND hwndParent, LANGID langid,
                                           REFGUID rguidProfile) = 0;
};
#endif

namespace kotoha {

// Method implementations for ITfFnConfigure. The text service inherits this
// small mixin so the legacy Text Services control panel can open the same
// native settings executable as the tray menu.
class ConfigureMixin : public ITfFnConfigure {
public:
    HRESULT STDMETHODCALLTYPE GetDisplayName(BSTR *name) override {
        if (!name) {
            return E_INVALIDARG;
        }
        *name = SysAllocString(L"Kotoha Settings");
        return *name ? S_OK : E_OUTOFMEMORY;
    }

    HRESULT STDMETHODCALLTYPE Show(HWND hwndParent, LANGID langid,
                                   REFGUID rguidProfile) override {
        (void)hwndParent;
        (void)langid;
        (void)rguidProfile;
        return launchKotohaSettings();
    }
};

} // namespace kotoha
