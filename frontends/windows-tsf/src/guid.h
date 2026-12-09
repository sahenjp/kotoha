#pragma once

#include <guiddef.h>
#include <msctf.h>

#include <windows.h>

namespace kotoha {

// Stable Kotoha TSF registration identities. Do not change either value after
// release: Windows stores them in the user input-profile configuration.
inline constexpr GUID CLSID_KotohaTextService = {
    0x7a1e6a01, 0x8c5b, 0x4f2a,
    {0x9e, 0x2b, 0x5b, 0x0d, 0x46, 0xc1, 0xa0, 0x01}};
inline constexpr GUID GUID_KotohaJapaneseProfile = {
    0x6f2b7d52, 0x36e0, 0x4b4f,
    {0x91, 0x8d, 0x21, 0x9d, 0x7f, 0xcd, 0x2a, 0x11}};

inline constexpr LANGID KotohaJapaneseLangid =
    MAKELANGID(LANG_JAPANESE, SUBLANG_DEFAULT); // 0x0411
inline constexpr wchar_t kDisplayName[] = L"Kotoha";
inline constexpr wchar_t kProfileDescription[] = L"Kotoha (ことは)";

} // namespace kotoha

namespace kotoha {

// Windows 8+ capability categories. They are copied here so the registration
// code does not depend on the newest SDK minor version.
inline constexpr GUID GUID_KOTOHACAT_IMMERSIVESUPPORT = {
    0x13a016df, 0x560b, 0x46cd, {0x94, 0x7a, 0x4c, 0x3a, 0xf1, 0xe0, 0xe3, 0x5d}};
inline constexpr GUID GUID_KOTOHACAT_SYSTRAYSUPPORT = {
    0x25504fb4, 0x7bab, 0x4bc1, {0x9c, 0x69, 0xcf, 0x81, 0x89, 0x0f, 0x0e, 0xf5}};
inline constexpr GUID GUID_KOTOHACAT_UIELEMENTENABLED = {
    0x49d2f9cf, 0x1f5e, 0x11d7, {0xa6, 0xd3, 0x00, 0x06, 0x5b, 0x84, 0x43, 0x5c}};

} // namespace kotoha
