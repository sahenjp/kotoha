cmake_minimum_required(VERSION 3.24)
project(kotoha_tsf LANGUAGES CXX)

if(NOT WIN32)
  message(FATAL_ERROR "kotoha_tsf is a Windows-only TSF text service")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(kotoha_tsf SHARED
  src/candidate_window.cpp
  src/dllmain.cpp
  src/text_service.cpp
  src/kotoha_tsf.def
)

option(KOTOHA_BUILD_SETTINGS_FALLBACK "Build minimal C++ settings launcher fallback" OFF)
if(KOTOHA_BUILD_SETTINGS_FALLBACK)
  add_executable(kotoha_settings src/settings_tool.cpp)
  set_target_properties(kotoha_settings PROPERTIES OUTPUT_NAME kotoha-settings)
  target_link_libraries(kotoha_settings PRIVATE shell32)
  target_compile_definitions(kotoha_settings PRIVATE UNICODE _UNICODE WIN32_LEAN_AND_MEAN NOMINMAX _WIN32_WINNT=0x0A00 WINVER=0x0A00)
  if(MSVC)
    target_compile_options(kotoha_settings PRIVATE /std:c++20 /W4 /permissive- /O2 /utf-8)
  else()
    target_compile_options(kotoha_settings PRIVATE -std=c++20 -Wall -Wextra -Wpedantic -O2)
    target_link_options(kotoha_settings PRIVATE -Wl,--gc-sections -s)
  endif()
endif()

target_compile_definitions(kotoha_tsf PRIVATE
  UNICODE
  _UNICODE
  WIN32_LEAN_AND_MEAN
  NOMINMAX
  _WIN32_WINNT=0x0A00
  WINVER=0x0A00
)

target_include_directories(kotoha_tsf PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/../../crates/kotoha-ffi/include
  ${CMAKE_CURRENT_SOURCE_DIR}/../../frontends/fcitx5/src
)

if(MSVC)
  set_target_properties(kotoha_tsf PROPERTIES
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  if(KOTOHA_BUILD_SETTINGS_FALLBACK)
    set_target_properties(kotoha_settings PROPERTIES
      MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  endif()
  target_compile_options(kotoha_tsf PRIVATE /std:c++20 /W4 /permissive- /O2 /GL /utf-8)
  target_link_options(kotoha_tsf PRIVATE /LTCG /OPT:REF /OPT:ICF /INCREMENTAL:NO)
else()
  target_compile_options(kotoha_tsf PRIVATE -std=c++20 -Wall -Wextra -Wpedantic -O2)
  target_link_options(kotoha_tsf PRIVATE -Wl,--gc-sections -s)
endif()

set(KOTOHA_FFI_LIB_DIR "" CACHE PATH "Directory containing the kotoha_ffi import library")
if(NOT KOTOHA_FFI_LIB_DIR)
  message(FATAL_ERROR "Pass -DKOTOHA_FFI_LIB_DIR=<dir> containing kotoha_ffi.dll.lib (MSVC) or libkotoha_ffi.dll.a (MinGW)")
endif()

find_library(KOTOHA_FFI_LIBRARY
  NAMES kotoha_ffi.dll.lib kotoha_ffi libkotoha_ffi.dll.a
  PATHS "${KOTOHA_FFI_LIB_DIR}"
  NO_DEFAULT_PATH
  REQUIRED
)

target_link_libraries(kotoha_tsf PRIVATE
  "${KOTOHA_FFI_LIBRARY}"
  ole32
  oleaut32
  uuid
  advapi32
  dwmapi
  gdi32
  user32
)

# TSF is reached through COM interfaces declared in msctf.h. No C exports
# from msctf.dll are referenced, so no msctf import library is linked.

set_target_properties(kotoha_tsf PROPERTIES
  OUTPUT_NAME kotoha_tsf
  PREFIX ""
)

include(CTest)
if(BUILD_TESTING
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry.cpp"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/candidate_geometry.h")
  add_executable(kotoha_geometry_test tests/geometry.cpp)
  target_include_directories(kotoha_geometry_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
  )
  if(MSVC)
    target_compile_options(kotoha_geometry_test PRIVATE /std:c++20 /W4 /permissive- /O2 /utf-8 /UNDEBUG)
  else()
    target_compile_options(kotoha_geometry_test PRIVATE -std=c++20 -Wall -Wextra -Wpedantic -O2 -UNDEBUG)
  endif()
  add_test(NAME geometry COMMAND kotoha_geometry_test)
endif()
