cmake_minimum_required(VERSION 3.22)
project(kotoha-fcitx5 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Fcitx5Core REQUIRED)
find_package(Threads REQUIRED)
include(CTest)
include(GNUInstallDirs)

set(KOTOHA_FFI_LIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../target/release" CACHE PATH
    "Directory containing libkotoha_ffi.so and kotoha_ffi_testgen")
set(KOTOHA_FFI_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../crates/kotoha-ffi/include")
find_library(KOTOHA_FFI_LIBRARY NAMES kotoha_ffi
    PATHS "${KOTOHA_FFI_LIB_DIR}" NO_DEFAULT_PATH)
if(NOT KOTOHA_FFI_LIBRARY)
    message(FATAL_ERROR "libkotoha_ffi.so not found in ${KOTOHA_FFI_LIB_DIR}; build kotoha-ffi first")
endif()

add_library(kotoha_ffi SHARED IMPORTED GLOBAL)
set_target_properties(kotoha_ffi PROPERTIES IMPORTED_LOCATION "${KOTOHA_FFI_LIBRARY}")

add_library(kotoha SHARED src/kotoha_addon.cpp)
# The addon lives in <libdir>/fcitx5 and its FFI library next to the other system
# libraries, so an installed kotoha.so never needs the Cargo build directory (or
# LD_LIBRARY_PATH) to resolve libkotoha_ffi.so.
set_target_properties(kotoha PROPERTIES
    PREFIX ""
    BUILD_RPATH "${KOTOHA_FFI_LIB_DIR}"
    INSTALL_RPATH "$ORIGIN/..;${CMAKE_INSTALL_FULL_LIBDIR}")
target_include_directories(kotoha PRIVATE "${KOTOHA_FFI_INCLUDE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(kotoha PRIVATE Fcitx5::Core kotoha_ffi Threads::Threads)

install(TARGETS kotoha LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}/fcitx5")
install(FILES "${KOTOHA_FFI_LIBRARY}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(FILES data/kotoha-addon.conf DESTINATION share/fcitx5/addon RENAME kotoha.conf)
install(FILES data/kotoha.conf DESTINATION share/fcitx5/inputmethod)

install(DIRECTORY theme/kotoha-dark DESTINATION share/fcitx5/themes
        FILES_MATCHING PATTERN "theme.conf" PATTERN "*.svg")

if(BUILD_TESTING)
    add_executable(test_candidate_page tests/test_candidate_page.cpp)
    target_include_directories(test_candidate_page PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(test_candidate_page PRIVATE Fcitx5::Core)
    add_test(NAME candidate_page COMMAND test_candidate_page)

    add_executable(test_ffi_bridge tests/test_ffi_bridge.cpp)
    target_include_directories(test_ffi_bridge PRIVATE "${KOTOHA_FFI_INCLUDE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(test_ffi_bridge PRIVATE kotoha_ffi)
    set_target_properties(test_ffi_bridge PROPERTIES BUILD_RPATH "${KOTOHA_FFI_LIB_DIR}")

    add_executable(test_neural_completion tests/test_neural_completion.cpp)
    target_include_directories(test_neural_completion PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(test_neural_completion PRIVATE Threads::Threads)
    add_test(NAME neural_completion COMMAND test_neural_completion)

    add_executable(test_neural_worker tests/test_neural_worker.cpp)
    target_include_directories(test_neural_worker PRIVATE "${KOTOHA_FFI_INCLUDE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(test_neural_worker PRIVATE kotoha_ffi Threads::Threads)
    set_target_properties(test_neural_worker PROPERTIES BUILD_RPATH "${KOTOHA_FFI_LIB_DIR}")

    set(KOTOHA_NEURAL_TEST_KDICT "" CACHE FILEPATH
        "Optional real mozc.kdict used by the neural worker smoke test")
    set(KOTOHA_NEURAL_TEST_GGUF "" CACHE FILEPATH
        "Optional real GGUF used by the neural worker smoke test")
    set(_kotoha_neural_test_kdict "${KOTOHA_NEURAL_TEST_KDICT}")
    set(_kotoha_neural_test_gguf "${KOTOHA_NEURAL_TEST_GGUF}")
    if(NOT _kotoha_neural_test_kdict)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../data/mozc.kdict")
            set(_kotoha_neural_test_kdict "${CMAKE_CURRENT_SOURCE_DIR}/../../data/mozc.kdict")
        elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../.git" AND NOT IS_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../.git")
            # Git worktrees do not copy large local fixtures. Follow the
            # worktree metadata back to the primary checkout when one exists.
            file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../../.git" _kotoha_gitdir)
            string(REGEX MATCH "^gitdir: ([^\n]+)" _match "${_kotoha_gitdir}")
            if(CMAKE_MATCH_1)
                get_filename_component(_worktree_gitdir "${CMAKE_MATCH_1}" ABSOLUTE)
                get_filename_component(_worktrees_dir "${_worktree_gitdir}" DIRECTORY)
                get_filename_component(_main_gitdir "${_worktrees_dir}" DIRECTORY)
                get_filename_component(_main_checkout "${_main_gitdir}" DIRECTORY)
                if(EXISTS "${_main_checkout}/data/mozc.kdict")
                    set(_kotoha_neural_test_kdict "${_main_checkout}/data/mozc.kdict")
                endif()
            endif()
        endif()
    endif()
    if(NOT _kotoha_neural_test_gguf AND EXISTS "$ENV{HOME}/models/kotoha-ultra-310m-v1-s3-Q8_0.gguf")
        set(_kotoha_neural_test_gguf "$ENV{HOME}/models/kotoha-ultra-310m-v1-s3-Q8_0.gguf")
    endif()
    add_test(NAME neural_worker
        COMMAND test_neural_worker "${_kotoha_neural_test_kdict}" "${_kotoha_neural_test_gguf}")
    set_tests_properties(neural_worker PROPERTIES TIMEOUT 120)

    set(KOTOHA_TEST_FIXTURE "${CMAKE_CURRENT_BINARY_DIR}/test.kdict")
    add_custom_command(
        OUTPUT "${KOTOHA_TEST_FIXTURE}"
        COMMAND "${KOTOHA_FFI_LIB_DIR}/kotoha_ffi_testgen" "${KOTOHA_TEST_FIXTURE}"
        DEPENDS "${KOTOHA_FFI_LIBRARY}"
        COMMENT "Generating synthetic kotoha dictionary for CTest")
    add_custom_target(kotoha_test_fixture DEPENDS "${KOTOHA_TEST_FIXTURE}")
    add_dependencies(test_ffi_bridge kotoha_test_fixture)
    add_test(NAME ffi_bridge COMMAND test_ffi_bridge "${KOTOHA_TEST_FIXTURE}")
endif()
