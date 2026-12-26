# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# Host layer tests: GenAI extension fixtures (mock extensions) + gtest executables.
# The fixtures only use the SDK headers and OpenVINO; they never link openvino_genai.

include(FetchContent)

if(NOT TARGET gtest)
    set(INSTALL_GTEST OFF CACHE BOOL "")
    set(BUILD_SHARED_LIBS_SAVED ${BUILD_SHARED_LIBS})
    set(BUILD_SHARED_LIBS OFF)
    FetchContent_Declare(
        googletest
        URL       https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
        URL_HASH SHA256=edd885a1ab32b6999515a880f669efadb80b3f880215f315985fa3f6eca7c4d3
    )
    FetchContent_MakeAvailable(googletest)
    set(BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS_SAVED})
endif()

set(MOCK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/mock_extension")
set(MOCK_OUT_DIR "${CMAKE_BINARY_DIR}/genai_ext_fixtures")

# The OpenVINO release the host runs on, as a mock declares it in `runtime_extension_target_version` (GA-12 #2), e.g.
# "2026.5". The host library reads OPENVINO_VERSION_MAJOR/MINOR while compiling, so the accepted value is taken from the
# same header: `openvino::runtime` is an imported target that carries the OpenVINO include directories.
set(OV_RUNTIME_VERSION_MAJOR "")
set(OV_RUNTIME_VERSION_MINOR "")
if(TARGET openvino::runtime)
    get_target_property(_ov_runtime_include_dirs openvino::runtime INTERFACE_INCLUDE_DIRECTORIES)
    foreach(_ov_include_dir IN LISTS _ov_runtime_include_dirs)
        if(OV_RUNTIME_VERSION_MAJOR STREQUAL "" AND EXISTS "${_ov_include_dir}/openvino/core/version.hpp")
            file(STRINGS "${_ov_include_dir}/openvino/core/version.hpp" _ov_version_major_line
                 REGEX "^#define OPENVINO_VERSION_MAJOR ")
            file(STRINGS "${_ov_include_dir}/openvino/core/version.hpp" _ov_version_minor_line
                 REGEX "^#define OPENVINO_VERSION_MINOR ")
            string(REGEX REPLACE "^#define OPENVINO_VERSION_MAJOR +([0-9]+).*" "\\1" OV_RUNTIME_VERSION_MAJOR
                                 "${_ov_version_major_line}")
            string(REGEX REPLACE "^#define OPENVINO_VERSION_MINOR +([0-9]+).*" "\\1" OV_RUNTIME_VERSION_MINOR
                                 "${_ov_version_minor_line}")
        endif()
    endforeach()
endif()
if(OV_RUNTIME_VERSION_MAJOR STREQUAL "" OR OV_RUNTIME_VERSION_MINOR STREQUAL "")
    message(FATAL_ERROR "Cannot read OPENVINO_VERSION_MAJOR/OPENVINO_VERSION_MINOR from the include directories of "
                        "openvino::runtime (have: '${_ov_runtime_include_dirs}')")
endif()
set(MOCK_DEFINED_TARGET_VERSION "${OV_RUNTIME_VERSION_MAJOR}.${OV_RUNTIME_VERSION_MINOR}")

# openvino/core/extension_abi.h (OpenVINO developer header) is used only by the dual-entry mocks. It comes from the
# openvino::core::dev interface target when the OpenVINO build exports it; without it the mocks are built anyway and just
# do not export the OpenVINO entry points (HAVE_OV_EXTENSION_ABI stays undefined, see mock_extension.cpp). The host tests
# themselves never include that header.
if(TARGET openvino::core::dev)
    set(MOCK_OV_DEV_API_TARGET openvino::core::dev)
else()
    set(MOCK_OV_DEV_API_TARGET "")
endif()

# add_mock_extension(<name> [DEFINITIONS <defs>...] [LINK <targets>...])
function(add_mock_extension name)
    cmake_parse_arguments(MOCK "" "" "DEFINITIONS;LINK" ${ARGN})
    add_library(${name} SHARED "${MOCK_DIR}/mock_extension.cpp")
    target_link_libraries(${name} PRIVATE openvino_genai_extension_sdk ${MOCK_LINK})
    set(_has_mock_name FALSE)
    foreach(_def IN LISTS MOCK_DEFINITIONS)
        if(_def MATCHES "^MOCK_NAME=")
            set(_has_mock_name TRUE)
        endif()
    endforeach()
    if(NOT _has_mock_name)
        list(APPEND MOCK_DEFINITIONS "MOCK_NAME=\"${name}\"")
    endif()
    target_compile_definitions(${name} PRIVATE ${MOCK_DEFINITIONS})
    if(MOCK_OV_DEV_API_TARGET)
        target_link_libraries(${name} PRIVATE ${MOCK_OV_DEV_API_TARGET})
        target_compile_definitions(${name} PRIVATE HAVE_OV_EXTENSION_ABI=1)
    endif()
    set_target_properties(${name} PROPERTIES
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        LIBRARY_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}"
        RUNTIME_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}"
        ARCHIVE_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}/lib"
        PREFIX "")
endfunction()

# A mock "Runtime extension": an OpenVINO extension library (libmock_rt_ext.so) that mock_dep_* link against.
add_library(mock_rt_ext SHARED "${MOCK_DIR}/mock_extension.cpp")
target_link_libraries(mock_rt_ext PRIVATE openvino_genai_extension_sdk)
target_compile_definitions(mock_rt_ext PRIVATE MOCK_NO_GENAI_ENTRY MOCK_OV_CREATE_EXTENSIONS)
if(MOCK_OV_DEV_API_TARGET)
    target_link_libraries(mock_rt_ext PRIVATE ${MOCK_OV_DEV_API_TARGET})
    target_compile_definitions(mock_rt_ext PRIVATE HAVE_OV_EXTENSION_ABI=1)
endif()
set_target_properties(mock_rt_ext PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    OUTPUT_NAME mock_rt_ext
    LIBRARY_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}"
    ARCHIVE_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}/lib")

add_mock_extension(mock_ok)
add_mock_extension(mock_ok2 DEFINITIONS MOCK_TASK="ext_echo2")
# Tasks of their own for the tests that are about one input the echo task does not act on (callbacks inside containers).
add_mock_extension(mock_nested_cb DEFINITIONS MOCK_TASK="ext_nested_cb")
# GA-12 #3: the same manifest name as mock_ok, a different task: the duplicate name must be rejected. mock_ok_named
# declares another name (no conflict) and mock_ok_unnamed has no name at all (a placeholder, never a conflict).
add_mock_extension(mock_ok_dup_name DEFINITIONS MOCK_TASK="ext_dup_name" MOCK_NAME="mock_ok")
add_mock_extension(mock_ok_named DEFINITIONS MOCK_TASK="ext_named" MOCK_NAME="mock_extension_named")
add_mock_extension(mock_ok_unnamed DEFINITIONS MOCK_TASK="ext_unnamed" MOCK_NAME="")
# GA-12 #2: the OpenVINO runtime the runtime extensions were built against.
add_mock_extension(mock_target_ok DEFINITIONS MOCK_TASK="ext_target_ok" MOCK_NAME="mock_target_ok"
                   MOCK_TARGET_VERSION="${MOCK_DEFINED_TARGET_VERSION}")
add_mock_extension(mock_target_major DEFINITIONS MOCK_TASK="ext_target_major" MOCK_NAME="mock_target_major"
                   MOCK_TARGET_VERSION="1.0")
add_mock_extension(mock_target_future DEFINITIONS MOCK_TASK="ext_target_future" MOCK_NAME="mock_target_future"
                   MOCK_TARGET_VERSION="2999.0")
add_mock_extension(mock_target_garbage DEFINITIONS MOCK_TASK="ext_target_garbage" MOCK_NAME="mock_target_garbage"
                   MOCK_TARGET_VERSION="not-a-version")
# With a SPI 1.0 sized manifest the appended target version field must not be read at all.
add_mock_extension(mock_legacy_manifest DEFINITIONS MOCK_TASK="ext_legacy_manifest" MOCK_NAME="mock_legacy_manifest"
                   MOCK_LEGACY_MANIFEST MOCK_TARGET_VERSION="not-a-version")
# A second loadable extension: the bare library name / dedup tests must not share a task with a library other tests load.
add_mock_extension(mock_ok3 DEFINITIONS MOCK_TASK="ext_echo3")
add_mock_extension(mock_bad_spi DEFINITIONS MOCK_TASK="ext_bad_spi" MOCK_BAD_SPI)
add_mock_extension(mock_bad_abi DEFINITIONS MOCK_TASK="ext_bad_abi" MOCK_BAD_ABI)
add_mock_extension(mock_dup_task)                       # same task as mock_ok
# The same task twice from one Provider: a duplicate registration inside a single extension.
add_mock_extension(mock_dup_task_in_extension DEFINITIONS MOCK_TASK="ext_dup_task_in_extension" MOCK_DUP_TASK)
add_mock_extension(mock_no_entry DEFINITIONS MOCK_NO_GENAI_ENTRY)
add_mock_extension(mock_dual DEFINITIONS MOCK_TASK="ext_dual" MOCK_OV_CREATE_EXTENSIONS)
add_mock_extension(mock_ov_fail DEFINITIONS MOCK_TASK="ext_ov_fail" MOCK_OV_FAIL)
add_mock_extension(mock_ov_only DEFINITIONS MOCK_NO_GENAI_ENTRY MOCK_OV_CREATE_EXTENSIONS)
add_mock_extension(mock_exporter DEFINITIONS MOCK_TASK="ext_exporter" MOCK_EXPORT_TYPE="mock_model"
                   MOCK_OV_CREATE_EXTENSIONS)
add_mock_extension(mock_exporter_dup DEFINITIONS MOCK_TASK="ext_exporter_dup" MOCK_EXPORT_TYPE="mock_model")
# ModelExporter only (no GenericPipelineProvider) / no capability at all / OpenVINO query entry only.
add_mock_extension(mock_exporter_only DEFINITIONS MOCK_NO_PROVIDER MOCK_EXPORT_TYPE="mock_model_only")
add_mock_extension(mock_no_capability DEFINITIONS MOCK_NO_PROVIDER)
# A Provider that declares no task, with no exporter and no Runtime extension dependency: nothing is provided.
add_mock_extension(mock_no_tasks DEFINITIONS MOCK_NO_TASKS)
add_mock_extension(mock_ov_query_only DEFINITIONS MOCK_NO_GENAI_ENTRY MOCK_OV_QUERY_ONLY)
# Loaded only through the `extensions` property by one test.
add_mock_extension(mock_lazy DEFINITIONS MOCK_TASK="ext_lazy")
# Zero-capability extension: no task at all, but an exporter / a declared Runtime extension dependency.
add_mock_extension(mock_no_tasks_exporter DEFINITIONS MOCK_NO_TASKS MOCK_EXPORT_TYPE="mock_model_no_tasks")
add_mock_extension(mock_no_tasks_dep DEFINITIONS MOCK_NO_TASKS MOCK_DEP_SONAME="$<TARGET_FILE_NAME:mock_rt_ext>"
                   MOCK_DEP_LINKED LINK mock_rt_ext)
# Declares libmock_rt_ext.so in the manifest and links it (DT_NEEDED).
add_mock_extension(mock_dep_ok DEFINITIONS MOCK_TASK="ext_dep_ok" MOCK_DEP_SONAME="$<TARGET_FILE_NAME:mock_rt_ext>"
                   MOCK_DEP_LINKED LINK mock_rt_ext)
# D5: a library that only forwards `create_extensions` from its dependency. It exports neither entry point itself: the
# definition it forwards lives in libmock_rt_ext, which it links. Without the OpenVINO developer API the dependency has no
# entry point to forward and the case cannot be expressed.
if(MOCK_OV_DEV_API_TARGET)
    add_mock_extension(mock_ov_forwarder DEFINITIONS MOCK_NO_GENAI_ENTRY MOCK_FORWARD_OV_ENTRY MOCK_DEP_LINKED
                       MOCK_DEP_SONAME="$<TARGET_FILE_NAME:mock_rt_ext>"
                       MOCK_DEP_MODULE="$<TARGET_FILE_BASE_NAME:mock_rt_ext>" LINK mock_rt_ext)
endif()
# Declares a library that is not loaded.
add_mock_extension(mock_dep_missing DEFINITIONS MOCK_TASK="ext_dep_missing" MOCK_DEP_SONAME="libmock_not_loaded.so")
# Needs a symbol nothing provides: RTLD_NOW must reject it at load time. Unix only: Windows LoadLibrary()+GetProcAddress
# cannot express "this import stays unresolved" (the mock itself would simply fail to link), so the target does not
# exist there and the host tests skip the corresponding case on _WIN32.
if(NOT WIN32)
    add_mock_extension(mock_undefined_symbol DEFINITIONS MOCK_TASK="ext_undef" MOCK_UNDEFINED_SYMBOL)
    if(APPLE)
        # ld64 has no --unresolved-symbols.
        target_link_options(mock_undefined_symbol PRIVATE "-Wl,-undefined,dynamic_lookup")
    else()
        target_link_options(mock_undefined_symbol PRIVATE "LINKER:--unresolved-symbols=ignore-all")
    endif()
endif()

set(MOCK_TARGETS mock_ok mock_ok2 mock_nested_cb mock_ok3 mock_bad_spi mock_bad_abi mock_dup_task mock_no_entry
                 mock_dual mock_ov_fail mock_ov_only mock_exporter mock_exporter_dup mock_rt_ext mock_dep_ok
                 mock_dep_missing mock_undefined_symbol mock_exporter_only mock_no_capability mock_no_tasks
                 mock_ov_query_only mock_lazy mock_no_tasks_exporter mock_no_tasks_dep
                 mock_ok_dup_name mock_ok_named mock_ok_unnamed mock_target_ok mock_target_major mock_target_future
                 mock_target_garbage mock_legacy_manifest mock_dup_task_in_extension)
if(MOCK_OV_DEV_API_TARGET)
    list(APPEND MOCK_TARGETS mock_ov_forwarder)
endif()

if(WIN32)
    # A library and its dependency in a directory that is on no search path: loading the first one must also find the
    # second, as the OpenVINO loader does. Without the OpenVINO developer API the dependency has no entry point at all and
    # the case cannot tell a found dependency from a missing one.
    if(MOCK_OV_DEV_API_TARGET)
        add_library(mock_dir_dep SHARED "${MOCK_DIR}/mock_extension.cpp")
        target_link_libraries(mock_dir_dep PRIVATE openvino_genai_extension_sdk ${MOCK_OV_DEV_API_TARGET})
        target_compile_definitions(mock_dir_dep PRIVATE MOCK_NO_GENAI_ENTRY MOCK_OV_CREATE_EXTENSIONS
                                   MOCK_NAME="mock_dir_dep" HAVE_OV_EXTENSION_ABI=1)
        add_mock_extension(mock_dir_user DEFINITIONS MOCK_TASK="ext_dir_dep"
                           MOCK_DEP_SONAME="$<TARGET_FILE_NAME:mock_dir_dep>" MOCK_DEP_LINKED LINK mock_dir_dep)
        set_target_properties(mock_dir_dep mock_dir_user PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}/dir_dep"
            RUNTIME_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}/dir_dep"
            ARCHIVE_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}/dir_dep/lib")
        list(APPEND MOCK_TARGETS mock_dir_user)
    endif()
endif()

function(add_host_test name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE openvino::genai gtest_main)
    # Mock libraries are <name>.dll on Windows and <name>.so elsewhere; the tests append the suffix themselves.
    target_compile_definitions(${name} PRIVATE MOCK_EXT_SUFFIX="${CMAKE_SHARED_LIBRARY_SUFFIX}")
    if(WIN32)
        # Test executables only dlopen / LoadLibrary the fixtures at run time.
        target_compile_definitions(${name} PRIVATE NOMINMAX)
    endif()
    target_compile_definitions(${name} PRIVATE MOCK_EXT_DIR="${MOCK_OUT_DIR}")
    add_dependencies(${name} ${MOCK_TARGETS})
    if(APPLE)
        set(_mock_rpath "@loader_path/../genai_ext_fixtures;@loader_path/../genai_ext_fixtures/bin")
    else()
        set(_mock_rpath "$ORIGIN/../genai_ext_fixtures;$ORIGIN/../genai_ext_fixtures/bin")
    endif()
    set_target_properties(${name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/genai_ext_tests"
        # The fixtures (and their dependencies) are found next to or beside the test executables.
        BUILD_RPATH "${_mock_rpath}")
    add_test(NAME ${name} COMMAND ${name})
endfunction()

enable_testing()
add_host_test(ov_genai_host_ext_tests host/host_ext_tests.cpp)
if(WIN32 AND TARGET mock_dir_user)
    target_compile_definitions(ov_genai_host_ext_tests PRIVATE MOCK_DIR_USER="$<TARGET_FILE:mock_dir_user>")
endif()
# The forwarder fixture exists only with the OpenVINO developer API; the host test that loads it skips otherwise.
if(TARGET mock_ov_forwarder)
    target_compile_definitions(ov_genai_host_ext_tests PRIVATE MOCK_HAS_OV_FORWARDER=1)
endif()
# GA-4: the loader search path (LD_LIBRARY_PATH, read by the dynamic loader at process startup) must name the fixtures
# in a test process of its own, before anything is loaded: the bare-name load of a mock that is not in the current
# directory then genuinely exercises the loader search (see BareLibraryNameIsResolvedThroughTheSearchPath* in
# host/host_ext_tests.cpp). The other cases never depend on it, so the main test keeps its inherited environment.
if(UNIX AND NOT APPLE AND NOT CMAKE_CROSSCOMPILING)
    add_test(NAME ov_genai_host_ext_search_path_tests COMMAND ov_genai_host_ext_tests)
    # The inherited LD_LIBRARY_PATH must survive the prepend: it carries the runtime dependencies the executable itself
    # needs (libtbb.so.12), which a plain ENVIRONMENT would overwrite.
    set_tests_properties(ov_genai_host_ext_search_path_tests PROPERTIES
        ENVIRONMENT_MODIFICATION "LD_LIBRARY_PATH=path_list_prepend:${MOCK_OUT_DIR}"
        LABELS "OV_EXT")
endif()

# GA-10: the compile-time ABI tag. No extension library is loaded: the expected string is the one the host compares.
add_executable(ov_genai_host_abi_tag_tests host/host_abi_tag_tests.cpp)
target_link_libraries(ov_genai_host_abi_tag_tests PRIVATE openvino_genai_extension_sdk gtest_main)
set_target_properties(ov_genai_host_abi_tag_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/genai_ext_tests")
add_test(NAME ov_genai_host_abi_tag_tests COMMAND ov_genai_host_abi_tag_tests)
set_tests_properties(ov_genai_host_abi_tag_tests PROPERTIES LABELS "OV_EXT")

add_host_test(ov_genai_host_ext_conflict_tests host/host_ext_conflict_tests.cpp)
target_compile_definitions(ov_genai_host_ext_conflict_tests PRIVATE MOCK_HOST_OV_VERSION="${MOCK_DEFINED_TARGET_VERSION}")

# GA-15: `library_stem` is the dedup key of the Runtime extensions the host registers, and a unit testable pure
# function: the test compiles it a second time from the source tree instead of linking it out of libopenvino_genai.
add_executable(ov_genai_host_library_stem_tests host/host_library_stem_tests.cpp
               "${OpenVINOGenAI_SOURCE_DIR}/src/cpp/src/extension_host/library_stem.cpp")
target_include_directories(ov_genai_host_library_stem_tests
    PRIVATE "${OpenVINOGenAI_SOURCE_DIR}/src/cpp/src")
target_link_libraries(ov_genai_host_library_stem_tests PRIVATE gtest_main)
set_target_properties(ov_genai_host_library_stem_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/genai_ext_tests")
add_test(NAME ov_genai_host_library_stem_tests COMMAND ov_genai_host_library_stem_tests)
set_tests_properties(ov_genai_host_library_stem_tests PROPERTIES LABELS "OV_EXT")

if(ENABLE_PYTHON)
    # ENABLE_PYTHON=ON with a missing binding target or interpreter is a broken build, not a reason to skip silently.
    if(NOT TARGET py_openvino_genai)
        message(FATAL_ERROR "ENABLE_PYTHON=ON but the target py_openvino_genai does not exist: the Python extension "
                            "tests cannot be registered")
    endif()
    if(NOT Python3_EXECUTABLE)
        message(FATAL_ERROR "ENABLE_PYTHON=ON but Python3_EXECUTABLE is not set: the Python extension tests cannot run")
    endif()
    add_test(NAME ov_genai_host_ext_python_tests
             COMMAND ${CMAKE_COMMAND} -E env
                     MOCK_EXT_DIR=${MOCK_OUT_DIR}
                     OV_GENAI_PY_DIR=$<TARGET_FILE_DIR:py_openvino_genai>
                     ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/python/test_generic_pipeline.py")
    set_tests_properties(ov_genai_host_ext_python_tests PROPERTIES LABELS "OV_EXT")

    # `genai-cli export --extension` against the mock exporter (CPU only, no model data): the mock is the extension that
    # owns `mock_model`, so no reference extension library is needed. The CLI sources are imported from the source tree.
    add_test(NAME ov_genai_ext_cli_export_mock_python_tests
             COMMAND ${CMAKE_COMMAND} -E env
                     MOCK_EXT_DIR=${MOCK_OUT_DIR}
                     MOCK_EXPORTER=$<TARGET_FILE:mock_exporter>
                     OV_GENAI_PY_DIR=$<TARGET_FILE_DIR:py_openvino_genai>
                     GENAI_PY_SRC=${OpenVINOGenAI_SOURCE_DIR}/src/python
                     ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/python/test_genai_cli_export.py")
    set_tests_properties(ov_genai_ext_cli_export_mock_python_tests PROPERTIES LABELS "OV_EXT")
endif()

# Host layer tests: they run without a reference extension library and gate the extension CI.
set_tests_properties(ov_genai_host_ext_tests ov_genai_host_ext_conflict_tests PROPERTIES LABELS "OV_EXT")
