# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

if(NOT TARGET gtest)
  set(INSTALL_GTEST OFF CACHE BOOL "")
  set(BUILD_SHARED_LIBS OFF)

  FetchContent_Declare(
    googletest
    URL       https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
    URL_HASH SHA256=edd885a1ab32b6999515a880f669efadb80b3f880215f315985fa3f6eca7c4d3
  )
  FetchContent_MakeAvailable(googletest)

  foreach(gtarget IN ITEMS gtest gmock gtest_main gmock_main)
    if(CMAKE_COMPILER_IS_GNUCXX OR OV_COMPILER_IS_CLANG OR (OV_COMPILER_IS_INTEL_LLVM AND UNIX))
      target_compile_options(${gtarget} PUBLIC -Wno-undef)
    endif()
  endforeach()
endif()

file(GLOB tests_src "*.cpp")
if(ENABLE_GGUF)
    file(GLOB gguf_tests_src "gguf/*.cpp")
    list(APPEND tests_src ${gguf_tests_src})
endif()
if(NOT TARGET openvino::runtime::dev)
    list(REMOVE_ITEM tests_src "${CMAKE_CURRENT_SOURCE_DIR}/plugin_managed_cache.cpp")
endif()

set(TEST_TARGET_NAME "tests_continuous_batching")

add_executable(${TEST_TARGET_NAME} ${tests_src} $<TARGET_OBJECTS:openvino_genai_obj>)
add_executable(tests_cache_allocation_failure allocation_failure/prepared_cache.cpp
               $<TARGET_OBJECTS:openvino_genai_obj>)

add_subdirectory(custom_op)
if(TARGET openvino::runtime::dev)
    add_subdirectory(mock_plugin_managed_cache)
endif()

if(ENABLE_GGUF)
    target_compile_definitions(${TEST_TARGET_NAME} PRIVATE ENABLE_GGUF)
    add_dependencies(${TEST_TARGET_NAME} openvino_custom_add_extension openvino_gguf_projector_test_extension)
endif()

target_link_libraries(${TEST_TARGET_NAME} PRIVATE $<TARGET_PROPERTY:openvino::genai,LINK_LIBRARIES> gtest_main gmock_main)
if(TARGET openvino::runtime::dev)
    target_link_libraries(${TEST_TARGET_NAME} PRIVATE openvino::runtime::dev openvino::core::dev)
    add_dependencies(${TEST_TARGET_NAME} openvino_mock_plugin_managed_cache)
    target_compile_definitions(${TEST_TARGET_NAME} PRIVATE
        MOCK_PLUGIN_MANAGED_CACHE_FILENAME="$<TARGET_FILE_NAME:openvino_mock_plugin_managed_cache>")
endif()

# Add OpenCL support if enabled via OpenVINO configuration (consistent with main library)
if(ENABLE_SYSTEM_OPENCL)
    find_package(OpenCL QUIET)
    if(TARGET OpenCL::OpenCL)
        target_link_libraries(${TEST_TARGET_NAME} PRIVATE OpenCL::OpenCL)
        target_compile_definitions(${TEST_TARGET_NAME} PRIVATE ENABLE_OPENCL_DPP)
      target_link_libraries(tests_cache_allocation_failure PRIVATE OpenCL::OpenCL)
      target_compile_definitions(tests_cache_allocation_failure PRIVATE ENABLE_OPENCL_DPP)
    endif()
endif()

target_include_directories(${TEST_TARGET_NAME} PRIVATE "${OpenVINOGenAI_SOURCE_DIR}/src/cpp/src"
                                                       $<TARGET_PROPERTY:openvino::genai,INTERFACE_INCLUDE_DIRECTORIES>)

target_link_libraries(tests_cache_allocation_failure PRIVATE
                      $<TARGET_PROPERTY:openvino::genai,LINK_LIBRARIES> gtest_main gmock)
target_include_directories(tests_cache_allocation_failure PRIVATE "${OpenVINOGenAI_SOURCE_DIR}/src/cpp/src"
                          $<TARGET_PROPERTY:openvino::genai,INTERFACE_INCLUDE_DIRECTORIES>)

if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  target_link_options(${TEST_TARGET_NAME} PRIVATE /IGNORE:4207,4286)
  target_link_options(tests_cache_allocation_failure PRIVATE /IGNORE:4207,4286)
endif()

install(TARGETS ${TEST_TARGET_NAME} tests_cache_allocation_failure
        RUNTIME DESTINATION tests/
        COMPONENT tests
        EXCLUDE_FROM_ALL)

install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/data/"
        DESTINATION tests/data/
        COMPONENT tests
        EXCLUDE_FROM_ALL)
