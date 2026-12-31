# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

add_library(openvino_mock_plugin_managed_cache MODULE mock_plugin.cpp)

if(DEFINED TEST_TARGET_NAME)
    set_target_properties(openvino_mock_plugin_managed_cache PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:${TEST_TARGET_NAME}>"
        RUNTIME_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:${TEST_TARGET_NAME}>"
    )
endif()

target_link_libraries(openvino_mock_plugin_managed_cache PRIVATE openvino::runtime openvino::runtime::dev)
target_compile_features(openvino_mock_plugin_managed_cache PRIVATE cxx_std_20)
target_compile_definitions(openvino_mock_plugin_managed_cache PRIVATE IMPLEMENT_OPENVINO_RUNTIME_PLUGIN)

install(TARGETS openvino_mock_plugin_managed_cache
        COMPONENT tests
        LIBRARY DESTINATION tests/
        RUNTIME DESTINATION tests/
        ARCHIVE DESTINATION tests/
        EXCLUDE_FROM_ALL)
