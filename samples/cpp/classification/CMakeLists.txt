# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

find_package(OpenVINOGenAI REQUIRED
    PATHS
        "${CMAKE_BINARY_DIR}"  # Reuse the package from the build.
        ${OpenVINO_DIR}  # GenAI may be installed alogside OpenVINO.
    NO_CMAKE_FIND_ROOT_PATH
)

include(${CMAKE_CURRENT_SOURCE_DIR}/../fetch_stb.cmake)

add_executable(minicpm_ocr_jev minicpm_ocr_jev.cpp ../visual_language_chat/load_image.cpp)
target_include_directories(minicpm_ocr_jev PRIVATE "${CMAKE_BINARY_DIR}")
target_link_libraries(minicpm_ocr_jev PRIVATE openvino::genai)
if(MSVC)
    # The sample source has a Chinese prompt in UTF-8
    target_compile_options(minicpm_ocr_jev PRIVATE /utf-8)
endif()

set_target_properties(minicpm_ocr_jev PROPERTIES
    COMPILE_PDB_NAME minicpm_ocr_jev
    # Ensure out-of-box LC_RPATH on macOS with SIP
    INSTALL_RPATH_USE_LINK_PATH ON)
install(TARGETS minicpm_ocr_jev
        RUNTIME DESTINATION samples_bin/
        COMPONENT samples_bin
        EXCLUDE_FROM_ALL)
