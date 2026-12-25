cmake_minimum_required(VERSION 3.26)
project(active_kv_repro LANGUAGES CXX)
find_package(OpenVINO REQUIRED COMPONENTS Runtime)
foreach(depth IN ITEMS 128 512)
    add_executable(probe${depth} probe${depth}.cpp)
    target_compile_features(probe${depth} PRIVATE cxx_std_20)
    target_compile_definitions(probe${depth} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN CL_TARGET_OPENCL_VERSION=300)
    target_include_directories(probe${depth} PRIVATE
        "${GENAI_HEADERS}" "${GENAI_GENERATED_HEADERS}" "${JSON_HEADERS}"
        "${OPENCL_HEADERS}" "${COMPUTE_RUNTIME_HEADERS}")
    target_compile_options(probe${depth} PRIVATE /bigobj /utf-8 /EHsc)
    target_link_libraries(probe${depth} PRIVATE openvino::runtime "${GENAI_LIB}" dxgi psapi)
endforeach()
