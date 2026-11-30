// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "../visual_language_chat/load_image.hpp"
#include "openvino/genai/classification/classification_pipeline.hpp"

// DIAG (temporary, do not merge): locate the Windows-only crash of this sample.
// The diagnostics are printed to stderr only when CLS_DIAG is set: tests compare the sample output.
#define DIAG(message)                                          \
    do {                                                       \
        if (diag_env("CLS_DIAG")) {                            \
            std::cerr << "DIAG " << message << std::endl;      \
        }                                                      \
    } while (false)

#ifdef _WIN32
#include <windows.h>
#include <tlhelp32.h>

#include <cstdint>

namespace {
bool diag_env(const char* name) {
    return GetEnvironmentVariableA(name, nullptr, 0) > 0;
}

std::string module_of(const void* address, uintptr_t& offset) {
    HMODULE module = nullptr;
    if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCSTR>(address),
                            &module)) {
        offset = reinterpret_cast<uintptr_t>(address);
        return "unknown";
    }
    char path[MAX_PATH] = {};
    GetModuleFileNameA(module, path, MAX_PATH);
    offset = reinterpret_cast<uintptr_t>(address) - reinterpret_cast<uintptr_t>(module);
    return path;
}

void print_frame(size_t index, const void* address) {
    uintptr_t offset = 0;
    const std::string name = module_of(address, offset);
    std::cerr << "DIAG frame " << index << ' ' << name << " +0x" << std::hex << offset << std::dec << std::endl;
}

LONG WINAPI crash_filter(EXCEPTION_POINTERS* info) {
    const EXCEPTION_RECORD& record = *info->ExceptionRecord;
    std::cerr << "DIAG crash code=0x" << std::hex << record.ExceptionCode << " address=" << record.ExceptionAddress
              << std::dec;
    if (record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION && record.NumberParameters >= 2) {
        // 0 - read, 1 - write, 8 - execute (DEP)
        std::cerr << " access_type=" << record.ExceptionInformation[0] << " target=0x" << std::hex
                  << record.ExceptionInformation[1] << std::dec;
    }
    std::cerr << std::endl;
#if defined(_M_X64)
    CONTEXT context = *info->ContextRecord;
    for (size_t frame = 0; frame < 32 && context.Rip != 0; ++frame) {
        print_frame(frame, reinterpret_cast<const void*>(context.Rip));
        DWORD64 image_base = 0;
        PRUNTIME_FUNCTION entry = RtlLookupFunctionEntry(context.Rip, &image_base, nullptr);
        if (entry == nullptr) {
            // A leaf function without unwind info: the return address is on top of the stack.
            context.Rip = *reinterpret_cast<DWORD64*>(context.Rsp);
            context.Rsp += sizeof(DWORD64);
            continue;
        }
        PVOID handler_data = nullptr;
        DWORD64 establisher_frame = 0;
        RtlVirtualUnwind(UNW_FLAG_NHANDLER,
                         image_base,
                         context.Rip,
                         entry,
                         &context,
                         &handler_data,
                         &establisher_frame,
                         nullptr);
    }
#endif
    return EXCEPTION_CONTINUE_SEARCH;
}

// Prints the loaded modules outside of the Windows directory: shows which OpenVINO binaries the process uses.
void print_modules() {
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, GetCurrentProcessId());
    if (snapshot == INVALID_HANDLE_VALUE) {
        return;
    }
    MODULEENTRY32W entry{};
    entry.dwSize = sizeof(entry);
    for (BOOL ok = Module32FirstW(snapshot, &entry); ok; ok = Module32NextW(snapshot, &entry)) {
        char path[MAX_PATH * 3] = {};
        WideCharToMultiByte(CP_UTF8, 0, entry.szExePath, -1, path, static_cast<int>(sizeof(path)), nullptr, nullptr);
        if (std::string(path).find("\\Windows\\") == std::string::npos) {
            std::cerr << "DIAG module " << path << std::endl;
        }
    }
    CloseHandle(snapshot);
}
}  // namespace

#define DIAG_SETUP()                                  \
    do {                                              \
        if (diag_env("CLS_DIAG")) {                   \
            SetUnhandledExceptionFilter(crash_filter); \
        }                                             \
    } while (false)
#define DIAG_MODULES()                \
    do {                              \
        if (diag_env("CLS_DIAG")) {   \
            print_modules();          \
        }                             \
    } while (false)
#else
namespace {
bool diag_env(const char* name) {
    return std::getenv(name) != nullptr;
}
}  // namespace

#define DIAG_SETUP() static_cast<void>(0)
#define DIAG_MODULES() static_cast<void>(0)
#endif

namespace {
// The prompt is part of MiniCPM-OCR-Jev: the model is trained with exactly this text and this order of the original
// image, the OCR text, the rendered image and the instruction, so don't change it.
std::string build_prompt(const std::string& ocr_text) {
    const std::string instruction =
        "第一张图是原图，第二张图是上述 OCR 文本渲染得到的图片。\n"
        "请判断该 OCR 文本及其对应渲染图是否与原图内容一致。\n"
        "这是一个二分类任务：一致标为 1，不一致标为 0。";
    return "<|im_start|>user\n<ov_genai_image_0>\nOCR文本：\n" + ocr_text + "\n<ov_genai_image_1>\n" + instruction +
           "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}
}  // namespace

int main(int argc, char* argv[]) try {
    DIAG_SETUP();
    std::atexit([] {
        DIAG("atexit handlers running");
    });
    if (argc != 5) {
        throw std::runtime_error(std::string{"Usage: "} + argv[0] +
                                 " <MODEL_DIR> '<OCR_TEXT>' <ORIGINAL_IMAGE_FILE> <RENDERED_IMAGE_FILE>");
    }

    const std::string models_path = argv[1];
    const std::string ocr_text = argv[2];
    // CLS_DIAG_IMAGE_3D: pass [H, W, 3] views of the loaded images like the Python sample does.
    const bool image_3d = diag_env("CLS_DIAG_IMAGE_3D");
    DIAG("start, image_3d=" << image_3d);
    std::vector<ov::Tensor> source_images;  // own the stb buffers behind the 3D views
    std::vector<ov::Tensor> images;  // the original image, then the image rendered from the OCR text
    for (int arg_idx = 3; arg_idx < argc; ++arg_idx) {
        ov::Tensor image = utils::load_image(argv[arg_idx]);
        DIAG("loaded " << argv[arg_idx] << " shape " << image.get_shape());
        if (image_3d) {
            const ov::Shape shape = image.get_shape();
            ov::Tensor view(image.get_element_type(), ov::Shape{shape[1], shape[2], shape[3]}, image.data());
            source_images.push_back(std::move(image));
            images.push_back(std::move(view));
        } else {
            images.push_back(std::move(image));
        }
    }

    const std::string device = "CPU";  // GPU can be used as well

    DIAG("creating pipeline");
    ov::genai::ClassificationPipeline pipeline(models_path, device);
    DIAG("pipeline created");
    DIAG_MODULES();

    const ov::genai::ClassificationResult result = pipeline.classify(build_prompt(ocr_text), images);
    DIAG("classified");

    // Label 1 means that the OCR text is consistent with the original image.
    std::cout << "OCR consistency probability: " << std::fixed << std::setprecision(4) << result.scores.at(0).at(1)
              << std::endl;
    DIAG("printed, leaving main");

} catch (const std::exception& error) {
    try {
        std::cerr << error.what() << '\n';
    } catch (const std::ios_base::failure&) {
    }
    return EXIT_FAILURE;
} catch (...) {
    try {
        std::cerr << "Non-exception object thrown\n";
    } catch (const std::ios_base::failure&) {
    }
    return EXIT_FAILURE;
}
