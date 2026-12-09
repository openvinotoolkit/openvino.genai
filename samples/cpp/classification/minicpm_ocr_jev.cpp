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
    if (argc != 5) {
        throw std::runtime_error(std::string{"Usage: "} + argv[0] +
                                 " <MODEL_DIR> '<OCR_TEXT>' <ORIGINAL_IMAGE_FILE> <RENDERED_IMAGE_FILE>");
    }

    const std::string models_path = argv[1];
    const std::string ocr_text = argv[2];
    std::vector<ov::Tensor> images;  // the original image, then the image rendered from the OCR text
    for (int arg_idx = 3; arg_idx < argc; ++arg_idx) {
        images.push_back(utils::load_image(argv[arg_idx]));
    }

    const std::string device = "CPU";  // GPU can be used as well

    ov::genai::ClassificationPipeline pipeline(models_path, device);

    const ov::genai::ClassificationResult result = pipeline.classify(build_prompt(ocr_text), images);

    // Label 1 means that the OCR text is consistent with the original image.
    std::cout << "OCR consistency probability: " << std::fixed << std::setprecision(4) << result.scores.at(0).at(1)
              << std::endl;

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
