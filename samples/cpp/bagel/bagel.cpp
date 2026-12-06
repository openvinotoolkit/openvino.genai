// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <iostream>
#include <string>
#include <vector>

#include "imwrite.hpp"
#include "load_image.hpp"
#include "openvino/genai/image_generation/image2image_pipeline.hpp"
#include "openvino/genai/image_generation/text2image_pipeline.hpp"
#include "openvino/genai/visual_language/pipeline.hpp"

int32_t main(int32_t argc, char* argv[]) try {
    OPENVINO_ASSERT(argc >= 5, "Usage: ", argv[0], " <MODEL_DIR> <DEVICE> <vqa|t2i|edit|frames> '<PROMPT>' [IMAGE...]");
    const std::string models_path = argv[1], device = argv[2], task = argv[3], prompt = argv[4];
    OPENVINO_ASSERT(task == "vqa" || task == "t2i" || task == "edit" || task == "frames", "Unknown task ", task);
    std::vector<ov::Tensor> images;
    for (int32_t i = 5; i < argc; ++i) {
        images.push_back(utils::load_image(argv[i]));
    }
    OPENVINO_ASSERT(task == "vqa" || task == "t2i" || !images.empty(), task, " requires an IMAGE");

    if (task == "vqa") {
        // on NPU the prompt has a static length; BAGEL encodes images at their native resolution
        ov::AnyMap properties;
        if (device == "NPU") {
            properties["MAX_PROMPT_LEN"] = 4096;
        }
        ov::genai::VLMPipeline pipe(models_path, device, properties);
        std::cout << pipe.generate(prompt, ov::genai::images(images), ov::genai::max_new_tokens(256)).texts[0]
                  << std::endl;
    } else if (task == "t2i") {
        ov::genai::Text2ImagePipeline pipe(models_path, device);
        imwrite("image_%d.bmp", pipe.generate(prompt), true);
    } else {
        ov::genai::Image2ImagePipeline pipe(models_path, device);
        if (task == "frames") {
            // the 3 frames that follow the input frames, with text and image guidance and a label before each frame
            imwrite("next_frame_%d.bmp", pipe.generate(prompt, images, ov::AnyMap{{"num_frames", 3}}), true);
        } else {
            imwrite("image_%d.bmp", pipe.generate(prompt, images), true);
        }
    }
    return EXIT_SUCCESS;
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
