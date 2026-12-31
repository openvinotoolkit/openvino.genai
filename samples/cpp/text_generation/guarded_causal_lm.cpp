// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <iostream>

#include "openvino/genai/llm_pipeline.hpp"

int main(int argc, char* argv[]) try {
    if (argc < 4 || argc > 5) {
        throw std::runtime_error(std::string{"Usage: "} + argv[0] +
                                 " <MODEL_DIR> <GUARD_MODEL_DIR> \"<PROMPT>\" [GUARD_DEVICE]");
    }
    const std::string prompt = argv[3];
    ov::genai::LLMPipeline pipe(argv[1], "CPU");
    // The guard model runs independently of the guarded model, so it can be placed on another device
    auto guard = std::make_shared<ov::genai::Guard>(argv[2], argc == 5 ? argv[4] : "CPU");

    ov::genai::GenerationConfig config;
    config.max_new_tokens = 100;
    config.guard = guard;
    // Moderate the response every 4 tokens; generation stops at the first violation and the flagged tokens are removed
    config.guard_config.chunk_size = 4;

    auto streamer = [](std::string subword) {
        std::cout << subword << std::flush;
        return ov::genai::StreamingStatus::RUNNING;
    };
    ov::genai::DecodedResults results = pipe.generate(prompt, config, streamer);
    std::cout << "\n----------\n" << *results.guard << '\n';
    if (results.guard->flagged()) {
        std::cout << "Returned text: " << results.texts[0] << '\n';
    }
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
