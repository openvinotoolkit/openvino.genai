// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <thread>

#include "../speech_generation/audio_utils.hpp"
#include "openvino/genai/automatic_speech_recognition/pipeline.hpp"

int main(int argc, char* argv[]) try {
    if (argc < 3 || argc > 4) {
        throw std::runtime_error(std::string{"Usage: "} + argv[0] + " <MODEL_DIR> \"<WAV_FILE_PATH>\" <DEVICE>");
    }

    std::filesystem::path models_path = argv[1];
    std::string wav_file_path = argv[2];
    std::string device = (argc == 4) ? argv[3] : "CPU";  // Default to CPU if no device is provided

    ov::genai::ASRPipeline pipeline(models_path, device);

    // Each decode pass is capped, so a pass cannot run for long if the model repeats itself.
    ov::genai::ASRGenerationConfig generation_config = pipeline.get_generation_config();
    generation_config.max_new_tokens = 32;

    ov::genai::ASRStreamingSession session(pipeline, ov::genai::ASRStreamingConfig{}, generation_config);

    // Pipeline expects normalized audio sampled at 16 kHz.
    const ov::genai::RawSpeechInput audio = utils::audio::read_wav(wav_file_path);
    constexpr size_t block_size = 8000;  // 0.5 s
    const auto block_duration = std::chrono::milliseconds(500);

    // read() runs a decode pass once a full chunk is buffered, and returns nothing until the next one.
    auto print_available_text = [&session]() {
        while (auto result = session.read()) {
            std::cout << result->new_committed_text << std::flush;
        }
    };

    for (size_t start = 0; start < audio.size(); start += block_size) {
        const size_t end = std::min(start + block_size, audio.size());
        // push() only buffers audio. The sleep simulates live capture.
        session.push({audio.begin() + start, audio.begin() + end});
        std::this_thread::sleep_for(block_duration);
        print_available_text();
    }

    session.end();
    print_available_text();
    std::cout << "\n";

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
