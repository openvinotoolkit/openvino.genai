// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <memory>
#include <string>
#include <random>
#include <filesystem>
#include <iostream>

#include "progress_bar.hpp"
#include "imwrite_video.hpp"
#include "save_audio.hpp"

#include <openvino/genai/video_generation/text2video_pipeline.hpp>


int main(int32_t argc, char* argv[]) try {
    OPENVINO_ASSERT(argc == 3 || argc == 4, "Usage: ", argv[0], " <MODEL_DIR> '<PROMPT>' [NUM_FRAMES]");

    std::filesystem::path models_dir = argv[1];
    std::string prompt = argv[2];

    const std::string device = "CPU";  // GPU can be used as well
    float frame_rate = 25.0f;

    ov::genai::Text2VideoPipeline pipe(models_dir, device);
    ov::AnyMap recipe = {
        ov::genai::negative_prompt("worst quality, inconsistent motion, blurry, jittery, distorted"),
        ov::genai::num_frames((argc == 4) ? std::stoll(argv[3]) : 161),
        ov::genai::num_inference_steps(25),
        ov::genai::frame_rate(frame_rate),
        ov::genai::guidance_scale(3),
    };
    const ov::genai::VideoGenerationConfig default_config = pipe.get_generation_config();
    if (default_config.num_frames == 0) {
        // LTX-2.5, whose duration head picks the frame count from the prompt: keep its own recipe, e.g. the distilled
        // transformer's 8 fixed steps with guidance off, which the settings above would replace
        frame_rate = default_config.frame_rate.value_or(frame_rate);
        recipe.clear();
        if (argc == 4) {
            recipe.insert(ov::genai::num_frames(std::stoll(argv[3])));
        }
    }
    recipe.insert({
        ov::genai::height(480),
        ov::genai::width(704),
        ov::genai::num_videos_per_prompt(1),
        ov::genai::callback(progress_bar),
        // LTX-2.5 can rewrite a short prompt into the detailed description it was trained on, with the prompt
        // enhancer it ships (off by default). To opt in:
        // ov::genai::enable_prompt_enhancement(true),
    });
    auto output = pipe.generate(prompt, recipe);

    save_video("genai_video.avi", output.video, frame_rate);
    // TODO: Combine audio and video into one file inside GenAI for LTX-2, so users don't need ffmpeg.
    // Models that generate audio (LTX-2) return it as a separate track. To combine both into one file:
    //   ffmpeg -i genai_video.avi -i genai_audio.wav genai_video.mp4
    if (output.audio_sample_rate) {
        save_audio("genai_audio.wav", output.audio, output.audio_sample_rate);
    }

    std::cout << "\nPerformance metrics:\n"
              << "  Load time: " << output.performance_stat.get_load_time() << " ms\n"
              << "  Generate duration: " << output.performance_stat.get_generate_duration() << " ms\n"
              << "  Transformer duration: " << output.performance_stat.get_transformer_infer_duration().mean << " ms\n"
              << "  VAE decoder duration: " << output.performance_stat.get_vae_decoder_infer_duration() << " ms\n";

    return EXIT_SUCCESS;
} catch (const std::exception& error) {
    try {
        std::cerr << error.what() << '\n';
    } catch (const std::ios_base::failure&) {}
    return EXIT_FAILURE;
} catch (...) {
    try {
        std::cerr << "Non-exception object thrown\n";
    } catch (const std::ios_base::failure&) {}
    return EXIT_FAILURE;
}
