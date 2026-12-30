// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::genai {

struct BagelImageGenerationConfig {
    // Text-to-image output size; 0 selects 512 capped to the largest size the model supports.
    // Image editing and frames keep the VAE resolution of the last input image
    size_t height = 0;
    size_t width = 0;
    // Image editing and frames: override the vae_min_size / vae_max_size of the image processor; the input images
    // are resized so their long edge is at most max and their short edge at least min, in multiples of the stride
    std::optional<int> vae_min_size;
    std::optional<int> vae_max_size;
    size_t num_inference_steps = 50;
    // Shifts the timestep schedule toward noise; 1 is the uniform schedule
    float timestep_shift = 3.0f;
    // Text guidance scale, 1 disables text guidance
    float cfg_text_scale = 4.0f;
    // Image editing and frames only; refines text guidance, so it needs cfg_text_scale > 1
    float cfg_img_scale = 2.0f;
    // Guidance applies for timesteps low < t <= high; (0.4, 1.0] for text-to-image, (0.0, 1.0] otherwise
    std::optional<std::pair<float, float>> cfg_interval;
    // Lower bound of the renormalization scale
    float cfg_renorm_min = 0.0f;
    // "global", "channel" or "text_channel"; "global" for text-to-image, "text_channel" otherwise, as BAGEL
    std::optional<std::string> cfg_renorm_type;
    // Initial noise matches numpy.random.RandomState(seed).randn
    uint32_t seed = 0;
    // Frames only: one text per input frame; "Frame i (t-k):" ... "Frame N (t, current):" if not set
    std::optional<std::vector<std::string>> frame_labels;
    // Called after each denoising step with (step, number of steps, latent tokens [height * width, patch size]);
    // returns true to cancel the generation, which then returns an empty tensor
    std::function<bool(size_t, size_t, ov::Tensor&)> callback;
};

struct BagelPerfMetrics {
    // compile_model per model, plus first-use compile of each NPUW_BAGEL static variant on NPU
    std::vector<std::pair<std::string, float>> compile_ms;
    // Per call, variant compile excluded
    std::vector<std::pair<std::string, float>> infer_ms;
    // Sum of first calls of new variants (compile + one inference)
    float first_call_ms = 0.0f;
};

// BAGEL image generation engine behind Text2ImagePipeline and Image2ImagePipeline. It runs the stateless
// mixture-of-transformers model of the export with the KV cache on the host, so the guidance branches share it.
// Images are u8 RGB tensors with [1, H, W, 3] or [H, W, 3] layout.
class BagelEngine {
public:
    // properties: "BAGEL_CONFIG_FILE" names a JSON file of compile properties: top-level entries apply to all models,
    // an object named after a model (language_model, vision_embeddings, vae_decoder_3img, ...) to that model only
    BagelEngine(const std::filesystem::path& models_path, const std::string& device, const ov::AnyMap& properties);
    ~BagelEngine();

    // u8 [1, height, width, 3]
    ov::Tensor generate_image(const std::string& prompt, const BagelImageGenerationConfig& config);

    // u8 [1, H, W, 3] at the VAE resolution of the last input image
    ov::Tensor edit_image(const std::vector<ov::Tensor>& images,
                          const std::string& prompt,
                          const BagelImageGenerationConfig& config);

    // u8 [num_frames, H, W, 3]: the next frames after `frames` (oldest first), as a world model. Frame k starts from
    // the noise of seed + k and replaces the oldest frame of the window; all frames decode at the end
    ov::Tensor generate_frames(const std::vector<ov::Tensor>& frames,
                               const std::string& prompt,
                               size_t num_frames,
                               const BagelImageGenerationConfig& config);

    BagelPerfMetrics get_perf_metrics() const;
    void reset_perf_metrics();

    // An engine with its own infer requests on the compiled models of this one, so both can generate concurrently
    std::shared_ptr<BagelEngine> clone() const;

private:
    class Impl;
    explicit BagelEngine(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> m_impl;
};

// An optimum-intel export (config.json model_type "bagel") or the original BAGEL IR set (bagel_ov_config.json)
bool is_bagel_model_dir(const std::filesystem::path& models_dir);

}  // namespace ov::genai
