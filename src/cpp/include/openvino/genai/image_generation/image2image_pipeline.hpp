// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include "openvino/genai/image_generation/inpainting_pipeline.hpp"

namespace ov {
namespace genai {

//
// Image to image pipeline
//

class OPENVINO_GENAI_EXPORTS Image2ImagePipeline {
public:
    explicit Image2ImagePipeline(const std::filesystem::path& models_path);

    Image2ImagePipeline(const std::filesystem::path& models_path, const std::string& device, const ov::AnyMap& properties = {});

    template <typename... Properties,
              typename std::enable_if<ov::util::StringAny<Properties...>::value, bool>::type = true>
    Image2ImagePipeline(const std::filesystem::path& models_path,
                        const std::string& device,
                        Properties&&... properties)
        : Image2ImagePipeline(models_path, device, ov::AnyMap{std::forward<Properties>(properties)...}) { }

    Image2ImagePipeline(const InpaintingPipeline& pipe);

    // creates either LCM or SD pipeline from building blocks
    static Image2ImagePipeline stable_diffusion(
        const std::shared_ptr<Scheduler>& scheduler_type,
        const CLIPTextModel& clip_text_model,
        const UNet2DConditionModel& unet,
        const AutoencoderKL& vae);

    // creates either LCM or SD pipeline from building blocks
    static Image2ImagePipeline latent_consistency_model(
        const std::shared_ptr<Scheduler>& scheduler_type,
        const CLIPTextModel& clip_text_model,
        const UNet2DConditionModel& unet,
        const AutoencoderKL& vae);

    // creates SDXL pipeline from building blocks
    static Image2ImagePipeline stable_diffusion_xl(
        const std::shared_ptr<Scheduler>& scheduler_type,
        const CLIPTextModel& clip_text_model,
        const CLIPTextModelWithProjection& clip_text_model_with_projection,
        const UNet2DConditionModel& unet,
        const AutoencoderKL& vae);

    // creates Flux pipeline from building blocks
    static Image2ImagePipeline flux(
        const std::shared_ptr<Scheduler>& scheduler,
        const CLIPTextModel& clip_text_model,
        const T5EncoderModel t5_encoder_model,
        const FluxTransformer2DModel& transformer,
        const AutoencoderKL& vae);

    // creates SD3 pipeline from building blocks
    static Image2ImagePipeline stable_diffusion_3(
        const std::shared_ptr<Scheduler>& scheduler,
        const CLIPTextModelWithProjection& clip_text_model_1,
        const CLIPTextModelWithProjection& clip_text_model_2,
        const T5EncoderModel& t5_encoder_model,
        const SD3Transformer2DModel& transformer,
        const AutoencoderKL& vae);

    // creates SD3 pipeline from building blocks
    static Image2ImagePipeline stable_diffusion_3(
        const std::shared_ptr<Scheduler>& scheduler,
        const CLIPTextModelWithProjection& clip_text_model_1,
        const CLIPTextModelWithProjection& clip_text_model_2,
        const SD3Transformer2DModel& transformer,
        const AutoencoderKL& vae);
    
    /**
     * Method to clone the pipeline to be used in parallel by another thread.
     * Reuses underlying models and recreates scheduler and generation config.
     * @returns A new pipeline for concurrent usage
     */
    Image2ImagePipeline clone();

    ImageGenerationConfig get_generation_config() const;
    void set_generation_config(const ImageGenerationConfig& generation_config);

    // ability to override scheduler
    void set_scheduler(std::shared_ptr<Scheduler> scheduler);

    // with static shapes performance is better
    void reshape(const int num_images_per_prompt, const int height, const int width, const float guidance_scale);

    void compile(const std::string& device, const ov::AnyMap& properties = {});

    template <typename... Properties>
    ov::util::EnableIfAllStringAny<void, Properties...> compile(
            const std::string& device,
            Properties&&... properties) {
        return compile(device, ov::AnyMap{std::forward<Properties>(properties)...});
    }

    /**
     * Compiles image generation pipeline for given devices for text encoding, denoising, and vae decoding.
     * @param text_encode_device A device to compile text encoder(s) with
     * @param denoise_device A device to compile denoiser (e.g. UNet, SD3 Transformer, etc.) with
     * @param vae_device A device to compile VAE encoder / decoder(s) with
     * @param properties A map of properties which affect models compilation
     * @note If pipeline was compiled before, an exception is thrown.
     */
    void compile(const std::string& text_encode_device,
                 const std::string& denoise_device,
                 const std::string& vae_device,
                 const ov::AnyMap& properties = {});

    template <typename... Properties>
    ov::util::EnableIfAllStringAny<void, Properties...> compile(const std::string& text_encode_device,
                                                                const std::string& denoise_device,
                                                                const std::string& vae_device,
                                                                Properties&&... properties) {
        return compile(text_encode_device,
                       denoise_device,
                       vae_device,
                       ov::AnyMap{std::forward<Properties>(properties)...});
    }

    /**
     * Performs initial image editing conditioned on a text prompt.
     * @param positive_prompt Prompt to generate image(s) from
     * @param initial_image RGB/BGR image of [1, height, width, 3] shape used to initialize latent image
     * @param properties Image generation parameters specified as properties. Values in 'properties' override default value for generation parameters.
     * @returns A tensor which has dimensions [num_images_per_prompt, height, width, channels], where channels is 3
     * for RGB models and 4 for models decoding RGBA, such as Qwen-Image 2.1
     * @note Output image size is the same as initial image size, but rounded down to be divisible by VAE scale factor (usually, 8)
     */
    ov::Tensor generate(const std::string& positive_prompt, ov::Tensor initial_image, const ov::AnyMap& properties = {});

    template <typename... Properties>
    ov::util::EnableIfAllStringAny<ov::Tensor, Properties...> generate(
            const std::string& positive_prompt,
            ov::Tensor initial_image,
            Properties&&... properties) {
        return generate(positive_prompt, initial_image, ov::AnyMap{std::forward<Properties>(properties)...});
    }

    /**
     * Performs image editing conditioned on a text prompt and several reference images.
     * @param positive_prompt Prompt to generate image(s) from
     * @param initial_images RGB/BGR images of [1, height, width, 3] shape the generation is conditioned on. The
     * images may differ in resolution and are referred to as "Picture 1", "Picture 2" and so on by the model.
     * For BAGEL, `num_frames` (int) predicts that many next frames from the images taken as frames, oldest first, and
     * returns [num_frames, height, width, 3]; `frame_labels` (list of str) sets the text before each input frame.
     * `vae_min_size` and `vae_max_size` (int) replace the sizes of preprocessor_config.json between which the input
     * images are resized.
     * @param properties Image generation parameters specified as properties. Values in 'properties' override default value for generation parameters.
     * @returns A tensor which has dimensions [num_images_per_prompt, height, width, channels], where channels is 3
     * for RGB models and 4 for models decoding RGBA, such as Qwen-Image 2.1
     */
    ov::Tensor generate(const std::string& positive_prompt, const std::vector<ov::Tensor>& initial_images, const ov::AnyMap& properties = {});

    template <typename... Properties>
    ov::util::EnableIfAllStringAny<ov::Tensor, Properties...> generate(
            const std::string& positive_prompt,
            const std::vector<ov::Tensor>& initial_images,
            Properties&&... properties) {
        return generate(positive_prompt, initial_images, ov::AnyMap{std::forward<Properties>(properties)...});
    }

    ov::Tensor decode(const ov::Tensor latent);

    ImageGenerationPerfMetrics get_performance_metrics();

    /**
      * @brief Exports compiled models to a specified directory.
      * @param export_path A path to a directory to export compiled models to
      *
      * See @ref ov::genai::blob_path property to load previously exported models and for more details.
      */
    void export_model(const std::filesystem::path& export_path);

private:
    std::shared_ptr<DiffusionPipeline> m_impl;

    explicit Image2ImagePipeline(const std::shared_ptr<DiffusionPipeline>& impl);

    // to create other pipelines from image to image
    friend class Text2ImagePipeline;
    friend class InpaintingPipeline;
};

} // namespace genai
} // namespace ov
