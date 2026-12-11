// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <ctime>
#include <cstdlib>
#include <filesystem>

#include "openvino/genai/image_generation/image2image_pipeline.hpp"

#include "image_generation/stable_diffusion_pipeline.hpp"
#include "image_generation/stable_diffusion_xl_pipeline.hpp"
#include "image_generation/stable_diffusion_3_pipeline.hpp"
#include "image_generation/flux_pipeline.hpp"
#include "image_generation/flux2_klein_pipeline.hpp"
#include "image_generation/qwen_image_pipeline.hpp"
#include "image_generation/qwen_image21_pipeline.hpp"
#include "image_generation/zimage_pipeline.hpp"

#include "utils.hpp"

namespace ov {
namespace genai {

Image2ImagePipeline::Image2ImagePipeline(const std::filesystem::path& root_dir) {
    const std::string class_name = get_class_name(root_dir);

    auto start_time = std::chrono::steady_clock::now();
    if (class_name == "StableDiffusionPipeline" || class_name == "LatentConsistencyModelPipeline") {
        m_impl = std::make_shared<StableDiffusionPipeline>(PipelineType::IMAGE_2_IMAGE, root_dir);
    } else if (class_name == "StableDiffusionXLPipeline") {
        m_impl = std::make_shared<StableDiffusionXLPipeline>(PipelineType::IMAGE_2_IMAGE, root_dir);
    } else if (class_name == "FluxPipeline") {
        m_impl = std::make_shared<FluxPipeline>(PipelineType::IMAGE_2_IMAGE, root_dir);
    } else if (class_name == "Flux2KleinPipeline") {
        m_impl = std::make_shared<Flux2KleinPipeline>(PipelineType::IMAGE_2_IMAGE, root_dir);
    } else if (class_name == "StableDiffusion3Pipeline") {
        m_impl = std::make_shared<StableDiffusion3Pipeline>(PipelineType::IMAGE_2_IMAGE, root_dir);
    } else if (class_name == "QwenImagePipeline") {
        m_impl = std::make_shared<QwenImagePipeline>(PipelineType::IMAGE_2_IMAGE, root_dir);
    } else if (class_name == "QwenImage21Pipeline") {
        m_impl = std::make_shared<QwenImage21Pipeline>(PipelineType::IMAGE_2_IMAGE, root_dir);
    } else if (class_name == "ZImagePipeline") {
        m_impl = std::make_shared<ZImagePipeline>(PipelineType::IMAGE_2_IMAGE, root_dir);
    } else {
        OPENVINO_THROW("Unsupported image to image generation pipeline '", class_name, "'");
    }
    m_impl->save_load_time(start_time);
}

Image2ImagePipeline::Image2ImagePipeline(const std::filesystem::path& root_dir, const std::string& device, const ov::AnyMap& properties) {
    const std::string class_name = get_class_name(root_dir);
    const auto compile_properties =
        utils::with_gpu_memory_pool_group(device, properties, utils::make_gpu_memory_pool_group_id("genai_diffusion"));

    auto start_time = std::chrono::steady_clock::now();
    if (class_name == "StableDiffusionPipeline" || class_name == "LatentConsistencyModelPipeline") {
        m_impl = std::make_shared<StableDiffusionPipeline>(PipelineType::IMAGE_2_IMAGE,
                                                           root_dir,
                                                           device,
                                                           compile_properties);
    } else if (class_name == "StableDiffusionXLPipeline") {
        m_impl = std::make_shared<StableDiffusionXLPipeline>(PipelineType::IMAGE_2_IMAGE,
                                                             root_dir,
                                                             device,
                                                             compile_properties);
    } else if (class_name == "FluxPipeline") {
        m_impl = std::make_shared<FluxPipeline>(PipelineType::IMAGE_2_IMAGE, root_dir, device, compile_properties);
    } else if (class_name == "Flux2KleinPipeline") {
        m_impl =
            std::make_shared<Flux2KleinPipeline>(PipelineType::IMAGE_2_IMAGE, root_dir, device, compile_properties);
    } else if (class_name == "StableDiffusion3Pipeline") {
        m_impl = std::make_shared<StableDiffusion3Pipeline>(PipelineType::IMAGE_2_IMAGE,
                                                            root_dir,
                                                            device,
                                                            compile_properties);
    } else if (class_name == "QwenImagePipeline") {
        m_impl = std::make_shared<QwenImagePipeline>(PipelineType::IMAGE_2_IMAGE, root_dir, device, compile_properties);
    } else if (class_name == "QwenImage21Pipeline") {
        m_impl =
            std::make_shared<QwenImage21Pipeline>(PipelineType::IMAGE_2_IMAGE, root_dir, device, compile_properties);
    } else if (class_name == "ZImagePipeline") {
        m_impl = std::make_shared<ZImagePipeline>(PipelineType::IMAGE_2_IMAGE, root_dir, device, compile_properties);
    } else {
        OPENVINO_THROW("Unsupported image to image generation pipeline '", class_name, "'");
    }
    m_impl->save_load_time(start_time);
}

Image2ImagePipeline::Image2ImagePipeline(const InpaintingPipeline& pipe) {
    auto start_time = std::chrono::steady_clock::now();
    if (auto stable_diffusion_xl = std::dynamic_pointer_cast<StableDiffusionXLPipeline>(pipe.m_impl); stable_diffusion_xl != nullptr) {
        m_impl = std::make_shared<StableDiffusionXLPipeline>(PipelineType::IMAGE_2_IMAGE, *stable_diffusion_xl);
    } else if (auto stable_diffusion = std::dynamic_pointer_cast<StableDiffusionPipeline>(pipe.m_impl); stable_diffusion != nullptr) {
        m_impl = std::make_shared<StableDiffusionPipeline>(PipelineType::IMAGE_2_IMAGE, *stable_diffusion);
    } else if (auto flux = std::dynamic_pointer_cast<FluxPipeline>(pipe.m_impl); flux != nullptr) {
        m_impl = std::make_shared<FluxPipeline>(PipelineType::IMAGE_2_IMAGE, *flux);
    } else if (auto flux2_klein = std::dynamic_pointer_cast<Flux2KleinPipeline>(pipe.m_impl); flux2_klein != nullptr) {
        m_impl = std::make_shared<Flux2KleinPipeline>(PipelineType::IMAGE_2_IMAGE, *flux2_klein);
    } else if (auto stable_diffusion_3 = std::dynamic_pointer_cast<StableDiffusion3Pipeline>(pipe.m_impl); stable_diffusion_3 != nullptr) {
        m_impl = std::make_shared<StableDiffusion3Pipeline>(PipelineType::IMAGE_2_IMAGE, *stable_diffusion_3);
    } else if (auto qwen_image = std::dynamic_pointer_cast<QwenImagePipeline>(pipe.m_impl); qwen_image != nullptr) {
        m_impl = std::make_shared<QwenImagePipeline>(PipelineType::IMAGE_2_IMAGE, *qwen_image);
    } else {
        OPENVINO_THROW("Cannot convert specified InpaintingPipeline to Image2ImagePipeline");
    }
    m_impl->save_load_time(start_time);
}

Image2ImagePipeline::Image2ImagePipeline(const std::shared_ptr<DiffusionPipeline>& impl)
    : m_impl(impl) {
    assert(m_impl != nullptr);
}

Image2ImagePipeline Image2ImagePipeline::stable_diffusion(
    const std::shared_ptr<Scheduler>& scheduler,
    const CLIPTextModel& clip_text_model,
    const UNet2DConditionModel& unet,
    const AutoencoderKL& vae) {
    auto impl = std::make_shared<StableDiffusionPipeline>(PipelineType::IMAGE_2_IMAGE, clip_text_model, unet, vae);

    assert(scheduler != nullptr);
    impl->set_scheduler(scheduler);

    return Image2ImagePipeline(impl);
}

Image2ImagePipeline Image2ImagePipeline::latent_consistency_model(
    const std::shared_ptr<Scheduler>& scheduler,
    const CLIPTextModel& clip_text_model,
    const UNet2DConditionModel& unet,
    const AutoencoderKL& vae) {
    auto impl = std::make_shared<StableDiffusionPipeline>(PipelineType::IMAGE_2_IMAGE, clip_text_model, unet, vae);

    assert(scheduler != nullptr);
    impl->set_scheduler(scheduler);

    return Image2ImagePipeline(impl);
}

Image2ImagePipeline Image2ImagePipeline::stable_diffusion_xl(
    const std::shared_ptr<Scheduler>& scheduler,
    const CLIPTextModel& clip_text_model,
    const CLIPTextModelWithProjection& clip_text_model_with_projection,
    const UNet2DConditionModel& unet,
    const AutoencoderKL& vae) {
    auto impl = std::make_shared<StableDiffusionXLPipeline>(PipelineType::IMAGE_2_IMAGE, clip_text_model, clip_text_model_with_projection, unet, vae);

    assert(scheduler != nullptr);
    impl->set_scheduler(scheduler);

    return Image2ImagePipeline(impl);
}

Image2ImagePipeline Image2ImagePipeline::flux(
    const std::shared_ptr<Scheduler>& scheduler,
    const CLIPTextModel& clip_text_model,
    const T5EncoderModel t5_encoder_model,
    const FluxTransformer2DModel& transformer,
    const AutoencoderKL& vae){
    auto impl = std::make_shared<FluxPipeline>(PipelineType::IMAGE_2_IMAGE, clip_text_model, t5_encoder_model, transformer, vae);

    assert(scheduler != nullptr);
    impl->set_scheduler(scheduler);

    return Image2ImagePipeline(impl);
}

Image2ImagePipeline Image2ImagePipeline::stable_diffusion_3(
    const std::shared_ptr<Scheduler>& scheduler,
    const CLIPTextModelWithProjection& clip_text_model_1,
    const CLIPTextModelWithProjection& clip_text_model_2,
    const T5EncoderModel& t5_encoder_model,
    const SD3Transformer2DModel& transformer,
    const AutoencoderKL& vae){
    auto impl = std::make_shared<StableDiffusion3Pipeline>(PipelineType::IMAGE_2_IMAGE, clip_text_model_1, clip_text_model_2, t5_encoder_model, transformer, vae);

    assert(scheduler != nullptr);
    impl->set_scheduler(scheduler);

    return Image2ImagePipeline(impl);
}

Image2ImagePipeline Image2ImagePipeline::stable_diffusion_3(
    const std::shared_ptr<Scheduler>& scheduler,
    const CLIPTextModelWithProjection& clip_text_model_1,
    const CLIPTextModelWithProjection& clip_text_model_2,
    const SD3Transformer2DModel& transformer,
    const AutoencoderKL& vae){
    auto impl = std::make_shared<StableDiffusion3Pipeline>(PipelineType::IMAGE_2_IMAGE, clip_text_model_1, clip_text_model_2, transformer, vae);

    assert(scheduler != nullptr);
    impl->set_scheduler(scheduler);

    return Image2ImagePipeline(impl);
}

ImageGenerationConfig Image2ImagePipeline::get_generation_config() const {
    return m_impl->get_generation_config();
}

void Image2ImagePipeline::set_generation_config(const ImageGenerationConfig& generation_config) {
    m_impl->set_generation_config(generation_config);
}

void Image2ImagePipeline::set_scheduler(std::shared_ptr<Scheduler> scheduler) {
    m_impl->set_scheduler(scheduler);
}

void Image2ImagePipeline::reshape(const int num_images_per_prompt, const int height, const int width, const float guidance_scale) {
    auto start_time = std::chrono::steady_clock::now();
    m_impl->reshape(num_images_per_prompt, height, width, guidance_scale);
    m_impl->save_load_time(start_time);
}

void Image2ImagePipeline::compile(const std::string& device, const ov::AnyMap& properties) {
    auto start_time = std::chrono::steady_clock::now();
    m_impl->compile(device, properties);
    m_impl->save_load_time(start_time);
}

void Image2ImagePipeline::compile(const std::string& text_encode_device,
                                  const std::string& denoise_device,
                                  const std::string& vae_device,
                                  const ov::AnyMap& properties) {
    auto start_time = std::chrono::steady_clock::now();
    m_impl->compile(text_encode_device, denoise_device, vae_device, properties);
    m_impl->save_load_time(start_time);
}

ov::Tensor Image2ImagePipeline::generate(const std::string& positive_prompt, ov::Tensor initial_image, const ov::AnyMap& properties) {
    OPENVINO_ASSERT(initial_image, "Initial image cannot be empty when passed to Image2ImagePipeline::generate");
    return m_impl->generate(positive_prompt, initial_image, {}, properties);
}

ov::Tensor Image2ImagePipeline::generate(const std::string& positive_prompt, const std::vector<ov::Tensor>& initial_images, const ov::AnyMap& properties) {
    OPENVINO_ASSERT(!initial_images.empty(), "Initial images cannot be empty when passed to Image2ImagePipeline::generate");
    for (const ov::Tensor& initial_image : initial_images) {
        OPENVINO_ASSERT(initial_image, "Initial image cannot be empty when passed to Image2ImagePipeline::generate");
    }
    return m_impl->generate(positive_prompt, initial_images, properties);
}

ov::Tensor Image2ImagePipeline::decode(const ov::Tensor latent) {
    return m_impl->decode(latent);
}

ImageGenerationPerfMetrics Image2ImagePipeline::get_performance_metrics() {
    return m_impl->get_performance_metrics();
}

void Image2ImagePipeline::export_model(const std::filesystem::path& export_path) {
    OPENVINO_ASSERT(std::dynamic_pointer_cast<StableDiffusionXLPipeline>(m_impl),
                     "Blob export is supported only for Stable Diffusion XL pipelines");
    m_impl->export_model(export_path);
}

Image2ImagePipeline Image2ImagePipeline::clone() {
    Image2ImagePipeline pipe(m_impl->clone());
    return pipe;
}

}  // namespace genai
}  // namespace ov
