// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>

#include "generation_config_utils.hpp"
#include "image_generation/numpy_utils.hpp"
#include "image_generation/schedulers/ischeduler.hpp"
#include "image_generation/threaded_callback.hpp"
#include "logger.hpp"
#include "lora/helper.hpp"
#include "openvino/genai/image_generation/t5_encoder_model.hpp"
#include "openvino/genai/video_generation/autoencoder_kl_wan.hpp"
#include "openvino/genai/video_generation/wan_transformer_3d_model.hpp"
#include "utils.hpp"
#include "video_generation/video_generation_utils.hpp"
#include "video_generation/video_pipeline.hpp"

namespace ov::genai {

namespace wan {

// Defaults of diffusers 'WanPipeline.__call__' (Wan2.1)
inline const VideoGenerationConfig WAN_DEFAULT_CONFIG = VideoGenerationConfig{
    std::nullopt,  // negative_prompt
    1,             // num_videos_per_prompt
    nullptr,       // generator
    5.0f,          // guidance_scale
    480,           // height
    832,           // width
    50,            // num_inference_steps
    512,           // max_sequence_length
    0.0f,          // guidance_rescale
    81,            // num_frames
    16.0f,         // frame_rate
    std::nullopt   // taylorseer_config
};

// Wan2.2 TI2V-5B, as recommended by its model card: 1280x704, 121 frames at 24 fps
inline const VideoGenerationConfig WAN2_2_TI2V_DEFAULT_CONFIG = VideoGenerationConfig{
    std::nullopt,  // negative_prompt
    1,             // num_videos_per_prompt
    nullptr,       // generator
    5.0f,          // guidance_scale
    704,           // height
    1280,          // width
    50,            // num_inference_steps
    512,           // max_sequence_length
    0.0f,          // guidance_rescale
    121,           // num_frames
    24.0f,         // frame_rate
    std::nullopt   // taylorseer_config
};

// diffusers 'prompt_clean' without ftfy / HTML unescaping: collapses whitespace runs and strips the ends
inline std::string prompt_clean(const std::string& text) {
    std::string result;
    result.reserve(text.size());
    bool pending_space = false;
    for (char c : text) {
        if (std::isspace(static_cast<unsigned char>(c))) {
            pending_space = !result.empty();
        } else {
            if (pending_space) {
                result.push_back(' ');
                pending_space = false;
            }
            result.push_back(c);
        }
    }
    return result;
}

}  // namespace wan

/// @brief Port of diffusers' WanPipeline (text-to-video) for the single-transformer Wan models, e.g. Wan2.1 and
/// Wan2.2 TI2V-5B. The two-transformer Wan2.2 A14B checkpoints (`transformer_2`) are not supported.
class WanPipeline : public VideoPipeline {
    std::filesystem::path m_models_dir;
    std::shared_ptr<IScheduler> m_scheduler;
    std::shared_ptr<T5EncoderModel> m_text_encoder;
    std::shared_ptr<WanTransformer3DModel> m_transformer;
    std::shared_ptr<AutoencoderKLWan> m_vae;
    const VideoGenerationConfig* m_default_config = &wan::WAN_DEFAULT_CONFIG;

    struct PromptEmbeds {
        ov::Tensor positive;
        ov::Tensor negative;  // empty without CFG
    };

    // An encoder compiled for one prompt (reshape without CFG) encodes the two CFG prompts in separate calls: the
    // transformer runs once per prompt anyway, so only the text encoder depends on the compiled batch.
    PromptEmbeds encode_prompt(const std::string& positive_prompt,
                               const std::string& negative_prompt,
                               const VideoGenerationConfig& config,
                               bool do_classifier_free_guidance,
                               bool encode_separately) {
        if (!do_classifier_free_guidance || !encode_separately) {
            return encode_prompts(positive_prompt, negative_prompt, config, do_classifier_free_guidance);
        }
        PromptEmbeds result;
        result.negative = encode_prompts(negative_prompt, "", config, false).positive;
        const float negative_duration = m_perf_metrics.encoder_inference_duration["text_encoder"];
        result.positive = encode_prompts(positive_prompt, "", config, false).positive;
        m_perf_metrics.encoder_inference_duration["text_encoder"] += negative_duration;
        return result;
    }

    // Mirrors 'WanPipeline.encode_prompt': the embeddings of padding tokens are zeroed
    PromptEmbeds encode_prompts(const std::string& positive_prompt,
                                const std::string& negative_prompt,
                                const VideoGenerationConfig& config,
                                bool do_classifier_free_guidance) {
        const auto infer_start = std::chrono::steady_clock::now();
        const int max_sequence_length = config.max_sequence_length;
        ov::Tensor embeds = m_text_encoder->infer(wan::prompt_clean(positive_prompt),
                                                  wan::prompt_clean(negative_prompt),
                                                  do_classifier_free_guidance,
                                                  max_sequence_length,
                                                  {ov::genai::pad_to_max_length(true),
                                                   ov::genai::max_length(max_sequence_length),
                                                   ov::genai::add_special_tokens(true)});
        m_perf_metrics.encoder_inference_duration["text_encoder"] =
            Ms{std::chrono::steady_clock::now() - infer_start}.count();

        const ov::Tensor mask = m_text_encoder->get_prompt_attention_mask();
        const ov::Shape shape = embeds.get_shape();  // [neg?, pos] x [L, D]
        OPENVINO_ASSERT(shape.size() == 3 && embeds.get_element_type() == ov::element::f32,
                        "Wan text encoder must return f32 [B, L, D] hidden states");
        const size_t batch = shape[0], seq_len = shape[1], dim = shape[2];
        OPENVINO_ASSERT(mask.get_size() == batch * seq_len, "Unexpected text encoder attention mask size");

        auto take = [&](size_t index) {
            ov::Tensor result(ov::element::f32, {1, seq_len, dim});
            const float* src = embeds.data<const float>() + index * seq_len * dim;
            float* dst = result.data<float>();
            for (size_t token = 0; token < seq_len; ++token) {
                const size_t mask_index = index * seq_len + token;
                const int64_t keep = mask.get_element_type() == ov::element::i32
                                         ? mask.data<const int32_t>()[mask_index]
                                         : mask.data<const int64_t>()[mask_index];
                if (keep) {
                    std::memcpy(dst + token * dim, src + token * dim, dim * sizeof(float));
                } else {
                    std::fill_n(dst + token * dim, dim, 0.0f);
                }
            }
            return numpy_utils::repeat(result, config.num_videos_per_prompt);
        };

        PromptEmbeds result;
        if (do_classifier_free_guidance) {
            OPENVINO_ASSERT(batch == 2, "Expected negative and positive text embeddings");
            result.negative = take(0);
            result.positive = take(1);
        } else {
            result.positive = take(0);
        }
        return result;
    }

    // latents / (1 / latents_std) + latents_mean, as diffusers does before decoding
    ov::Tensor denormalize_latents(const ov::Tensor& latent) const {
        const ov::Shape shape = latent.get_shape();
        OPENVINO_ASSERT(shape.size() == 5, "Wan latents must be [B, C, F, H, W]");
        const auto& vae_config = m_vae->get_config();
        OPENVINO_ASSERT(shape[1] == vae_config.z_dim,
                        "Latent channels (", shape[1], ") differ from the VAE 'z_dim' (", vae_config.z_dim, ")");
        ov::Tensor result(ov::element::f32, shape);
        const size_t plane = shape[2] * shape[3] * shape[4];
        const float* src = latent.data<const float>();
        float* dst = result.data<float>();
        for (size_t b = 0; b < shape[0]; ++b) {
            for (size_t c = 0; c < shape[1]; ++c) {
                const float std_inv = 1.0f / vae_config.latents_std[c];
                const float mean = vae_config.latents_mean[c];
                const size_t offset = (b * shape[1] + c) * plane;
                for (size_t i = 0; i < plane; ++i) {
                    dst[offset + i] = src[offset + i] / std_inv + mean;
                }
            }
        }
        return result;
    }

    // Mirrors the size adjustments of 'WanPipeline.__call__'
    void adjust_sizes(VideoGenerationConfig& config) const {
        // 'WanPipeline.check_inputs' rejects sizes that are not multiples of 16 before the rounding below
        OPENVINO_ASSERT(config.height % 16 == 0 && config.width % 16 == 0,
                        "'height' and 'width' have to be divisible by 16 but are ",
                        config.height,
                        " and ",
                        config.width);
        const int64_t temporal = m_vae->get_config().scale_factor_temporal;
        if ((static_cast<int64_t>(config.num_frames) - 1) % temporal != 0) {
            const size_t adjusted = std::max<size_t>(config.num_frames / temporal * temporal + 1, 1);
            GENAI_WARN("'num_frames - 1' has to be divisible by ", temporal, ". Rounding ", config.num_frames, " to ",
                       adjusted);
            config.num_frames = adjusted;
        }
        const auto& patch_size = m_transformer->get_config().patch_size;
        const int64_t spatial = m_vae->get_config().scale_factor_spatial;
        const int64_t h_multiple_of = spatial * static_cast<int64_t>(patch_size[1]);
        const int64_t w_multiple_of = spatial * static_cast<int64_t>(patch_size[2]);
        const int64_t height = config.height / h_multiple_of * h_multiple_of;
        const int64_t width = config.width / w_multiple_of * w_multiple_of;
        if (height != config.height || width != config.width) {
            GENAI_WARN("'height' and 'width' must be multiples of (", h_multiple_of, ", ", w_multiple_of,
                       "). Adjusting (", config.height, ", ", config.width, ") -> (", height, ", ", width, ")");
            config.height = height;
            config.width = width;
        }
        video_generation_utils::check_video_size(config.height, config.width, h_multiple_of);
    }

    static void check_inputs(const VideoGenerationConfig& config) {
        OPENVINO_ASSERT(config.max_sequence_length > 0, "'max_sequence_length' must be positive");
        OPENVINO_ASSERT(config.num_inference_steps > 0, "'num_inference_steps' must be positive");
        OPENVINO_ASSERT(config.guidance_rescale.value_or(0.0f) == 0.0f,
                        "'guidance_rescale' is not supported by Wan pipelines");
        OPENVINO_ASSERT(!config.taylorseer_config.has_value(), "TaylorSeer is not supported by Wan pipelines");
        OPENVINO_ASSERT(!config.adapters.has_value() || config.adapters->get_adapters().empty(),
                        "LoRA adapters are not supported by Wan pipelines");
        OPENVINO_ASSERT(!config.audio_guidance_scale.has_value() && !config.audio_guidance_rescale.has_value() &&
                            !config.stg_scale.has_value() && !config.audio_stg_scale.has_value() &&
                            !config.modality_scale.has_value() && !config.audio_modality_scale.has_value() &&
                            !config.spatio_temporal_guidance_blocks.has_value(),
                        "Audio, spatio-temporal and modality guidance are not supported by Wan pipelines");
        check_decode_controls(config);
    }

    // The Wan VAE decoder is not timestep-conditioned.
    static void check_decode_controls(const VideoGenerationConfig& config) {
        OPENVINO_ASSERT(!config.decode_timestep.has_value() && !config.decode_noise_scale.has_value(),
                        "decode_timestep and decode_noise_scale are not supported by Wan pipelines");
    }

    static bool do_classifier_free_guidance(float guidance_scale) {
        return guidance_scale > 1.0f;
    }

public:
    explicit WanPipeline(const std::filesystem::path& root_dir,
                         std::chrono::steady_clock::time_point start_time = std::chrono::steady_clock::now())
        : m_models_dir(root_dir) {
        const std::filesystem::path model_index_path = root_dir / "model_index.json";
        std::ifstream file(model_index_path);
        OPENVINO_ASSERT(file.is_open(), "Failed to open ", model_index_path);
        const nlohmann::json data = nlohmann::json::parse(file);

        // Wan2.2 A14B switches to a second, low-noise transformer at 'boundary_ratio'
        const bool has_transformer_2 = data.contains("transformer_2") && data["transformer_2"].is_array() &&
                                       !data["transformer_2"][0].is_null();
        OPENVINO_ASSERT(!has_transformer_2 && (!data.contains("boundary_ratio") || data["boundary_ratio"].is_null()),
                        "Wan pipelines with a second transformer ('transformer_2', e.g. Wan2.2 A14B) are not supported");

        m_scheduler = video_generation_utils::cast_scheduler(
            Scheduler::from_config(root_dir / "scheduler/scheduler_config.json"));

        const std::string text_encoder = data["text_encoder"][1].get<std::string>();
        OPENVINO_ASSERT(text_encoder == "UMT5EncoderModel" || text_encoder == "T5EncoderModel",
                        "Unsupported '", text_encoder, "' text encoder type");
        m_text_encoder = std::make_shared<T5EncoderModel>(root_dir / "text_encoder");

        const std::string transformer = data["transformer"][1].get<std::string>();
        OPENVINO_ASSERT(transformer == "WanTransformer3DModel", "Unsupported '", transformer, "' Transformer type");
        m_transformer = std::make_shared<WanTransformer3DModel>(root_dir / "transformer");

        const std::string vae = data["vae"][1].get<std::string>();
        OPENVINO_ASSERT(vae == "AutoencoderKLWan", "Unsupported '", vae, "' VAE decoder type");
        m_vae = std::make_shared<AutoencoderKLWan>(root_dir / "vae_decoder");

        // 'expand_timesteps' (a timestep per latent token) is set only by Wan2.2 TI2V
        bool expand_timesteps = false;
        utils::read_json_param(data, "expand_timesteps", expand_timesteps);
        OPENVINO_ASSERT(expand_timesteps == (m_transformer->get_timestep_rank() == 2),
                        "'expand_timesteps' of model_index.json does not match the transformer's 'timestep' rank");
        m_default_config = expand_timesteps ? &wan::WAN2_2_TI2V_DEFAULT_CONFIG : &wan::WAN_DEFAULT_CONFIG;
        m_generation_config = *m_default_config;

        m_load_time = Ms{std::chrono::steady_clock::now() - start_time};
    }

    WanPipeline(const std::filesystem::path& models_dir,
                const std::string& device,
                const ov::AnyMap& properties,
                std::chrono::steady_clock::time_point start_time = std::chrono::steady_clock::now())
        : WanPipeline(models_dir, start_time) {
        compile(device, properties);
        m_load_time = Ms{std::chrono::steady_clock::now() - start_time};
    }

    std::shared_ptr<VideoPipeline> clone() override {
        OPENVINO_ASSERT(m_is_compiled, "Cannot clone an uncompiled WanPipeline");
        auto cloned = std::make_shared<WanPipeline>(*this);
        cloned->m_generation_config.generator.reset();
        cloned->m_scheduler = video_generation_utils::cast_scheduler(
            Scheduler::from_config(m_models_dir / "scheduler/scheduler_config.json"));
        cloned->m_text_encoder = m_text_encoder->clone();
        cloned->m_transformer = std::make_shared<WanTransformer3DModel>(m_transformer->clone());
        cloned->m_vae = std::make_shared<AutoencoderKLWan>(m_vae->clone());
        return cloned;
    }

    // The conditional and unconditional passes are separate transformer calls at batch N, as in diffusers
    size_t get_transformer_expected_batch_size() const override {
        return 0;
    }

    void reshape_models(const VideoGenerationConfig& generation_config, size_t batch_size_multiplier) override {
        m_reshape_batch_size_multiplier = batch_size_multiplier;
        const auto& vae_config = m_vae->get_config();
        const int64_t num_videos = static_cast<int64_t>(generation_config.num_videos_per_prompt);
        m_text_encoder->reshape(static_cast<int>(batch_size_multiplier), generation_config.max_sequence_length);
        m_transformer->reshape(num_videos,
                               (static_cast<int64_t>(generation_config.num_frames) - 1) / vae_config.scale_factor_temporal + 1,
                               generation_config.height / vae_config.scale_factor_spatial,
                               generation_config.width / vae_config.scale_factor_spatial,
                               generation_config.max_sequence_length);
        m_vae->reshape(num_videos, generation_config.num_frames, generation_config.height, generation_config.width);
    }

    VideoGenerationResult generate(const std::string& positive_prompt, const ov::AnyMap& properties) override {
        const auto gen_start = std::chrono::steady_clock::now();
        m_perf_metrics.clean_up();

        VideoGenerationConfig config = merge_generation_config(properties);
        check_inputs(config);
        adjust_sizes(config);
        OPENVINO_ASSERT(config.generator, "Generator must not be null");

        const bool use_cfg = do_classifier_free_guidance(config.guidance_scale);
        // 1 when the text encoder was compiled for one prompt, then the CFG prompts are encoded separately
        const size_t batch_size_multiplier = resolve_batch_size_multiplier(config, use_cfg);

        std::shared_ptr<ThreadedCallbackWrapper> callback_ptr = nullptr;
        auto callback_iter = properties.find(ov::genai::callback.name());
        if (callback_iter != properties.end()) {
            callback_ptr = std::make_shared<ThreadedCallbackWrapper>(
                callback_iter->second.as<std::function<bool(size_t, size_t, ov::Tensor&)>>());
            callback_ptr->start();
        }

        const PromptEmbeds prompt_embeds =
            encode_prompt(positive_prompt, config.negative_prompt.value_or(""), config, use_cfg, batch_size_multiplier == 1);

        m_scheduler->set_timesteps(static_cast<size_t>(config.num_inference_steps), 1.0f);
        m_scheduler->set_begin_index(0);
        const std::vector<float> timesteps = m_scheduler->get_float_timesteps();

        // prepare_latents: randn [B, C, (F - 1) / temporal + 1, H / spatial, W / spatial] in float32
        const auto& vae_config = m_vae->get_config();
        const ov::Shape latent_shape{config.num_videos_per_prompt,
                                     m_transformer->get_config().in_channels,
                                     (config.num_frames - 1) / static_cast<size_t>(vae_config.scale_factor_temporal) + 1,
                                     static_cast<size_t>(config.height / vae_config.scale_factor_spatial),
                                     static_cast<size_t>(config.width / vae_config.scale_factor_spatial)};
        ov::Tensor latent = config.generator->randn_tensor(latent_shape);

        for (size_t step = 0; step < timesteps.size(); ++step) {
            const auto step_start = std::chrono::steady_clock::now();
            const float t = timesteps[step];

            auto infer_start = std::chrono::steady_clock::now();
            ov::Tensor noise_pred = m_transformer->infer(latent, t, prompt_embeds.positive);
            m_perf_metrics.raw_metrics.transformer_inference_durations.emplace_back(
                MicroSeconds(PerfMetrics::get_microsec(std::chrono::steady_clock::now() - infer_start)));

            if (use_cfg) {
                infer_start = std::chrono::steady_clock::now();
                const ov::Tensor noise_uncond = m_transformer->infer(latent, t, prompt_embeds.negative);
                m_perf_metrics.raw_metrics.transformer_inference_durations.emplace_back(
                    MicroSeconds(PerfMetrics::get_microsec(std::chrono::steady_clock::now() - infer_start)));

                float* cond = noise_pred.data<float>();
                const float* uncond = noise_uncond.data<const float>();
                for (size_t i = 0; i < noise_pred.get_size(); ++i) {
                    cond[i] = uncond[i] + config.guidance_scale * (cond[i] - uncond[i]);
                }
            }

            latent = m_scheduler->step(noise_pred, latent, step, config.generator)["latent"];

            const auto step_us = PerfMetrics::get_microsec(std::chrono::steady_clock::now() - step_start);
            m_perf_metrics.raw_metrics.iteration_durations.emplace_back(MicroSeconds(step_us));

            if (callback_ptr && callback_ptr->has_callback() &&
                callback_ptr->write(step, timesteps.size(), latent) == CallbackStatus::STOP) {
                callback_ptr->end();
                m_perf_metrics.generate_duration =
                    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - gen_start)
                        .count();
                return {ov::Tensor(ov::element::u8, {}), m_perf_metrics, ov::Tensor(ov::element::f32, ov::Shape{0})};
            }
        }
        if (callback_ptr) {
            callback_ptr->end();
        }

        const auto decode_start = std::chrono::steady_clock::now();
        ov::Tensor video = m_vae->decode(denormalize_latents(latent));
        m_perf_metrics.vae_decoder_inference_duration =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - decode_start)
                .count();
        m_perf_metrics.generate_duration =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - gen_start).count();

        return VideoGenerationResult{video, m_perf_metrics, ov::Tensor(ov::element::f32, ov::Shape{0})};
    }

    VideoGenerationResult decode(const ov::Tensor& latent,
                                 const std::optional<VideoGenerationConfig>& generation_config) override {
        check_decode_controls(generation_config ? *generation_config : m_generation_config);
        const auto decode_start = std::chrono::steady_clock::now();
        ov::Tensor video = m_vae->decode(denormalize_latents(latent));
        // Decode-only metrics: the ones of the preceding generate() describe work this call did not do
        VideoGenerationPerfMetrics decode_metrics{};
        decode_metrics.vae_decoder_inference_duration =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - decode_start)
                .count();
        return VideoGenerationResult{video, std::move(decode_metrics), ov::Tensor(ov::element::f32, ov::Shape{0})};
    }

    void reshape(int64_t num_videos_per_prompt,
                 int64_t num_frames,
                 int64_t height,
                 int64_t width,
                 float guidance_scale) override {
        const auto& patch_size = m_transformer->get_config().patch_size;
        video_generation_utils::check_video_size(height,
                                                 width,
                                                 m_vae->get_config().scale_factor_spatial *
                                                     static_cast<int64_t>(std::max(patch_size[1], patch_size[2])));
        OPENVINO_ASSERT(num_frames > 0 && (num_frames - 1) % m_vae->get_config().scale_factor_temporal == 0,
                        "'num_frames - 1' must be divisible by ", m_vae->get_config().scale_factor_temporal);

        VideoGenerationConfig reshaped_config = m_generation_config;
        reshaped_config.num_videos_per_prompt = num_videos_per_prompt;
        reshaped_config.num_frames = num_frames;
        reshaped_config.height = height;
        reshaped_config.width = width;
        reshaped_config.guidance_scale = guidance_scale;
        reshape_models(reshaped_config, do_classifier_free_guidance(guidance_scale) ? 2 : 1);
    }

    void compile(const std::string& text_encode_device,
                 const std::string& denoise_device,
                 const std::string& vae_device,
                 const ov::AnyMap& properties) override {
        OPENVINO_ASSERT(!m_is_compiled, "WanPipeline has already been compiled");
        std::optional<AdapterConfig> adapters;
        auto filtered_properties = extract_adapters_from_properties(properties, &adapters);
        OPENVINO_ASSERT(!adapters || adapters->get_adapters().empty(),
                        "LoRA adapters are not supported by Wan pipelines");
        m_text_encoder->compile(text_encode_device, *filtered_properties);
        m_transformer->compile(denoise_device, *filtered_properties);
        m_vae->compile(vae_device, *filtered_properties);
        m_is_compiled = true;
        m_compiled_batch_size_multiplier = m_reshape_batch_size_multiplier;
    }

    void compile(const std::string& device, const ov::AnyMap& properties) override {
        compile(device, device, device, properties);
    }

protected:
    void replace_defaults(VideoGenerationConfig& config) const override {
        const VideoGenerationConfig& defaults = *m_default_config;
        if (-1 == config.height) {
            config.height = defaults.height;
        }
        if (-1 == config.width) {
            config.width = defaults.width;
        }
        if (-1 == config.num_inference_steps) {
            config.num_inference_steps = defaults.num_inference_steps;
        }
        if (-1 == config.max_sequence_length) {
            config.max_sequence_length = defaults.max_sequence_length;
        }
        if (!config.guidance_rescale.has_value()) {
            config.guidance_rescale = defaults.guidance_rescale;
        }
        if (0 == config.num_frames) {
            config.num_frames = defaults.num_frames;
        }
        if (!config.frame_rate.has_value()) {
            config.frame_rate = defaults.frame_rate;
        }
    }
};

}  // namespace ov::genai
