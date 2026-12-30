// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstring>
#include <limits>
#include <mutex>

#include "bagel/pipeline.hpp"
#include "image_generation/diffusion_pipeline.hpp"
#include "lora/helper.hpp"
#include "openvino/genai/perf_metrics.hpp"

namespace ov::genai {

// BAGEL-7B-MoT text-to-image, image editing (one or several images) and world-model frames (Image2ImagePipeline with
// `num_frames`). BAGEL-specific generate() properties: cfg_img_scale, cfg_interval, timestep_shift, cfg_renorm_min,
// cfg_renorm_type, vae_min_size, vae_max_size, num_frames and frame_labels, see BagelImageGenerationConfig.
// A pipeline instance runs one generate() at a time; get_performance_metrics() may be polled from another thread.
class BagelImagePipeline : public DiffusionPipeline {
public:
    BagelImagePipeline(PipelineType pipeline_type, const std::filesystem::path& root_dir)
        : DiffusionPipeline(pipeline_type) {
        OPENVINO_ASSERT(pipeline_type != PipelineType::INPAINTING, "BAGEL does not support inpainting");
        m_root_dir = root_dir;
        initialize_generation_config("BagelPipeline");
    }

    BagelImagePipeline(PipelineType pipeline_type,
                       const std::filesystem::path& root_dir,
                       const std::string& device,
                       const ov::AnyMap& properties)
        : BagelImagePipeline(pipeline_type, root_dir) {
        compile(device, device, device, properties);
    }

    // Shares the compiled models of `pipe`, not its infer requests and context: the two pipelines can run concurrently
    BagelImagePipeline(PipelineType pipeline_type, const BagelImagePipeline& pipe)
        : BagelImagePipeline(pipeline_type, pipe.m_root_dir) {
        if (pipe.m_engine) {
            m_engine = pipe.m_engine->clone();
            m_device = pipe.m_device;
            m_properties = pipe.m_properties;
        }
    }

    // BagelEngine::denoise() builds the flow-matching timestep schedule itself, a scheduler would be silently ignored
    void set_scheduler(std::shared_ptr<Scheduler> scheduler) override {
        OPENVINO_THROW("BAGEL builds its own timestep schedule, set_scheduler() is not supported");
    }

    void reshape(const int num_images_per_prompt,
                 const int height,
                 const int width,
                 const float guidance_scale) override {
        OPENVINO_THROW("BAGEL takes the image size per generate() call, reshape() is not supported");
    }

    void compile(const std::string& text_encode_device,
                 const std::string& denoise_device,
                 const std::string& vae_device,
                 const ov::AnyMap& properties) override {
        OPENVINO_ASSERT(text_encode_device == denoise_device && denoise_device == vae_device,
                        "BAGEL runs all its models on one device");
        // an empty adapters property is fine (WWB passes one), the plugins don't know the key
        std::optional<AdapterConfig> adapters;
        const auto engine_properties = extract_adapters_from_properties(properties, &adapters);
        OPENVINO_ASSERT(!adapters || !*adapters, "LoRA adapters are not supported by BAGEL");
        m_engine = std::make_shared<BagelEngine>(m_root_dir, denoise_device, *engine_properties);
        m_device = denoise_device;
        m_properties = properties;
    }

    std::shared_ptr<DiffusionPipeline> clone() override {
        auto pipe = std::make_shared<BagelImagePipeline>(m_pipeline_type, m_root_dir);
        // the compiled models are shared, the infer requests and the generation config are not
        if (m_engine) {
            pipe->m_engine = m_engine->clone();
            pipe->m_device = m_device;
            pipe->m_properties = m_properties;
        }
        pipe->m_generation_config = m_generation_config;
        return pipe;
    }

    std::tuple<ov::Tensor, ov::Tensor, ov::Tensor, ov::Tensor> prepare_latents(
        ov::Tensor initial_image,
        const ImageGenerationConfig& generation_config) override {
        OPENVINO_THROW("prepare_latents() is not supported by BAGEL");
    }

    void compute_hidden_states(const std::string& positive_prompt,
                               const ImageGenerationConfig& generation_config) override {
        OPENVINO_THROW("compute_hidden_states() is not supported by BAGEL");
    }

    void set_lora_adapters(std::optional<AdapterConfig> adapters) override {
        OPENVINO_ASSERT(!adapters || !*adapters, "LoRA adapters are not supported by BAGEL");
    }

    ov::Tensor generate(const std::string& positive_prompt,
                        ov::Tensor initial_image,
                        ov::Tensor mask_image,
                        const ov::AnyMap& properties) override {
        OPENVINO_ASSERT(!mask_image, "BAGEL does not support inpainting");
        return run(positive_prompt,
                   initial_image ? std::vector<ov::Tensor>{initial_image} : std::vector<ov::Tensor>{},
                   properties);
    }

    ov::Tensor generate(const std::string& positive_prompt,
                        const std::vector<ov::Tensor>& initial_images,
                        const ov::AnyMap& properties) override {
        return run(positive_prompt, initial_images, properties);
    }

    ov::Tensor decode(const ov::Tensor latent) override {
        OPENVINO_THROW("BAGEL decodes inside generate(), decode() is not supported");
    }

    ImageGenerationPerfMetrics get_performance_metrics() override {
        std::lock_guard<std::mutex> lock(m_metrics_mutex);
        m_perf_metrics.load_time = m_load_time_ms;
        return m_perf_metrics;
    }

protected:
    void initialize_generation_config(const std::string& class_name) override {
        m_generation_config = ImageGenerationConfig();
        m_generation_config.guidance_scale = 4.0f;
        m_generation_config.num_inference_steps = 50;
    }

    void check_image_size(const int height, const int width) const override {}

    void check_inputs(const ImageGenerationConfig& generation_config, ov::Tensor initial_image) const override {}

    size_t get_config_in_channels() const override {
        return 0;
    }

private:
    static float as_float(const ov::Any& value, const std::string& name) {
        if (value.is<float>()) {
            return value.as<float>();
        }
        if (value.is<double>()) {
            return static_cast<float>(value.as<double>());
        }
        if (value.is<int64_t>()) {
            return static_cast<float>(value.as<int64_t>());
        }
        if (value.is<int>()) {
            return static_cast<float>(value.as<int>());
        }
        OPENVINO_THROW(name, " must be a number");
    }

    static int as_int(const ov::Any& value, const std::string& name) {
        if (value.is<int64_t>()) {
            const auto number = value.as<int64_t>();
            OPENVINO_ASSERT(number >= std::numeric_limits<int>::min() && number <= std::numeric_limits<int>::max(),
                            name,
                            " must fit in a 32-bit integer, got ",
                            number);
            return static_cast<int>(number);
        }
        if (value.is<int>()) {
            return value.as<int>();
        }
        OPENVINO_THROW(name, " must be an integer");
    }

    static std::pair<float, float> as_interval(const ov::Any& value) {
        std::vector<float> bounds;
        if (value.is<std::pair<float, float>>()) {
            const auto interval = value.as<std::pair<float, float>>();
            bounds = {interval.first, interval.second};
        } else if (value.is<std::vector<double>>()) {
            for (double v : value.as<std::vector<double>>()) {
                bounds.push_back(static_cast<float>(v));
            }
        } else if (value.is<std::vector<float>>()) {
            bounds = value.as<std::vector<float>>();
        } else if (value.is<std::vector<int64_t>>()) {
            for (int64_t v : value.as<std::vector<int64_t>>()) {
                bounds.push_back(static_cast<float>(v));
            }
        }
        OPENVINO_ASSERT(bounds.size() == 2, "cfg_interval must be two numbers (low, high)");
        return {bounds[0], bounds[1]};
    }

    // Checked on the configs as given: update_generation_config() always fills in a default generator
    static void reject_unsupported(const ImageGenerationConfig& config) {
        OPENVINO_ASSERT(!config.generator,
                        "BAGEL draws the initial noise as numpy.random.RandomState(rng_seed), a generator is not "
                        "supported");
        OPENVINO_ASSERT(config.max_sequence_length == -1, "max_sequence_length is not supported by BAGEL");
    }

    BagelImageGenerationConfig bagel_config(const ImageGenerationConfig& config,
                                            const ov::AnyMap& properties,
                                            bool has_images) const {
        reject_unsupported(m_generation_config);
        if (const auto whole = properties.find("SD_GENERATION_CONFIG"); whole != properties.end()) {
            reject_unsupported(whole->second.as<ImageGenerationConfig>());
        }
        OPENVINO_ASSERT(properties.find(ov::genai::generator.name()) == properties.end(),
                        "BAGEL draws the initial noise as numpy.random.RandomState(rng_seed), a generator is not "
                        "supported");
        OPENVINO_ASSERT(properties.find(ov::genai::max_sequence_length.name()) == properties.end(),
                        "max_sequence_length is not supported by BAGEL");
        OPENVINO_ASSERT(!config.negative_prompt && !config.negative_prompt_2 && !config.negative_prompt_3 &&
                            !config.prompt_2 && !config.prompt_3,
                        "BAGEL takes a single prompt, without negative prompts");
        OPENVINO_ASSERT(!config.adapters || !*config.adapters, "LoRA adapters are not supported by BAGEL");
        OPENVINO_ASSERT(!config.taylorseer_config.has_value(), "TaylorSeer caching is not supported by BAGEL");
        OPENVINO_ASSERT(config.strength == 1.0f, "BAGEL edits from pure noise, strength must be 1.0");
        OPENVINO_ASSERT((config.height == -1 || config.height > 0) && (config.width == -1 || config.width > 0),
                        "height and width must be positive, or -1 for the default size, got ",
                        config.height,
                        " and ",
                        config.width);
        OPENVINO_ASSERT(!has_images || (config.height <= 0 && config.width <= 0),
                        "BAGEL keeps the size of the last input image, height and width can't be set");
        OPENVINO_ASSERT(config.rng_seed <= std::numeric_limits<uint32_t>::max(), "rng_seed must fit in 32 bits");

        BagelImageGenerationConfig bagel;
        bagel.height = config.height > 0 ? static_cast<size_t>(config.height) : 0;
        bagel.width = config.width > 0 ? static_cast<size_t>(config.width) : 0;
        bagel.num_inference_steps = config.num_inference_steps;
        bagel.cfg_text_scale = config.guidance_scale;
        bagel.seed = static_cast<uint32_t>(config.rng_seed);
        if (const auto callback = properties.find(ov::genai::callback.name()); callback != properties.end()) {
            bagel.callback = callback->second.as<std::function<bool(size_t, size_t, ov::Tensor&)>>();
        }
        for (const auto& [name, value] : properties) {
            if (name == "cfg_img_scale") {
                bagel.cfg_img_scale = as_float(value, name);
            } else if (name == "timestep_shift") {
                bagel.timestep_shift = as_float(value, name);
            } else if (name == "cfg_renorm_min") {
                bagel.cfg_renorm_min = as_float(value, name);
            } else if (name == "cfg_interval") {
                bagel.cfg_interval = as_interval(value);
            } else if (name == "cfg_renorm_type") {
                bagel.cfg_renorm_type = value.as<std::string>();
            } else if (name == "vae_min_size") {
                bagel.vae_min_size = as_int(value, name);
            } else if (name == "vae_max_size") {
                bagel.vae_max_size = as_int(value, name);
            } else if (name == "frame_labels") {
                // an empty Python list arrives as an empty Any
                bagel.frame_labels = value.empty() ? std::vector<std::string>{} : value.as<std::vector<std::string>>();
            }
        }
        return bagel;
    }

    static size_t num_frames(const ov::AnyMap& properties) {
        const auto it = properties.find("num_frames");
        if (it == properties.end()) {
            return 0;
        }
        const int64_t n = it->second.is<int64_t>() ? it->second.as<int64_t>()
                          : it->second.is<int>()   ? it->second.as<int>()
                                                   : static_cast<int64_t>(it->second.as<size_t>());
        OPENVINO_ASSERT(n > 0, "num_frames must be positive, got ", n);
        return static_cast<size_t>(n);
    }

    // [1, H, W, 3] results of each image -> [N, H, W, 3]
    static ov::Tensor concat(const std::vector<ov::Tensor>& images) {
        if (images.size() == 1) {
            return images.front();
        }
        auto shape = images.front().get_shape();
        shape[0] = images.size();
        ov::Tensor out(ov::element::u8, shape);
        auto* dst = static_cast<uint8_t*>(out.data());
        for (const auto& image : images) {
            std::memcpy(dst, image.data(), image.get_byte_size());
            dst += image.get_byte_size();
        }
        return out;
    }

    ov::Tensor run(const std::string& prompt, const std::vector<ov::Tensor>& images, const ov::AnyMap& properties) {
        OPENVINO_ASSERT(m_engine, "BAGEL pipeline is not compiled, call compile() first");
        const auto gen_start = std::chrono::steady_clock::now();
        ImageGenerationConfig config = m_generation_config;
        config.update_generation_config(properties);
        auto bagel = bagel_config(config, properties, !images.empty());
        const size_t frames = num_frames(properties);
        OPENVINO_ASSERT(frames == 0 || !images.empty(), "num_frames needs the input frames as images");
        OPENVINO_ASSERT(config.num_images_per_prompt > 0, "num_images_per_prompt must be positive");
        OPENVINO_ASSERT(frames == 0 || config.num_images_per_prompt == 1,
                        "num_frames generates one sequence of frames, num_images_per_prompt must be 1");

        m_engine->reset_perf_metrics();
        ov::Tensor result;
        if (frames > 0) {
            result = m_engine->generate_frames(images, prompt, frames, bagel);
        } else {
            std::vector<ov::Tensor> outputs;
            const uint32_t seed = bagel.seed;
            for (size_t i = 0; i < config.num_images_per_prompt; ++i) {
                bagel.seed = seed + static_cast<uint32_t>(i);
                outputs.push_back(images.empty() ? m_engine->generate_image(prompt, bagel)
                                                 : m_engine->edit_image(images, prompt, bagel));
                if (outputs.back().get_shape().empty()) {
                    // cancelled by the callback
                    break;
                }
            }
            result = outputs.back().get_shape().empty() ? outputs.back() : concat(outputs);
        }
        collect_metrics(gen_start);
        return result;
    }

    // Built aside and published under the lock, so a poll from another thread never sees a half-filled snapshot
    void collect_metrics(std::chrono::steady_clock::time_point gen_start) {
        ImageGenerationPerfMetrics metrics;
        metrics.vae_encoder_inference_duration = 0.0f;
        metrics.vae_decoder_inference_duration = 0.0f;
        for (const auto& [stage, ms] : m_engine->get_perf_metrics().infer_ms) {
            if (stage == "text_emb") {
                metrics.encoder_inference_duration["text_embeddings"] += ms;
            } else if (stage == "vit") {
                metrics.encoder_inference_duration["vision_embeddings"] += ms;
            } else if (stage == "vae_enc") {
                metrics.vae_encoder_inference_duration += ms;
            } else if (stage == "vae_dec") {
                metrics.vae_decoder_inference_duration += ms;
            } else if (stage == "lm.denoise.infer") {
                metrics.raw_metrics.transformer_inference_durations.emplace_back(MicroSeconds(ms * 1000.0f));
            } else if (stage == "step.cfg" || stage == "step.nocfg") {
                metrics.raw_metrics.iteration_durations.emplace_back(MicroSeconds(ms * 1000.0f));
            } else if (stage.rfind("lm.", 0) == 0 && stage.size() > 6 && stage.substr(stage.size() - 6) == ".infer") {
                metrics.encoder_inference_duration["language_model"] += ms;
            }
        }
        metrics.generate_duration =
            std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - gen_start).count();
        std::lock_guard<std::mutex> lock(m_metrics_mutex);
        metrics.load_time = m_load_time_ms;
        m_perf_metrics = std::move(metrics);
    }

    std::mutex m_metrics_mutex;
    std::shared_ptr<BagelEngine> m_engine;
    std::string m_device;
    ov::AnyMap m_properties;
};

}  // namespace ov::genai
