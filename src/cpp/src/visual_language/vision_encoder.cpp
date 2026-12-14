// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <fstream>

#include "vision_encoder.hpp"

#include "utils.hpp"
#include "logger.hpp"

#include "visual_language/qwen2vl/classes.hpp"
#include "visual_language/qwen2_5_vl/classes.hpp"
#include "visual_language/qwen3_vl/classes.hpp"
#include "visual_language/qwen3_5/classes.hpp"
#include "visual_language/qwen4/classes.hpp"
#include "visual_language/qwen3_omni/classes.hpp"
#include "visual_language/phi3_vision/classes.hpp"
#include "visual_language/phi4mm/classes.hpp"
#include "visual_language/minicpm/classes.hpp"
#include "visual_language/nanollava/classes.hpp"
#include "visual_language/llava/classes.hpp"
#include "visual_language/llava_next/classes.hpp"
#include "visual_language/llava_next_video/classes.hpp"
#include "visual_language/internvl_chat/classes.hpp"
#include "visual_language/minicpmv4_6/classes.hpp"
#include "visual_language/gemma3/classes.hpp"
#include "visual_language/gemma3n/classes.hpp"
#include "visual_language/gemma4/classes.hpp"
#include "visual_language/deepseek_ocr2/classes.hpp"
#include "visual_language/videochat_flash/classes.hpp"
#include "visual_language/muse_glimmer/classes.hpp"
#include "visual_language/minicpmv4_7/classes.hpp"
#include "visual_language/mistral3/classes.hpp"
#include "visual_language/lfm3_vl/classes.hpp"
#include "visual_language/molmo2/classes.hpp"

namespace ov::genai {

VisionEncoder::VisionEncoder(const VLMModelSource& source, const std::string& device, const ov::AnyMap properties) {
    resolve_processor_configs(source.get_config_dir());
    auto model_properties = utils::get_model_properties(properties, "vision_embeddings", device);
    init_vision_encoder(
        source,
        [device, model_properties = std::move(model_properties)](const VLMModelSource& model_source) {
            auto compiled_model = model_source.compile_model("vision_embeddings", device, model_properties);
            ov::genai::utils::print_compiled_model_properties(compiled_model, "VLM vision embeddings model");
            return std::make_unique<CircularBufferQueue<ov::InferRequest>>(
                compiled_model.get_property(ov::optimal_number_of_infer_requests),
                [&compiled_model]() -> ov::InferRequest {
                    return compiled_model.create_infer_request();
                });
        });
}

void VisionEncoder::init_vision_encoder(const VLMModelSource& source, VisionEncoderCompileFn compile_fn) {
    std::lock_guard<std::mutex> lock(m_vision_encoder_mutex);
    m_ireq_queue_vision_encoder.reset();
    m_deferred_source.reset();
    m_deferred_compile_fn = nullptr;

    if (auto persistent = source.clone_if_persistent(); persistent && source.has_model("vision_embeddings")) {
        m_deferred_source = std::move(persistent);
        m_deferred_compile_fn = std::move(compile_fn);
        return;
    }

    m_ireq_queue_vision_encoder = compile_fn(source);
}

void VisionEncoder::set_vision_encoder_queue(std::unique_ptr<CircularBufferQueue<ov::InferRequest>> queue) {
    std::lock_guard<std::mutex> lock(m_vision_encoder_mutex);
    m_ireq_queue_vision_encoder = std::move(queue);
    m_deferred_source.reset();
    m_deferred_compile_fn = nullptr;
}

CircularBufferQueue<ov::InferRequest>* VisionEncoder::get_vision_encoder_queue() {
    std::lock_guard<std::mutex> lock(m_vision_encoder_mutex);
    if (!m_ireq_queue_vision_encoder && m_deferred_compile_fn) {
        OPENVINO_ASSERT(m_deferred_source != nullptr, "Deferred vision encoder model source is missing.");
        m_ireq_queue_vision_encoder = m_deferred_compile_fn(*m_deferred_source);
        m_deferred_source.reset();
        m_deferred_compile_fn = nullptr;
    }
    return m_ireq_queue_vision_encoder.get();
}

bool VisionEncoder::is_vision_encoder_compiled() const {
    std::lock_guard<std::mutex> lock(m_vision_encoder_mutex);
    return m_ireq_queue_vision_encoder != nullptr;
}

void VisionEncoder::resolve_processor_configs(const std::filesystem::path& config_dir_path) {
    const std::string processor_config_filename = "processor_config.json";
    const std::string preprocessor_config_filename = "preprocessor_config.json";
    const std::string video_preprocessor_config_filename = "video_preprocessor_config.json";

    const auto processor_config_path = config_dir_path / processor_config_filename;
    nlohmann::json parsed_processor_config;
    if (std::filesystem::exists(processor_config_path)) {
        std::ifstream stream(processor_config_path);
        OPENVINO_ASSERT(stream.is_open(),
            "Failed to open '", processor_config_path, "' in '", config_dir_path.string(), "'");
        parsed_processor_config = nlohmann::json::parse(stream);
    }

    m_processor_config = parsed_processor_config.contains("image_processor")
        ? ProcessorConfig(parsed_processor_config.at("image_processor"))
        : utils::from_config_json_if_exists<ProcessorConfig>(config_dir_path, preprocessor_config_filename.c_str());

    const auto video_config_path = config_dir_path / video_preprocessor_config_filename;
    if (parsed_processor_config.contains("video_processor")) {
        m_video_processor_config = VideoProcessorConfig(parsed_processor_config.at("video_processor"));
    } else if (std::filesystem::exists(video_config_path)) {
        m_video_processor_config = VideoProcessorConfig(video_config_path);
    } else if (parsed_processor_config.contains("image_processor") &&
               !std::filesystem::exists(config_dir_path / preprocessor_config_filename)) {
        m_video_processor_config = VideoProcessorConfig(parsed_processor_config.at("image_processor"));
    } else {
        GENAI_INFO(video_preprocessor_config_filename + " not found in '" + config_dir_path.string() +
            "'. Falling back to " + preprocessor_config_filename + " for video processing configuration.");
        m_video_processor_config = utils::from_config_json_if_exists<VideoProcessorConfig>(config_dir_path, preprocessor_config_filename.c_str());
    }

    // Processor-level options are saved at the top level of processor_config.json.
    m_processor_config.read_processor_options(parsed_processor_config);
    m_video_processor_config.read_processor_options(parsed_processor_config);
}

VisionEncoder::VisionEncoder(const VLMModelSource& source, ConfigOnlyTag) {
    resolve_processor_configs(source.get_config_dir());
}

ProcessorConfig VisionEncoder::get_processor_config() const {
    return m_processor_config;
}

VideoProcessorConfig VisionEncoder::get_video_processor_config() const {
    return m_video_processor_config;
}

VisionEncoder::Ptr VisionEncoder::create(
    const VLMModelSource& source,
    const VLMModelType model_type,
    const std::string& device,
    const ov::AnyMap properties
) {
    if (model_type == VLMModelType::MINICPM) {
        return std::make_shared<VisionEncoderMiniCPM>(source, device, properties);
    } else if (model_type == VLMModelType::MINICPMV4_6 || model_type == VLMModelType::MINICPM_OCR) {
        return std::make_shared<VisionEncoderMiniCPMV4_6>(source, device, properties);
    } else if (model_type == VLMModelType::LFM3_VL || model_type == VLMModelType::LFM3_OMNI) {
        return std::make_shared<VisionEncoderLFM3VL>(source, device, properties);
    } else if (model_type == VLMModelType::LLAVA) {
        return std::make_shared<VisionEncoderLLaVA>(source, device, properties);
    } else if (model_type == VLMModelType::NANOLLAVA) {
        return std::make_shared<VisionEncoderNanoLLaVA>(source, device, properties);
    } else if (model_type == VLMModelType::LLAVA_NEXT) {
        return std::make_shared<VisionEncoderLLaVANext>(source, device, properties);
    } else if (model_type == VLMModelType::LLAVA_NEXT_VIDEO) {
        return std::make_shared<VisionEncoderLLaVANextVideo>(source, device, properties);
    } else if (model_type == VLMModelType::INTERNVL_CHAT) {
        return std::make_shared<VisionEncoderInternVLChat>(source, device, properties);
    } else if (model_type == VLMModelType::PHI3_V) {
        return std::make_shared<VisionEncoderPhi3V>(source, device, properties);
    } else if (model_type == VLMModelType::PHI4MM) {
        return std::make_shared<VisionEncoderPhi4MM>(source, device, properties);
    } else if (model_type == VLMModelType::QWEN2_VL) {
        return std::make_shared<VisionEncoderQwen2VL>(source, device, properties);
    } else if (model_type == VLMModelType::QWEN2_5_VL) {
        return std::make_shared<VisionEncoderQwen2_5_VL>(source, device, properties);
    } else if (model_type == VLMModelType::QWEN3_VL) {
        return std::make_shared<VisionEncoderQwen3VL>(source, device, properties);
    } else if (model_type == VLMModelType::QWEN3_5 || model_type == VLMModelType::QWEN3_5_MOE) {
        return std::make_shared<VisionEncoderQwen3_5>(source, device, properties);
    } else if (
        model_type == VLMModelType::QWEN4 ||
        model_type == VLMModelType::QWEN4_EXP ||
        model_type == VLMModelType::QWEN4_MOE
    ) {
        return std::make_shared<VisionEncoderQwen4>(source, device, properties);
    } else if (model_type == VLMModelType::QWEN3_OMNI) {
        return std::make_shared<VisionEncoderQwen3Omni>(source, device, properties);
    } else if (model_type == VLMModelType::GEMMA3) {
        return std::make_shared<VisionEncoderGemma3>(source, device, properties);
    } else if (model_type == VLMModelType::GEMMA3N) {
        return std::make_shared<VisionEncoderGemma3n>(source, device, properties);
    } else if (model_type == VLMModelType::GEMMA4 || model_type == VLMModelType::GEMMA4_UNIFIED) {
        return std::make_shared<VisionEncoderGemma4>(source, device, properties);
    } else if (model_type == VLMModelType::VIDEOCHAT_FLASH_QWEN) {
        return std::make_shared<VisionEncoderVideoChatFlashQwen>(source, device, properties);
    } else if (model_type == VLMModelType::DEEPSEEK_OCR2) {
        return std::make_shared<VisionEncoderDeepseekOCR2>(source, device, properties);
    } else if (model_type == VLMModelType::MUSE_GLIMMER) {
        return std::make_shared<VisionEncoderMuseGlimmer>(source, device, properties);
    } else if (model_type == VLMModelType::MINICPMV4_7) {
        return std::make_shared<VisionEncoderMiniCPMv4_7>(source, device, properties);
    } else if (model_type == VLMModelType::MISTRAL3) {
        return std::make_shared<VisionEncoderMistral3>(source, device, properties);
    } else if (model_type == VLMModelType::MOLMO2) {
        return std::make_shared<VisionEncoderMolmo2>(source, device, properties);
    } else {
        OPENVINO_THROW("Unsupported model type in VLM VisionEncoder class. Please, create feature request on new model support");
    }
}

} // namespace ov::genai
