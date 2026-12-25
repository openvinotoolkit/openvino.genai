// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "openvino/genai/speech_generation/text2speech_pipeline.hpp"

#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>

#include "json_utils.hpp"
#include "kokoro_tts_model.hpp"
#include "openvino/genai/speech_generation/speech_generation_config.hpp"
#include "speech_generation/qwen3_tts/qwen3_tts_model.hpp"
#include "speech_generation/qwen3_tts/qwen3_tts_paged_model.hpp"
#include "speech_generation/qwen3_tts/qwen3_tts_utils.hpp"
#include "speecht5_tts_model.hpp"
#include "utils.hpp"

namespace {

const std::string get_class_name(const std::filesystem::path& root_dir) {
    const std::filesystem::path model_index_path = root_dir / "config.json";
    std::ifstream file(model_index_path);
    OPENVINO_ASSERT(file.is_open(), "Failed to open ", model_index_path);

    nlohmann::json data = nlohmann::json::parse(file);
    using ov::genai::utils::read_json_param;

    std::string arch = "none";
    if (data.contains("architectures") && data["architectures"].is_array() &&
        data["architectures"].get<std::vector<std::string>>().size() > 0) {
        arch = data["architectures"].get<std::vector<std::string>>()[0];
    }

    return arch;
}

enum class SpeechBackend {
    SpeechT5,
    Kokoro,
    Qwen3TTS,
};

SpeechBackend resolve_backend(const std::filesystem::path& root_dir,
                             const std::string& class_name) {
    if (class_name == "SpeechT5ForTextToSpeech") {
        return SpeechBackend::SpeechT5;
    }

    const bool architecture_mentions_qwen3_tts = class_name.find("Qwen3TTS") != std::string::npos;

    if (architecture_mentions_qwen3_tts) {
        return SpeechBackend::Qwen3TTS;
    }

    const bool has_openvino_model = std::filesystem::exists(root_dir / "openvino_model.xml");
    const bool architecture_mentions_kokoro = class_name.find("Kokoro") != std::string::npos;

    bool has_kokoro_vocab = false;
    const std::filesystem::path config_json_path = root_dir / "config.json";
    if (std::filesystem::exists(config_json_path)) {
        std::ifstream config_file(config_json_path);
        if (config_file.is_open()) {
            const nlohmann::json config = nlohmann::json::parse(config_file, nullptr, false);
            has_kokoro_vocab = !config.is_discarded() && config.contains("vocab") && config["vocab"].is_object();
        }
    }

    if (has_openvino_model && (architecture_mentions_kokoro || has_kokoro_vocab)) {
        return SpeechBackend::Kokoro;
    }

    OPENVINO_THROW("Unsupported text to speech generation pipeline '", class_name,
                   "'. Unable to auto-detect a supported backend from model metadata/files. "
                   "Expected SpeechT5 architecture metadata or Kokoro-specific model layout");
}

}  // namespace

namespace ov {
namespace genai {

Text2SpeechPipeline::Text2SpeechPipeline(const std::filesystem::path& root_dir,
                                         const std::string& device,
                                         const ov::AnyMap& properties)
    : m_speech_gen_config(utils::from_config_json_if_exists<SpeechGenerationConfig>(root_dir)) {
    const std::string class_name = get_class_name(root_dir);

    const auto backend = resolve_backend(root_dir, class_name);
    if (backend == SpeechBackend::SpeechT5) {
        auto tokenizer = ov::genai::Tokenizer(root_dir);
        m_impl = std::make_shared<SpeechT5TTSImpl>(root_dir, device, properties, tokenizer);
    } else if (backend == SpeechBackend::Qwen3TTS) {
        auto tokenizer = ov::genai::Tokenizer(root_dir);
        auto [talker_device, _] = qwen3_tts::resolve_component_target(device, properties, qwen3_tts::roles::TALKER);
        const bool is_npu_talker = talker_device.find("NPU") != std::string::npos;
        const bool has_explicit_attention_backend = properties.find("attention_backend") != properties.end();
        const bool has_scheduler_config = properties.find(ov::genai::scheduler_config.name()) != properties.end();
        auto [__, attention_backend] = utils::extract_attention_backend(properties, is_npu_talker);

        const bool request_paged_attention =
            !is_npu_talker &&
            ((has_explicit_attention_backend && attention_backend == PA_BACKEND) ||
             (!has_explicit_attention_backend && has_scheduler_config));

        if (request_paged_attention) {
            try {
                m_impl = std::make_shared<Qwen3TTSPagedImpl>(root_dir, device, properties, tokenizer);
            } catch (const ov::Exception& e) {
                if (has_explicit_attention_backend && attention_backend == PA_BACKEND) {
                    throw;
                }
                utils::log_paged_attention_fallback(e);
                m_impl = std::make_shared<Qwen3TTSImpl>(root_dir, device, properties, tokenizer);
            }
        } else {
            m_impl = std::make_shared<Qwen3TTSImpl>(root_dir, device, properties, tokenizer);
        }
    } else {
        m_impl = std::make_shared<KokoroTTSImpl>(root_dir, device, properties);
    }
}

Text2SpeechDecodedResults Text2SpeechPipeline::generate(const std::vector<std::string>& texts,
                                                        const ov::Tensor& speaker_embedding,
                                                        const ov::AnyMap& properties) {
    SpeechGenerationConfig request_config = m_speech_gen_config;
    ov::AnyMap filtered_properties = properties;
    const AudioStreamerVariant streamer = utils::get_audio_streamer_from_map(filtered_properties);
    filtered_properties.erase(utils::AUDIO_STREAMER_ARG_NAME);
    filtered_properties.erase(utils::SPEECH_STREAMER_ARG_NAME);
    request_config.update_generation_config(filtered_properties);
    request_config.validate();
    return m_impl->generate(texts, speaker_embedding, request_config, streamer);
}

Text2SpeechDecodedResults Text2SpeechPipeline::generate(
    const std::vector<std::string>& texts,
    const ov::Tensor& speaker_embedding,
    const std::optional<SpeechGenerationConfig>& generation_config) {
    return generate(texts, speaker_embedding, generation_config, std::monostate{});
}

Text2SpeechDecodedResults Text2SpeechPipeline::generate(
    const std::vector<std::string>& texts,
    const ov::Tensor& speaker_embedding,
    const std::optional<SpeechGenerationConfig>& generation_config,
    const AudioStreamerVariant& streamer) {
    const SpeechGenerationConfig request_config = generation_config.has_value() ? *generation_config : m_speech_gen_config;
    request_config.validate();
    return m_impl->generate(texts, speaker_embedding, request_config, streamer);
}

SpeechGenerationConfig Text2SpeechPipeline::get_generation_config() const {
    return m_speech_gen_config;
}

void Text2SpeechPipeline::set_generation_config(const SpeechGenerationConfig& new_config) {
    new_config.validate();
    m_speech_gen_config = new_config;
}

ov::Shape Text2SpeechPipeline::get_speaker_embedding_shape() const {
    return m_impl->get_speaker_embedding_shape();
}

}  // namespace genai
}  // namespace ov
