// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <memory>
#include <openvino/runtime/properties.hpp>

#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "openvino/genai/generation_handle.hpp"
#include "openvino/genai/tokenizer.hpp"
#include "continuous_batching/pipeline_impl.hpp"
#include "continuous_batching/generate_properties.hpp"
#include "continuous_batching/strategy_factory.hpp"
#include "continuous_batching/timer.hpp"
#include "model_desc.hpp"
#include "model_resolver.hpp"
#include "utils.hpp"
#include "visual_language/inputs_embedder.hpp"
#include "visual_language/multimodal_inputs.hpp"


using namespace ov::genai;

namespace {

bool are_token_ids(const ov::Tensor& input) {
    return input.get_element_type().is_integral_number();
}

float get_load_time(std::chrono::steady_clock::time_point start_time) {
    auto stop_time = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(stop_time - start_time).count();
}

void assert_supported_add_request_lora_mode(const std::optional<AdapterConfig>& adapters) {
    if (adapters && static_cast<bool>(*adapters)) {
        const auto mode = adapters->get_mode();
        OPENVINO_ASSERT(mode != AdapterConfig::MODE_DYNAMIC && mode != AdapterConfig::MODE_AUTO && mode != AdapterConfig::MODE_STATIC_RANK,
            "MODE_DYNAMIC, MODE_AUTO, and MODE_STATIC_RANK LoRA adapters are not supported in the add_request() + step() flow. "
            "Use MODE_STATIC or MODE_FUSE instead.");
    }
}

// The restriction applies to the public add_request() + step() flow only; generate() applies the adapters itself.
void assert_supported_add_request_lora_modes(const std::optional<AdapterConfig>& pipeline_adapters,
                                             const GenerationConfig& sampling_params) {
    assert_supported_add_request_lora_mode(pipeline_adapters);
    assert_supported_add_request_lora_mode(sampling_params.adapters);
}

} // namespace

ContinuousBatchingPipeline::ContinuousBatchingPipeline(const std::filesystem::path& models_path,
                                                       const SchedulerConfig& scheduler_config,
                                                       const std::string& device,
                                                       const ov::AnyMap& properties,
                                                       const ov::AnyMap& tokenizer_properties,
                                                       const ov::AnyMap& vision_encoder_properties) {
    (void)vision_encoder_properties;
    auto start_time = std::chrono::steady_clock::now();
    auto resolved = ModelResolver::resolve_directory(models_path, device, properties, std::nullopt, tokenizer_properties);
    m_impl = ContinuousBatchingStrategyFactory::create_from_resolved(resolved, scheduler_config);
    m_impl->m_load_time_ms = get_load_time(start_time);
}

ContinuousBatchingPipeline::ContinuousBatchingPipeline(const std::shared_ptr<ov::Model>& language_model,
                                                       const std::filesystem::path& models_path,
                                                       const SchedulerConfig& scheduler_config,
                                                       const std::string& device,
                                                       const ov::AnyMap& properties,
                                                       const ov::AnyMap& tokenizer_properties,
                                                       const ov::AnyMap& vision_encoder_properties) {
    (void)vision_encoder_properties;
    auto start_time = std::chrono::steady_clock::now();
    auto resolved = ModelResolver::resolve_model_with_directory(
        language_model, models_path, device, properties, std::nullopt, tokenizer_properties);
    m_impl = ContinuousBatchingStrategyFactory::create_from_resolved(resolved, scheduler_config);
    m_impl->m_load_time_ms = get_load_time(start_time);
}

ContinuousBatchingPipeline::ContinuousBatchingPipeline(const std::filesystem::path& models_path,
                                                       const Tokenizer& tokenizer,
                                                       const SchedulerConfig& scheduler_config,
                                                       const std::string& device,
                                                       const ov::AnyMap& properties) {
    auto start_time = std::chrono::steady_clock::now();
    auto resolved = ModelResolver::resolve_directory(models_path, device, properties, tokenizer);
    m_impl = ContinuousBatchingStrategyFactory::create_from_resolved(resolved, scheduler_config);
    m_impl->m_load_time_ms = get_load_time(start_time);
}

ContinuousBatchingPipeline::ContinuousBatchingPipeline(const std::shared_ptr<ov::Model>& language_model,
                                                       const ov::genai::Tokenizer& tokenizer,
                                                       const SchedulerConfig& scheduler_config,
                                                       const std::string& device,
                                                       const ov::AnyMap& properties,
                                                       const ov::genai::GenerationConfig& generation_config,
                                                       const std::filesystem::path& model_config_dir_path) {
    auto start_time = std::chrono::steady_clock::now();
    auto resolved = ModelResolver::resolve_model_with_directory(language_model,
                                                                model_config_dir_path,
                                                                device,
                                                                properties,
                                                                tokenizer,
                                                                std::nullopt,
                                                                generation_config,
                                                                /*validate_vlm_roles=*/false);
    // Only LLMPipeline uses this constructor, and it has no image, video or audio input.
    m_impl = ContinuousBatchingStrategyFactory::create_from_resolved(
        resolved, scheduler_config, InputsEmbedder::ModalityFlags{});
    m_impl->m_load_time_ms = get_load_time(start_time);
}

ContinuousBatchingPipeline::ContinuousBatchingPipeline(const std::string& model_str,
                                                       const ov::Tensor& weights_tensor,
                                                       const Tokenizer& tokenizer,
                                                       const SchedulerConfig& scheduler_config,
                                                       const std::string& device,
                                                       const ov::AnyMap& properties,
                                                       const ov::genai::GenerationConfig& generation_config) {
    auto start_time = std::chrono::steady_clock::now();
    auto resolved =
        ModelResolver::resolve_model_str(model_str, weights_tensor, tokenizer, device, properties, generation_config);
    m_impl = ContinuousBatchingStrategyFactory::create_from_resolved(resolved, scheduler_config);
    m_impl->m_load_time_ms = get_load_time(start_time);
}

ContinuousBatchingPipeline::ContinuousBatchingPipeline(const ModelsMap& models_map,
                                                       const ov::genai::Tokenizer& tokenizer,
                                                       const SchedulerConfig& scheduler_config,
                                                       const std::string& device,
                                                       std::optional<std::filesystem::path> embedder_config_dir_path,
                                                       const ov::AnyMap& properties,
                                                       const ov::genai::GenerationConfig& generation_config) {
    auto start_time = std::chrono::steady_clock::now();
    auto resolved = ModelResolver::resolve_models_map(
        models_map, tokenizer, embedder_config_dir_path, device, properties, generation_config);
    m_impl = ContinuousBatchingStrategyFactory::create_from_resolved(resolved, scheduler_config);
    m_impl->m_load_time_ms = get_load_time(start_time);
}

ContinuousBatchingPipeline::ContinuousBatchingPipeline(const std::shared_ptr<ov::Model>& language_model,
                                                       const ModelsMap& models_map,
                                                       const ov::genai::Tokenizer& tokenizer,
                                                       const SchedulerConfig& scheduler_config,
                                                       const std::string& device,
                                                       std::optional<std::filesystem::path> embedder_config_dir_path,
                                                       const ov::AnyMap& properties,
                                                       const ov::genai::GenerationConfig& generation_config) {
    auto start_time = std::chrono::steady_clock::now();
    auto resolved = ModelResolver::resolve_models_map(models_map,
                                                      tokenizer,
                                                      embedder_config_dir_path,
                                                      device,
                                                      properties,
                                                      generation_config,
                                                      language_model);
    m_impl = ContinuousBatchingStrategyFactory::create_from_resolved(resolved, scheduler_config);
    m_impl->m_load_time_ms = get_load_time(start_time);
}

ov::genai::Tokenizer ContinuousBatchingPipeline::get_tokenizer() const{
    return m_impl->get_tokenizer();
}

ov::genai::GenerationConfig ContinuousBatchingPipeline::get_config() const{
    return m_impl->get_config();
}

void ContinuousBatchingPipeline::set_config(const ov::genai::GenerationConfig& config) {
    m_impl->set_config(config);
}

PipelineMetrics ContinuousBatchingPipeline::get_metrics() const{
    return m_impl->get_metrics();
}

GenerationHandle ContinuousBatchingPipeline::add_request(uint64_t request_id, const std::string& prompt, const ov::genai::GenerationConfig& sampling_params) {
    assert_supported_add_request_lora_modes(m_impl->get_pipeline_adapters(), sampling_params);
    return m_impl->add_request(request_id, prompt, sampling_params);
}

GenerationHandle ContinuousBatchingPipeline::add_request(uint64_t request_id, const ov::Tensor& input_ids, const ov::genai::GenerationConfig& sampling_params) {
    assert_supported_add_request_lora_modes(m_impl->get_pipeline_adapters(), sampling_params);
    if (m_impl->m_model_input_type == ModelInputType::EMBEDDINGS && are_token_ids(input_ids)) {
        return m_impl->add_request_from_token_ids(request_id, input_ids, sampling_params);
    }
    return m_impl->add_request(request_id, input_ids, sampling_params);
}

GenerationHandle ContinuousBatchingPipeline::add_request(uint64_t request_id, const std::string& prompt, const std::vector<ov::Tensor>& images, const ov::genai::GenerationConfig& sampling_params) {
    assert_supported_add_request_lora_modes(m_impl->get_pipeline_adapters(), sampling_params);
    return m_impl->add_request(request_id, prompt, images, sampling_params);
}

GenerationHandle ContinuousBatchingPipeline::add_request(uint64_t request_id, const std::string& prompt, const std::vector<ov::Tensor>& images, const std::vector<ov::Tensor>& videos, const ov::genai::GenerationConfig& sampling_params) {
    assert_supported_add_request_lora_modes(m_impl->get_pipeline_adapters(), sampling_params);
    return m_impl->add_request(request_id, prompt, images, videos, sampling_params);
}

GenerationHandle ContinuousBatchingPipeline::add_request(uint64_t request_id,
                                                         const std::string& prompt,
                                                         const std::vector<ov::Tensor>& images,
                                                         const std::vector<ov::Tensor>& videos,
                                                         const std::vector<ov::Tensor>& audios,
                                                         const ov::genai::GenerationConfig& sampling_params) {
    assert_supported_add_request_lora_modes(m_impl->get_pipeline_adapters(), sampling_params);
    return m_impl->add_request(request_id, prompt, images, videos, {}, audios, sampling_params);
}

GenerationHandle ContinuousBatchingPipeline::add_request(
    uint64_t request_id,
    const std::string& prompt,
    const ov::AnyMap& properties_map
) {
    ov::genai::OptionalGenerationConfig generation_config = utils::get_config_from_map(properties_map);
    OPENVINO_ASSERT(generation_config.has_value(),
        "\"generation_config\" property is required in add_request with properties map");

    assert_supported_add_request_lora_modes(m_impl->get_pipeline_adapters(), generation_config.value());

    const auto multimodal_inputs = extract_multimodal_inputs(properties_map);

    if (!multimodal_inputs.has_value()) {
        return m_impl->add_request(request_id, prompt, generation_config.value());
    }

    return m_impl->add_request(
        request_id,
        prompt,
        multimodal_inputs.images.value_or(std::vector<ov::Tensor>{}),
        multimodal_inputs.videos.value_or(std::vector<ov::Tensor>{}),
        multimodal_inputs.videos_metadata.value_or(std::vector<VideoMetadata>{}),
        multimodal_inputs.audios.value_or(std::vector<ov::Tensor>{}),
        generation_config.value()
    );
}

void ContinuousBatchingPipeline::step() {
    m_impl->step();
}

bool ContinuousBatchingPipeline::has_non_finished_requests() {
    return m_impl->has_non_finished_requests();
}

std::vector<EncodedGenerationResult> ContinuousBatchingPipeline::generate(const std::vector<ov::Tensor>& input_ids, const std::vector<ov::genai::GenerationConfig>& sampling_params, const StreamerVariant& streamer) {
    // ModelRunner uses one input representation for the entire batch.
    OPENVINO_ASSERT(!input_ids.empty(), "At least one input tensor is required");
    const bool token_ids = are_token_ids(input_ids.front());
    OPENVINO_ASSERT(std::all_of(input_ids.begin(), input_ids.end(), [token_ids](const ov::Tensor& input) {
                        return are_token_ids(input) == token_ids;
                    }),
                    "Cannot mix token IDs and embeddings in the same batch");
    const bool embed_token_ids = m_impl->m_model_input_type == ModelInputType::EMBEDDINGS && token_ids;
    auto encoded_results = embed_token_ids ? m_impl->generate_from_token_ids(input_ids, sampling_params, streamer)
                                           : m_impl->generate(input_ids, sampling_params, streamer);

    for (auto& encoded_result : encoded_results) {
        encoded_result.perf_metrics.load_time = m_impl->m_load_time_ms;
    }

    return encoded_results;
}

std::vector<GenerationResult> ContinuousBatchingPipeline::generate(const std::vector<std::string>& prompts, const std::vector<ov::genai::GenerationConfig>& sampling_params, const StreamerVariant& streamer) {
    auto decoded_results = m_impl->generate(prompts, sampling_params, streamer);

    for (auto& decoded_result : decoded_results) {
        decoded_result.perf_metrics.load_time = m_impl->m_load_time_ms;
    }

    return decoded_results;
}

std::vector<GenerationResult> ContinuousBatchingPipeline::generate(
    const std::vector<ChatHistory>& histories,
    const std::vector<ov::genai::GenerationConfig>& sampling_params,
    const StreamerVariant& streamer
) {
    auto decoded_results = m_impl->generate(histories, sampling_params, streamer);

    for (auto& decoded_result : decoded_results) {
        decoded_result.perf_metrics.load_time = m_impl->m_load_time_ms;
    }

    return decoded_results;
}

std::vector<VLMDecodedResults> ContinuousBatchingPipeline::generate(
             const std::vector<std::string>& prompts,
             const std::vector<std::vector<ov::Tensor>>& images,
             const std::vector<GenerationConfig>& sampling_params,
             const StreamerVariant& streamer) {
    return m_impl->generate(prompts, images, sampling_params, streamer);
}

std::vector<VLMDecodedResults> ContinuousBatchingPipeline::generate(
    const std::vector<std::string>& prompts,
    const std::vector<std::vector<ov::Tensor>>& images,
    const std::vector<std::vector<ov::Tensor>>& videos,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer) {
    return m_impl->generate(prompts, images, videos, sampling_params, streamer);
}

std::vector<VLMDecodedResults> ContinuousBatchingPipeline::generate(
    const std::vector<std::string>& prompts,
    const ov::AnyMap& properties_map
) {
    const size_t batch_size = prompts.size();
    const auto properties = extract_cb_generate_properties(properties_map);

    OPENVINO_ASSERT(properties.generation_config_batches.has_value(),
        "\"generation_config_batches\" property is required in generate with properties map");

    OPENVINO_ASSERT(properties.has_media_properties(),
                    "Media properties are required for VLM generate with properties map. "
                    "Use the text-only generate overload for LLM requests.");

    return m_impl->generate(
        prompts,
        CBGenerateProperties::resolve_property(properties.images_batches, batch_size),
        CBGenerateProperties::resolve_property(properties.videos_batches, batch_size),
        CBGenerateProperties::resolve_property(properties.videos_metadata_batches, batch_size),
        CBGenerateProperties::resolve_property(properties.audios_batches, batch_size),
        properties.generation_config_batches.value(),
        properties.streamer
    );
}

std::vector<VLMDecodedResults> ContinuousBatchingPipeline::generate(
    const std::vector<ChatHistory>& histories,
    const std::vector<std::vector<ov::Tensor>>& images,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer
) {
    return m_impl->generate(histories, images, sampling_params, streamer);
}

std::vector<VLMDecodedResults> ContinuousBatchingPipeline::generate(
    const std::vector<ChatHistory>& histories,
    const std::vector<std::vector<ov::Tensor>>& images,
    const std::vector<std::vector<ov::Tensor>>& videos,
    const std::vector<GenerationConfig>& sampling_params,
    const StreamerVariant& streamer
) {
    return m_impl->generate(histories, images, videos, sampling_params, streamer);
}

std::vector<VLMDecodedResults> ContinuousBatchingPipeline::generate(
    const std::vector<ChatHistory>& histories,
    const ov::AnyMap& properties_map
) {
    const size_t batch_size = histories.size();
    const auto properties = extract_cb_generate_properties(properties_map);

    OPENVINO_ASSERT(properties.generation_config_batches.has_value(),
        "\"generation_config_batches\" property is required in generate with properties map");

    OPENVINO_ASSERT(properties.has_media_properties(),
                    "Media properties are required for VLM generate with properties map. "
                    "Use the text-only generate overload for LLM requests.");

    return m_impl->generate(
        histories,
        CBGenerateProperties::resolve_property(properties.images_batches, batch_size),
        CBGenerateProperties::resolve_property(properties.videos_batches, batch_size),
        CBGenerateProperties::resolve_property(properties.videos_metadata_batches, batch_size),
        CBGenerateProperties::resolve_property(properties.audios_batches, batch_size),
        properties.generation_config_batches.value(),
        properties.streamer
    );
}

void ContinuousBatchingPipeline::start_chat(const std::string& system_message) {
    m_impl->finish_chat();
    m_impl->start_chat(system_message);
}

void ContinuousBatchingPipeline::finish_chat() {
    m_impl->finish_chat();
}
