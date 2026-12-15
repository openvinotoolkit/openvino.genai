// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "pipeline.hpp"

#include "backend_selection.hpp"
#include "utils.hpp"

namespace {

ov::genai::ContinuousBatchingPipeline create_continuous_batching_pipeline(const std::filesystem::path& models_path,
                                                                          const ov::genai::Tokenizer& tokenizer,
                                                                          const std::string& device,
                                                                          const ov::AnyMap& properties) {
    auto [properties_without_backend, attention_backend] = ov::genai::utils::extract_attention_backend(properties);
    OPENVINO_ASSERT(attention_backend == ov::genai::PA_BACKEND,
                    "Qwen3ASRContinuousBatchingAdapter requires '",
                    ov::genai::PA_BACKEND,
                    "' attention backend, got '",
                    attention_backend,
                    "'");
    ov::genai::erase_allowed_asr_ctor_properties(properties_without_backend);
    auto [plugin_properties, scheduler_config] =
        ov::genai::utils::extract_scheduler_config(properties_without_backend,
                                                   ov::genai::utils::get_latency_oriented_scheduler_config());
    return ov::genai::ContinuousBatchingPipeline{models_path, tokenizer, scheduler_config, device, plugin_properties};
}

std::unique_ptr<ov::genai::VLMPipeline> create_sdpa_vlm_pipeline(const std::filesystem::path& models_path,
                                                                 const std::string& device,
                                                                 const ov::AnyMap& properties) {
    // VLMPipeline would create its own ContinuousBatchingPipeline for PagedAttention backend.
    OPENVINO_ASSERT(ov::genai::utils::extract_attention_backend(properties).second == ov::genai::SDPA_BACKEND,
                    "Qwen3ASRVLMPipelineAdapter requires '",
                    ov::genai::SDPA_BACKEND,
                    "' attention backend");
    ov::AnyMap vlm_properties = properties;
    ov::genai::erase_allowed_asr_ctor_properties(vlm_properties);
    return std::make_unique<ov::genai::VLMPipeline>(models_path, device, vlm_properties);
}

ov::genai::GenerationConfig create_chunk_generation_config(const ov::genai::ASRGenerationConfig& config) {
    ov::genai::GenerationConfig chunk_config = config;
    // The prompt is already formatted by Qwen3ASRPipelineBase::build_text_prompt().
    chunk_config.apply_chat_template = false;
    return chunk_config;
}

// Read-only tensor wraps chunk samples without copying.
ov::Tensor wrap_chunk_audio(const ov::genai::AudioChunk& chunk) {
    return ov::Tensor{ov::element::f32, {chunk.wav.size()}, chunk.wav.data()};
}

template <typename T>
void append(std::vector<T>& destination, const std::vector<T>& source) {
    destination.insert(destination.end(), source.begin(), source.end());
}

/**
 * @brief Accumulate metrics of requests processed in one generate() call.
 * Generation counters are shared by all requests of the call, so they are taken from the first result.
 */
void append_perf_metrics(const std::vector<ov::genai::VLMDecodedResults>& results,
                         ov::genai::ASRPerfMetrics& perf_metrics) {
    ov::genai::RawPerfMetrics& raw_metrics = perf_metrics.raw_metrics;
    ov::genai::ASRRawPerfMetrics& asr_raw_metrics = perf_metrics.asr_raw_metrics;

    const ov::genai::RawPerfMetrics& generation_metrics = results.front().perf_metrics.raw_metrics;
    raw_metrics.m_inference_durations[0] += generation_metrics.m_inference_durations.at(0);
    append(raw_metrics.m_new_token_times, generation_metrics.m_new_token_times);
    append(raw_metrics.m_batch_sizes, generation_metrics.m_batch_sizes);
    append(raw_metrics.m_token_infer_durations, generation_metrics.m_token_infer_durations);
    append(raw_metrics.m_sampling_durations, generation_metrics.m_sampling_durations);
    append(asr_raw_metrics.decode_inference_durations, generation_metrics.m_token_infer_durations);

    for (const ov::genai::VLMDecodedResults& result : results) {
        append(raw_metrics.tokenization_durations, result.perf_metrics.raw_metrics.tokenization_durations);
        append(raw_metrics.detokenization_durations, result.perf_metrics.raw_metrics.detokenization_durations);
        for (const ov::genai::MicroSeconds& duration : result.perf_metrics.vlm_raw_metrics.audio_encoding_durations) {
            raw_metrics.m_inference_durations[0] += duration;
            asr_raw_metrics.encode_inference_durations.push_back(duration);
        }
    }
}

}  // namespace

namespace ov::genai {

Qwen3ASRContinuousBatchingAdapter::Qwen3ASRContinuousBatchingAdapter(const std::filesystem::path& models_path,
                                                                     const std::string& device,
                                                                     const ov::AnyMap& properties)
    : Qwen3ASRPipelineBase(models_path, properties),
      m_impl{create_continuous_batching_pipeline(models_path, m_tokenizer, device, properties)} {}

std::vector<std::string> Qwen3ASRContinuousBatchingAdapter::infer(const std::vector<AudioChunk>& chunks,
                                                                  const ASRGenerationConfig& config,
                                                                  ASRPerfMetrics& perf_metrics,
                                                                  const std::shared_ptr<StreamerBase>& streamer) {
    const std::string prompt = build_text_prompt(config);

    std::vector<std::vector<ov::Tensor>> audios;
    audios.reserve(chunks.size());
    for (const AudioChunk& chunk : chunks) {
        audios.push_back({wrap_chunk_audio(chunk)});
    }

    // Qwen3ASRPipelineBase::generate() allows a streamer only for a single chunk.
    const StreamerVariant chunk_streamer =
        streamer ? StreamerVariant{create_chunk_streamer(streamer, config)} : StreamerVariant{std::monostate{}};
    const std::vector<VLMDecodedResults> results = m_impl.generate(
        std::vector<std::string>(chunks.size(), prompt),
        audios_batches(audios),
        generation_config_batches(std::vector<GenerationConfig>(chunks.size(), create_chunk_generation_config(config))),
        ov::genai::streamer(chunk_streamer));
    append_perf_metrics(results, perf_metrics);

    std::vector<std::string> texts;
    texts.reserve(results.size());
    for (const VLMDecodedResults& result : results) {
        texts.push_back(result.texts.at(0));
    }
    return texts;
}

Qwen3ASRVLMPipelineAdapter::Qwen3ASRVLMPipelineAdapter(const std::filesystem::path& models_path,
                                                       const std::string& device,
                                                       const ov::AnyMap& properties)
    : Qwen3ASRVLMPipelineAdapter(models_path, create_sdpa_vlm_pipeline(models_path, device, properties), properties) {
    if (device == "NPU") {
        m_max_asr_input_seconds = 60;
    }
}

Qwen3ASRVLMPipelineAdapter::Qwen3ASRVLMPipelineAdapter(const std::filesystem::path& models_path,
                                                       std::unique_ptr<VLMPipeline> impl,
                                                       const ov::AnyMap& properties)
    : Qwen3ASRPipelineBase(models_path, impl->get_tokenizer(), properties),
      m_impl{std::move(impl)} {}

std::vector<std::string> Qwen3ASRVLMPipelineAdapter::infer(const std::vector<AudioChunk>& chunks,
                                                           const ASRGenerationConfig& config,
                                                           ASRPerfMetrics& perf_metrics,
                                                           const std::shared_ptr<StreamerBase>& streamer) {
    const std::string prompt = build_text_prompt(config);
    const GenerationConfig chunk_config = create_chunk_generation_config(config);
    // Qwen3ASRPipelineBase::generate() allows a streamer only for a single chunk.
    const StreamerVariant chunk_streamer =
        streamer ? StreamerVariant{create_chunk_streamer(streamer, config)} : StreamerVariant{std::monostate{}};

    std::vector<std::string> texts;
    texts.reserve(chunks.size());
    for (const AudioChunk& chunk : chunks) {
        VLMDecodedResults result =
            m_impl->generate(prompt, {}, {}, {wrap_chunk_audio(chunk)}, {}, chunk_config, chunk_streamer);
        texts.push_back(result.texts.at(0));
        append_perf_metrics({std::move(result)}, perf_metrics);
    }
    return texts;
}

std::unique_ptr<ASRPipelineImplBase> create_qwen3_asr_split_pipeline(const std::filesystem::path& models_path,
                                                                     const std::string& device,
                                                                     const ov::AnyMap& properties) {
    ov::AnyMap option_probe = properties;
    erase_allowed_asr_ctor_properties(option_probe);
    const GenAIProperties genai_properties = ModelResolver::extract_genai_properties(option_probe, device);
    const AttentionBackendSelection selection = select_attention_backend(
        genai_properties,
        device,
        option_probe,
        AttentionBackendSelectionInput{
            .pipeline_type = GenAIPipelineType::QWEN3_ASR,
            .model_input_type = ModelInputType::EMBEDDINGS,
        });

    auto make_sdpa = [&]() {
        ov::AnyMap sdpa_properties = properties;
        sdpa_properties["ATTENTION_BACKEND"] = SDPA_BACKEND;
        return std::make_unique<Qwen3ASRVLMPipelineAdapter>(models_path, device, sdpa_properties);
    };

    switch (selection.type) {
    case AttentionBackendType::STATEFUL:
        return make_sdpa();
    case AttentionBackendType::PAGED_ATTENTION_EXPLICIT:
    case AttentionBackendType::NPUW_PA:
        return std::make_unique<Qwen3ASRContinuousBatchingAdapter>(models_path, device, properties);
    case AttentionBackendType::PAGED_ATTENTION_WITH_FALLBACK:
        try {
            return std::make_unique<Qwen3ASRContinuousBatchingAdapter>(models_path, device, properties);
        } catch (const ov::Exception& exception) {
            utils::log_paged_attention_fallback(exception);
        }
        return make_sdpa();
    }
    OPENVINO_THROW("Unreachable AttentionBackendType in create_qwen3_asr_split_pipeline");
}

}  // namespace ov::genai
