// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "automatic_speech_recognition/pipeline_base.hpp"
#include "openvino/genai/whisper_pipeline.hpp"
#include "utils.hpp"

namespace ov::genai {

class WhisperASRPipelineAdapter : public ASRPipelineImplBase {
public:
    WhisperASRPipelineAdapter(const std::filesystem::path& models_path,
                              const std::string& device,
                              const ov::AnyMap& properties)
        : ASRPipelineImplBase(models_path),
          m_whisper_pipeline(models_path, device, properties) {}

    void set_generation_config(const ASRGenerationConfig& incoming_config) override {
        ASRGenerationConfig config = incoming_config;
        config.validate();
        m_whisper_pipeline.set_generation_config(to_whisper_config(config));
        m_generation_config = std::move(config);
    }

    ASRDecodedResults generate(const AudiosView& audios,
                               const std::optional<ASRGenerationConfig>& generation_config,
                               const std::shared_ptr<StreamerBase> streamer) override {
        const std::vector<float>& raw_speech = validate_single_audio_and_get(audios);
        OptionalWhisperGenerationConfig whisper_config = std::nullopt;
        if (generation_config.has_value()) {
            whisper_config = to_whisper_config(generation_config.value());
        }

        StreamerVariant streamer_variant = streamer ? StreamerVariant{streamer} : StreamerVariant{std::monostate{}};

        WhisperDecodedResults whisper_result =
            m_whisper_pipeline.generate(raw_speech, std::move(whisper_config), streamer_variant);

        return to_asr_results(std::move(whisper_result));
    }

private:
    WhisperPipeline m_whisper_pipeline;

    static WhisperGenerationConfig to_whisper_config(const ASRGenerationConfig& asr_config) {
        WhisperGenerationConfig config;
        static_cast<GenerationConfig&>(config) = static_cast<const GenerationConfig&>(asr_config);

        config.decoder_start_token_id = asr_config.decoder_start_token_id;
        config.pad_token_id = asr_config.pad_token_id;
        config.translate_token_id = asr_config.translate_token_id;
        config.transcribe_token_id = asr_config.transcribe_token_id;
        config.prev_sot_token_id = asr_config.prev_sot_token_id;
        config.no_timestamps_token_id = asr_config.no_timestamps_token_id;
        config.max_initial_timestamp_index = asr_config.max_initial_timestamp_index;
        config.is_multilingual = asr_config.is_multilingual;
        config.language = asr_config.language;
        config.lang_to_id = asr_config.lang_to_id;
        config.task = asr_config.task;
        config.return_timestamps = asr_config.return_timestamps;
        config.word_timestamps = asr_config.word_timestamps;
        config.return_avg_logprob = asr_config.return_avg_logprob;
        config.return_no_speech_prob = asr_config.return_no_speech_prob;
        config.alignment_heads = asr_config.alignment_heads;
        config.initial_prompt = asr_config.initial_prompt;
        config.hotwords = asr_config.hotwords;
        config.begin_suppress_tokens = asr_config.begin_suppress_tokens;
        config.suppress_tokens = asr_config.suppress_tokens;

        return config;
    }

    static ASRDecodedResults to_asr_results(WhisperDecodedResults&& whisper_result) {
        PerfMetrics base_metrics = static_cast<PerfMetrics&>(whisper_result.perf_metrics);
        ASRDecodedResults result;
        result.texts = std::move(whisper_result.texts);
        result.scores = std::move(whisper_result.scores);
        result.languages = std::vector<std::string>{std::move(whisper_result.language)};
        result.perf_metrics = ASRPerfMetrics{base_metrics};
        result.perf_metrics.asr_raw_metrics.features_extraction_durations =
            std::move(whisper_result.perf_metrics.whisper_raw_metrics.features_extraction_durations);
        result.perf_metrics.asr_raw_metrics.word_level_timestamps_processing_durations =
            std::move(whisper_result.perf_metrics.whisper_raw_metrics.word_level_timestamps_processing_durations);
        result.perf_metrics.asr_raw_metrics.encode_inference_durations =
            std::move(whisper_result.perf_metrics.whisper_raw_metrics.encode_inference_durations);
        result.perf_metrics.asr_raw_metrics.decode_inference_durations =
            std::move(whisper_result.perf_metrics.whisper_raw_metrics.decode_inference_durations);
        result.perf_metrics.features_extraction_duration = whisper_result.perf_metrics.features_extraction_duration;
        result.perf_metrics.word_level_timestamps_processing_duration =
            whisper_result.perf_metrics.word_level_timestamps_processing_duration;
        result.perf_metrics.encode_inference_duration = whisper_result.perf_metrics.encode_inference_duration;
        result.perf_metrics.decode_inference_duration = whisper_result.perf_metrics.decode_inference_duration;

        if (whisper_result.chunks.has_value()) {
            std::vector<ASRDecodedResultChunk> chunks;
            chunks.reserve(whisper_result.chunks->size());
            for (auto& chunk : *whisper_result.chunks) {
                chunks.push_back({chunk.start_ts, chunk.end_ts, std::move(chunk.text), {}});
            }
            result.chunks = {std::move(chunks)};
        }

        if (whisper_result.words.has_value()) {
            std::vector<ASRDecodedResultChunk> words;
            words.reserve(whisper_result.words->size());
            for (auto& word : *whisper_result.words) {
                words.push_back({word.start_ts, word.end_ts, std::move(word.word), std::move(word.token_ids)});
            }
            result.words = {std::move(words)};
        }

        if (whisper_result.avg_logprobs.has_value()) {
            auto& avg_logprobs = *whisper_result.avg_logprobs;
            const size_t num_texts = result.texts.size();
            OPENVINO_ASSERT(avg_logprobs.size() == num_texts,
                            "Whisper avg_logprobs has ",
                            avg_logprobs.size(),
                            " rows, but there are ",
                            num_texts,
                            " transcriptions.");
            if (!result.metadata.has_value()) {
                result.metadata = std::vector<ov::AnyMap>(num_texts);
            }
            OPENVINO_ASSERT(result.metadata->size() == num_texts,
                            "ASR metadata has ",
                            result.metadata->size(),
                            " entries, but there are ",
                            num_texts,
                            " transcriptions.");
            for (size_t i = 0; i < num_texts; ++i) {
                (*result.metadata)[i]["avg_logprobs"] = std::move(avg_logprobs[i]);
            }
        }

        if (whisper_result.no_speech_probs.has_value()) {
            auto& no_speech_probs = *whisper_result.no_speech_probs;
            OPENVINO_ASSERT(no_speech_probs.size() == result.texts.size(),
                            "Whisper no_speech_probs must have one entry per transcription.");
            if (!result.metadata.has_value()) {
                result.metadata.emplace(result.texts.size());
            }
            OPENVINO_ASSERT(result.metadata->size() == result.texts.size(),
                            "ASR metadata must have one entry per transcription.");
            for (size_t i = 0; i < no_speech_probs.size(); ++i) {
                (*result.metadata)[i]["no_speech_probs"] = std::move(no_speech_probs[i]);
            }
        }

        return result;
    }
};

}  // namespace ov::genai
