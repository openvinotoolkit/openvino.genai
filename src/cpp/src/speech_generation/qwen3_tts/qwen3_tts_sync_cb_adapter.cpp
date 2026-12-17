// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "speech_generation/qwen3_tts/qwen3_tts_sync_cb_adapter.hpp"

#include <atomic>
#include <chrono>

#include "omni/speech_streamer_utils.hpp"
#include "speech_generation/qwen3_tts/qwen3_tts_continuous_batching_impl.hpp"
#include "speech_generation/qwen3_tts/qwen3_tts_streaming_session.hpp"
#include "speech_generation/text2speech_pipeline_impl.hpp"

namespace ov::genai {

class Qwen3TTSSyncContinuousBatchingAdapter final : public Text2SpeechPipelineImpl {
public:
    Qwen3TTSSyncContinuousBatchingAdapter(const std::filesystem::path& models_path,
                                         const std::string& device,
                                         const ov::AnyMap& properties,
                                         const SchedulerConfig& scheduler_config,
                                         const Tokenizer& tokenizer)
        : m_cb_impl(models_path, scheduler_config, device, properties, tokenizer) {}

    Text2SpeechDecodedResults generate(const std::vector<std::string>& texts,
                                      const ov::Tensor& speaker_embedding,
                                      const SpeechGenerationConfig& generation_config) override {
        return generate(texts, speaker_embedding, generation_config, std::monostate{});
    }

    Text2SpeechDecodedResults generate(const std::vector<std::string>& texts,
                                      const ov::Tensor& speaker_embedding,
                                      const SpeechGenerationConfig& generation_config,
                                      const OmniSpeechStreamerVariant& streamer) override {
        const bool streaming = is_speech_streamer_active(streamer);
        // end() must run exactly once on every exit path, including validation errors below.
        SpeechStreamerGuard streamer_guard(streamer, streaming);
        OPENVINO_ASSERT(m_live_streaming_sessions.load() == 0,
                        "generate() cannot run while a Text2SpeechStreamingSession is alive: they share the "
                        "scheduler. Destroy the session first.");
        OPENVINO_ASSERT(!streaming || texts.size() == 1,
                        "Audio output streaming supports exactly one input text per generate() call.");

        const auto generation_start = std::chrono::steady_clock::now();
        Text2SpeechDecodedResults result;
        result.output_sample_rate = m_cb_impl.get_output_sample_rate();
        result.speeches.reserve(texts.size());

        std::vector<SpeechGenerationHandle> handles;
        handles.reserve(texts.size());
        ov::Tensor shared_speaker_embedding = speaker_embedding;
        SpeechGenerationConfig shared_config = generation_config;
        const uint64_t first_request_id = m_next_request_id.fetch_add(texts.size(), std::memory_order_relaxed);
        try {
            if (!texts.empty()) {
                m_cb_impl.prepare_shared_voice_inputs(shared_speaker_embedding, shared_config);
            }
            for (const auto& text : texts) {
                const uint64_t request_id = first_request_id + handles.size();
                handles.push_back(
                    m_cb_impl.add_speech_request(request_id, text, shared_speaker_embedding, shared_config, streaming));
            }
        } catch (...) {
            for (size_t index = 0; index < handles.size(); ++index) {
                m_cb_impl.discard_awaiting_speech_request(first_request_id + index);
            }
            m_cb_impl.report_perf_if_drained();
            throw;
        }

        // Streaming: chunks reach the user's streamer on this thread, between scheduler steps.
        std::vector<float> streamed_samples;
        ov::Tensor streamed_speaker_embedding;
        ov::Tensor streamed_ref_codec_ids;
        bool stopped_by_streamer = false;
        auto drain_stream = [&]() {
            const auto& handle = handles.front();
            while (!stopped_by_streamer && handle->can_read()) {
                auto chunk = handle->read();
                if (chunk.speaker_embedding) {
                    streamed_speaker_embedding = chunk.speaker_embedding;
                }
                if (chunk.ref_codec_ids) {
                    streamed_ref_codec_ids = chunk.ref_codec_ids;
                }
                const size_t num_samples = chunk.waveform ? chunk.waveform.get_size() : 0;
                if (num_samples == 0) {
                    continue;
                }
                const float* data = chunk.waveform.data<const float>();
                streamed_samples.insert(streamed_samples.end(), data, data + num_samples);
                ov::Tensor out(ov::element::f32, ov::Shape{1, 1, num_samples});
                std::copy(data, data + num_samples, out.data<float>());
                if (invoke_speech_streamer(streamer, out) != StreamingStatus::RUNNING) {
                    stopped_by_streamer = true;
                    handle->stop();  // keep stepping below, so the scheduler releases the request
                }
            }
        };

        try {
            while (m_cb_impl.has_non_finished_requests()) {
                m_cb_impl.step();
                if (streaming) {
                    drain_stream();
                }
            }
            if (streaming) {
                drain_stream();
            }
        } catch (...) {
            // A throwing user streamer must not leave the request in the scheduler.
            if (streaming && !handles.empty()) {
                handles.front()->cancel();
                try {
                    while (m_cb_impl.has_non_finished_requests()) {
                        m_cb_impl.step();
                    }
                } catch (...) {
                }
                m_cb_impl.clear_dynamic_cache_after_batch();
                m_cb_impl.report_perf_if_drained();
            }
            throw;
        }
        m_cb_impl.clear_dynamic_cache_after_batch();
        m_cb_impl.report_perf_if_drained();

        if (streaming) {
            streamer_guard.end();
            const auto& handle = handles.front();
            OPENVINO_ASSERT(handle->get_status() != GenerationStatus::IGNORED,
                            "Qwen3-TTS request ran out of KV-cache memory. "
                            "Increase SchedulerConfig.cache_size or reduce the batch size.");
            ov::Tensor waveform(ov::element::f32, ov::Shape{streamed_samples.size()});
            std::copy(streamed_samples.begin(), streamed_samples.end(), waveform.data<float>());
            const auto metrics = handle->get_perf_metrics();
            result.perf_metrics.num_generated_samples += waveform.get_size();
            result.perf_metrics.raw_metrics.tokenization_durations.insert(
                result.perf_metrics.raw_metrics.tokenization_durations.end(),
                metrics.raw_metrics.tokenization_durations.begin(),
                metrics.raw_metrics.tokenization_durations.end());
            result.speeches.push_back(std::move(waveform));
            result.speaker_embedding = streamed_speaker_embedding;
            result.ref_codec_ids = streamed_ref_codec_ids;
        } else {
            for (const auto& handle : handles) {
                const auto status = handle->get_status();
                OPENVINO_ASSERT(status != GenerationStatus::IGNORED,
                                "Qwen3-TTS request ran out of KV-cache memory. "
                                "Increase SchedulerConfig.cache_size or reduce the batch size.");
                OPENVINO_ASSERT(status == GenerationStatus::FINISHED, "Qwen3-TTS request did not finish");
                auto output = handle->read();
                const auto metrics = handle->get_perf_metrics();
                result.perf_metrics.num_generated_samples += output.waveform.get_size();
                result.perf_metrics.raw_metrics.tokenization_durations.insert(
                    result.perf_metrics.raw_metrics.tokenization_durations.end(),
                    metrics.raw_metrics.tokenization_durations.begin(),
                    metrics.raw_metrics.tokenization_durations.end());
                result.speeches.push_back(std::move(output.waveform));
                if (output.speaker_embedding) {
                    result.speaker_embedding = output.speaker_embedding;
                }
                if (output.ref_codec_ids) {
                    result.ref_codec_ids = output.ref_codec_ids;
                }
            }
        }
        result.perf_metrics.raw_metrics.generate_durations.emplace_back(
            PerfMetrics::get_microsec(std::chrono::steady_clock::now() - generation_start));
        result.perf_metrics.evaluate_statistics();
        m_perf_metrics = result.perf_metrics;
        return result;
    }

    ov::Shape get_speaker_embedding_shape() const override {
        return m_cb_impl.get_speaker_embedding_shape();
    }

    // Input streaming: the session is one request of the continuous-batching engine. One at a time, like the SDPA
    // backend: the engine is stepped by the session's read() and by nothing else while the session is alive.
    size_t max_streaming_sessions() const override {
        return 1;
    }

    std::unique_ptr<Text2SpeechStreamingSessionImpl> create_streaming_session_impl(
        std::shared_ptr<Text2SpeechPipelineImpl> owner,
        const ov::Tensor& speaker_embedding,
        const SpeechGenerationConfig& generation_config,
        const Text2SpeechStreamingConfig& streaming_config) override {
        OPENVINO_ASSERT(owner.get() == this, "The streaming session owner must be this pipeline implementation");
        OPENVINO_ASSERT(!m_cb_impl.has_non_finished_requests(),
                        "A streaming session cannot start while requests of this pipeline are running.");
        auto slot = acquire_streaming_session_slot();
        return create_qwen3_tts_cb_streaming_session(std::move(owner),
                                                     m_cb_impl,
                                                     m_next_request_id.fetch_add(1, std::memory_order_relaxed),
                                                     std::move(slot),
                                                     speaker_embedding,
                                                     generation_config,
                                                     streaming_config);
    }

private:
    ContinuousBatchingPipeline::Qwen3TTSContinuousBatchingImpl m_cb_impl;
    std::atomic<uint64_t> m_next_request_id{1};
};

std::shared_ptr<Text2SpeechPipelineImpl> make_qwen3_tts_sync_cb_adapter(
    const std::filesystem::path& models_path,
    const std::string& device,
    const ov::AnyMap& properties,
    const SchedulerConfig& scheduler_config,
    const Tokenizer& tokenizer) {
    return std::make_shared<Qwen3TTSSyncContinuousBatchingAdapter>(
        models_path, device, properties, scheduler_config, tokenizer);
}

}  // namespace ov::genai
