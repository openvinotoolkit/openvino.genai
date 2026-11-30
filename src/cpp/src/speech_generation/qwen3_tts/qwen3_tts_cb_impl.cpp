// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "speech_generation/qwen3_tts/qwen3_tts_cb_impl.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

#include "openvino/genai/perf_metrics.hpp"
#include "speech_generation/qwen3_tts/qwen3_tts_model.hpp"
#include "speech_generation/qwen3_tts/qwen3_tts_step_hook.hpp"
#include "speech_generation/qwen3_tts/qwen3_tts_utils.hpp"
#include "utils.hpp"

namespace ov::genai {

namespace {

// The talker request of one text. Qwen3TTSStepHook ends it on codec EOS and at its frame cap, so the core limit only
// has to leave room for the frame sampled at the cap.
GenerationConfig make_talker_config(const SpeechGenerationConfig& config, int64_t codec_eos_token_id) {
    GenerationConfig talker_config = config;
    size_t max_new_tokens = config.get_max_new_tokens();
    if (max_new_tokens == SIZE_MAX) {
        max_new_tokens = 2048;
    }
    talker_config.max_new_tokens = std::max(max_new_tokens, size_t{1});
    // The text tokenizer EOS is not a codec id, so name the codec EOS; ignore_eos leaves the stop to the hook.
    talker_config.ignore_eos = true;
    talker_config.eos_token_id = codec_eos_token_id;
    talker_config.stop_token_ids = {codec_eos_token_id};
    talker_config.stop_strings.clear();
    return talker_config;
}

void assert_has_speech(const Qwen3TTSPayload& payload, size_t text_index) {
    OPENVINO_ASSERT(payload.result || payload.dropped_status != GenerationStatus::IGNORED,
                    "Qwen3-TTS text ",
                    text_index,
                    " was dropped: the KV cache ran out of memory. Increase cache_size in the scheduler config or "
                    "shorten the text.");
    // generate() rethrows the error of a failed request first, so this only backs it up.
    OPENVINO_ASSERT(payload.result || payload.dropped_status != GenerationStatus::FAILED,
                    "Qwen3-TTS text ",
                    text_index,
                    " failed");
    OPENVINO_ASSERT(payload.result, "Qwen3-TTS talker request for text ", text_index, " ended without speech");
}

}  // namespace

Qwen3TTSContinuousBatchingImpl::Qwen3TTSContinuousBatchingImpl(const std::filesystem::path& models_path,
                                                               const std::string& device,
                                                               const ov::AnyMap& properties,
                                                               const Tokenizer& tokenizer) {
    auto [plugin_properties, scheduler_config] =
        utils::extract_scheduler_config(properties, utils::get_latency_oriented_scheduler_config());
    m_engine = std::make_shared<Qwen3TTSCodecEngine>(models_path, device, plugin_properties, tokenizer);

    const auto [talker_device, talker_properties] =
        qwen3_tts::resolve_component_target(device, plugin_properties, qwen3_tts::roles::TALKER);
    const auto talker_model = utils::singleton_core().read_model(models_path / qwen3_tts::TALKER_NAME);
    m_talker = std::make_shared<ContinuousBatchingPipeline::ContinuousBatchingImpl>(talker_model,
                                                                                    nullptr,
                                                                                    m_engine->tokenizer(),
                                                                                    scheduler_config,
                                                                                    talker_device,
                                                                                    talker_properties,
                                                                                    GenerationConfig{});
    m_talker->set_step_hook(std::make_shared<Qwen3TTSStepHook>(m_engine));
}

Text2SpeechDecodedResults Qwen3TTSContinuousBatchingImpl::generate(const std::vector<std::string>& texts,
                                                                   const ov::Tensor& speaker_embedding,
                                                                   const SpeechGenerationConfig& generation_config) {
    Text2SpeechDecodedResults result;
    result.output_sample_rate = m_engine->output_sample_rate();

    const auto generation_start = std::chrono::steady_clock::now();

    auto inputs = resolve_qwen3_tts_inputs(*m_engine, texts, speaker_embedding, generation_config);
    result.speaker_embedding = inputs.speaker_embedding;
    result.ref_codec_ids = inputs.ref_codec_ids;
    result.perf_metrics.raw_metrics.tokenization_durations = inputs.tokenization_durations;

    const GenerationConfig talker_config = make_talker_config(generation_config, m_engine->codec_eos_token_id());
    std::vector<ov::Tensor> talker_inputs;
    std::vector<std::shared_ptr<Qwen3TTSPayload>> payloads;
    talker_inputs.reserve(inputs.texts.size());
    payloads.reserve(inputs.texts.size());
    int64_t talker_prefill_tokens = 0;
    for (auto& text : inputs.texts) {
        // The hook sets the same prefill again; the core only needs its length here.
        talker_inputs.push_back(text.prefill.talker_prefill);
        talker_prefill_tokens += static_cast<int64_t>(text.prefill.talker_prefill.get_shape()[1]);
        payloads.push_back(std::make_shared<Qwen3TTSPayload>(std::move(text.prefill),
                                                             generation_config,
                                                             std::move(text.ref_codec_ids)));
    }

    m_talker->generate_with_omni_streamer(talker_inputs,
                                          std::vector<GenerationConfig>(talker_inputs.size(), talker_config),
                                          std::monostate{},
                                          nullptr,
                                          std::nullopt,
                                          std::nullopt,
                                          std::nullopt,
                                          {payloads.begin(), payloads.end()});

    for (size_t i = 0; i < payloads.size(); ++i) {
        const auto& payload = *payloads[i];
        assert_has_speech(payload, i);
        result.perf_metrics.num_generated_samples += payload.result->waveform.get_size();
        result.speeches.push_back(payload.result->waveform);
    }

    const auto generation_end = std::chrono::steady_clock::now();
    result.perf_metrics.raw_metrics.generate_durations.emplace_back(
        PerfMetrics::get_microsec(generation_end - generation_start));
    result.perf_metrics.evaluate_statistics();
    m_perf_metrics = result.perf_metrics;
    m_engine->perf_print_and_reset(talker_prefill_tokens);
    return result;
}

ov::Shape Qwen3TTSContinuousBatchingImpl::get_speaker_embedding_shape() const {
    if (m_engine->is_base_model()) {
        return ov::Shape{1, 1, m_engine->speaker_embedding_dim()};
    }
    // Qwen3 CustomVoice does not consume external speaker embeddings in the GenAI API.
    return ov::Shape{};
}

}  // namespace ov::genai
