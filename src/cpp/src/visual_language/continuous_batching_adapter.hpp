// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <functional>
#include <set>

#include "continuous_batching/pipeline_base.hpp"
#include "continuous_batching/pipeline_impl.hpp"
#include "logger.hpp"
#include "lora/helper.hpp"
#include "omni/speech_streamer_utils.hpp"
#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "prompt_lookup/prompt_lookup_impl.hpp"
#include "utils.hpp"
#include "visual_language/chat_history_state.hpp"
#include "visual_language/lfm3_omni/speech_step_hook.hpp"
#include "visual_language/pipeline_base.hpp"
#include "visual_language/vlm_config.hpp"

using namespace ov::genai;

class ov::genai::VLMPipeline::VLMContinuousBatchingAdapter : public ov::genai::VLMPipeline::VLMBackend {
public:
    ContinuousBatchingPipeline m_impl;

    // TODO Consider moving to new ContinuousBatchingPipelineFactory
    VLMContinuousBatchingAdapter(const std::shared_ptr<ov::Model>& language_model,
                                 const std::shared_ptr<InputsEmbedder>& embedder,
                                 const Tokenizer& tokenizer,
                                 const VLMConfig& config,
                                 const SchedulerConfig& scheduler_config,
                                 const std::string& device,
                                 const ov::AnyMap& properties,
                                 const GenerationConfig& generation_config)
        : m_vlm_config(config) {
        auto backend_properties = properties;
        bool prompt_lookup_enabled = false;
        if (const auto it = backend_properties.find(ov::genai::prompt_lookup.name()); it != backend_properties.end()) {
            prompt_lookup_enabled = it->second.as<bool>();
            backend_properties.erase(it);
        }
        if (prompt_lookup_enabled) {
            // TODO(CVS-201701): Apply this Prompt Lookup + LoRA config handling to the other constructors.
            auto effective_config = generation_config;
            update_adapters_from_properties(utils::get_model_properties(backend_properties, "language_model", device),
                                            effective_config.adapters);
            if (effective_config.adapters)
                effective_config.adapters->set_tensor_name_prefix("base_model.model.");
            m_impl.m_impl = std::make_shared<ContinuousBatchingPipeline::PromptLookupImpl>(language_model,
                                                                                           embedder,
                                                                                           tokenizer,
                                                                                           scheduler_config,
                                                                                           device,
                                                                                           backend_properties,
                                                                                           generation_config);
            m_impl.m_impl->set_config(effective_config);
        } else {
            m_impl.m_impl = std::make_shared<ContinuousBatchingPipeline::ContinuousBatchingImpl>(language_model,
                                                                                                 embedder,
                                                                                                 tokenizer,
                                                                                                 scheduler_config,
                                                                                                 device,
                                                                                                 backend_properties,
                                                                                                 generation_config);
        }
        set_attention_backend(PA_BACKEND);
    }

    VLMContinuousBatchingAdapter(const std::filesystem::path& models_dir,
                                 const SchedulerConfig& scheduler_config,
                                 const std::string& device,
                                 const ov::AnyMap& properties)
        : m_impl{models_dir, scheduler_config, device, properties} {
        set_attention_backend(PA_BACKEND);
        load_vlm_config(models_dir);
        install_speech_hook(has_lfm3_speech_models(models_dir), [&] {
            return std::make_unique<LFM3SpeechModels>(models_dir, device, properties);
        });
    }

    VLMContinuousBatchingAdapter(const std::shared_ptr<ov::Model>& language_model,
                                 const std::filesystem::path& models_dir,
                                 const SchedulerConfig& scheduler_config,
                                 const std::string& device,
                                 const ov::AnyMap& properties)
        : m_impl{language_model, models_dir, scheduler_config, device, properties} {
        set_attention_backend(PA_BACKEND);
        load_vlm_config(models_dir);
        install_speech_hook(has_lfm3_speech_models(models_dir), [&] {
            return std::make_unique<LFM3SpeechModels>(models_dir, device, properties);
        });
    }

    VLMContinuousBatchingAdapter(const ModelsMap& models_map,
                                 const Tokenizer& tokenizer,
                                 const std::filesystem::path& config_dir_path,
                                 const SchedulerConfig& scheduler_config,
                                 const std::string& device,
                                 const ov::AnyMap& properties,
                                 const ov::genai::GenerationConfig& generation_config)
        : m_impl{models_map, tokenizer, scheduler_config, device, config_dir_path, properties, generation_config} {
        set_attention_backend(PA_BACKEND);
        load_vlm_config(config_dir_path);
        install_speech_hook(has_lfm3_speech_models(models_map), [&] {
            return std::make_unique<LFM3SpeechModels>(models_map, config_dir_path, device, properties);
        });
    }

    VLMContinuousBatchingAdapter(const std::shared_ptr<ov::Model>& language_model,
                                 const ModelsMap& models_map,
                                 const Tokenizer& tokenizer,
                                 const std::filesystem::path& config_dir_path,
                                 const SchedulerConfig& scheduler_config,
                                 const std::string& device,
                                 const ov::AnyMap& properties,
                                 const ov::genai::GenerationConfig& generation_config)
        : m_impl{language_model,
                 models_map,
                 tokenizer,
                 scheduler_config,
                 device,
                 config_dir_path,
                 properties,
                 generation_config} {
        set_attention_backend(PA_BACKEND);
        load_vlm_config(config_dir_path);
        install_speech_hook(has_lfm3_speech_models(models_map), [&] {
            return std::make_unique<LFM3SpeechModels>(models_map, config_dir_path, device, properties);
        });
    }

    VLMDecodedResults generate(const std::string& prompt,
                               const std::vector<ov::Tensor>& images,
                               const GenerationConfig& generation_config,
                               const StreamerVariant& streamer) override {
        return generate(prompt, images, {}, generation_config, streamer);
    }

    VLMDecodedResults generate(const std::string& prompt,
                               const std::vector<ov::Tensor>& images,
                               const std::vector<ov::Tensor>& videos,
                               const GenerationConfig& generation_config,
                               const StreamerVariant& streamer) override {
        return generate(prompt, images, videos, {}, {}, generation_config, streamer);
    }

    VLMDecodedResults generate(const std::string& prompt,
                               const std::vector<ov::Tensor>& images,
                               const std::vector<ov::Tensor>& videos,
                               const std::vector<ov::Tensor>& audios,
                               const std::vector<VideoMetadata>& videos_metadata,
                               const GenerationConfig& generation_config,
                               const StreamerVariant& streamer) override {
        return generate_with_speech(prompt,
                                    images,
                                    videos,
                                    audios,
                                    videos_metadata,
                                    generation_config,
                                    streamer,
                                    std::nullopt);
    }

    VLMDecodedResults generate_with_speech(const std::string& prompt,
                                           const std::vector<ov::Tensor>& images,
                                           const std::vector<ov::Tensor>& videos,
                                           const std::vector<ov::Tensor>& audios,
                                           const std::vector<VideoMetadata>& videos_metadata,
                                           const GenerationConfig& generation_config,
                                           const StreamerVariant& streamer,
                                           const std::optional<SpeechRequest>& speech_request) override {
        auto start_time = std::chrono::steady_clock::now();
        const auto run = [&](const GenerationConfig& config,
                             const StreamerVariant& text_streamer,
                             const std::shared_ptr<StepRequestPayload>& payload) {
            std::vector<std::shared_ptr<StepRequestPayload>> step_payloads;
            if (payload) {
                step_payloads.push_back(payload);
            }
            // ContinuousBatchingPipeline::generate() takes no step payload, so the backend is called directly.
            return m_impl.m_impl->generate({prompt},
                                           {images},
                                           {videos},
                                           {videos_metadata},
                                           {audios},
                                           {config},
                                           text_streamer,
                                           nullptr,
                                           step_payloads)[0];
        };
        if (speech_request) {
            return decode_with_speech(generation_config, streamer, *speech_request, start_time, run);
        }
        const auto decoded_results = run(generation_config, streamer, nullptr);
        auto stop_time = std::chrono::steady_clock::now();
        return finalize_decoded_results(decoded_results, start_time, stop_time);
    }

    VLMDecodedResults generate(const std::string& prompt,
                               const std::vector<ov::Tensor>& images,
                               const std::vector<ov::Tensor>& videos,
                               const std::vector<ov::Tensor>& audios,
                               const std::vector<VideoMetadata>& videos_metadata,
                               const GenerationConfig& generation_config,
                               const StreamerVariant& streamer,
                               const std::shared_ptr<OmniStreamerBase>& omni_streamer) override {
        auto start_time = std::chrono::steady_clock::now();
        // ContinuousBatchingPipeline::generate() takes no bridge, so the backend is called directly.
        const auto decoded_results = m_impl.m_impl->generate({prompt},
                                                             {images},
                                                             {videos},
                                                             {videos_metadata},
                                                             {audios},
                                                             {generation_config},
                                                             streamer,
                                                             omni_streamer)[0];
        auto stop_time = std::chrono::steady_clock::now();
        return finalize_decoded_results(decoded_results, start_time, stop_time);
    }

    VLMDecodedResults generate(const ChatHistory& history,
                               const std::vector<ov::Tensor>& images,
                               const GenerationConfig& generation_config,
                               const StreamerVariant& streamer) override {
        return generate(history, images, {}, generation_config, streamer);
    }

    VLMDecodedResults generate(const ChatHistory& history,
                               const std::vector<ov::Tensor>& images,
                               const std::vector<ov::Tensor>& videos,
                               const GenerationConfig& generation_config,
                               const StreamerVariant& streamer) override {
        return generate(history, images, videos, {}, {}, generation_config, streamer);
    }

    VLMDecodedResults generate(const ChatHistory& history,
                               const std::vector<ov::Tensor>& images,
                               const std::vector<ov::Tensor>& videos,
                               const std::vector<ov::Tensor>& audios,
                               const std::vector<VideoMetadata>& videos_metadata,
                               const GenerationConfig& generation_config,
                               const StreamerVariant& streamer) override {
        return generate_with_speech(history,
                                    images,
                                    videos,
                                    audios,
                                    videos_metadata,
                                    generation_config,
                                    streamer,
                                    std::nullopt);
    }

    VLMDecodedResults generate_with_speech(const ChatHistory& history,
                                           const std::vector<ov::Tensor>& images,
                                           const std::vector<ov::Tensor>& videos,
                                           const std::vector<ov::Tensor>& audios,
                                           const std::vector<VideoMetadata>& videos_metadata,
                                           const GenerationConfig& generation_config,
                                           const StreamerVariant& streamer,
                                           const std::optional<SpeechRequest>& speech_request) override {
        auto start_time = std::chrono::steady_clock::now();
        ChatHistoryInternalState::get_or_create(history);
        const auto run = [&](const GenerationConfig& config,
                             const StreamerVariant& text_streamer,
                             const std::shared_ptr<StepRequestPayload>& payload) {
            std::vector<std::shared_ptr<StepRequestPayload>> step_payloads;
            if (payload) {
                step_payloads.push_back(payload);
            }
            // ContinuousBatchingPipeline::generate() takes no step payload, so the backend is called directly.
            return m_impl.m_impl->generate({history},
                                           {images},
                                           {videos},
                                           {videos_metadata},
                                           {audios},
                                           {config},
                                           text_streamer,
                                           nullptr,
                                           step_payloads)[0];
        };
        if (speech_request) {
            return decode_with_speech(generation_config, streamer, *speech_request, start_time, run);
        }
        const auto decoded_results = run(generation_config, streamer, nullptr);
        auto stop_time = std::chrono::steady_clock::now();
        return finalize_decoded_results(decoded_results, start_time, stop_time);
    }

    VLMDecodedResults generate(const ChatHistory& history,
                               const std::vector<ov::Tensor>& images,
                               const std::vector<ov::Tensor>& videos,
                               const std::vector<ov::Tensor>& audios,
                               const std::vector<VideoMetadata>& videos_metadata,
                               const GenerationConfig& generation_config,
                               const StreamerVariant& streamer,
                               const std::shared_ptr<OmniStreamerBase>& omni_streamer) override {
        auto start_time = std::chrono::steady_clock::now();
        ChatHistoryInternalState::get_or_create(history);
        // ContinuousBatchingPipeline::generate() takes no bridge, so the backend is called directly.
        const auto decoded_results = m_impl.m_impl->generate({history},
                                                             {images},
                                                             {videos},
                                                             {videos_metadata},
                                                             {audios},
                                                             {generation_config},
                                                             streamer,
                                                             omni_streamer)[0];
        auto stop_time = std::chrono::steady_clock::now();
        return finalize_decoded_results(decoded_results, start_time, stop_time);
    }

    void start_chat(const std::string& system_message) override {
        m_impl.start_chat(system_message);
        m_is_chat_conversation = true;
    }

    void finish_chat() override {
        m_impl.finish_chat();
        m_is_chat_conversation = false;
    }

    Tokenizer get_tokenizer() const override {
        return m_impl.get_tokenizer();
    }

    void set_chat_template(const std::string& new_template) override {
        OPENVINO_ASSERT(!m_is_chat_conversation,
                        "Chat template cannot be changed once start_chat() is called. Please, finish current chat via "
                        "finish_chat()");
        // The tokenizer handle is shared with the inputs embedder, so both apply the new template.
        m_impl.get_tokenizer().set_chat_template(new_template);
    }

    GenerationConfig get_generation_config() const override {
        return m_impl.get_config();
    }

    void set_generation_config(const GenerationConfig& new_config) override {
        m_impl.set_config(new_config);
    }

    bool supports_hidden_states_collection() const override {
        return true;
    }

    void check_speech_in_stream(const OmniTalkerSpeechConfig& speech_config) const override {
        if (!m_is_lfm3_on_plain_core) {
            VLMBackend::check_speech_in_stream(speech_config);
            return;
        }
        check_lfm3_speech_models_loaded(m_speech_hook != nullptr);
        LFM3SpeechRequest::validate(speech_config);
    }

    bool is_audio_output_enabled() const override {
        return m_vlm_config.enable_audio_output;
    }

private:
    bool m_is_chat_conversation = false;

    /// VLM config loaded once at construction so model-type/audio-output queries are cheap.
    /// Empty/default when no config.json is present (e.g., test scaffolding paths).
    VLMConfig m_vlm_config;

    /// LFM3-Omni on a plain continuous batching core, the only core that can decode speech.
    bool m_is_lfm3_on_plain_core = false;
    /// LFM3-Omni speech output; null for other models, other cores and exports without the speech models.
    std::shared_ptr<LFM3SpeechStepHook> m_speech_hook;

    void install_speech_hook(bool has_speech_models,
                             const std::function<std::unique_ptr<LFM3SpeechModels>()>& make_models) {
        if (m_vlm_config.model_type != VLMModelType::LFM3_OMNI) {
            return;
        }
        // Speculative and prompt lookup pipelines wrap other cores; speech stays unavailable there.
        const auto impl = std::dynamic_pointer_cast<ContinuousBatchingPipeline::ContinuousBatchingImpl>(m_impl.m_impl);
        if (!impl) {
            GENAI_DEBUG("LFM3-Omni speech output is unavailable with speculative decoding or prompt lookup");
            return;
        }
        m_is_lfm3_on_plain_core = true;
        if (!has_speech_models) {
            GENAI_DEBUG("LFM3-Omni speech output is unavailable: the export has no speech models");
            return;
        }
        m_speech_hook = std::make_shared<LFM3SpeechStepHook>(make_models(), impl->get_embedding_model());
        impl->set_step_hook(m_speech_hook);
        GENAI_DEBUG("LFM3-Omni speech output is decoded on continuous batching");
    }

    /// @brief LFM3-Omni speech on continuous batching: the sampler draws the text slots under the rules the step hook
    /// sets, the hook makes the speech frames, and only the hook may end the turn on the speech tokens.
    template <typename Generate>
    VLMDecodedResults decode_with_speech(const GenerationConfig& generation_config,
                                         const StreamerVariant& streamer,
                                         const SpeechRequest& speech_request,
                                         std::chrono::steady_clock::time_point start_time,
                                         const Generate& run) {
        check_lfm3_speech_models_loaded(m_speech_hook != nullptr);
        GenerationConfig text_config = generation_config;
        const GenerationConfig defaults = m_impl.get_config();
        // Same order as ContinuousBatchingImpl::add_request(): set_eos_token_id() adds EOS to the stop ids.
        if (text_config.stop_token_ids.empty()) {
            text_config.stop_token_ids = defaults.stop_token_ids;
        }
        if (text_config.eos_token_id == -1) {
            text_config.set_eos_token_id(defaults.eos_token_id);
        }
        // Checked here, as on SDPA: the pipeline validates only the copy below, whose stop ids differ.
        text_config.validate();
        const LFM3SpeechRequest request(speech_request.config, text_config);

        const LFM3SpeechModelConfig& speech_config = m_speech_hook->config();

        GenerationConfig pipeline_config = text_config;
        // <|text_end|> starts the speech tail of an interleaved answer and every frame slot forces the audio output
        // token, so only the hook may end the turn on either.
        const std::set<int64_t> hook_token_ids{speech_config.text_end_token_id, speech_config.audio_out_token_id};
        for (const int64_t token_id : hook_token_ids) {
            pipeline_config.stop_token_ids.erase(token_id);
        }
        if (hook_token_ids.count(pipeline_config.eos_token_id)) {
            // validate() needs the EOS among the stop ids. A media placeholder is neither sampled as text nor forced
            // for a frame, so the pipeline never stops on it, and the stop ids stay non-empty for add_request().
            const auto& placeholders = speech_config.placeholder_token_ids;
            const auto placeholder = std::find_if(placeholders.begin(), placeholders.end(), [&](int64_t token_id) {
                return token_id != speech_config.audio_out_token_id;
            });
            OPENVINO_ASSERT(placeholder != placeholders.end(), "LFM3-Omni config.json defines no media placeholder");
            pipeline_config.set_eos_token_id(*placeholder);
        }

        Tokenizer tokenizer = m_impl.get_tokenizer();
        auto text_streamer = std::make_shared<ThreadedStreamerWrapper>(streamer, tokenizer);
        const auto payload =
            std::make_shared<LFM3SpeechPayload>(request,
                                                speech_request.streamer_guard,
                                                text_streamer->has_callback() ? text_streamer : nullptr);

        // The hook writes the text streamer itself, so the pipeline streams nothing.
        VLMDecodedResults decoded_results;
        text_streamer->start();
        try {
            decoded_results = run(pipeline_config, std::monostate{}, payload);
        } catch (...) {
            // As in ContinuousBatchingImpl::generate(): the text streamer is ended on failure too, and an end()
            // failure is dropped so the original error reaches the caller.
            try {
                text_streamer->end();
            } catch (...) {
            }
            throw;
        }
        OPENVINO_ASSERT(payload->result, "LFM3-Omni speech request ended without a result");
        LFM3SpeechResult speech = std::move(*payload->result);
        const auto stop_time = std::chrono::steady_clock::now();
        VLMDecodedResults decoded = finalize_decoded_results(decoded_results, start_time, stop_time);
        // Text tokens only, as on SDPA; a speech frame adds no log-probability.
        decoded.scores = {speech.text_log_prob};
        // Speech and text come from one decode loop, so the speech time is the whole call.
        decoded.speech_result.perf_metrics.generation_time_ms =
            PerfMetrics::get_microsec(stop_time - start_time) / 1000.0f;
        if (speech.waveform) {
            decoded.speech_result.perf_metrics.num_generated_samples = speech.waveform.get_size();
            decoded.speech_result.waveforms.push_back(std::move(speech.waveform));
        }
        return decoded;
    }

    void load_vlm_config(const std::filesystem::path& models_dir) {
        if (!std::filesystem::exists(models_dir / "config.json")) {
            return;
        }
        m_vlm_config = utils::from_config_json_if_exists<VLMConfig>(models_dir, "config.json");
    }

    /// @brief Build VLMDecodedResults from CB generate output, attaching pipeline-level perf metrics.
    /// Speech generation is intentionally NOT performed here; the speech pipeline lives in
    /// `OmniPipelineImpl`.
    VLMDecodedResults finalize_decoded_results(const VLMDecodedResults& result,
                                               std::chrono::steady_clock::time_point start_time,
                                               std::chrono::steady_clock::time_point stop_time) {
        VLMDecodedResults decoded;
        decoded.perf_metrics = result.perf_metrics;
        decoded.perf_metrics.load_time = get_load_time();
        decoded.perf_metrics.raw_metrics.generate_durations.clear();
        decoded.perf_metrics.raw_metrics.generate_durations.emplace_back(
            PerfMetrics::get_microsec(stop_time - start_time));
        decoded.perf_metrics.m_evaluated = false;
        decoded.perf_metrics.evaluate_statistics(start_time);
        decoded.extended_perf_metrics = result.extended_perf_metrics;

        for (size_t idx = 0; idx < result.texts.size(); ++idx) {
            decoded.texts.push_back(result.texts.at(idx));
            decoded.scores.push_back(result.scores.at(idx));
        }
        decoded.finish_reasons = result.finish_reasons;
        // Forward hidden-states fields so OmniPipelineImpl / TalkerBase can drive speech
        // generation. Inner ov::Tensor copies are ref-counted handles, so the outer-vector
        // copies are O(n) in step count, not in tensor bytes.
        decoded.intermediate_hidden_states = result.intermediate_hidden_states;
        decoded.full_token_ids = result.full_token_ids;
        return decoded;
    }
};
