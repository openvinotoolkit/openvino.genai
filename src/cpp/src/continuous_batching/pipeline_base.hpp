// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <utility>

#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "continuous_batching/input_frontend.hpp"
#include "visual_language/inputs_embedder.hpp"
#include "visual_language/embeddings_registry.hpp"

#include "sampling/sampler.hpp"
#include "continuous_batching/model_runner.hpp"
#include "continuous_batching/scheduler.hpp"
#include "continuous_batching/threaded_streamer.hpp"

namespace ov::genai {

/// Unified internal result for one request before converting to GenerationResult or VLMDecodedResults.
struct InternalGenerationResult {
    uint64_t request_id = 0;
    std::vector<std::string> texts;
    std::vector<float> scores;
    std::vector<GenerationFinishReason> finish_reasons;
    GenerationStatus status = GenerationStatus::RUNNING;
    VLMPerfMetrics perf_metrics;
    std::shared_ptr<ExtendedPerfMetrics> extended_perf_metrics;
    std::vector<std::vector<ov::Tensor>> intermediate_hidden_states;
    std::vector<std::vector<int64_t>> full_token_ids;
};

/// @brief Abandon a thinker -> talker bridge still owned by the current generate() scope. Once
/// ownership is transferred to a decode loop, that loop becomes responsible for ending the bridge.
struct PendingOmniStreamerGuard {
    std::shared_ptr<OmniStreamerBase>& slot;
    ~PendingOmniStreamerGuard() noexcept {
        if (auto unconsumed = std::exchange(slot, nullptr)) {
            try {
                unconsumed->abandon();
            } catch (...) {
            }
        }
    }
};


/**
 * Base interface for all continuous batching based pipelines
 */
class ContinuousBatchingPipeline::IContinuousBatchingPipeline {
protected:
    Tokenizer m_tokenizer;

    // Pipeline-level generation config used for getting
    // eos_token_id and stop_token_ids (as fallbacks when a request omits them)
    // and adapters (for LoRA adapter setup at load time).
    GenerationConfig m_generation_config;

    PipelineMetrics m_pipeline_metrics;

    std::string m_device;

    struct PerfTime {
        float m_paged_attention_time_ms = 0.0f;
        float m_matmul_time_ms = 0.0f;
        float m_infer_total_ms = 0.0f;

        ~PerfTime() {
            // std::cout << "Inference requests aggregated statistic: " << std::endl;
            // std::cout << "Paged attention % of inference execution: " << (m_paged_attention_time_ms / m_infer_total_ms) * 100 << std::endl;
            // std::cout << "MatMul % of inference execution: " << (m_matmul_time_ms / m_infer_total_ms) * 100 << std::endl;
            // std::cout << "Total inference execution secs: " << m_infer_total_ms / 1000. << std::endl;
            // std::cout << std::endl;
        }
    } m_perf;

    bool m_is_chat_conversation = false;
    ChatHistory m_history;
    std::vector<ov::genai::EncodedImage> m_history_images;
    std::vector<size_t> m_history_image_ids;
    std::vector<ov::genai::EncodedVideo> m_history_videos;
    std::vector<ov::genai::EncodedAudio> m_history_audios;
    std::vector<size_t> m_history_audio_ids;
    std::vector<size_t> m_history_video_ids;
    std::vector<std::pair<std::size_t, std::size_t>> m_history_vision_count;  // pair<video count, image count>
    size_t m_image_id = 0;
    size_t m_video_id = 0;
    size_t m_audio_id = 0;

    float m_load_time_ms = 0.0f;
    // to access m_load_time_ms
    friend class ContinuousBatchingPipeline;
    friend class ContinuousBatchingStrategyFactory;

    ModelInputType m_model_input_type = ModelInputType::TOKENS;
    std::shared_ptr<InputsEmbedder> m_inputs_embedder;
    mutable std::shared_ptr<IInputFrontend> m_frontend;
    std::mutex m_embeddings_mutex;

    std::shared_ptr<EmbeddingsRegistry> m_embeddings_registry;

    void stream_tokens(const std::shared_ptr<ThreadedStreamerWrapper>& streamer_ptr, const GenerationHandle& handle);

protected:
    const std::shared_ptr<IInputFrontend>& ensure_frontend() const;
    std::shared_ptr<TokenInputFrontend> ensure_token_frontend() const;
    std::shared_ptr<EmbeddingsInputFrontend> ensure_embeddings_frontend() const;
    virtual bool needs_text_only_prompt_embeddings(const GenerationConfig& sampling_params) const;
    static std::vector<PreparedPrompt> pack_prepared_prompts(
        const std::vector<ov::Tensor>& input_ids,
        const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids,
        const std::optional<std::vector<ov::Tensor>>& prompt_ids,
        const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list);
public:
    GenerationConfig get_config() const;
    void set_config(const GenerationConfig& config);
    PipelineMetrics get_metrics() const;
    Tokenizer get_tokenizer();

    /**
     * Returns LoRA adapters the pipeline itself was constructed with.
     * Wrapper pipelines forward the call to the pipeline actually holding the adapters.
     */
    virtual std::optional<AdapterConfig> get_pipeline_adapters() const;

    /**
     * Adds a self-contained `PreparedPrompt` to the awaiting queue without mutating shared embedder state.
     */
    virtual GenerationHandle add_prepared_request(uint64_t request_id,
                                                  const PreparedPrompt& prompt,
                                                  const GenerationConfig& sampling_params);

    /**
     * Adds requests to awaiting queue using encoded inputs.
     * @note LoRA adapters are only supported in MODE_STATIC or MODE_FUSE modes.
     *       MODE_DYNAMIC, MODE_AUTO and MODE_STATIC_RANK are not supported in the add_request() + step() flow.
     */
    virtual GenerationHandle add_request(uint64_t request_id,
                                         const ov::Tensor& input_ids,
                                         const GenerationConfig& sampling_params,
                                         std::optional<ov::Tensor> prompt_ids = std::nullopt,
                                         std::optional<std::unordered_map<std::string, ov::Tensor>> lm_extra_inputs = std::nullopt) = 0;

    /**
     * Adds request to running queue based on string input.
     * This step also tokenizes the prompt (Tokenizer::encode).
     * @note LoRA adapters are only supported in MODE_STATIC or MODE_FUSE modes.
     *       MODE_DYNAMIC, MODE_AUTO and MODE_STATIC_RANK are not supported in the add_request() + step() flow.
     */
    virtual GenerationHandle add_request(uint64_t request_id,
                                         const std::string& prompt,
                                         const GenerationConfig& sampling_params) = 0;

    /**
     * Adds request to running queue based on string input and vector of images
     * This step also performs tokenization's encode
     * @note LoRA adapters are only supported in MODE_STATIC or MODE_FUSE modes.
     *       MODE_DYNAMIC, MODE_AUTO and MODE_STATIC_RANK are not supported in the add_request() + step() flow.
     */
    GenerationHandle add_request(uint64_t request_id,
                                 const std::string& prompt,
                                 const std::vector<ov::Tensor>& images,
                                 GenerationConfig sampling_params);

    /**
     * Adds request to running queue based on string input and vector of images and videos
     * This step also performs tokenization's encode
     * @note LoRA adapters are only supported in MODE_STATIC or MODE_FUSE modes.
     * MODE_DYNAMIC, MODE_AUTO and MODE_STATIC_RANK are not supported in the add_request() + step() flow.
     */
    GenerationHandle add_request(uint64_t request_id,
                                 const std::string& prompt,
                                 const std::vector<ov::Tensor>& images,
                                 const std::vector<ov::Tensor>& videos,
                                 GenerationConfig sampling_params);

    /**
     * Adds request to running queue based on string input, vector of images, videos and videos metadata
     * This step also performs tokenization's encode
     */
    GenerationHandle add_request(uint64_t request_id,
                                 const std::string& prompt,
                                 const std::vector<ov::Tensor>& images,
                                 const std::vector<ov::Tensor>& videos,
                                 const std::vector<VideoMetadata>& videos_metadata,
                                 GenerationConfig sampling_params);

    GenerationHandle add_request(uint64_t request_id,
                                 const std::string& prompt,
                                 const std::vector<ov::Tensor>& images,
                                 const std::vector<ov::Tensor>& videos,
                                 const std::vector<VideoMetadata>& videos_metadata,
                                 const std::vector<ov::Tensor>& audios,
                                 GenerationConfig sampling_params);

    /**
     * Checks whether server (pipeline) has non-finished requests and step() should be called within a loop
     */
    virtual bool has_non_finished_requests() = 0;

    /**
     * Performs a single inference step of all running (and pulls awaiting) requests
     */
    virtual void step() = 0;

    /**
     * Performs monolithic generation based on self-contained prepared prompts.
     */
    virtual std::vector<EncodedGenerationResult>
    generate_prepared(const std::vector<PreparedPrompt>& prompts,
                      const std::vector<GenerationConfig>& sampling_params,
                      const StreamerVariant& streamer) = 0;

    /// @brief Low-level generation on prepared prompts with a thinker -> talker bridge.
    virtual std::vector<EncodedGenerationResult> generate_prepared_with_omni_streamer(
        const std::vector<PreparedPrompt>& prompts,
        const std::vector<GenerationConfig>& sampling_params,
        const StreamerVariant& streamer,
        std::shared_ptr<OmniStreamerBase> omni_streamer);

    /**
     * Performs monolithic generation based on encoded prompts
     */
    virtual std::vector<EncodedGenerationResult>
    generate(const std::vector<ov::Tensor>& input_ids,
             const std::vector<GenerationConfig>& sampling_params,
             const StreamerVariant& streamer,
             const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids = std::nullopt,
             const std::optional<std::vector<ov::Tensor>>& prompt_ids = std::nullopt,
             const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list = std::nullopt);

    /// @brief Low-level generation with a thinker -> talker bridge. Backends that do not support
    ///        bridge streaming reject it; the plain continuous batching implementation overrides it.
    virtual std::vector<EncodedGenerationResult> generate_with_omni_streamer(
        const std::vector<ov::Tensor>& input_ids,
        const std::vector<GenerationConfig>& sampling_params,
        const StreamerVariant& streamer,
        std::shared_ptr<OmniStreamerBase> omni_streamer,
        const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids = std::nullopt,
        const std::optional<std::vector<ov::Tensor>>& prompt_ids = std::nullopt,
        const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list = std::nullopt);

    /**
     * Performs monolithic generation based on text prompts
     */
    std::vector<GenerationResult> generate(
        const std::vector<std::string>& prompts,
        std::vector<GenerationConfig> sampling_params,
        const StreamerVariant& streamer
    );

    virtual std::vector<VLMDecodedResults> generate(
        const std::vector<std::string>& prompts,
        const std::vector<std::vector<ov::Tensor>>& rgbs,
        const std::vector<GenerationConfig>& sampling_params,
        const StreamerVariant& streamer
    );

    virtual std::vector<VLMDecodedResults> generate(
        const std::vector<std::string>& prompts,
        const std::vector<std::vector<ov::Tensor>>& images,
        const std::vector<std::vector<ov::Tensor>>& videos,
        const std::vector<GenerationConfig>& sampling_params,
        const StreamerVariant& streamer
    );

    virtual std::vector<VLMDecodedResults> generate(
        const std::vector<std::string>& prompts,
        const std::vector<std::vector<ov::Tensor>>& images,
        const std::vector<std::vector<ov::Tensor>>& videos,
        const std::vector<std::vector<VideoMetadata>>& videos_metadata,
        const std::vector<GenerationConfig>& sampling_params,
        const StreamerVariant& streamer
    );

    virtual std::vector<VLMDecodedResults> generate(
        const std::vector<std::string>& prompts,
        const std::vector<std::vector<ov::Tensor>>& images,
        const std::vector<std::vector<ov::Tensor>>& videos,
        const std::vector<std::vector<VideoMetadata>>& videos_metadata,
        const std::vector<std::vector<ov::Tensor>>& audios,
        const std::vector<GenerationConfig>& sampling_params,
        const StreamerVariant& streamer,
        std::shared_ptr<OmniStreamerBase> omni_streamer = nullptr
    );


    /**
     * Performs monolithic generation based on ChatHistory objects
     */
    std::vector<GenerationResult> generate(
        const std::vector<ChatHistory>& histories,
        const std::vector<GenerationConfig>& sampling_params,
        const StreamerVariant& streamer
    );

    virtual std::vector<VLMDecodedResults> generate(
        const std::vector<ChatHistory>& histories,
        const std::vector<std::vector<ov::Tensor>>& rgbs,
        const std::vector<GenerationConfig>& sampling_params,
        const StreamerVariant& streamer
    );

    virtual std::vector<VLMDecodedResults> generate(
        const std::vector<ChatHistory>& histories,
        const std::vector<std::vector<ov::Tensor>>& images,
        const std::vector<std::vector<ov::Tensor>>& videos,
        const std::vector<GenerationConfig>& sampling_params,
        const StreamerVariant& streamer
    );

    virtual std::vector<VLMDecodedResults> generate(
        const std::vector<ChatHistory>& histories,
        const std::vector<std::vector<ov::Tensor>>& images,
        const std::vector<std::vector<ov::Tensor>>& videos,
        const std::vector<std::vector<VideoMetadata>>& videos_metadata,
        const std::vector<GenerationConfig>& sampling_params,
        const StreamerVariant& streamer
    );

    virtual std::vector<VLMDecodedResults> generate(
        const std::vector<ChatHistory>& histories,
        const std::vector<std::vector<ov::Tensor>>& images,
        const std::vector<std::vector<ov::Tensor>>& videos,
        const std::vector<std::vector<VideoMetadata>>& videos_metadata,
        const std::vector<std::vector<ov::Tensor>>& audios,
        const std::vector<GenerationConfig>& sampling_params,
        const StreamerVariant& streamer,
        std::shared_ptr<OmniStreamerBase> omni_streamer = nullptr
    );

    std::vector<InternalGenerationResult> decode_results(
        std::vector<EncodedGenerationResult>&& encoded_results,
        std::vector<VLMPerfMetrics>&& frontend_metrics,
        const std::vector<GenerationConfig>& sampling_params,
        std::chrono::steady_clock::time_point generate_start_time);

    /// The generate() overloads for a model that takes embeddings convert what these two return.
    std::vector<InternalGenerationResult> generate_on_embeddings_path(
        const std::vector<std::string>& prompts,
        const std::vector<std::vector<ov::Tensor>>& images,
        const std::vector<std::vector<ov::Tensor>>& videos,
        const std::vector<std::vector<VideoMetadata>>& videos_metadata,
        const std::vector<std::vector<ov::Tensor>>& audios,
        const std::vector<GenerationConfig>& sampling_params,
        const StreamerVariant& streamer,
        std::shared_ptr<OmniStreamerBase> omni_streamer);

    /// Token ID prompts for a model that takes embeddings: they are embedded as the text prompts they encode are.
    std::vector<EncodedGenerationResult> generate_from_token_ids(const std::vector<ov::Tensor>& input_ids,
                                                                 const std::vector<GenerationConfig>& sampling_params,
                                                                 const StreamerVariant& streamer);

    GenerationHandle add_request_from_token_ids(uint64_t request_id,
                                                const ov::Tensor& input_ids,
                                                GenerationConfig sampling_params);

    std::vector<InternalGenerationResult> generate_on_embeddings_path(
        const std::vector<ChatHistory>& histories,
        const std::vector<std::vector<ov::Tensor>>& images,
        const std::vector<std::vector<ov::Tensor>>& videos,
        const std::vector<std::vector<VideoMetadata>>& videos_metadata,
        const std::vector<std::vector<ov::Tensor>>& audios,
        const std::vector<GenerationConfig>& sampling_params,
        const StreamerVariant& streamer,
        std::shared_ptr<OmniStreamerBase> omni_streamer);

    /**
     * Starts chat with a given system prompt
     * 
     * In chat scenario prompts passed to `generate` method are accumulated inside the pipeline until `finish_chat` is called
     */
    void start_chat(const std::string& system_message);

    /**
     * Ends chat
     */
    void finish_chat();

    ~IContinuousBatchingPipeline();
};
}
