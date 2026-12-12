// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <limits>
#include <memory>
#include <optional>
#include <utility>

#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "visual_language/inputs_embedder.hpp"
#include "visual_language/embeddings_registry.hpp"

#include "sampling/sampler.hpp"
#include "continuous_batching/model_runner.hpp"
#include "continuous_batching/scheduler.hpp"
#include "continuous_batching/threaded_streamer.hpp"

namespace ov::genai {

enum class ModelInputType {
    TOKENS,
    EMBEDDINGS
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


namespace detail {

/**
 * Validates that a request with @p prompt_len prompt tokens and @p sampling_params can fit
 * within the static cache token capacity @p max_request_tokens without decode starvation.
 *
 * A prompt of length L consumes L cache slots during prefill. When effective max_new_tokens <= 1
 * (0 for echo-only, or 1 sampled directly from the final prefill logits), generation finishes
 * at the end of prefill without allocating another cache slot, so L <= capacity suffices.
 * Otherwise, at least one decode step runs and requires L + 1 <= capacity.
 */
inline void validate_request_cache_capacity(size_t prompt_len,
                                            const GenerationConfig& sampling_params,
                                            std::optional<size_t> max_request_tokens) {
    if (!max_request_tokens.has_value()) {
        return;
    }
    constexpr size_t unlimited = std::numeric_limits<size_t>::max();
    const size_t effective_max_new_tokens =
        sampling_params.max_new_tokens != unlimited
            ? sampling_params.max_new_tokens
            : (sampling_params.max_length > prompt_len ? sampling_params.max_length - prompt_len : 0);
    const size_t reserved_decode_slots = effective_max_new_tokens > 1 ? 1 : 0;
    const bool fits_cache = prompt_len <= *max_request_tokens &&
                            (*max_request_tokens - prompt_len) >= reserved_decode_slots;
    OPENVINO_ASSERT(
        fits_cache,
        "The requested prompt length (",
        prompt_len,
        " tokens)",
        reserved_decode_slots > 0 && prompt_len == *max_request_tokens ? " plus at least 1 decode token" : "",
        " exceeds the maximum token capacity supported by the current cache configuration (",
        *max_request_tokens,
        " tokens). Increase cache_size / num_kv_blocks, reduce prompt length",
        reserved_decode_slots > 0 && prompt_len == *max_request_tokens ? ", set max_new_tokens=1" : "",
        ", or raise cache_interval_multiplier for hybrid models.");
}

}  // namespace detail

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

    ModelInputType m_model_input_type = ModelInputType::TOKENS;
    std::shared_ptr<InputsEmbedder> m_inputs_embedder;
    std::mutex m_embeddings_mutex;

    std::shared_ptr<EmbeddingsRegistry> m_embeddings_registry;

    void stream_tokens(const std::shared_ptr<ThreadedStreamerWrapper>& streamer_ptr, const GenerationHandle& handle);

protected:
    virtual void prepare_inputs_embedder(const GenerationConfig& sampling_params) const;
    virtual std::unordered_map<std::string, ov::Tensor> prepare_lm_extra_inputs(
        std::unordered_map<std::string, ov::Tensor> lm_extra_inputs) const;
public:
    GenerationConfig get_config() const;
    void set_config(const GenerationConfig& config);
    PipelineMetrics get_metrics() const;
    Tokenizer get_tokenizer();
    virtual std::optional<size_t> get_max_request_tokens() const {
        return std::nullopt;
    }

    /**
     * Returns LoRA adapters the pipeline itself was constructed with.
     * Wrapper pipelines forward the call to the pipeline actually holding the adapters.
     */
    virtual std::optional<AdapterConfig> get_pipeline_adapters() const;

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
     * Performs monolithic generation based on encoded prompts
     */
    virtual std::vector<EncodedGenerationResult>
    generate(const std::vector<ov::Tensor>& input_ids,
             const std::vector<GenerationConfig>& sampling_params,
             const StreamerVariant& streamer,
             const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids = std::nullopt,
             const std::optional<std::vector<ov::Tensor>>& prompt_ids = std::nullopt,
             const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list = std::nullopt) = 0;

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
