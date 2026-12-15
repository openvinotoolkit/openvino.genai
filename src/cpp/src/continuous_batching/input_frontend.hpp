// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "model_resolver.hpp"
#include "openvino/genai/chat_history.hpp"
#include "openvino/genai/generation_config.hpp"
#include "openvino/genai/tokenizer.hpp"
#include "openvino/genai/visual_language/perf_metrics.hpp"
#include "openvino/genai/visual_language/pipeline.hpp"
#include "openvino/runtime/tensor.hpp"
#include "speculative_decoding/draft_model_transforms.hpp"
#include "visual_language/inputs_embedder.hpp"

namespace ov::genai {

/// Self-contained prepared prompt passed from `IInputFrontend` to continuous-batching strategies.
struct PreparedPrompt {
    using PositionIds = std::pair<ov::Tensor, std::optional<int64_t>>;
    using ExtraInputs = std::unordered_map<std::string, ov::Tensor>;

    ov::Tensor inputs;                        ///< [1, L] i64 token IDs or [1, L, H] f32 merged embeddings
    std::optional<ov::Tensor> prompt_ids;     ///< [1, L] i64 token IDs (1 per token/embedding position)
    ov::Tensor text_only_embeds;              ///< Optional [1, L, H] f32 text-only embeddings (EAGLE3 on VLM)
    std::optional<PositionIds> position_ids;  ///< Per-request (position_ids, rope_delta) on embeddings path
    ExtraInputs lm_extra_inputs;              ///< Target-only auxiliary inputs (deepstack, per_layer, ngram, etc.)
};

/// Configuration controlling per-request prompt preparation in `IInputFrontend`.
struct PromptPrepareConfig {
    bool capture_prompt_ids = true;
    bool strict_prompt_id_length = false;
    bool need_text_only_embeds = false;
    bool deep_copy_extra_inputs = false;
    bool recalculate_merged_embeddings = true;
    size_t base_image_id = 0;
    size_t base_video_id = 0;
    size_t base_audio_id = 0;
};

/// Strategy-facing frontend interface abstracting token-ID vs embeddings prompt preparation.
class IInputFrontend {
public:
    virtual ~IInputFrontend() = default;

    virtual ModelInputType get_input_type() const = 0;

    virtual PreparedPrompt prepare_token_ids(const ov::Tensor& input_ids,
                                             const GenerationConfig& sampling_params,
                                             VLMPerfMetrics& metrics,
                                             const PromptPrepareConfig& config = {}) = 0;

    virtual PreparedPrompt prepare_prompt(const std::string& prompt,
                                          const std::vector<ov::Tensor>& images,
                                          const std::vector<ov::Tensor>& videos,
                                          const std::vector<VideoMetadata>& videos_metadata,
                                          const std::vector<ov::Tensor>& audios,
                                          const GenerationConfig& sampling_params,
                                          VLMPerfMetrics& metrics,
                                          const PromptPrepareConfig& config = {}) = 0;

    virtual ov::Tensor embed(const ov::Tensor& token_ids) = 0;

    virtual utils::draft::DraftEmbeddingSource get_draft_embedding_source(
        const std::shared_ptr<ov::Model>& target_model) const = 0;

    static std::shared_ptr<IInputFrontend> create(const Tokenizer& tokenizer,
                                                  const std::shared_ptr<InputsEmbedder>& inputs_embedder);
};

/// Frontend for fused-embedding LLMs taking `input_ids` directly.
class TokenInputFrontend final : public IInputFrontend {
public:
    explicit TokenInputFrontend(Tokenizer tokenizer);

    ModelInputType get_input_type() const override {
        return ModelInputType::TOKENS;
    }

    PreparedPrompt prepare_token_ids(const ov::Tensor& input_ids,
                                     const GenerationConfig& sampling_params,
                                     VLMPerfMetrics& metrics,
                                     const PromptPrepareConfig& config = {}) override;

    PreparedPrompt prepare_prompt(const std::string& prompt,
                                  const std::vector<ov::Tensor>& images,
                                  const std::vector<ov::Tensor>& videos,
                                  const std::vector<VideoMetadata>& videos_metadata,
                                  const std::vector<ov::Tensor>& audios,
                                  const GenerationConfig& sampling_params,
                                  VLMPerfMetrics& metrics,
                                  const PromptPrepareConfig& config = {}) override;

    PreparedPrompt prepare_chat_history(const ChatHistory& history,
                                        const GenerationConfig& sampling_params,
                                        VLMPerfMetrics& metrics);

    ov::Tensor embed(const ov::Tensor& token_ids) override;

    utils::draft::DraftEmbeddingSource get_draft_embedding_source(
        const std::shared_ptr<ov::Model>& target_model) const override;

private:
    Tokenizer m_tokenizer;
};

/// Frontend for decomposed VLMs/LLMs taking `inputs_embeds` via `InputsEmbedder`.
class EmbeddingsInputFrontend final : public IInputFrontend {
public:
    EmbeddingsInputFrontend(Tokenizer tokenizer, std::shared_ptr<InputsEmbedder> inputs_embedder);

    ModelInputType get_input_type() const override {
        return ModelInputType::EMBEDDINGS;
    }

    PreparedPrompt prepare_token_ids(const ov::Tensor& input_ids,
                                     const GenerationConfig& sampling_params,
                                     VLMPerfMetrics& metrics,
                                     const PromptPrepareConfig& config = {}) override;

    PreparedPrompt prepare_prompt(const std::string& prompt,
                                  const std::vector<ov::Tensor>& images,
                                  const std::vector<ov::Tensor>& videos,
                                  const std::vector<VideoMetadata>& videos_metadata,
                                  const std::vector<ov::Tensor>& audios,
                                  const GenerationConfig& sampling_params,
                                  VLMPerfMetrics& metrics,
                                  const PromptPrepareConfig& config = {}) override;

    /// Completes `PreparedPrompt` construction for pre-templated chat turns (`start_chat` and `ChatHistory`).
    PreparedPrompt prepare_templated_chat(
        const std::string& templated_history,
        const std::vector<EncodedImage>& encoded_images,
        const std::vector<EncodedVideo>& encoded_videos,
        const std::vector<EncodedAudio>& encoded_audios,
        const std::vector<size_t>& image_sequence,
        const std::vector<size_t>& video_sequence,
        const std::vector<size_t>& audio_sequence,
        const std::vector<std::pair<size_t, size_t>>& vision_counts,
        VLMPerfMetrics& metrics,
        const PromptPrepareConfig& config = {});

    ov::Tensor embed(const ov::Tensor& token_ids) override;

    utils::draft::DraftEmbeddingSource get_draft_embedding_source(
        const std::shared_ptr<ov::Model>& target_model) const override;

    const std::shared_ptr<InputsEmbedder>& get_inputs_embedder() const {
        return m_inputs_embedder;
    }

private:
    PreparedPrompt finalize_from_embedder(ov::Tensor inputs,
                                          size_t cache_size_before,
                                          const PromptPrepareConfig& config);

    Tokenizer m_tokenizer;
    std::shared_ptr<InputsEmbedder> m_inputs_embedder;
};

}  // namespace ov::genai
