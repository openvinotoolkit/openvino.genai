// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <functional>
#include <regex>
#include <set>
#include <string>
#include <vector>

#include "lm_encoding.hpp"
#include "openvino/core/enum_mask.hpp"
#include "openvino/genai/tokenizer.hpp"
#include "openvino/genai/visual_language/pipeline.hpp"
#include "openvino/runtime/infer_request.hpp"
#include "openvino/runtime/tensor.hpp"
#include "utils.hpp"
#include "visual_language/embedding_model.hpp"
#include "visual_language/vision_encoder.hpp"
#include "visual_language/vision_token_pruning_processor.hpp"
#include "visual_language/vlm_config.hpp"
#include "visual_language/vlm_model_source.hpp"

namespace ov::genai {

struct VLMPerfMetrics;

const static std::regex UNIVERSAL_IMAGE_PATTERN{R"(<ov_genai_image_(\d+)>)"};
const static std::regex UNIVERSAL_VIDEO_PATTERN{R"(<ov_genai_video_(\d+)>)"};
const static std::regex UNIVERSAL_AUDIO_PATTERN{R"(<ov_genai_audio_(\d+)>)"};

// Explicit add_special_tokens settings override these defaults.
enum class PromptFormatting {
    Raw,              // Skip templating; add special tokens by default outside chat.
    NeedsTemplate,    // Apply the template; omit extra special tokens by default.
    AlreadyTemplated  // Skip templating and extra special tokens by default.
};

struct NormalizedPrompt {
    std::string unified_prompt;
    std::vector<size_t> images_sequence;
    std::vector<size_t> videos_sequence;
    std::vector<size_t> audios_sequence;
};

class InputsEmbedder {
public:
    enum class ModalityFlag : uint8_t {
        VISION = 1u << 0,
        AUDIO = 1u << 1,
        ALL = VISION | AUDIO,
    };
    using ModalityFlags = ov::EnumMask<ModalityFlag>;

    InputsEmbedder(const std::filesystem::path& model_dir,
                   const Tokenizer& tokenizer,
                   const std::string& device,
                   const ov::AnyMap device_config,
                   ModalityFlags requested_modalities = ModalityFlag::ALL);

    InputsEmbedder(const std::filesystem::path& model_dir,
                   const std::string& device,
                   const ov::AnyMap device_config);

    InputsEmbedder(const ModelsMap& models_map,
                   const Tokenizer& tokenizer,
                   const std::filesystem::path& config_dir_path,
                   const std::string& device,
                   const ov::AnyMap device_config,
                   ModalityFlags requested_modalities = ModalityFlag::ALL);

    InputsEmbedder(const VLMModelSource& source,
                   const Tokenizer& tokenizer,
                   const std::string& device,
                   const ov::AnyMap device_config,
                   ModalityFlags requested_modalities = ModalityFlag::ALL);

    // compute input embedding for prompt and multiple images
    ov::Tensor get_inputs_embeds(const std::string& prompt, const std::vector<ov::genai::EncodedImage>& images, ov::genai::VLMPerfMetrics& metrics, bool recalculate_merged_embeddings = true, const std::vector<size_t>& image_sequence = {});

    ov::Tensor get_inputs_embeds(const std::string& prompt,
                                 const std::vector<ov::genai::EncodedImage>& images,
                                 const std::vector<ov::genai::EncodedVideo>& videos,
                                 ov::genai::VLMPerfMetrics& metrics,
                                 bool recalculate_merged_embeddings = true,
                                 const std::vector<size_t>& image_sequence = {},
                                 const std::vector<size_t>& videos_sequence = {},
                                 const std::vector<std::pair<std::size_t, std::size_t>>& history_vision_count = {});

    // Returns cached text embeddings used to prepare Eagle3 speculative-decoding inputs.
    // Returns an empty tensor when no cached text embeddings are available.
    ov::Tensor get_cached_text_embeds() const;

    void set_cached_text_embeds_enabled(bool enabled);

    const std::unordered_map<std::string, ov::Tensor>& get_lm_extra_inputs() const;

    // Token ids the text decode must never sample, for example media placeholders.
    const std::set<int64_t>& get_suppressed_token_ids() const;

    // returns per-layer embeddings callback, or nullptr if not available
    std::function<ov::Tensor(const ov::Tensor& new_input_ids)> get_per_layer_embeddings_callback();
    
    // returns ngram embeddings callback, or nullptr if not available
    std::function<ov::Tensor(const ov::Tensor& input_ids, const ov::Tensor& ngram_history)>
    get_ngram_embeddings_callback();

    std::vector<ov::genai::EncodedImage> encode_images(const std::vector<ov::Tensor>& images);

    std::vector<ov::genai::EncodedVideo> encode_videos(
        const std::vector<ov::Tensor>& videos,
        const std::vector<VideoMetadata>& videos_metadata = {}
    );

    std::vector<EncodedAudio> encode_audios(const std::vector<ov::Tensor>& audios);

    // compute position ids for language model input
    std::pair<ov::Tensor, std::optional<int64_t>> get_position_ids(const size_t inputs_embeds_size, const size_t history_size);

    /**
     * Encodes the original prompt text into token IDs for use as a lookup table in prompt lookup decoding.
     *
     * @param original_prompt The original prompt text to be encoded.
     * @return An ov::Tensor containing the encoded token IDs of the prompt.
     */
    ov::Tensor encode_prompt(const std::string& original_prompt);

    void set_position_ids(const ov::Tensor& position_ids);

    void set_rope_delta(int64_t rope_delta);

    std::pair<ov::Tensor, std::optional<int64_t>> get_generation_phase_position_ids(const size_t inputs_embeds_size, const size_t history_size, int64_t rope_delta);

    // returns embedding model which converts token_id(s) to embedding vectors
    EmbeddingsModel::Ptr get_embedding_model() const;

    // sets LoRA adapters to apply to the vision sub-models during the next generation
    void set_adapters(const std::optional<AdapterConfig>& adapters);

    std::optional<std::string> get_lora_tensor_prefix() const;

    // returns tokenizer
    Tokenizer get_tokenizer() const;

    // get reflection of tokens contained in the kv cache
    utils::CacheState& get_cache_state();

    // starts chat and adds optional system_message to chat history
    void start_chat(const std::string& system_message);

    // adds currently generated text to chat history
    void update_chat_history(const std::string& decoded_results, const ov::genai::GenerationStatus generation_finish_status);

    // gets last pruned prompt after vision token pruning
    std::string get_last_pruned_prompt(const std::string& original_prompt) const;

    void set_prompt_formatting(PromptFormatting prompt_formatting);

    // finishes chat and clears a chat history
    void finish_chat();

    // set CDPruner setting
    virtual void set_vision_token_pruning_config(size_t pruning_ratio, float relevance_weight);
    virtual NormalizedPrompt normalize_prompt(
        const std::string& prompt,
        size_t base_id,
        const std::vector<EncodedImage>& images
    ) const;

    virtual NormalizedPrompt normalize_prompt(
        const std::string& prompt,
        size_t base_image_id,
        size_t base_video_id,
        const std::vector<EncodedImage>& images,
        const std::vector<EncodedVideo>& videos) const;

    /// @brief Audio-aware normalization. Fills audios_sequence and expands each placeholder run.
    virtual NormalizedPrompt normalize_prompt(
        const std::string& prompt,
        size_t base_image_id,
        size_t base_video_id,
        size_t base_audio_id,
        const std::vector<EncodedImage>& images,
        const std::vector<EncodedVideo>& videos,
        const std::vector<EncodedAudio>& audios) const;

    /// @brief Validates and normalizes a single-request token-ID tensor ({seq_len} or {1, seq_len}, i64 or i32)
    /// into a contiguous {1, seq_len} i64 tensor.
    static ov::Tensor normalize_token_ids(const ov::Tensor& input_ids);

    /// @brief Embeddings of a prompt without images, video or audio that is already tokenized. Everything the model
    /// family does to a text prompt after tokenizing it applies, without reading or mutating chat state.
    ov::Tensor get_inputs_embeds(const ov::Tensor& input_ids, ov::genai::VLMPerfMetrics& metrics);

    /// @brief Audio-aware embeds. audios_sequence indexes audios directly, like the vision
    /// sequences: callers rebase it with vlm_utils::rebase_media_sequence() first.
    ov::Tensor get_inputs_embeds(const std::string& prompt,
                                 const std::vector<ov::genai::EncodedImage>& images,
                                 const std::vector<ov::genai::EncodedVideo>& videos,
                                 const std::vector<ov::genai::EncodedAudio>& audios,
                                 ov::genai::VLMPerfMetrics& metrics,
                                 bool recalculate_merged_embeddings,
                                 const std::vector<size_t>& image_sequence,
                                 const std::vector<size_t>& videos_sequence,
                                 const std::vector<size_t>& audios_sequence,
                                 const std::vector<std::pair<std::size_t, std::size_t>>& history_vision_count);

private:
    class IInputsEmbedder {
    protected:
        // VLM config
        VLMConfig m_vlm_config;
        // Modalities requested by the owning pipeline facade.
        ModalityFlags m_requested_modalities = ModalityFlag::ALL;
        // Processor configs stored directly on IInputsEmbedder so text-only / audio-only pipelines do not need
        // a dummy VisionEncoder instance when reading merge_size / temporal_patch_size.
        ProcessorConfig m_processor_config;
        VideoProcessorConfig m_video_processor_config;
        // An encoder to infer embeddings of an image (nullptr when VISION modality is not requested).
        VisionEncoder::Ptr m_vision_encoder;
        // A model to compute token embeddings.
        // Input shape: [N, conversation length].
        // Output shape: [1, conversation length, hidden_size].
        EmbeddingsModel::Ptr m_embedding;
        // A tokenizer encoding a prompt.
        Tokenizer m_tokenizer;
        // Vision token processor for post-processing visual features (pruning, etc.)
        std::shared_ptr<VisionTokenPruningProcessor> m_pruning_processor;
        // True if chat mode is activated to save conversation
        // history between generate() calls.
        bool m_is_chat_conversation = false;
        PromptFormatting m_prompt_formatting = PromptFormatting::NeedsTemplate;
        // Finish reason of last generation for chat scenario
        ov::genai::GenerationStatus m_chat_generation_finish_status = ov::genai::GenerationStatus::RUNNING;
        // reflection of tokens contained in the kv cache
        utils::CacheState m_cache_state;
        // length of attention_mask/kv cache at the beginning of generation()
        size_t m_prev_hist_length = 0;
        // True if tokenizer should add special tokens
        bool m_add_special_tokens = true;
        // True, if m_add_special_tokens was set, otherwise default behaviour is used
        bool m_add_special_tokens_is_set = false;
        // position ids
        ov::Tensor m_position_ids;
        int64_t m_rope_delta = 0;
        // Text-only embeddings cached for the speculative (Eagle3) draft path.
        ov::Tensor m_cached_text_embeds;
        bool m_cached_text_embeds_enabled = false;
        virtual ~IInputsEmbedder() = default;

    public:
        // Architectures that support LoRA for the vision part override this to pick up the per-generation config.
        virtual void set_adapters(const std::optional<AdapterConfig>& adapters) {}
        virtual std::optional<std::string> get_lora_tensor_prefix() const { return std::nullopt; }
        virtual ov::Tensor get_inputs_embeds(const std::string& prompt, const std::vector<ov::genai::EncodedImage>& images, ov::genai::VLMPerfMetrics& metrics, bool recalculate_merged_embeddings = true, const std::vector<size_t>& image_sequence = {}) = 0;

        virtual ov::Tensor get_inputs_embeds(const std::string& prompt,
                                             const std::vector<ov::genai::EncodedImage>& images,
                                             const std::vector<ov::genai::EncodedVideo>& videos,
                                             ov::genai::VLMPerfMetrics& metrics,
                                             bool recalculate_merged_embeddings = true,
                                             const std::vector<size_t>& image_sequence = {},
                                             const std::vector<size_t>& videos_sequence = {},
                                             const std::vector<std::pair<std::size_t, std::size_t>>& history_vision_count = {});

        virtual const std::unordered_map<std::string, ov::Tensor>& get_lm_extra_inputs() const;

        virtual const std::set<int64_t>& get_suppressed_token_ids() const;

        virtual std::function<ov::Tensor(const ov::Tensor& new_input_ids)> get_per_layer_embeddings_callback() {
            return nullptr;
        }

        virtual std::function<ov::Tensor(const ov::Tensor& input_ids, const ov::Tensor& ngram_history)>
        get_ngram_embeddings_callback() {
            return nullptr;
        }

        virtual std::vector<ov::genai::EncodedImage> encode_images(const std::vector<ov::Tensor>& images);

        virtual std::vector<ov::genai::EncodedVideo> encode_videos(
            const std::vector<ov::Tensor>& videos,
            const std::vector<VideoMetadata>& videos_metadata = {}
        );

        /// @brief Encode each audio independently, holding no state. The default guards the input
        /// vector, so a model with no audio tower fails loudly instead of discarding the audio.
        virtual std::vector<ov::genai::EncodedAudio> encode_audios(const std::vector<ov::Tensor>& audios) {
            OPENVINO_ASSERT(audios.empty(), "Audio input isn't supported by this model.");
            return {};
        }

        /// @brief normalize_prompt() for audio-capable models. Fills audios_sequence with absolute
        /// indices in prompt order and expands each run to its real placeholder count.
        virtual NormalizedPrompt normalize_prompt(
            const std::string& prompt,
            size_t image_base_id,
            size_t video_base_id,
            size_t audio_base_id,
            const std::vector<EncodedImage>& images,
            const std::vector<EncodedVideo>& videos,
            const std::vector<ov::genai::EncodedAudio>& audios) const;

        /// @brief get_inputs_embeds() for audio-capable models. audios_sequence lists indices
        /// into audios in placeholder order, which is what allows audio anywhere in the prompt.
        virtual ov::Tensor get_inputs_embeds(
            const std::string& prompt,
            const std::vector<ov::genai::EncodedImage>& images,
            const std::vector<ov::genai::EncodedVideo>& videos,
            const std::vector<ov::genai::EncodedAudio>& audios,
            ov::genai::VLMPerfMetrics& metrics,
            bool recalculate_merged_embeddings,
            const std::vector<size_t>& image_sequence,
            const std::vector<size_t>& videos_sequence,
            const std::vector<size_t>& audios_sequence,
            const std::vector<std::pair<std::size_t, std::size_t>>& history_vision_count);

        virtual std::pair<ov::Tensor, std::optional<int64_t>> get_position_ids(const size_t inputs_embeds_size, const size_t history_size);
        
        void set_position_ids(const ov::Tensor& position_ids) {
            m_position_ids = position_ids;
        }

        void set_rope_delta(int64_t rope_delta) {
            m_rope_delta = rope_delta;
        }

        virtual std::pair<ov::Tensor, std::optional<int64_t>> get_generation_phase_position_ids(const size_t inputs_embeds_size, const size_t history_size, int64_t rope_delta);

        EmbeddingsModel::Ptr get_embedding_model() const {
            return m_embedding;
        }

        Tokenizer get_tokenizer() const {
            return m_tokenizer;
        }

        virtual void set_vision_token_pruning_config(size_t pruning_ratio, float relevance_weight) {
            if (!m_pruning_processor)
                return;
            auto config = m_pruning_processor->get_config();
            config.pruning_ratio = pruning_ratio;
            config.relevance_weight = relevance_weight;
            m_pruning_processor->set_config(config);
        }

        utils::CacheState& get_cache_state() {
            return m_cache_state;
        }

        void set_prompt_formatting(PromptFormatting prompt_formatting) {
            m_prompt_formatting = prompt_formatting;
        }

        /**
         * Encodes the original prompt text into token IDs for use as a lookup table in prompt lookup decoding.
         *
         * @param original_prompt The original prompt text to be encoded.
         * @return An ov::Tensor containing the encoded token IDs of the prompt.
         */
        ov::Tensor encode_prompt(const std::string& original_prompt);

        /// @brief Embeds pre-tokenized text input_ids (normalized to {1, seq_len} i64) without reading or updating
        /// chat history, then runs prepare_inputs_for_token_ids() for family-specific side inputs.
        ov::Tensor embed_token_ids(const ov::Tensor& input_ids, ov::genai::VLMPerfMetrics& metrics);

        void set_add_special_tokens(bool value) {
            m_add_special_tokens = value;
            m_add_special_tokens_is_set = true;
        }

        virtual void start_chat(const std::string& system_message);

        virtual void update_chat_history(const std::string& decoded_results, const ov::genai::GenerationStatus generation_finish_status);

        // Get last pruned prompt after vision token pruning.
        virtual std::string get_last_pruned_prompt(const std::string& original_prompt) const {
            OPENVINO_THROW_NOT_IMPLEMENTED(
                "get_last_pruned_prompt() must be implemented by derived classes that support vision token pruning");
        }

        virtual void finish_chat();

        virtual NormalizedPrompt normalize_prompt(
            const std::string& prompt,
            size_t base_id,
            const std::vector<EncodedImage>& images
        ) const = 0;
        virtual NormalizedPrompt normalize_prompt(
            const std::string& prompt,
            size_t base_image_id,
            size_t base_video_id,
            const std::vector<EncodedImage>& images,
            const std::vector<EncodedVideo>& videos) const;

        virtual ov::Tensor get_cached_text_embeds() const {
            return m_cached_text_embeds;
        }

        void set_cached_text_embeds_enabled(bool enabled) {
            m_cached_text_embeds_enabled = enabled;
            if (!enabled) {
                m_cached_text_embeds = ov::Tensor();
            }
        }

        void set_cached_text_embeds(const ov::Tensor& text_embeds) {
            if (!m_cached_text_embeds_enabled) {
                return;
            }
            OPENVINO_ASSERT(text_embeds, "Cannot cache an empty text embeddings tensor");
            if (!m_cached_text_embeds || m_cached_text_embeds.get_element_type() != text_embeds.get_element_type() ||
                m_cached_text_embeds.get_shape() != text_embeds.get_shape()) {
                m_cached_text_embeds = ov::Tensor(text_embeds.get_element_type(), text_embeds.get_shape());
            }
            OPENVINO_ASSERT(m_cached_text_embeds.get_element_type() == text_embeds.get_element_type() &&
                                m_cached_text_embeds.get_shape() == text_embeds.get_shape(),
                            "Cached and source text embeddings must have matching element types and shapes");
            text_embeds.copy_to(m_cached_text_embeds);
        }

    protected:
        IInputsEmbedder(
            const VLMConfig& vlm_config,
            const Tokenizer& tokenizer,
            EmbeddingsModel::Ptr embedding);

        IInputsEmbedder(const VLMConfig& vlm_config,
                        const VLMModelSource& source,
                        const Tokenizer& tokenizer,
                        const std::string& device,
                        const ov::AnyMap device_config,
                        ModalityFlags requested_modalities = ModalityFlag::ALL);

        const ProcessorConfig& get_processor_config() const {
            return m_processor_config;
        }

        const VideoProcessorConfig& get_video_processor_config() const {
            return m_video_processor_config;
        }

        const VisionEncoder::Ptr& require_vision_encoder() const;

        virtual ov::Tensor apply_chat_template_tokenize(const std::string& prompt, ov::genai::VLMPerfMetrics& metrics);

        /// @brief Populates family-specific position IDs or extra LM inputs for pre-tokenized text input_ids.
        virtual void prepare_inputs_for_token_ids(const ov::Tensor& input_ids, const ov::Tensor& inputs_embeds) {}

        ov::Tensor update_history(const ov::Tensor& new_chat_tokens);

        ov::Tensor get_encoded_input_ids(const std::string& prompt, ov::genai::VLMPerfMetrics& metrics);

        /**
         * @brief 1. Verify native and universal tags aren't mixed.
         * 2. Replace universal tags with native and save image order.
         * 3. If there were no universal tags, restore image order from native.
         * 4. If no tags were found, prepend native tags and assume incremental ordering.
         * 
         * @param automatic_tag MiniCPM-V-2_6 inserts
         * <image>./</image>\n per image but it only replaces
         * <image>./</image> leaving \n untouched.
         * automatic_tag allows to handle this by being separated from native_tag param.
         */
        std::pair<std::string, std::vector<size_t>> normalize(
            const std::string& prompt,
            const std::string& native_tag,
            const std::string& automatic_tag,
            size_t base_idx,
            size_t n_visions,
            ModalityType modality_type = ModalityType::IMAGE
        ) const;

        /**
         * @brief Sample video frames if metadata indicates sampling is needed.
         */
        ov::Tensor sample_video_if_needed(const ov::Tensor& video, const VideoMetadata& metadata) const;

        /**
        * @brief Converts a vector of batched images ([NHWC]) into a vector of individual image tensors ([1HWC]).
        *
        * @param images A vector of tensors representing the images. Each tensor can have a shape of either [NHWC] or [HWC].
        * @return A vector of tensors where each tensor represents a single image with a shape of [1, H, W, C].
        */
        std::vector<ov::Tensor> to_single_image_tensors(const std::vector<ov::Tensor>& images);

        ov::Tensor get_text_embedding(
            EmbeddingsRequest& req,
            const ov::Tensor& input_ids,
            ov::genai::VLMPerfMetrics& metrics
        );

        /**
         * @brief Check if CDPruner is available and enabled.
         * @return true if CDPruner processor exists, is available, and enabled (pruning_ratio > 0)
         */
        bool is_cdpruner_active() const {
            if (!m_pruning_processor) {
                return false;
            }
            auto current_pruning_config = m_pruning_processor->get_config();
            bool pruner_enabled = current_pruning_config.pruning_ratio > 0;
            return m_pruning_processor->is_available() && pruner_enabled;
        }

        /**
         * @brief Execute the full CDPruner pipeline.
         * This method orchestrates the entire pruning workflow by calling VisionTokenPruningProcessor functions.
         * @param context PruningContext containing all necessary parameters and state
         * @return std::optional<PruningResult> with pruned data if pruning occurred, std::nullopt otherwise
         */
        std::optional<VisionTokenPruningProcessor::PruningResult> execute_pruning_pipeline(
            const PruningContext& context) {
            return m_pruning_processor->execute(context,
                                                m_position_ids,
                                                m_cache_state,
                                                m_prev_hist_length);
        }
    };

    std::shared_ptr<IInputsEmbedder> m_impl;

    friend class InputsEmbedderMiniCPM;
    friend class InputsEmbedderMiniCPMV4_6;
    friend class InputsEmbedderLLaVA;
    friend class InputsEmbedderNanoLLaVA;
    friend class InputsEmbedderLLaVANext;
    friend class InputsEmbedderInternVLChat;
    friend class InputsEmbedderPhi3V;
    friend class InputsEmbedderPhi4MM;
    friend class InputsEmbedderQwen2VL;
    friend class InputsEmbedderQwen2_5_VL;
    friend class InputsEmbedderQwen3VL;
    friend class InputsEmbedderQwen3_5;
    friend class InputsEmbedderQwen3Omni;
    friend class InputsEmbedderQwen3ASR;
    friend class InputsEmbedderGemma3;
    friend class InputsEmbedderGemma3n;
    friend class InputsEmbedderGemma4;
    friend class InputsEmbedderDeepseekOCR2;
    friend class InputsEmbedderVideoChatFlashQwen;
    friend class InputsEmbedderMuseGlimmer;
    friend class InputsEmbedderMiniCPMv4_7;
    friend class InputsEmbedderMistral3;
    friend class InputsEmbedderLFM3VL;
    friend class InputsEmbedderLFM3Omni;
    friend class InputsEmbedderMolmo2;
};

/// @brief Universal-tag pattern for a modality. A switch, not a ternary on IMAGE: a ternary would
/// route every non-IMAGE modality to the video regex.
inline const std::regex& universal_pattern_for(ModalityType modality_type) {
    switch (modality_type) {
        case ModalityType::IMAGE:
            return UNIVERSAL_IMAGE_PATTERN;
        case ModalityType::VIDEO:
            return UNIVERSAL_VIDEO_PATTERN;
        case ModalityType::AUDIO:
            return UNIVERSAL_AUDIO_PATTERN;
        default:
            OPENVINO_THROW("Unhandled ModalityType in universal_pattern_for().");
    }
}

template <typename Func>
std::pair<std::string, std::vector<size_t>> universal_to_native(
    const std::string& prompt,
    const Func& write_native,
    ModalityType modality_type = ModalityType::IMAGE
) {
    std::stringstream stream;
    std::vector<size_t> vision_sequence;
    std::smatch match;
    const std::regex& universal_pattern = universal_pattern_for(modality_type);
    std::regex_search(prompt, match, universal_pattern);
    auto search_begin = prompt.begin();
    while (!match.empty()) {
        stream.write(&*search_begin, match.position());
        vision_sequence.push_back(std::stoul(match.str(1)));
        write_native(stream, vision_sequence.back());
        search_begin = match.suffix().first;
        std::regex_search(search_begin, prompt.end(), match, universal_pattern);
    }
    stream.write(&*search_begin, prompt.end() - search_begin);
    return {stream.str(), std::move(vision_sequence)};
}

void verify_ids(const std::vector<size_t>& vision_indices, size_t base_idx, size_t n_visions);

/// @brief Resolve media tags into a native-tag prompt plus absolute media indices. Same policy for
/// every modality. Free function so it is unit-testable without a model; normalize() forwards here.
std::pair<std::string, std::vector<size_t>> normalize_media_tags(
    const std::string& prompt,
    const std::string& native_tag,
    const std::string& automatic_tag,
    size_t base_idx,
    size_t n_media,
    ModalityType modality_type
);

} // namespace ov::genai
