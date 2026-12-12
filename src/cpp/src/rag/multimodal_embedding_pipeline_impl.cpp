// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "multimodal_embedding_pipeline_impl.hpp"

#include <algorithm>
#include <numeric>
#include <optional>
#include <tuple>
#include <unordered_set>

#include "openvino/genai/chat_history.hpp"
#include "openvino/genai/visual_language/perf_metrics.hpp"
#include "text_embedding_utils.hpp"
#include "visual_language/inputs_embedder.hpp"

namespace {

ov::genai::TextEmbeddingPipeline::Config get_multimodal_config(const ov::AnyMap& properties) {
    if (properties.count(ov::genai::text_embedding_config.name())) {
        return properties.at(ov::genai::text_embedding_config.name())
            .as<ov::genai::TextEmbeddingPipeline::Config>();
    }

    ov::genai::TextEmbeddingPipeline::Config config(properties);
    if (!properties.count(ov::genai::pooling_type.name())) {
        config.pooling_type = ov::genai::TextEmbeddingPipeline::PoolingType::LAST_TOKEN;
    }
    return config;
}

ov::Tensor make_text_position_ids(size_t sequence_length) {
    ov::Tensor position_ids(ov::element::i64, {3, 1, sequence_length});
    for (size_t dim_idx = 0; dim_idx < 3; ++dim_idx) {
        int64_t* data = position_ids.data<int64_t>() + dim_idx * sequence_length;
        std::iota(data, data + sequence_length, 0);
    }
    return position_ids;
}

bool has_visual_tag(const std::string& text) {
    return text.find("<ov_genai_image_") != std::string::npos ||
           text.find("<ov_genai_video_") != std::string::npos ||
           text.find("<|vision_start|><|image_pad|><|vision_end|>") != std::string::npos ||
           text.find("<|vision_start|><|video_pad|><|vision_end|>") != std::string::npos;
}

std::string append_visual_tags(const std::string& text, size_t image_count, size_t video_count) {
    if ((image_count == 0 && video_count == 0) || has_visual_tag(text)) {
        return text;
    }

    std::string result = text;
    for (size_t image_idx = 0; image_idx < image_count; ++image_idx) {
        result += "<ov_genai_image_" + std::to_string(image_idx) + ">";
    }
    for (size_t video_idx = 0; video_idx < video_count; ++video_idx) {
        result += "<ov_genai_video_" + std::to_string(video_idx) + ">";
    }
    return result;
}

}  // namespace

namespace ov::genai {

MultimodalEmbeddingPipelineImpl::MultimodalEmbeddingPipelineImpl(const std::filesystem::path& models_path,
                                                                 const std::string& device,
                                                                 const ov::AnyMap& properties)
    : m_config{get_multimodal_config(properties)} {
    m_config.validate();
    const ov::AnyMap plugin_properties = utils::remove_config_properties(properties);
    init_multimodal(models_path, device, plugin_properties);
}

EmbedResult MultimodalEmbeddingPipelineImpl::embed(const StringInputs& text, const ov::AnyMap& properties) {
    std::optional<std::string> prompt;
    utils::read_anymap_param(properties, embedding_prompt.name(), prompt);

    std::vector<std::string> texts = std::holds_alternative<std::string>(text)
        ? std::vector<std::string>{std::get<std::string>(text)}
        : std::get<std::vector<std::string>>(text);

    std::vector<EncodedImage> encoded_images;
    std::vector<EncodedVideo> encoded_videos;
    return multimodal_embed(texts, encoded_images, encoded_videos, prompt);
}

EmbedResult MultimodalEmbeddingPipelineImpl::embed(const StringInputs& text,
                                                   const std::vector<ov::Tensor>& images,
                                                   const std::vector<ov::Tensor>& videos,
                                                   const std::vector<VideoMetadata>& videos_metadata,
                                                   const ov::AnyMap& properties) {
    std::optional<std::string> prompt;
    utils::read_anymap_param(properties, embedding_prompt.name(), prompt);

    OPENVINO_ASSERT(videos_metadata.empty() || videos_metadata.size() == videos.size(),
                    "videos_metadata size (",
                    videos_metadata.size(),
                    ") must be equal to videos size (",
                    videos.size(),
                    ") or empty");

    std::vector<EncodedImage> encoded_images = m_inputs_embedder->encode_images(images);
    std::vector<EncodedVideo> encoded_videos = m_inputs_embedder->encode_videos(videos, videos_metadata);
    std::vector<std::string> texts = std::holds_alternative<std::string>(text)
        ? std::vector<std::string>{std::get<std::string>(text)}
        : std::get<std::vector<std::string>>(text);

    return multimodal_embed(texts, encoded_images, encoded_videos, prompt);
}

void MultimodalEmbeddingPipelineImpl::init_multimodal(const std::filesystem::path& models_path,
                                                      const std::string& device,
                                                      const ov::AnyMap& properties) {
        ov::AnyMap properties_copy = properties;
        utils::extract_extensions_to_core(properties_copy);
        const ov::AnyMap language_model_properties =
            utils::get_model_properties(properties_copy, "language_model", device);

        m_inputs_embedder = std::make_shared<InputsEmbedder>(models_path, device, properties_copy);
        m_inputs_embedder->set_prompt_formatting(PromptFormatting::Raw);
        std::shared_ptr<ov::Model> language_model =
            utils::singleton_core().read_model(models_path / "openvino_language_model.xml");
        language_model = utils::apply_postprocessing(language_model, m_config);
        m_compiled_language_model =
            utils::singleton_core().compile_model(language_model, device, language_model_properties);
        m_language_model_request = m_compiled_language_model.create_infer_request();

        for (const auto& input : m_compiled_language_model.inputs()) {
            const auto& input_names = input.get_names();
            m_language_model_input_names.insert(input_names.begin(), input_names.end());
        }
        for (const auto& output : m_compiled_language_model.outputs()) {
            const auto& output_names = output.get_names();
            m_language_model_output_names.insert(output_names.begin(), output_names.end());
        }

        OPENVINO_ASSERT(has_lm_output("logits"),
                        "Language model must expose 'logits' output for EmbeddingPipeline");
        m_embedding_output_name = "logits";
        OPENVINO_ASSERT(has_lm_input("inputs_embeds"),
                        "Language model must expose 'inputs_embeds' input for EmbeddingPipeline");
    }

EmbedResult MultimodalEmbeddingPipelineImpl::multimodal_embed(
    const std::vector<std::string>& texts,
    const std::vector<EncodedImage>& encoded_images,
    const std::vector<EncodedVideo>& encoded_videos,
    const std::optional<std::string>& prompt) {
        if (texts.empty()) {
            return EmbedResult{ov::Tensor(ov::element::f32, {0, 0})};
        }

        struct BatchItem {
            ov::Tensor inputs_embeds;
            std::optional<ov::Tensor> token_type_ids;
            std::optional<ov::Tensor> position_ids;
        };

        std::vector<BatchItem> batch_items;
        batch_items.reserve(texts.size());
        size_t max_seq_length = 0;

        VLMPerfMetrics metrics;
        for (const std::string& batch_text : texts) {
            const std::string formatted_text =
                append_visual_tags(batch_text, encoded_images.size(), encoded_videos.size());
            const NormalizedPrompt normalized_prompt =
                m_inputs_embedder->normalize_prompt(format_prompt(formatted_text, prompt),
                                                    0,
                                                    0,
                                                    encoded_images,
                                                    encoded_videos);

            BatchItem item;
            {
                CacheStateResetGuard cache_state_guard(m_inputs_embedder->get_cache_state());
                item.inputs_embeds = m_inputs_embedder->get_inputs_embeds(normalized_prompt.unified_prompt,
                                                                          encoded_images,
                                                                          encoded_videos,
                                                                          metrics,
                                                                          true,
                                                                          normalized_prompt.images_sequence,
                                                                          normalized_prompt.videos_sequence);
            }

            const auto& lm_extra_inputs = m_inputs_embedder->get_lm_extra_inputs();
            if (auto it = lm_extra_inputs.find("token_type_ids"); it != lm_extra_inputs.end()) {
                item.token_type_ids = it->second;
            }

            const size_t seq_length = item.inputs_embeds.get_shape().at(1);
            max_seq_length = std::max(max_seq_length, seq_length);
            if (encoded_images.empty() && encoded_videos.empty() && has_lm_input("visual_pos_masks")) {
                item.position_ids = make_text_position_ids(seq_length);
            } else {
                std::tie(item.position_ids, std::ignore) = m_inputs_embedder->get_position_ids(seq_length, 0);
            }
            batch_items.push_back(std::move(item));
        }

        const size_t batch_size = texts.size();
        OPENVINO_ASSERT(batch_size > 0, "embed() called with an empty batch");
        const size_t embed_dim = batch_items[0].inputs_embeds.get_shape().at(2);

        ov::Tensor batched_inputs_embeds(ov::element::f32, {batch_size, max_seq_length, embed_dim});
        std::fill_n(batched_inputs_embeds.data<float>(), batched_inputs_embeds.get_size(), 0.0f);
        ov::Tensor batched_attention_mask(ov::element::i64, {batch_size, max_seq_length});
        std::fill_n(batched_attention_mask.data<int64_t>(), batched_attention_mask.get_size(), 0);

        std::optional<ov::Tensor> batched_token_type_ids;
        if (batch_items[0].token_type_ids.has_value()) {
            batched_token_type_ids = ov::Tensor(ov::element::i64, {batch_size, max_seq_length});
            std::fill_n(batched_token_type_ids->data<int64_t>(), batched_token_type_ids->get_size(), 0);
        }

        std::optional<ov::Tensor> batched_position_ids;
        if (batch_items[0].position_ids.has_value() && has_lm_input("position_ids")) {
            const auto& first_pos_shape = batch_items[0].position_ids->get_shape();
            OPENVINO_ASSERT(first_pos_shape.size() == 3,
                            "Expected position_ids to have rank 3, got rank ",
                            first_pos_shape.size());
            ov::Shape batched_pos_shape = first_pos_shape;
            batched_pos_shape[1] = batch_size;
            batched_pos_shape.back() = max_seq_length;
            batched_position_ids = ov::Tensor(ov::element::i64, batched_pos_shape);
            std::fill_n(batched_position_ids->data<int64_t>(), batched_position_ids->get_size(), 0);
        }

        for (size_t batch_idx = 0; batch_idx < batch_size; ++batch_idx) {
            const auto& item = batch_items[batch_idx];
            const size_t seq_length = item.inputs_embeds.get_shape().at(1);
            OPENVINO_ASSERT(item.inputs_embeds.get_element_type() == ov::element::f32,
                            "inputs_embeds must be float32 for EmbeddingPipeline batching, got ",
                            item.inputs_embeds.get_element_type());

            float* dst_embeds =
                batched_inputs_embeds.data<float>() + batch_idx * max_seq_length * embed_dim;
            std::copy_n(item.inputs_embeds.data<const float>(), seq_length * embed_dim, dst_embeds);

            int64_t* dst_mask = batched_attention_mask.data<int64_t>() + batch_idx * max_seq_length;
            std::fill_n(dst_mask, seq_length, 1);

            if (item.token_type_ids.has_value()) {
                int64_t* dst_token_type_ids =
                    batched_token_type_ids->data<int64_t>() + batch_idx * max_seq_length;
                std::copy_n(item.token_type_ids->data<const int64_t>(), seq_length, dst_token_type_ids);
            }

            if (batched_position_ids.has_value() && item.position_ids.has_value()) {
                const size_t num_dims = batched_position_ids->get_shape()[0];
                const int64_t* src_position_ids = item.position_ids->data<const int64_t>();
                for (size_t dim_idx = 0; dim_idx < num_dims; ++dim_idx) {
                    int64_t* dst_position_ids = batched_position_ids->data<int64_t>() +
                                                dim_idx * batch_size * max_seq_length +
                                                batch_idx * max_seq_length;
                    std::copy_n(src_position_ids + dim_idx * seq_length, seq_length, dst_position_ids);
                }
            }
        }

        m_language_model_request.reset_state();
        m_language_model_request.set_tensor("inputs_embeds", batched_inputs_embeds);
        if (has_lm_input("attention_mask")) {
            m_language_model_request.set_tensor("attention_mask", batched_attention_mask);
        }
        if (batched_token_type_ids.has_value() && has_lm_input("token_type_ids")) {
            m_language_model_request.set_tensor("token_type_ids", *batched_token_type_ids);
        }
        if (batched_position_ids.has_value() && has_lm_input("position_ids")) {
            m_language_model_request.set_tensor("position_ids", *batched_position_ids);
        }
        if (has_lm_input("beam_idx")) {
            ov::Tensor beam_idx(ov::element::i32, {batch_size});
            std::fill_n(beam_idx.data<int32_t>(), batch_size, 0);
            m_language_model_request.set_tensor("beam_idx", beam_idx);
        }

        const auto& lm_extra_inputs = m_inputs_embedder->get_lm_extra_inputs();
        for (const auto& [name, tensor] : lm_extra_inputs) {
            if (name == "token_type_ids") {
                // token_type_ids LM input is set above via batched_token_type_ids
                continue;
            }
            if (name == "visual_pos_masks" && encoded_images.empty() && encoded_videos.empty() &&
                has_lm_input(name)) {
                // Text-only batch: the mask must cover the whole padded batch [batch_size, max_seq_length],
                // the per-item dummy mask only matches a single unpadded sequence.
                const auto mask_type = m_compiled_language_model.input(name).get_element_type();
                OPENVINO_ASSERT(mask_type == ov::element::boolean,
                                "visual_pos_masks must have element type boolean, got ",
                                mask_type);
                ov::Tensor batched_visual_pos_masks(mask_type, {batch_size, max_seq_length});
                std::fill_n(batched_visual_pos_masks.data<bool>(), batched_visual_pos_masks.get_size(), false);
                m_language_model_request.set_tensor(name, batched_visual_pos_masks);
                continue;
            }
            if (has_lm_input(name) && tensor.get_size() > 0) {
                m_language_model_request.set_tensor(name, tensor);
            }
        }

        m_language_model_request.infer();
        ov::Tensor batched_output = m_language_model_request.get_tensor(m_embedding_output_name);
        const ov::Shape output_shape = batched_output.get_shape();
        OPENVINO_ASSERT(output_shape.size() == 2,
                        "Expected rank-2 language model output after pooling (shape [batch, embed_dim]), got rank ",
                        output_shape.size(),
                        ". Verify that apply_postprocessing reduces the sequence dimension.");
        OPENVINO_ASSERT(output_shape[0] == batch_size,
                        "Language model output batch dimension mismatch: expected ",
                        batch_size,
                        ", got ",
                        output_shape[0]);
        OPENVINO_ASSERT(batched_output.get_element_type() == ov::element::f32,
                        "Language model output must be float32, got ",
                        batched_output.get_element_type(),
                        ". Export the model with float32 output precision.");

        ov::Tensor output_copy(ov::element::f32, output_shape);
        std::copy_n(batched_output.data<const float>(), batched_output.get_size(), output_copy.data<float>());
        return EmbedResult{std::move(output_copy)};
    }

bool MultimodalEmbeddingPipelineImpl::has_lm_input(const std::string& input_name) const {
    return m_language_model_input_names.count(input_name) > 0;
}

bool MultimodalEmbeddingPipelineImpl::has_lm_output(const std::string& output_name) const {
    return m_language_model_output_names.count(output_name) > 0;
}

std::string MultimodalEmbeddingPipelineImpl::format_prompt(
    const std::string& text,
    const std::optional<std::string>& prompt) const {
        Tokenizer tokenizer = m_inputs_embedder->get_tokenizer();
        if (!prompt.has_value()) {
            return append_added_special_tokens(tokenizer, text);
        }
        if (tokenizer.get_chat_template().empty()) {
            return append_added_special_tokens(tokenizer, *prompt + text);
        }

        ChatHistory history({{{"role", "system"}, {"content", *prompt}},
                             {{"role", "user"}, {"content", text}}});
        constexpr bool add_generation_prompt = false;
        return append_added_special_tokens(tokenizer, tokenizer.apply_chat_template(history, add_generation_prompt));
    }

std::string MultimodalEmbeddingPipelineImpl::append_added_special_tokens(Tokenizer& tokenizer,
                                                                        const std::string& text) const {
        const ov::Tensor with_special_tokens = tokenizer.encode(text, add_special_tokens(true)).input_ids;
        const ov::Tensor without_special_tokens = tokenizer.encode(text, add_special_tokens(false)).input_ids;
        const ov::Shape with_shape = with_special_tokens.get_shape();
        const ov::Shape without_shape = without_special_tokens.get_shape();
        OPENVINO_ASSERT(with_shape.size() == 2 && without_shape.size() == 2,
                        "Expected rank-2 tokenized prompt tensors");
        OPENVINO_ASSERT(with_shape[0] == 1 && without_shape[0] == 1,
                        "Expected single tokenized prompt");
        OPENVINO_ASSERT(with_shape[1] >= without_shape[1],
                        "Tokenizer with special tokens returned fewer tokens than tokenizer without special tokens");

        const size_t added_tokens_num = with_shape[1] - without_shape[1];
        if (added_tokens_num == 0) {
            return text;
        }

        const int64_t* with_data = with_special_tokens.data<const int64_t>();
        const int64_t* without_data = without_special_tokens.data<const int64_t>();
        for (size_t token_idx = 0; token_idx < without_shape[1]; ++token_idx) {
            OPENVINO_ASSERT(with_data[token_idx] == without_data[token_idx],
                            "Tokenizer special tokens are expected only at the end of the prompt");
        }

        std::vector<int64_t> added_tokens(with_data + without_shape[1], with_data + with_shape[1]);
        return text + tokenizer.decode(added_tokens, skip_special_tokens(false));
    }

}  // namespace ov::genai
