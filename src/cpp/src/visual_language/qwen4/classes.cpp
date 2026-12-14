// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "visual_language/qwen4/classes.hpp"
#include "logger.hpp"

#include <algorithm>
#include <numeric>

namespace ov::genai {

namespace {

std::string patch_qwen4_chat_template(const std::string& chat_template) {
    const std::string pending_sort = "{%- set order.pending = order.pending | sort(attribute='position') -%}";
    const std::string replacement =
        "{%- set order.sorted_pending = [] -%}"
        "{%- for call_id in order.call_ids -%}"
        "{%-     set position = loop.index0 -%}"
        "{%-     for item in order.pending -%}"
        "{%-         if item.position == position -%}"
        "{%-             set order.sorted_pending = order.sorted_pending + [item] -%}"
        "{%-         endif -%}"
        "{%-     endfor -%}"
        "{%- endfor -%}"
        "{%- set order.pending = order.sorted_pending -%}";
    std::string patched = utils::patch_chat_template_undefined_tests(chat_template);
    size_t position = 0;
    while ((position = patched.find(pending_sort, position)) != std::string::npos) {
        patched.replace(position, pending_sort.size(), replacement);
        position += replacement.size();
    }
    return patched;
}

}  // namespace

InputsEmbedderQwen4::InputsEmbedderQwen4(
    const VLMConfig& vlm_config,
    const VLMModelSource& source,
    const Tokenizer& tokenizer,
    const std::string& device,
    const ov::AnyMap device_config
) : InputsEmbedderQwen3_5(vlm_config, source, tokenizer, device, device_config) {
    set_chat_template_patcher(m_tokenizer, patch_qwen4_chat_template);

    m_has_ngram_embeddings = source.has_model("ngram_embeddings");

    if (!m_has_ngram_embeddings) {
        return;
    }

    init_ngram_embeddings_model(source.read_model("ngram_embeddings"), device, device_config);
}

void InputsEmbedderQwen4::init_ngram_embeddings_model(
    const std::shared_ptr<ov::Model>& model,
    const std::string& device,
    const ov::AnyMap& device_config
) {
    // Set m_ngram_context_length
    const auto& ngram_history_input_pshape = model->input("ngram_history").get_partial_shape();
    OPENVINO_ASSERT(ngram_history_input_pshape.rank().is_static()
        && ngram_history_input_pshape.rank().get_length() == 2
        && ngram_history_input_pshape[1].is_static(),
        "Qwen4Exp ngram_history input must have shape [batch, ngram_size - 1] with static dim 1, got ",
        ngram_history_input_pshape);
    m_ngram_context_length = static_cast<size_t>(ngram_history_input_pshape[1].get_length());

    const auto& ngram_embeddings_output_pshape = model->output("ngram_embeddings").get_partial_shape();
    OPENVINO_ASSERT(ngram_embeddings_output_pshape.rank().is_static()
        && ngram_embeddings_output_pshape.rank().get_length() == 4
        && ngram_embeddings_output_pshape[2].is_static()
        && ngram_embeddings_output_pshape[3].is_static(),
        "Qwen4 ngram_embeddings output must have shape [batch, seq, num_layers, embed_dim] with static dims 2 and 3, got ",
        ngram_embeddings_output_pshape);
    m_ngram_num_layers = static_cast<size_t>(ngram_embeddings_output_pshape[2].get_length());
    m_ngram_embed_dim = static_cast<size_t>(ngram_embeddings_output_pshape[3].get_length());

    // Exact 64-bit hash function for ngram embeddings is properly calculated only on CPU
    const std::string model_supported_device = "CPU";
    if (device != model_supported_device) {
        GENAI_WARN("Ngram embeddings model will be executed on CPU. Provided device (%s) is not currently supported.",
            device.c_str());
    }
    auto compiled_model = utils::singleton_core().compile_model(
        model,
        model_supported_device,
        utils::get_model_properties(device_config, "ngram_embeddings", model_supported_device)
    );

    ov::genai::utils::print_compiled_model_properties(compiled_model, "VLM ngram embeddings model");

    m_ngram_embeddings_ireq_queue = std::make_unique<CircularBufferQueue<ov::InferRequest>>(
        compiled_model.get_property(ov::optimal_number_of_infer_requests),
        [&compiled_model]() -> ov::InferRequest {
            return compiled_model.create_infer_request();
        }
    );
}

std::pair<ov::Tensor, ov::Tensor> InputsEmbedderQwen4::get_ngram_embeddings(
    const ov::Tensor& input_ids,
    const ov::Tensor& ngram_history
) {
    OPENVINO_ASSERT(m_ngram_embeddings_ireq_queue, "Ngram embeddings model is not loaded");

    CircularBufferQueueElementGuard<ov::InferRequest> guard(m_ngram_embeddings_ireq_queue.get());

    ov::InferRequest& ngram_embeddings_ireq = guard.get();

    ngram_embeddings_ireq.set_tensor("input_ids", input_ids);
    ngram_embeddings_ireq.set_tensor("ngram_history", ngram_history);
    ngram_embeddings_ireq.infer();

    const ov::Tensor new_ngram_history_view = ngram_embeddings_ireq.get_tensor("new_ngram_history");
    ov::Tensor new_ngram_history(new_ngram_history_view.get_element_type(), new_ngram_history_view.get_shape());
    new_ngram_history_view.copy_to(new_ngram_history);

    const ov::Tensor ngram_embeddings_view = ngram_embeddings_ireq.get_tensor("ngram_embeddings");
    ov::Tensor ngram_embeddings(ngram_embeddings_view.get_element_type(), ngram_embeddings_view.get_shape());
    ngram_embeddings_view.copy_to(ngram_embeddings);

    return {std::move(ngram_embeddings), std::move(new_ngram_history)};
}

ov::Tensor InputsEmbedderQwen4::get_inputs_embeds(
    const std::string& prompt,
    const std::vector<EncodedImage>& images,
    const std::vector<EncodedVideo>& videos,
    VLMPerfMetrics& metrics,
    bool recalculate_merged_embeddings,
    const std::vector<size_t>& images_sequence,
    const std::vector<size_t>& videos_sequence,
    const std::vector<std::pair<size_t, size_t>>& history_vision_count
) {
    OPENVINO_ASSERT(!is_cdpruner_active(), "Qwen4Exp n-gram embeddings do not support vision token pruning.");
    const int64_t previous_rope_delta = m_rope_delta;

    ov::Tensor inputs_embeds = InputsEmbedderQwen3VL::get_inputs_embeds(
        prompt,
        images,
        videos,
        metrics,
        recalculate_merged_embeddings,
        images_sequence,
        videos_sequence,
        history_vision_count
    );

    const auto& input_shape = m_last_input_ids.get_shape();
    OPENVINO_ASSERT(input_shape.size() == 2 && input_shape[0] == 1,
        "Qwen4Exp prompt embedding currently supports batch 1.");

    ov::Tensor ngram_history;
    if (m_has_ngram_embeddings) {
        const int64_t ngram_eos_token_id = m_vlm_config.text_config_eos_token_id;
        OPENVINO_ASSERT(ngram_eos_token_id > 0, "EOS token id for ngram history padding must be set.");
        ngram_history = ov::Tensor(ov::element::i64, {1, m_ngram_context_length});
        std::fill_n(ngram_history.data<int64_t>(), m_ngram_context_length, ngram_eos_token_id);
    }

    if (m_is_chat_conversation && !m_cache_state.needs_reset()) {
        const auto& cached_ids = m_cache_state.get_state();
        OPENVINO_ASSERT(cached_ids.size() >= input_shape[1], "Qwen4Exp cache is shorter than the current prompt.");
        const size_t prefix_length = cached_ids.size() - input_shape[1];
        // Update position_ids
        int64_t* position_ids_data = m_position_ids.data<int64_t>();
        for (size_t axis = 0; axis < 4; ++axis) {
            const int64_t offset = static_cast<int64_t>(prefix_length) +
                                   (axis > 0 && prefix_length > 0 ? previous_rope_delta : 0);
            for (size_t token_index = 0; token_index < input_shape[1]; ++token_index) {
                position_ids_data[axis * input_shape[1] + token_index] += offset;
            }
        }
        if (prefix_length > 0) {
            m_rope_delta += previous_rope_delta;
        }
        if (m_has_ngram_embeddings) {
            const size_t context_length = std::min(prefix_length, m_ngram_context_length);
            std::copy_n(cached_ids.begin() + prefix_length - context_length,
                        context_length,
                        ngram_history.data<int64_t>() + m_ngram_context_length - context_length);
        }
    }
    
    if (m_has_ngram_embeddings) {
        if (m_lazy_ngram_embeddings) {
            // Defer prompt n-gram table lookup to ModelRunner's scheduled prefill chunks so prefix-cached
            // tokens are never looked up and full-prompt [1, prompt_len, L, D] buffers are never allocated.
            const size_t prompt_len = input_shape[1];
            const int64_t* ids_data = m_last_input_ids.data<const int64_t>();
            const int64_t* init_hist_data = ngram_history.data<const int64_t>();
            ov::Tensor new_ngram_history(ov::element::i64, {1, m_ngram_context_length});
            int64_t* new_hist_data = new_ngram_history.data<int64_t>();
            for (size_t i = 0; i < m_ngram_context_length; ++i) {
                const size_t combined_idx = prompt_len + i;
                new_hist_data[i] = combined_idx < m_ngram_context_length
                                       ? init_hist_data[combined_idx]
                                       : ids_data[combined_idx - m_ngram_context_length];
            }
            m_lm_extra_inputs["ngram_embeddings"] =
                ov::Tensor(ov::element::f32, {1, 0, m_ngram_num_layers, m_ngram_embed_dim});
            m_lm_extra_inputs["ngram_history"] = std::move(new_ngram_history);
            m_lm_extra_inputs["ngram_prompt_initial_history"] = std::move(ngram_history);
        } else {
            auto [ngram_embeddings, new_ngram_history] = get_ngram_embeddings(m_last_input_ids, ngram_history);
            m_lm_extra_inputs["ngram_embeddings"] = std::move(ngram_embeddings);
            // ngram_history is needed for further ngram embeddings of generated tokens, not actual LM input
            m_lm_extra_inputs["ngram_history"] = std::move(new_ngram_history);
            m_lm_extra_inputs.erase("ngram_prompt_initial_history");
        }
    }

    return inputs_embeds;
}

std::function<ov::Tensor(const ov::Tensor& input_ids, const ov::Tensor& ngram_history)>
InputsEmbedderQwen4::get_ngram_embeddings_callback() {
    if (!m_has_ngram_embeddings) {
        return nullptr;
    }

    return [this](const ov::Tensor& input_ids, const ov::Tensor& ngram_history) {
        return get_ngram_embeddings(input_ids, ngram_history).first;
    };
}

std::pair<ov::Tensor, std::optional<int64_t>> InputsEmbedderQwen4::get_position_ids(
    size_t inputs_embeds_size, size_t
) {
    OPENVINO_ASSERT(m_position_ids.get_shape()[2] == inputs_embeds_size,
                    "Qwen4Exp prompt positions must match the input embedding sequence.");
    return {m_position_ids, m_rope_delta};
}

void InputsEmbedderQwen4::start_chat() {
    InputsEmbedderQwen3_5::start_chat();
    m_lm_extra_inputs.clear();
}

void InputsEmbedderQwen4::finish_chat() {
    InputsEmbedderQwen3_5::finish_chat();
    m_lm_extra_inputs.clear();
}

std::pair<ov::Tensor, int64_t> InputsEmbedderQwen4::create_position_ids(
    const ov::Tensor& input_ids_tensor,
    const std::vector<std::array<size_t, 3>>& images_grid_thw,
    const std::vector<size_t>& images_sequence,
    const size_t image_id,
    const std::vector<std::array<size_t, 3>>& videos_grid_thw,
    const std::vector<size_t>& videos_sequence,
    const size_t video_id,
    const int64_t,
    const std::vector<std::pair<std::size_t, std::size_t>>&
) {
    OPENVINO_ASSERT(input_ids_tensor.get_shape().size() == 2 && input_ids_tensor.get_shape()[0] == 1,
                    "Qwen4Exp prompt positions currently support batch size one.");
    const size_t sequence_length = input_ids_tensor.get_shape()[1];
    OPENVINO_ASSERT(sequence_length > 0, "Qwen4Exp prompt must contain at least one token.");
    const size_t merge_size = m_vision_encoder->get_processor_config().merge_size;
    OPENVINO_ASSERT(merge_size > 0, "Qwen4Exp spatial merge size must be positive.");
    const int64_t image_token_id = m_vision_token_ids.at("image_pad");
    const int64_t video_token_id = m_vision_token_ids.at("video_pad");
    const int64_t* tokens = input_ids_tensor.data<const int64_t>();
    ov::Tensor position_ids(ov::element::i64, {4, 1, sequence_length});
    int64_t* positions = position_ids.data<int64_t>();
    std::iota(positions, positions + sequence_length, int64_t{0});

    std::vector<std::array<size_t, 3>> frame_grids;
    for (size_t video_index : videos_sequence) {
        const auto& grid = videos_grid_thw.at(video_index - video_id);
        for (size_t frame = 0; frame < grid[0]; ++frame) {
            frame_grids.push_back({1, grid[1], grid[2]});
        }
    }
    size_t image_index = 0;
    size_t frame_index = 0;
    int64_t current_position = 0;
    for (size_t start = 0; start < sequence_length;) {
        const int64_t token = tokens[start];
        if (token != image_token_id && token != video_token_id) {
            for (size_t axis = 1; axis < 4; ++axis) {
                positions[axis * sequence_length + start] = current_position;
            }
            ++current_position;
            ++start;
            continue;
        }
        size_t end = start + 1;
        while (end < sequence_length && tokens[end] == token) {
            ++end;
        }
        const auto& grid = token == image_token_id
                               ? images_grid_thw.at(images_sequence.at(image_index++) - image_id)
                               : frame_grids.at(frame_index++);
        OPENVINO_ASSERT(grid[1] % merge_size == 0 && grid[2] % merge_size == 0,
                        "Qwen4Exp vision grid must be divisible by spatial merge size.");
        const size_t grid_height = grid[1] / merge_size;
        const size_t grid_width = grid[2] / merge_size;
        OPENVINO_ASSERT(end - start == grid[0] * grid_height * grid_width,
                        "Qwen4Exp vision placeholder count does not match its grid.");
        for (size_t offset = 0; offset < end - start; ++offset) {
            positions[sequence_length + start + offset] = current_position + offset / (grid_height * grid_width);
            positions[2 * sequence_length + start + offset] = current_position + (offset / grid_width) % grid_height;
            positions[3 * sequence_length + start + offset] = current_position + offset % grid_width;
        }
        current_position += std::max(grid_height, grid_width);
        start = end;
    }
    OPENVINO_ASSERT(image_index == images_sequence.size() && frame_index == frame_grids.size(),
                    "Qwen4Exp vision grids do not match the prompt's image/video runs.");
    const int64_t maximum_position = *std::max_element(
        positions + sequence_length,
        positions + position_ids.get_size()
    );
    return {position_ids, maximum_position + 1 - static_cast<int64_t>(sequence_length)};
}

std::string InputsEmbedderQwen4::get_expanded_video_tag(const EncodedVideo& encoded_video) const {
    std::string frames_tag = InputsEmbedderQwen3_5::get_expanded_video_tag(encoded_video);

    const bool is_qwen4vl_processor = m_vision_encoder->get_processor_config().processor_class == "Qwen4VLProcessor";
    if (is_qwen4vl_processor) {
        return m_vlm_config.vision_start_token + frames_tag + m_vlm_config.vision_end_token;
    }
    return frames_tag;
}

std::pair<ov::Tensor, std::optional<int64_t>> InputsEmbedderQwen4::get_generation_phase_position_ids(
    const size_t inputs_embeds_size,
    const size_t history_size,
    int64_t rope_delta
) {
    ov::Tensor position_ids(ov::element::i64, {4, 1, inputs_embeds_size});
    int64_t* positions = position_ids.data<int64_t>();
    std::iota(positions, positions + inputs_embeds_size, static_cast<int64_t>(history_size));
    for (size_t axis = 1; axis < 4; ++axis) {
        std::iota(positions + axis * inputs_embeds_size,
                  positions + (axis + 1) * inputs_embeds_size,
                  static_cast<int64_t>(history_size) + rope_delta);
    }
    return {position_ids, rope_delta};
}

const std::unordered_map<std::string, ov::Tensor>& InputsEmbedderQwen4::get_lm_extra_inputs() const {
    return m_lm_extra_inputs;
}

} // namespace ov::genai
