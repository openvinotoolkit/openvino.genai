// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "stateful_decoder.hpp"

#include <algorithm>
#include <exception>
#include <map>
#include <memory>
#include <numeric>
#include <tuple>
#include <utility>

#include "openvino/op/softmax.hpp"
#include "openvino/pass/manager.hpp"
#include "utils.hpp"
#include "whisper/alignment_heads.hpp"
#include "whisper/word_level_timestamps.hpp"

namespace {
void reshape_hidden_states_to_static(std::shared_ptr<ov::Model> model, const ov::PartialShape& lhstates_shape) {
    ov::PartialShape new_shape = model->input("encoder_hidden_states").get_partial_shape();
    OPENVINO_ASSERT(new_shape.size() > 1 && lhstates_shape.size() > 1);
    new_shape[1] = lhstates_shape[1];
    std::map<std::string, ov::PartialShape> name_to_shape{{"encoder_hidden_states", new_shape}};
    model->reshape(name_to_shape);
}
}  // namespace

namespace ov::genai {
WhisperStatefulDecoder::WhisperStatefulDecoder(const std::filesystem::path& models_path,
                                               const std::string& device,
                                               const ov::AnyMap& properties,
                                               const ov::PartialShape& lhs_shape,
                                               const bool decompose_cross_attention_spda)
    : m_decompose_cross_attention_spda_ops(decompose_cross_attention_spda) {
    ov::Core core = utils::singleton_core();

    auto model = core.read_model(models_path / "openvino_decoder_model.xml", {}, std::as_const(properties));

    m_has_cache_position = utils::has_input(model, "cache_position");

    ov::CompiledModel compiled_model;
    if (device == "NPU") {
        auto kv_pos = ov::genai::utils::get_kv_axes_pos(model);

        reshape_hidden_states_to_static(model, lhs_shape);

        utils::KVDesc kv_desc;
        std::tie(compiled_model, kv_desc) = utils::compile_decoder_for_npu(model, properties, kv_pos, true);
    } else {
        if (m_decompose_cross_attention_spda_ops) {
            ov::genai::decompose_scaled_dot_product_attention_for_whisper(model);
            m_cross_attention_head_counts = ov::genai::get_cross_attention_head_counts(model);
            m_gathers_alignment_heads =
                device == "CPU" && ov::genai::can_gather_alignment_heads(m_cross_attention_head_counts);
            if (!m_gathers_alignment_heads) {
                ov::genai::add_cross_attention_qk_scaled_scores_outputs_for_whisper(model);
            }
        }

        utils::apply_gather_before_matmul_transformation(model);
        m_has_sampled_tokens_indices = utils::has_input(model, "sampled_tokens_indices");

        if (m_gathers_alignment_heads) {
            ov::genai::add_alignment_head_outputs(model);
        }

        compiled_model = core.compile_model(model, device, properties);
    }

    utils::print_compiled_model_properties(compiled_model, "whisper decoder model");
    m_request = compiled_model.create_infer_request();
    set_alignment_heads({});
}

void WhisperStatefulDecoder::set_alignment_heads(const std::vector<std::pair<size_t, size_t>>& alignment_heads) {
    validate_alignment_heads(alignment_heads);
    if (!m_gathers_alignment_heads) {
        return;
    }

    std::vector<std::vector<int64_t>> layer_head_indices(m_cross_attention_head_counts.size());
    for (const auto& [layer_idx, head_idx] : alignment_heads) {
        layer_head_indices[layer_idx].push_back(static_cast<int64_t>(head_idx));
    }
    for (size_t layer_idx = 0; layer_idx < layer_head_indices.size(); ++layer_idx) {
        const auto& head_indices = layer_head_indices[layer_idx];
        ov::Tensor indices{ov::element::i64, ov::Shape{head_indices.size()}};
        std::ranges::copy(head_indices, indices.data<int64_t>());
        m_request.set_tensor("alignment_head_indices_" + std::to_string(layer_idx), indices);
    }
}

void WhisperStatefulDecoder::start_async(const Tensor& encoder_hidden_state,
                                         const Tensor& input_ids,
                                         const Tensor& beam_idx,
                                         std::optional<size_t> extra_logits_position) {
    const size_t seq_len = input_ids.get_shape().at(1);

    // Cross-attention K/V are initialized from the batch-1 encoder output
    // and broadcast across beams. Rebind the encoder output to use the current audio chunk.
    OPENVINO_ASSERT(encoder_hidden_state.get_shape().at(0) == 1,
                    "Whisper encoder hidden state is expected to have batch 1.");

    // NPU skips the Gather-before-MatMul transformation, so it has no sampled_tokens_indices input.
    if (m_has_sampled_tokens_indices) {
        set_sampled_tokens_indices(seq_len, extra_logits_position);
    } else {
        OPENVINO_ASSERT(!extra_logits_position.has_value(),
                        "'return_no_speech_prob' is not currently supported by this Whisper decoder, including the NPU "
                        "integration.");
    }

    m_request.set_tensor("encoder_hidden_states", encoder_hidden_state);

    if (m_has_cache_position) {
        _set_cache_position_tensor(seq_len);
    }
    m_request.set_tensor("input_ids", input_ids);
    m_request.set_tensor("beam_idx", beam_idx);

    m_request.start_async();
};

void WhisperStatefulDecoder::_set_cache_position_tensor(const size_t seq_len) {
    ov::Tensor cache_position_tensor = m_request.get_tensor("cache_position");

    int64_t start_cache_position = 0;

    if (cache_position_tensor.get_size() != 0) {
        start_cache_position = cache_position_tensor.data<int64_t>()[cache_position_tensor.get_size() - 1] + 1;
    }

    cache_position_tensor.set_shape({seq_len});

    auto cache_data = cache_position_tensor.data<int64_t>();
    std::iota(cache_data, cache_data + seq_len, start_cache_position);
};

void WhisperStatefulDecoder::set_sampled_tokens_indices(const size_t seq_len,
                                                        std::optional<size_t> extra_logits_position) {
    OPENVINO_ASSERT(seq_len > 0, "Whisper decoder input_ids must not be empty.");
    const size_t last_position = seq_len - 1;
    OPENVINO_ASSERT(!extra_logits_position.has_value() || *extra_logits_position < seq_len,
                    "Extra logits position ",
                    extra_logits_position.value_or(0),
                    " is out of range for ",
                    seq_len,
                    " input tokens.");
    const bool has_extra_row = extra_logits_position.has_value() && *extra_logits_position != last_position;

    ov::Tensor indices = m_request.get_tensor("sampled_tokens_indices");
    const size_t num_indices = has_extra_row ? 2 : 1;
    if (indices.get_shape()[0] != num_indices) {
        indices.set_shape({num_indices});
    }
    int64_t* data = indices.data<int64_t>();
    if (has_extra_row) {
        data[0] = static_cast<int64_t>(*extra_logits_position);
    }
    data[num_indices - 1] = static_cast<int64_t>(last_position);
}

Tensor WhisperStatefulDecoder::wait() {
    m_request.wait();
    return m_request.get_tensor("logits");
}

void WhisperStatefulDecoder::reset_state() {
    m_request.reset_state();
    if (m_has_cache_position) {
        m_request.set_tensor("cache_position", create_host_tensor(ov::element::i64, {0}));
    }
};

ov::Tensor WhisperStatefulDecoder::create_host_tensor(const element::Type element_type, const Shape& shape) {
    try {
        return m_request.get_compiled_model().get_context().create_host_tensor(element_type, shape);
    } catch (std::exception& ex) {
        return ov::Tensor(element_type, shape);
    }
}

std::vector<Tensor> WhisperStatefulDecoder::get_alignments_heads_qks(
    const std::vector<std::pair<size_t, size_t>>& alignment_heads) {
    OPENVINO_ASSERT(m_decompose_cross_attention_spda_ops,
                    "Encoder attention heads are not decomposed. Cannot get encoder attention QKs.");

    if (m_gathers_alignment_heads) {
        return ov::genai::get_gathered_alignment_scores(m_request, alignment_heads);
    }
    return ov::genai::get_whisper_alignments_heads_qks(m_request, alignment_heads);
}

void WhisperStatefulDecoder::validate_alignment_heads(
    const std::vector<std::pair<size_t, size_t>>& alignment_heads) const {
    if (m_cross_attention_head_counts.empty()) {
        return;
    }
    for (const auto& [layer_idx, head_idx] : alignment_heads) {
        OPENVINO_ASSERT(layer_idx < m_cross_attention_head_counts.size(),
                        "Alignment head layer ",
                        layer_idx,
                        " is out of range, the decoder has ",
                        m_cross_attention_head_counts.size(),
                        " layers");
        const ov::Dimension& num_heads = m_cross_attention_head_counts[layer_idx];
        OPENVINO_ASSERT(num_heads.is_dynamic() || std::cmp_less(head_idx, num_heads.get_length()),
                        "Alignment head ",
                        head_idx,
                        " is out of range for layer ",
                        layer_idx,
                        " with ",
                        num_heads,
                        " heads");
    }
}

}  // namespace ov::genai
