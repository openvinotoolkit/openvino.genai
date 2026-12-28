// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstring>
#include <vector>
#include <cstdlib>
#include <optional>
#include <set>

#include <openvino/runtime/infer_request.hpp>

#include "visual_language/embedding_model.hpp"
#include "visual_language/inputs_embedder.hpp"
#include "sequence_group.hpp"
#include "continuous_batching/scheduler.hpp"
#include "continuous_batching/timer.hpp"
#include "continuous_batching/hidden_state_export.hpp"

#include "continuous_batching/attention_output.hpp"
#include "continuous_batching/cache/cache_eviction.hpp"

namespace ov::genai {

inline std::string get_paged_attention_score_output_for_decoder_layer(size_t decoder_layer_id) {
    std::stringstream ss;
    ss << "scores." << decoder_layer_id;
    return ss.str();
}

inline std::string get_adaptive_rkv_diversity_score_output_for_decoder_layer(size_t decoder_layer_id) {
    std::stringstream ss;
    ss << "adaptive_rkv_diversity." << decoder_layer_id;
    return ss.str();
}

/**
 * @brief Bitwise flags for hidden state handling in ModelRunner, used in certain speculative decoding, e.g eagle series.
 *
 * The HiddenStateFlags enumeration defines bitwise flags used to control the behavior of hidden state handling in the model runner.
 * Each flag represents a specific mode or capability related to hidden state export, import, or internal processing.
 *
 * Usage:
 *   - Flags can be combined using bitwise OR to enable multiple behaviors simultaneously.
 *   - Helper methods (e.g., enable_hidden_state_export) set or clear these flags.
 *   - Use bitwise AND to check if a flag is enabled.
 *
 * Enum values:
 *   - HS_NONE:    No hidden state operations are enabled (default).
 *   - HS_EXPORT:  Enables exporting hidden states from the model for draft model usage.
 *   - HS_IMPORT:  Enables importing hidden states into the model for a valid draft model forward.
 *   - HS_INTERNAL: Enables internal handling of hidden states for draft model forward.
 */
enum HiddenStateFlags : uint8_t {
    HS_NONE      = 0,
    HS_EXPORT    = 1 << 0,
    HS_IMPORT    = 1 << 1,
    HS_INTERNAL  = 1 << 2
};

/**
 * @brief Uniquely identifies a sequence within a group for hidden state mapping.
 *
 * The SequenceKey struct is used as a composite key for mapping hidden state ranges.
 * It combines a request ID and a grouped sequence ID to uniquely identify a sequence within a batch or group.
 *
 * Members:
 *   - request_id: The unique identifier for the request.
 *   - grouped_sequence_id: The identifier for the sequence within its group.
 *
 * Comparison:
 *   - operator< is defined to allow use as a key in std::map or std::set.
 */
struct SequenceKey {
    size_t request_id{};
    size_t grouped_sequence_id{};
    bool operator<(const SequenceKey& other) const {
        return std::tie(request_id, grouped_sequence_id) <
            std::tie(other.request_id, other.grouped_sequence_id);
    }
};

/**
 * @brief Represents the range of tokens for which hidden states are stored or processed.
 *
 * The HiddenStateRange struct defines a contiguous range of tokens in a sequence,
 * used to indicate which part of the sequence's hidden states are relevant in a batch processing context.
 *
 * Members:
 *   - start_token_idx: The starting index of the token range.
 *   - length: The number of tokens in the range.
 */
struct HiddenStateRange {
    size_t start_token_idx{};
    size_t length{};
};


/**
 * @brief Per-forward-call context for aggregating and filling deepstack visual embedding inputs.
 */
struct DeepstackContext {
    struct DeepstackGroupData {
        size_t scheduled_vision_tokens_num = 0;
        size_t vision_tokens_offset = 0;
    };

    std::vector<DeepstackGroupData> deepstack_group_data_list;
    size_t deepstack_layers_num = 0;
    size_t total_scheduled_vision_tokens = 0;
    size_t deepstack_embeds_write_offset = 0;
    bool have_deepstack_visual_inputs = false;

    void aggregate_deepstack_data(const SequenceGroup::CPtr& sequence_group, size_t num_sequence_groups) {
        if (sequence_group->get_deepstack_visual_embeds() && sequence_group->get_visual_pos_masks()) {
            have_deepstack_visual_inputs = true;
            deepstack_group_data_list.reserve(num_sequence_groups);
        }

        if (!have_deepstack_visual_inputs) {
            return;
        }

        const size_t num_sequences = sequence_group->num_running_seqs();
        const auto& deepstack_shape = sequence_group->get_deepstack_visual_embeds().get_shape();
        if (deepstack_layers_num == 0) {
            deepstack_layers_num = deepstack_shape[0];
        } else {
            OPENVINO_ASSERT(deepstack_layers_num == deepstack_shape[0],
                "Inconsistent number of deepstack layers across sequence groups");
        }

        // Count scheduled vision tokens based on visual_pos_masks to sync with deepstack_visual_embeds
        DeepstackGroupData deepstack_group_data{};
        if (const auto& mask = sequence_group->get_visual_pos_masks()) {
            const size_t num_scheduled_tokens = sequence_group->get_num_scheduled_tokens();
            const size_t group_position_id = sequence_group->get_num_processed_tokens();
            const size_t prompt_len = sequence_group->get_prompt_len();

            // Count vision tokens before the scheduled window
            for (size_t pos = 0; pos < group_position_id && pos < mask->size(); ++pos) {
                if ((*mask)[pos]) {
                    deepstack_group_data.vision_tokens_offset++;
                }
            }

            // Count vision tokens within the scheduled window
            for (size_t j = 0; j < num_scheduled_tokens; ++j) {
                const size_t pos = group_position_id + j;
                if (pos < prompt_len && pos < mask->size() && (*mask)[pos]) {
                    deepstack_group_data.scheduled_vision_tokens_num++;
                }
            }

            total_scheduled_vision_tokens += deepstack_group_data.scheduled_vision_tokens_num * num_sequences;
        }
        deepstack_group_data_list.push_back(deepstack_group_data);
    }

    void fill_deepstack_visual_embeds(
        ov::Tensor& deepstack_visual_embeds,
        const SequenceGroup::CPtr& sequence_group,
        size_t group_index,
        size_t hidden_size,
        size_t num_running_sequences
    ) {
        OPENVINO_ASSERT(have_deepstack_visual_inputs, "No deepstack visual inputs to fill");
        OPENVINO_ASSERT(group_index < deepstack_group_data_list.size(),
            "Deepstack group data list does not contain data for group index " + std::to_string(group_index));

        const auto& deepstack_group_data = deepstack_group_data_list[group_index];

        if (total_scheduled_vision_tokens == 0) {
            OPENVINO_ASSERT(deepstack_visual_embeds.get_shape()[1] == 1,
                "Unexpected deepstack_visual_embeds shape when no vision tokens are scheduled");
        } else if (deepstack_group_data.scheduled_vision_tokens_num > 0) {
            const auto& deepstack = sequence_group->get_deepstack_visual_embeds();
            
            const float* src = deepstack.data<const float>();
            const size_t src_vision_tokens_num = deepstack.get_shape()[1];
            float* dst = deepstack_visual_embeds.data<float>();

            // Copy block of vision tokens within scheduled window per each deepstack layer
            const size_t vision_tokens_copy_num = deepstack_group_data.scheduled_vision_tokens_num;
            for (size_t seq_idx = 0; seq_idx < num_running_sequences; ++seq_idx) {
                for (size_t layer = 0; layer < deepstack_layers_num; ++layer) {
                    const size_t src_offset = layer * src_vision_tokens_num * hidden_size
                                            + deepstack_group_data.vision_tokens_offset * hidden_size;
                    const size_t dst_offset = layer * total_scheduled_vision_tokens * hidden_size
                                            + (deepstack_embeds_write_offset + seq_idx * vision_tokens_copy_num) * hidden_size;
                    std::copy_n(src + src_offset, vision_tokens_copy_num * hidden_size, dst + dst_offset);
                }
            }
            deepstack_embeds_write_offset += vision_tokens_copy_num * num_running_sequences;
        }
    }
};

/**
 * @brief Per-forward-call context for per-layer embedding inputs (e.g. Gemma4).
 */
struct PerLayerInputsContext {
    size_t num_hidden_layers = 0;
    size_t hidden_size = 0;
    size_t per_token_size = 0; // num_hidden_layers * hidden_size

    std::function<ov::Tensor(const ov::Tensor& input_ids)> embeds_callback;

    size_t filled_tokens_offset = 0;
    bool has_per_layer_inputs = false;

    void init(
        const ov::Tensor& initial_per_layer_inputs,
        const std::function<ov::Tensor(const ov::Tensor&)>& per_layer_embeddings_callback
    ) {
        if (!initial_per_layer_inputs) {
            return;
        }

        OPENVINO_ASSERT(per_layer_embeddings_callback,
            "per_layer_embeddings_callback is not set while per_layer_inputs is provided");
        OPENVINO_ASSERT(initial_per_layer_inputs.get_element_type() == ov::element::f32,
            "per_layer_inputs must have element type f32");

        const auto& initial_per_layer_inputs_shape = initial_per_layer_inputs.get_shape();

        OPENVINO_ASSERT(initial_per_layer_inputs_shape.size() == 4 && initial_per_layer_inputs_shape[0] == 1,
            "initial_per_layer_inputs must have shape [1, tokens, num_hidden_layers, hidden_size]");

        num_hidden_layers = initial_per_layer_inputs_shape.at(2);
        hidden_size = initial_per_layer_inputs_shape.at(3);
        per_token_size = num_hidden_layers * hidden_size;
        embeds_callback = per_layer_embeddings_callback;
        has_per_layer_inputs = true;
    }

    void fill_per_layer_inputs(
        ov::Tensor& per_layer_inputs,
        const SequenceGroup::CPtr& sequence_group,
        Sequence::CPtr sequence
    ) {
        const size_t num_scheduled_tokens = sequence_group->get_num_scheduled_tokens();
        const size_t num_processed_tokens = sequence_group->get_num_processed_tokens();
        const size_t prompt_len = sequence_group->get_prompt_len();

        float* dst = per_layer_inputs.data<float>() + filled_tokens_offset * per_token_size;
        // A recompute after preemption can schedule the prompt tail and generated tokens in one chunk.
        const size_t num_prompt_tokens =
            num_processed_tokens < prompt_len ? std::min(num_scheduled_tokens, prompt_len - num_processed_tokens) : 0;
        const size_t num_generated_tokens = num_scheduled_tokens - num_prompt_tokens;

        // Initial per_layer_inputs and per_layer_inputs_callback output have shape [1, total_num_tokens, num_hidden_layers, hidden_size].
        // PA model expects [total_num_tokens, 1, num_hidden_layers, hidden_size] input shape.
        if (num_prompt_tokens > 0) {
            // prompt tokens: copy from stored per_layer_inputs
            const auto& initial_per_layer_inputs = sequence_group->get_per_layer_inputs();
            OPENVINO_ASSERT(initial_per_layer_inputs, "per_layer_inputs not stored for sequence group in prompt phase");
            OPENVINO_ASSERT(initial_per_layer_inputs.get_element_type() == ov::element::f32,
                "per_layer_inputs must have element type f32");
            OPENVINO_ASSERT(initial_per_layer_inputs.get_size() >= (num_processed_tokens + num_prompt_tokens) * per_token_size,
                "stored per_layer_inputs is smaller than required scheduled window");
            const float* src = initial_per_layer_inputs.data<const float>() + num_processed_tokens * per_token_size;
            std::memcpy(dst, src, num_prompt_tokens * per_token_size * sizeof(float));
        }
        if (num_generated_tokens > 0) {
            // generated tokens: call callback to get per-layer embeddings
            const auto& generated_ids = sequence->get_generated_ids();
            const size_t first_generated = num_processed_tokens + num_prompt_tokens - prompt_len;
            ov::Tensor input_ids(ov::element::i64, {1, num_generated_tokens});
            int64_t* input_ids_data = input_ids.data<int64_t>();
            for (size_t i = 0; i < num_generated_tokens; ++i) {
                input_ids_data[i] = generated_ids[first_generated + i];
            }
            const ov::Tensor per_layer_embeds = embeds_callback(input_ids);
            OPENVINO_ASSERT(per_layer_embeds.get_element_type() == ov::element::f32,
                "per_layer_embeddings_callback must return a tensor with element type f32");
            OPENVINO_ASSERT(per_layer_embeds.get_size() >= num_generated_tokens * per_token_size,
                "per-layer embeddings tensor is smaller than required scheduled window");
            std::memcpy(dst + num_prompt_tokens * per_token_size, per_layer_embeds.data<const float>(),
                        num_generated_tokens * per_token_size * sizeof(float));
        }

        filled_tokens_offset += num_scheduled_tokens;
    }
};

/**
 * @brief Per-forward-call context for ngram embedding inputs (e.g. Qwen4Exp).
 */
struct NgramEmbeddingsContext {
    size_t num_layers = 0;
    size_t embed_dim = 0;
    size_t per_token_size = 0; // num_layers * embed_dim

    std::function<ov::Tensor(const ov::Tensor& input_ids, const ov::Tensor& ngram_history)> ngram_embeds_callback;

    size_t filled_tokens_offset = 0;
    bool has_ngram_embeddings = false;

    void init(
        const ov::Tensor& prompt_ngram_embeddings,
        const std::function<ov::Tensor(const ov::Tensor&, const ov::Tensor&)>& ngram_embeddings_callback
    ) {
        if (!prompt_ngram_embeddings) {
            return;
        }

        OPENVINO_ASSERT(ngram_embeddings_callback,
            "ngram_embeddings_callback is not set while ngram_embeddings are provided");
        OPENVINO_ASSERT(prompt_ngram_embeddings.get_element_type() == ov::element::f32,
            "ngram_embeddings must have element type f32, got ", prompt_ngram_embeddings.get_element_type());

        const auto& prompt_ngram_embeddings_shape = prompt_ngram_embeddings.get_shape();
        OPENVINO_ASSERT(prompt_ngram_embeddings_shape.size() == 4 && prompt_ngram_embeddings_shape[0] == 1,
            "ngram_embeddings must have shape [1, tokens, num_layers, embed_dim], got ", prompt_ngram_embeddings_shape);

        num_layers = prompt_ngram_embeddings_shape[2];
        embed_dim = prompt_ngram_embeddings_shape[3];
        per_token_size = num_layers * embed_dim;
        ngram_embeds_callback = ngram_embeddings_callback;
        has_ngram_embeddings = true;
    }

    void fill_ngram_embeddings(
        ov::Tensor& ngram_embeddings,
        const SequenceGroup::CPtr& sequence_group,
        Sequence::CPtr sequence
    ) {
        const size_t num_scheduled_tokens = sequence_group->get_num_scheduled_tokens();
        const size_t num_processed_tokens = sequence_group->get_num_processed_tokens();
        const size_t prompt_len = sequence_group->get_prompt_len();
        // A scheduled window may end the prompt and continue with generated tokens (e.g. recompute after preemption)
        const size_t num_scheduled_prompt_tokens =
            num_processed_tokens < prompt_len ? std::min(num_scheduled_tokens, prompt_len - num_processed_tokens) : 0;
        const size_t num_generated_tokens = num_scheduled_tokens - num_scheduled_prompt_tokens;

        float* dst = ngram_embeddings.data<float>() + filled_tokens_offset * per_token_size;

        if (num_scheduled_prompt_tokens > 0) {
            const ov::Tensor& prompt_ngram_embeddings = sequence_group->get_ngram_embeddings();
            OPENVINO_ASSERT(prompt_ngram_embeddings, "ngram_embeddings not stored for sequence group in prompt phase");
            OPENVINO_ASSERT(prompt_ngram_embeddings.get_size() == prompt_len * per_token_size,
                "stored ngram_embeddings have ", prompt_ngram_embeddings.get_size(), " elements, expected ",
                prompt_len * per_token_size);
            std::copy_n(prompt_ngram_embeddings.data<const float>() + num_processed_tokens * per_token_size,
                        num_scheduled_prompt_tokens * per_token_size,
                        dst);
        }

        if (num_generated_tokens > 0) {
            const auto& generated_ids = sequence->get_generated_ids();
            const size_t generated_offset_from_prompt = num_processed_tokens + num_scheduled_prompt_tokens - prompt_len;

            ov::Tensor input_ids(ov::element::i64, {1, num_generated_tokens});
            std::copy_n(generated_ids.begin() + generated_offset_from_prompt, num_generated_tokens, input_ids.data<int64_t>());

            const ov::Tensor& prompt_ngram_history = sequence_group->get_ngram_history();
            OPENVINO_ASSERT(prompt_ngram_history, "ngram_history not stored for sequence group");
            ov::Tensor ngram_history(ov::element::i64, {1, prompt_ngram_history.get_size()});
            fill_ngram_history(
                prompt_ngram_history,
                generated_ids,
                generated_offset_from_prompt,
                ngram_history.data<int64_t>()
            );

            const ov::Tensor new_ngram_embeddings = ngram_embeds_callback(input_ids, ngram_history);
            OPENVINO_ASSERT(new_ngram_embeddings.get_element_type() == ov::element::f32,
                "ngram_embeddings_callback must return a tensor with element type f32");
            OPENVINO_ASSERT(new_ngram_embeddings.get_size() == num_generated_tokens * per_token_size,
                "ngram_embeddings_callback returned ", new_ngram_embeddings.get_size(), " elements, expected ",
                num_generated_tokens * per_token_size);
            std::copy_n(new_ngram_embeddings.data<const float>(),
                        num_generated_tokens * per_token_size,
                        dst + num_scheduled_prompt_tokens * per_token_size);
        }

        filled_tokens_offset += num_scheduled_tokens;
    }
};

/**
 * @brief Runs the LLM infer request, parsing the continuous batching scheduler output into proper inputs in terms of OV API (e.g. token input IDs,
 * KV cache block indices etc.) and returning the logit scores for the next token to be generated for each of the currently scheduled sequences.
 */
class ModelRunner {
    ov::InferRequest m_request;
    AttentionScoresForEachSubsequence m_last_attention_scores;
    BlockDiversityForEachSubsequence m_last_block_diversities;
    size_t m_block_size;
    size_t m_num_decoder_layers;
    bool m_collect_attention_scores;
    bool m_use_per_layer_kv_block_indices;

    bool m_is_use_rotation_inputs;
    std::vector<std::map<size_t, std::vector<size_t>>> m_rotated_block_logical_indices_per_sequence_for_each_layer;
    std::vector<ov::Tensor> m_cache_rotation_deltas_for_each_layer;
    ov::Tensor m_cache_rotation_trig_lut;

    bool m_is_aggregate_attention_scores;

    bool m_is_use_xattention_inputs;

    bool m_is_use_adaptive_rkv;
    /// Descriptor for a linear attention paging group discovered from model inputs.
    struct PagingGroup {
        std::string prefix;  ///< e.g. "paged_conv_" or "paged_gdn."
        ov::Tensor cached_block_indices;
        ov::Tensor cached_block_indices_begins;
        ov::Tensor cached_past_lens;
        ov::Tensor cached_cache_interval;
    };
    std::vector<PagingGroup> m_linear_attention_paging_groups;
    // A model to compute token embeddings.
    // Input shape: [N, conversation length].
    // Output shape: [1, conversation length, hidden_size].
    EmbeddingsModel::Ptr m_embedding;
    uint8_t m_hidden_state_flags = HS_NONE;
    HiddenStateExportPolicy m_hidden_state_export_policy;
    // Speculative decoding reads the hidden state of a sequence after a forward that did not run it.
    bool m_preserve_unscheduled_hidden_states = false;
    bool m_mtp_draft_positions = false;
    // a container which uses sequence group id and request id as key to store hidden states
    std::map<SequenceKey, HiddenStateRange> m_sequence_hidden_state_mapping;
    std::unordered_map<size_t, ov::Tensor> m_initial_hidden_states; // shape: [N, seq_len, hidden_size]

    std::shared_ptr<InputsEmbedder> m_inputs_embedder;

    // Cached pre-allocated tensors to avoid CPU->GPU copy
    ov::Tensor m_cached_input_ids;
    ov::Tensor m_cached_inputs_embeds;
    ov::Tensor m_cached_position_ids;
    ov::Tensor m_cached_past_lens;
    ov::Tensor m_cached_subsequence_begins;
    ov::Tensor m_cached_block_indices_begins;
    ov::Tensor m_cached_max_context_len;
    ov::Tensor m_cached_score_aggregation_window;
    ov::Tensor m_cached_token_type_ids;
    ov::Tensor m_cached_deepstack_visual_embeds;
    ov::Tensor m_cached_visual_pos_masks;
    ov::Tensor m_cached_per_layer_inputs;
    ov::Tensor m_cached_ngram_embeddings;
public:
    /**
     * Constructs the ModelRunner.
     * @param request The ov::InferRequest for the LLM to be inferred in the continuous batching mode.
     * @param num_decoder_layers Number of decoder attention layers in the LLM corresponding to the request.
     * @param collect_attention_scores If true, then after each `forward` call the ModelRunner will collect and make
     * available the per-token attention scores for each decoder layer, so that these can be used in per-step cache
     * optimizations (such as cache eviction algorithm).
     * @param use_per_layer_kv_block_indices If true, then the runner will pass KV block index input tensors to the model
     * on a per-attention-layer basis.
     * @param is_use_rotation_inputs If true, then the runner will pass cache rotation input tensors to the model
     * on a per-attention layer basis.
     * @param is_aggregate_attention_scores If true, then the runner will pass the input tensors containing per-sequence
     * score aggregation window sizes to the model as requested by the scheduler.
     * on a per-attention layer basis.
     * @param is_use_xattention_inputs If true, then the runner will pass the input tensors containing XAttention
     * configuration per-sequence on a per-attention layer basis.
     */
    ModelRunner(ov::InferRequest request,
                size_t block_size,
                size_t num_decoder_layers = 1,
                bool collect_attention_scores = false,
                bool use_per_layer_kv_block_indices = false,
                bool is_use_rotation_inputs = false,
                bool is_aggregate_attention_scores = false,
                bool is_use_xattention_inputs = false,
                bool m_is_use_adaptive_rkv_inputs = false)
        : m_request(std::move(request)),
          m_block_size(block_size),
          m_num_decoder_layers(num_decoder_layers),
          m_collect_attention_scores(collect_attention_scores),
          m_use_per_layer_kv_block_indices(use_per_layer_kv_block_indices),
          m_is_use_rotation_inputs(is_use_rotation_inputs),
          m_rotated_block_logical_indices_per_sequence_for_each_layer(num_decoder_layers),
          m_is_aggregate_attention_scores(is_aggregate_attention_scores),
          m_is_use_xattention_inputs(is_use_xattention_inputs),
          m_is_use_adaptive_rkv(m_is_use_adaptive_rkv_inputs) {
        OPENVINO_ASSERT(m_num_decoder_layers != 0, "num_decoder_layers must be non-zero");
        _reset_cache_rotation_coefficients();

        // Discover linear attention paging groups from model inputs.
        // Each group has {prefix}block_indices, {prefix}block_indices_begins,
        // {prefix}past_lens, {prefix}cache_interval.
        // A paging group is identified by any input whose name ends with "block_indices_begins"
        // but is not exactly "block_indices_begins" (which belongs to the KV cache).
        auto compiled_model = m_request.get_compiled_model();
        for (const auto& input : compiled_model.inputs()) {
            for (const auto& name : input.get_names()) {
                const std::string marker = "block_indices_begins";
                if (name.size() > marker.size() &&
                    name.compare(name.size() - marker.size(), marker.size(), marker) == 0) {
                    std::string prefix = name.substr(0, name.size() - marker.size());
                    m_linear_attention_paging_groups.push_back({prefix, {}, {}, {}, {}});
                } else if (name == "qq_bias_begins") {
                    m_has_qq_bias_input = true;
                }
                break;  // use first name per input
            }
        }

        // Detect model output names for hidden state handling (Qwen3-Omni)
        // An output may carry aliases, so get_any_name() could hide the one looked for.
        for (const auto& output : compiled_model.outputs()) {
            const auto& names = output.get_names();
            m_has_hidden_states_output |= names.count("hidden_states") > 0;
            m_has_last_hidden_state_output |= names.count("last_hidden_state") > 0;
            m_has_intermediate_hidden_states_output |= names.count("intermediate_hidden_states") > 0;
            m_has_next_hidden_states_output |= names.count("next_hidden_states") > 0;
        }

        // The hidden state input may be wider than the token embeddings (Qwen4Exp MTP: hyper-connection streams).
        // M-RoPE position_ids are [N, total_num_tokens] after the PA conversion.
        for (const auto& input : compiled_model.inputs()) {
            const auto& names = input.get_names();
            const auto& shape = input.get_partial_shape();
            if (names.count("hidden_states") && shape.rank().is_static() && shape[shape.size() - 1].is_static()) {
                m_hidden_state_input_size = shape[shape.size() - 1].get_length();
            } else if (names.count("position_ids") && shape.rank().is_static()) {
                m_has_mrope_position_ids = shape.size() == 2;
            }
        }
    }

    /**
     * @return The ov::InferRequest this ModelRunner is handling.
     */
    ov::InferRequest get_infer_request() {
        return m_request;
    }

    /// @brief Exports the "hidden_states" output, as the SDPA pipelines read it, whatever else the model outputs.
    /// A model without it exports "last_hidden_state", which forward() reads by default.
    void use_hidden_states_output() {
        OPENVINO_ASSERT(m_has_hidden_states_output || m_has_last_hidden_state_output,
                        "The language model has neither a hidden_states nor a last_hidden_state output to export");
        m_use_hidden_states_output = m_has_hidden_states_output;
    }

    void enable_hidden_state_export(bool on)   { on ? m_hidden_state_flags |= HS_EXPORT   : m_hidden_state_flags &= ~HS_EXPORT; }
    void enable_hidden_state_import(bool on)   { on ? m_hidden_state_flags |= HS_IMPORT   : m_hidden_state_flags &= ~HS_IMPORT; }
    void enable_hidden_state_internal(bool on) { on ? m_hidden_state_flags |= HS_INTERNAL : m_hidden_state_flags &= ~HS_INTERNAL; }
    void enable_unscheduled_hidden_state_preservation(bool on) { m_preserve_unscheduled_hidden_states = on; }
    /// @brief Picks per scheduled request what forward() exports; speculative pipelines' HS_EXPORT adds Window for all.
    void set_hidden_state_export_policy(HiddenStateExportPolicy policy) {
        m_hidden_state_export_policy = std::move(policy);
    }

    /// @brief Whether the model has the outputs forward() reads for export_kind; Accumulate also needs
    /// "intermediate_hidden_states".
    bool can_export(HiddenStateExport export_kind) const {
        if (export_kind == HiddenStateExport::None) {
            return true;
        }
        return _hidden_states_output_name() != nullptr &&
               (export_kind == HiddenStateExport::Window || m_has_intermediate_hidden_states_output);
    }

    // MTP draft uses rank-1 sequential positions instead of VLM M-RoPE positions.
    void enable_mtp_draft_positions(bool on) { m_mtp_draft_positions = on && !m_has_mrope_position_ids; }

    bool has_mrope_position_ids() const { return m_has_mrope_position_ids; }

    // DFlash draft: each scheduled request forwards [target hidden-state rows ; seed + mask block]. The target
    // rows come from set_initial_hidden_state() and get token type 0; the remaining scheduled rows are the block
    // and get token type 1. The block rows after the first `candidate_position_offset` ones are gathered.
    void enable_dflash_draft(size_t candidate_position_offset) {
        // a token-input draft gives the runner no embedding width, so hidden_states is sized from the model
        m_dflash_hidden_state_size = static_cast<size_t>(
            m_request.get_compiled_model().input("hidden_states").get_partial_shape()[2].get_length());
        m_dflash_draft = true;
        m_dflash_candidate_position_offset = candidate_position_offset;
    }

    void set_inputs_embedder(const std::shared_ptr<InputsEmbedder>& inputs_embedder) {
        m_inputs_embedder = inputs_embedder;
        m_embedding = inputs_embedder->get_embedding_model();
    }

    /**
     * @return A map of sequence IDs to vectors of ov::Tensor per-token attention scores. Each vector element is associated with its own
     * decoder layer, in order of their execution in the model. Each ov::Tensor has a shape of {N_k}, where N_k is the length of
     * a sequence with ID k processed during the previous `forward` call.
     */
    const AttentionScoresForEachSubsequence& get_last_attention_scores() const {
        return m_last_attention_scores;
    }

    const BlockDiversityForEachSubsequence& get_last_block_diversities() const {
        return m_last_block_diversities;
    }

    void set_cache_rotation_trig_lut(ov::Tensor&& rotation_trig_lut) {
        m_cache_rotation_trig_lut = std::move(rotation_trig_lut);
    }

    void set_cache_rotation_data(std::vector<std::map<size_t, std::vector<size_t>>>&&
                                     rotated_logical_block_indices_per_sequence_for_each_layer,
                                 std::vector<ov::Tensor>&& rotation_deltas_for_each_layer) {
        m_rotated_block_logical_indices_per_sequence_for_each_layer =
            std::move(rotated_logical_block_indices_per_sequence_for_each_layer);
        m_cache_rotation_deltas_for_each_layer = std::move(rotation_deltas_for_each_layer);
    }

    void set_initial_hidden_state(uint64_t request_id, const ov::Tensor& hidden_state) {
        // get_size() throws on a default-constructed tensor; represent it as absent.
        if (!hidden_state) {
            m_initial_hidden_states.erase(request_id);
            return;
        }
        m_initial_hidden_states[request_id] = hidden_state;
    }

    /**
     * Runs the forward inference call on the underlying LLM's ov::InferRequest, scheduling for inferencing tokens for given sequences
     * taking into account the supplied scheduler output struct.
     * @param sequence_groups A vector of pointers to sequence groups to be processed during this `forward` call
     * @param scheduler_output The scheduler output struct with information on the specifics of the token scheduling during this forward call
     * @return An ov::Tensor with next-token logit scores for each sequence processed during this `forward` call.
     */
    ov::Tensor forward(const std::vector<SequenceGroup::Ptr> & sequence_groups, const ContinuousBatchingScheduler::Output& scheduler_output) {
        _preserve_hidden_states_of_unscheduled_sequences(sequence_groups, scheduler_output);
        m_sequence_hidden_state_mapping.clear();
        size_t num_sequence_groups = scheduler_output.m_scheduled_sequence_groups_ids.size();

        // Speculative decoding may inject generated tokens before their embeddings are computed.
        if (m_embedding && !sequence_groups.empty() &&
            sequence_groups[0]->get_sequence_group_type() == SequenceGroupType::EMBEDDINGS &&
            _has_missing_generated_embeddings(sequence_groups, scheduler_output)) {
            append_embeddings(sequence_groups, scheduler_output);
        }

        size_t batch_size_in_sequences = 0;
        size_t total_num_tokens = 0;
        size_t max_context_len_val = 0;
        size_t hidden_size = 0;
        bool have_token_type_ids = false;

        DeepstackContext deepstack_context;
        PerLayerInputsContext per_layer_inputs_context;
        NgramEmbeddingsContext ngram_embeddings_context;

        OPENVINO_ASSERT(sequence_groups.size() > 0);
        auto sequence_group_type = sequence_groups[0]->get_sequence_group_type();
        if (sequence_group_type == SequenceGroupType::EMBEDDINGS) {
            OPENVINO_ASSERT(m_inputs_embedder, "Inputs embedder is not set for embeddings-based model");

            hidden_size = sequence_groups[0]->get_hidden_size();

            const size_t first_sequence_groups_id = scheduler_output.m_scheduled_sequence_groups_ids[0];
            per_layer_inputs_context.init(
                sequence_groups[first_sequence_groups_id]->get_per_layer_inputs(),
                m_inputs_embedder->get_per_layer_embeddings_callback()
            );
            ngram_embeddings_context.init(
                sequence_groups[first_sequence_groups_id]->get_ngram_embeddings(),
                m_inputs_embedder->get_ngram_embeddings_callback()
            );
        }


        // compute aggregated values
        std::vector<HiddenStateExport> hidden_state_exports(num_sequence_groups, HiddenStateExport::None);
        bool any_hidden_state_export = false;
        for (size_t i = 0; i < num_sequence_groups; ++i) {
            size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i];
            SequenceGroup::CPtr sequence_group = sequence_groups[seq_group_id];
            hidden_state_exports[i] = _hidden_state_export_of(*sequence_group);
            // Checked before any input is bound, so a request the model cannot serve wastes no inference.
            OPENVINO_ASSERT(can_export(hidden_state_exports[i]),
                            "Request ",
                            sequence_group->get_request_id(),
                            " asks for hidden states, but the language model has no output to export them from",
                            hidden_state_exports[i] == HiddenStateExport::Accumulate
                                ? " (accumulating them needs an intermediate_hidden_states output)"
                                : "");
            any_hidden_state_export |= hidden_state_exports[i] != HiddenStateExport::None;
            size_t num_sequences = sequence_group->num_running_seqs();
            batch_size_in_sequences += num_sequences;
            total_num_tokens += sequence_group->get_num_scheduled_tokens() * num_sequences;
            max_context_len_val = std::max(max_context_len_val, sequence_group->get_context_len());

            if (sequence_group_type == SequenceGroupType::EMBEDDINGS) {
                deepstack_context.aggregate_deepstack_data(sequence_group, num_sequence_groups);
            }
        }

        // Use cached pre-allocated tensors instead of creating new ones
        ov::Tensor input_ids = _get_or_resize_tensor(m_cached_input_ids, "input_ids", {total_num_tokens}, ov::element::i64);
        ov::Tensor inputs_embeds = _get_or_resize_tensor(m_cached_inputs_embeds, "inputs_embeds",
            {total_num_tokens, hidden_size}, ov::element::f32);
        // PA specific parameters
        ov::Tensor past_lens = _get_or_resize_tensor(m_cached_past_lens, "past_lens",
            {batch_size_in_sequences}, ov::element::i32);
        ov::Tensor subsequence_begins = _get_or_resize_tensor(m_cached_subsequence_begins, "subsequence_begins", 
            {batch_size_in_sequences + 1}, ov::element::i32);
        ov::Tensor block_indices_begins = _get_or_resize_tensor(m_cached_block_indices_begins, "block_indices_begins", 
            {batch_size_in_sequences + 1}, ov::element::i32);
        ov::Tensor max_context_len = _get_or_resize_tensor(m_cached_max_context_len, "max_context_len", 
            {}, ov::element::i32);

        ov::Tensor token_type_ids = _get_or_resize_tensor(m_cached_token_type_ids, "token_type_ids",
            {total_num_tokens, 1}, ov::element::i64);
        
        ov::Tensor score_aggregation_window = _get_or_resize_tensor(m_cached_score_aggregation_window, "score_aggregation_window",
            {batch_size_in_sequences}, ov::element::i32);

        size_t hidden_state_size = m_has_next_hidden_states_output && m_hidden_state_input_size ? m_hidden_state_input_size
                                                                                                : hidden_size;
        ov::Tensor hidden_state_input = m_dflash_draft
                                            ? _make_zeroed_hidden_state_input(total_num_tokens, m_dflash_hidden_state_size)
                                            : _prepare_hidden_state_input(total_num_tokens, hidden_state_size);

        float* hidden_state_data = nullptr;
        if (hidden_state_input) {
            hidden_state_data = hidden_state_input.data<float>();
        }

        ov::Tensor generated_ids_embeds;
        float *generated_ids_embeds_data = nullptr;

        max_context_len.data<int32_t>()[0] = max_context_len_val;

        // get raw pointers to copy to
        float *inputs_embeds_data = nullptr;
        int64_t *input_ids_data = nullptr;
        int64_t *token_type_ids_data = nullptr;
        // DFlash sets token types for token and embedding inputs alike, so it does not share the VLM cursor
        // token_type_ids_data; each request writes at its first row, dflash_token_type_ids_data + current_token_idx.
        int64_t *dflash_token_type_ids_data = m_dflash_draft ? token_type_ids.data<int64_t>() : nullptr;

        ov::Tensor deepstack_visual_embeds;
        ov::Tensor visual_pos_masks;
        bool *visual_pos_masks_data = nullptr;

        ov::Tensor per_layer_inputs;

        ov::Tensor ngram_embeddings;

        ov::Tensor position_ids;
        if (sequence_group_type == SequenceGroupType::EMBEDDINGS) {
            inputs_embeds_data = inputs_embeds.data<float>();
            token_type_ids_data = token_type_ids.data<int64_t>();

            ov::Shape position_ids_shape;
            if (m_mtp_draft_positions) {
                position_ids_shape = {total_num_tokens};
            } else {
                auto position_ids_elem = sequence_groups[0]->get_running_sequences()[0]->get_position_ids_list();
                position_ids_shape = position_ids_elem[0].get_shape();
                if (position_ids_shape.size() == 3) {
                    position_ids_shape[2] = total_num_tokens;
                } else {
                    position_ids_shape = {total_num_tokens};
                }
            }
            position_ids = _get_or_resize_tensor(m_cached_position_ids, "position_ids", position_ids_shape, ov::element::i64);

            if (deepstack_context.have_deepstack_visual_inputs) {
                const ov::Shape deepstack_embeds_shape{
                    deepstack_context.deepstack_layers_num,
                    std::max(deepstack_context.total_scheduled_vision_tokens, size_t(1)),
                    hidden_size
                };
                deepstack_visual_embeds = _get_or_resize_tensor(m_cached_deepstack_visual_embeds, "deepstack_visual_embeds",
                    deepstack_embeds_shape, ov::element::f32);
                
                std::fill_n(deepstack_visual_embeds.data<float>(), deepstack_visual_embeds.get_size(), 0.0f);
                
                visual_pos_masks = _get_or_resize_tensor(m_cached_visual_pos_masks, "visual_pos_masks",
                    {1, total_num_tokens}, ov::element::boolean);

                visual_pos_masks_data = visual_pos_masks.data<bool>();
                std::fill_n(visual_pos_masks_data, total_num_tokens, false);
            }

            if (per_layer_inputs_context.has_per_layer_inputs) {
                // PA model expects [total_num_tokens, 1, num_hidden_layers, hidden_size] input shape
                per_layer_inputs = _get_or_resize_tensor(m_cached_per_layer_inputs, "per_layer_inputs",
                    {total_num_tokens, 1, per_layer_inputs_context.num_hidden_layers, per_layer_inputs_context.hidden_size},
                    ov::element::f32);
            }

            if (ngram_embeddings_context.has_ngram_embeddings) {
                // PA model expects [total_num_tokens, 1, num_layers, embed_dim] input shape
                ngram_embeddings = _get_or_resize_tensor(m_cached_ngram_embeddings, "ngram_embeddings",
                    {total_num_tokens, 1, ngram_embeddings_context.num_layers, ngram_embeddings_context.embed_dim},
                    ov::element::f32);
            }
        } else if (sequence_group_type == SequenceGroupType::TOKENS) {
            input_ids_data = input_ids.data<int64_t>();
            position_ids = _get_or_resize_tensor(m_cached_position_ids, "position_ids", {total_num_tokens}, ov::element::i64);
        }

        int64_t
            * position_ids_data = position_ids.data<int64_t>();

        int32_t
            * past_lens_data = past_lens.data<int32_t>(),
            * subsequence_begins_data = subsequence_begins.data<int32_t>(),
            * block_indices_begins_data = block_indices_begins.data<int32_t>(),
            * score_aggregation_window_data = score_aggregation_window.data<int32_t>();

        // sub-sequence data starts with 0
        subsequence_begins_data[0] = 0;
        block_indices_begins_data[0] = 0;

        bool matmul_gathering_is_available = false;
        size_t gathering_current_index = 0;
        std::vector<int64_t> gather_indices_values;
        try {
            std::ignore = m_request.get_tensor("sampled_tokens_indices");
            matmul_gathering_is_available = true;
        } catch (const ov::Exception&) {}

        size_t current_token_idx = 0;
        std::map<size_t, std::set<size_t>> seq_id_to_skipped_blocks_map;
        size_t position_ids_idx = 0;

        for (size_t i = 0; i < num_sequence_groups; ++i) {
            const size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i];
            SequenceGroup::Ptr sequence_group = sequence_groups[seq_group_id];
            std::vector<Sequence::Ptr> running_sequences = sequence_group->get_running_sequences();
            const size_t num_running_sequences = running_sequences.size();
            const size_t num_scheduled_tokens = sequence_group->get_num_scheduled_tokens();
            const size_t group_position_id = sequence_group->get_num_processed_tokens();
            const size_t prompt_len = sequence_group->get_prompt_len();

            // Next variables are only for sliced matmul case
            size_t output_seq_len = 0;
            const bool echo_output = sequence_group->get_sampling_parameters().echo;
            const bool sampling_is_required = sequence_group->requires_sampling();
            size_t tokens_to_sample_per_sequence = 1 + sequence_group->get_num_tokens_to_validate();

            if (sequence_group_type == SequenceGroupType::EMBEDDINGS 
                && deepstack_context.have_deepstack_visual_inputs
            ) {
                deepstack_context.fill_deepstack_visual_embeds(
                    deepstack_visual_embeds,
                    sequence_group,
                    i,
                    hidden_size,
                    num_running_sequences
                );
            }

            for (size_t seq_idx = 0; seq_idx < num_running_sequences; ++seq_idx) {
                output_seq_len = 0;
                Sequence::CPtr sequence = running_sequences[seq_idx];

                if (sequence_group_type == SequenceGroupType::EMBEDDINGS) {
                    // compute token_type_ids for current sequence
                    if (auto token_type_ids = sequence_group->get_token_type_ids()) {
                        have_token_type_ids = true;
                        OPENVINO_ASSERT(token_type_ids->size() >= prompt_len, "Token type IDs size is smaller than prompt_len");
                        for (size_t j = 0; j < num_scheduled_tokens; ++j) {
                            size_t pos = group_position_id + j;
                            token_type_ids_data[j] = (pos < prompt_len ? (*token_type_ids)[pos] : 0);
                        }
                    }

                    if (deepstack_context.have_deepstack_visual_inputs) {
                        // Fill visual_pos_masks_data
                        const auto& mask = sequence_group->get_visual_pos_masks();
                        for (size_t j = 0; j < num_scheduled_tokens; ++j) {
                            size_t pos = group_position_id + j;
                            visual_pos_masks_data[j] = (mask && pos < mask->size()) ? (*mask)[pos] : false;
                        }
                    }

                    if (per_layer_inputs_context.has_per_layer_inputs) {
                        per_layer_inputs_context.fill_per_layer_inputs(per_layer_inputs, sequence_group, sequence);
                    }

                    if (ngram_embeddings_context.has_ngram_embeddings) {
                        ngram_embeddings_context.fill_ngram_embeddings(ngram_embeddings, sequence_group, sequence);
                    }
                }

                if (hidden_state_exports[i] != HiddenStateExport::None) {
                    size_t start_token_idx = current_token_idx;
                    size_t sequence_length = num_scheduled_tokens;

                    SequenceKey key{sequence_group->get_request_id(), sequence->get_grouped_id()};
                    m_sequence_hidden_state_mapping[key] = HiddenStateRange{start_token_idx, sequence_length};
                } else if (running_sequences[seq_idx]->get_hidden_state()) {
                    // A view of an earlier forward's output would show rows the next inference overwrites.
                    running_sequences[seq_idx]->update_hidden_state(ov::Tensor());
                }
                if (_is_hs_import()) {
                    auto it = m_initial_hidden_states.find(sequence_group->get_request_id());
                    OPENVINO_ASSERT(it != m_initial_hidden_states.end() && it->second &&
                                        it->second.get_size() > 0,
                                    "Missing initial hidden state for draft model inference.");
                    const auto& stored_hidden_state = it->second;
                    auto stored_shape = stored_hidden_state.get_shape();
                    OPENVINO_ASSERT(stored_shape.size() > 0, "Unexpected hidden state shape for draft model inference.");
                    size_t stored_seq_len = stored_shape[0];
                    size_t stored_hidden_size = stored_shape[stored_shape.size() - 1];

                    OPENVINO_ASSERT(stored_hidden_size == hidden_state_size,
                                    "Hidden-state import: hidden size mismatch. request_id=",
                                    sequence_group->get_request_id(),
                                    ", grouped_id=", sequence->get_grouped_id(),
                                    ", stored_hidden_size=", stored_hidden_size,
                                    ", expected_hidden_size=", hidden_state_size);
                    OPENVINO_ASSERT(stored_seq_len == num_scheduled_tokens,
                                    "Hidden-state import: seq len mismatch. request_id=",
                                    sequence_group->get_request_id(),
                                    ", grouped_id=", sequence->get_grouped_id(),
                                    ", stored_seq_len=", stored_seq_len,
                                    ", num_scheduled_tokens=", num_scheduled_tokens);

                    // fill the draft model hidden state input with the target hidden state
                    _copy_roi_between_tensors(stored_hidden_state, 0, stored_seq_len, hidden_state_input, current_token_idx);
                } else if (_is_hs_internal()) {
                    // fill hidden_state_data with m_hidden_states
                    if (hidden_state_data) {
                        OPENVINO_ASSERT(num_scheduled_tokens == 1,
                                        "Unexpected num_scheduled_tokens in speculative hidden-state drafting stage.");
                        std::memset(hidden_state_data + current_token_idx * hidden_state_size,
                                    0,
                                    num_scheduled_tokens * hidden_state_size * sizeof(float));
                        auto hidden_state = running_sequences[seq_idx]->get_hidden_state();
                        if (hidden_state && hidden_state.get_size() > 0) {
                            auto shape = hidden_state.get_shape();
                            if (shape.size() >= 2 && shape[shape.size() - 1] == hidden_state_size) {
                                size_t seq_len = shape[0];
                                size_t copy_length = std::min(seq_len, num_scheduled_tokens);

                                size_t src_start_idx = seq_len >= copy_length ? seq_len - copy_length : 0;
                                auto target_shape = ov::Shape{num_scheduled_tokens, 1, hidden_state_size};
                                ov::Tensor target_base(ov::element::f32, target_shape, hidden_state_data + current_token_idx * hidden_state_size);
                                _copy_roi_between_tensors(hidden_state, src_start_idx, copy_length, target_base, 0);
                            }
                        }
                    }
                } else if (m_dflash_draft) {
                    tokens_to_sample_per_sequence = _fill_dflash_draft_rows(sequence_group->get_request_id(),
                                                                            num_scheduled_tokens,
                                                                            current_token_idx,
                                                                            hidden_state_input,
                                                                            dflash_token_type_ids_data + current_token_idx);
                }
                for (size_t token_id = 0, position_id = group_position_id; token_id < num_scheduled_tokens; ++token_id, ++position_id, ++gathering_current_index) {
                    // compute token for current sequence
                    if (sequence_group_type == SequenceGroupType::TOKENS) {
                        input_ids_data[token_id] = position_id < prompt_len ?
                            sequence_group->get_prompt_ids()[position_id] :
                            sequence->get_generated_ids()[position_id - prompt_len];
                        // Tree position IDs represent the depth/layer of each candidate token in the speculative decoding tree.
                        // Example: [0, 1, 1, 2, 2, 2, 2] indicates:
                        //   - token[0] is the root at tree layer 0
                        //   - tokens[1-2] are direct children at tree layer 1 (branching from root)
                        //   - tokens[3-6] are grandchildren at tree layer 2 (branching from layer 1 nodes)
                        // These IDs compute relative position offsets for parallel evaluation in tree-based speculative decoding (e.g., EAGLE).
                        const auto& tree_pos_ids = sequence->get_tree_metadata().tree_position_ids;
                        if (_is_hs_export_only() && !tree_pos_ids.empty()) {
                            OPENVINO_ASSERT(num_scheduled_tokens <= tree_pos_ids.size(),
                                           "num_scheduled_tokens (", num_scheduled_tokens,
                                           ") exceeds tree_position_ids.size() (", tree_pos_ids.size(),
                                           "); position_ids_idx=", position_ids_idx,
                                           ", seq_id=", sequence->get_id());
                            int64_t tree_pos_id = tree_pos_ids[token_id];
                            OPENVINO_ASSERT(tree_pos_id >= 0,
                                            "tree_position_ids[", token_id, "] must be non-negative, got ", tree_pos_id,
                                            "; position_ids_idx=", position_ids_idx,
                                            ", seq_id=", sequence->get_id());
                            position_ids_data[position_ids_idx] = static_cast<int64_t>(group_position_id) + tree_pos_id;
                        } else {
                            position_ids_data[position_ids_idx] = position_id;
                        }
                    } else if (sequence_group_type == SequenceGroupType::EMBEDDINGS) {
                        const auto& generated_embeds = sequence->get_generated_ids_embeds();
                        const float* src = position_id < prompt_len ? sequence_group->get_input_embeds()[position_id].data() :  generated_embeds[position_id - prompt_len].data();
                        std::copy_n(src, hidden_size, inputs_embeds_data + token_id * hidden_size);
                        if (m_mtp_draft_positions) {
                            position_ids_data[position_ids_idx] = position_id;
                        } else {
                            const auto& tree_pos_ids = sequence->get_tree_metadata().tree_position_ids;
                            const auto& position_ids_list = sequence->get_position_ids_list();
                            size_t effective_position_id = position_id;
                            if (_is_hs_export_only() && !tree_pos_ids.empty()) {
                                OPENVINO_ASSERT(num_scheduled_tokens <= tree_pos_ids.size(),
                                               "num_scheduled_tokens (", num_scheduled_tokens,
                                               ") exceeds tree_position_ids.size() (", tree_pos_ids.size(),
                                               "); position_ids_idx=", position_ids_idx,
                                               ", seq_id=", sequence->get_id());
                                int64_t tree_pos_id = tree_pos_ids[token_id];
                                OPENVINO_ASSERT(tree_pos_id >= 0,
                                                "tree_position_ids[", token_id, "] must be non-negative, got ", tree_pos_id,
                                                "; position_ids_idx=", position_ids_idx,
                                                ", seq_id=", sequence->get_id());
                                effective_position_id = group_position_id + static_cast<size_t>(tree_pos_id);
                                OPENVINO_ASSERT(effective_position_id < position_ids_list.size(),
                                                "effective_position_id (", effective_position_id,
                                                ") is out of range for position_ids_list (size=", position_ids_list.size(),
                                                "); position_ids_idx=", position_ids_idx,
                                                ", seq_id=", sequence->get_id());
                            }
                            const auto& position_ids_elem = position_ids_list[effective_position_id];
                            const auto [begin, end] = Sequence::get_position_ids_elem_coordinates(position_ids_elem.get_shape(), position_ids_idx, false);

                            ov::Tensor dst_roi(position_ids, begin, end);
                            position_ids_elem.copy_to(dst_roi);
                        }
                    } else {
                        OPENVINO_THROW("Unknown model inputs type.");
                    }

                    // Check if token gathering is required for the entire sequence group
                    if (matmul_gathering_is_available && (sampling_is_required || echo_output)) {
                        // Determine if the current token should be gathered
                        if (echo_output ||
                            // Skip gathering for prompt tokens
                            group_position_id + token_id >= prompt_len - 1 &&
                            // Gather only the last scheduled token or 1 + num_tokens_to_validate tokens for SD
                            // In SD, tokens_to_sample_per_sequence may exceed num_scheduled_tokens
                            token_id + tokens_to_sample_per_sequence >= num_scheduled_tokens) {
                            gather_indices_values.push_back(gathering_current_index);
                            output_seq_len++;
                        }
                    }
                    position_ids_idx++;
                }

                const auto& kv_blocks = scheduler_output.get_kv_block_tables(sequence->get_id());
                const size_t num_blocks = kv_blocks[0].size();
                const size_t expected_kv_cache_size = sequence_group->get_num_processed_tokens() - sequence_group->get_num_evicted_tokens();
                size_t num_past_blocks_to_ignore = 0;

                if (scheduler_output.get_kv_paged_attention_global_data().apply_sparse_attention_mask) {
                    const auto& skipped_blocks = scheduler_output.get_sparse_attention_skipped_logical_blocks(sequence->get_id());
                    if (!skipped_blocks.empty()) {
                        seq_id_to_skipped_blocks_map[sequence->get_id()] = skipped_blocks;
                        num_past_blocks_to_ignore = skipped_blocks.size();
                    }
                }

                OPENVINO_ASSERT(num_blocks >= num_past_blocks_to_ignore);
                size_t num_blocks_utilized = num_blocks - num_past_blocks_to_ignore;

                past_lens_data[0] = expected_kv_cache_size - num_past_blocks_to_ignore * m_block_size;

                subsequence_begins_data[1] = subsequence_begins_data[0] + num_scheduled_tokens;

                block_indices_begins_data[1] = block_indices_begins_data[0] + num_blocks_utilized;

                // apply strides to shift to a next sequence
                if (sequence_group_type == SequenceGroupType::TOKENS) {
                    input_ids_data += num_scheduled_tokens;
                } else if (sequence_group_type == SequenceGroupType::EMBEDDINGS) {
                    inputs_embeds_data += num_scheduled_tokens * hidden_size;

                    if (have_token_type_ids)
                        token_type_ids_data += num_scheduled_tokens;
                    
                    if (deepstack_context.have_deepstack_visual_inputs) {
                        visual_pos_masks_data += num_scheduled_tokens;
                    }
                }

                if (m_is_aggregate_attention_scores) {
                    size_t seq_id = sequence->get_id();
                    if (scheduler_output.has_score_aggregation_window(seq_id)) {
                        *score_aggregation_window_data = scheduler_output.get_score_aggregation_window(seq_id); // the prompt has reached the SnapKV window, either fully or partially
                    }
                    else {
                        // either the prompt has not reached the SnapKV window yet (in which case we will disregard the scores anyway),
                        // or the sequence is in the generation stage already
                        *score_aggregation_window_data = 1;
                    }
                }
                current_token_idx += num_scheduled_tokens;
                past_lens_data += 1;
                subsequence_begins_data += 1;
                block_indices_begins_data += 1;
                score_aggregation_window_data += 1;
            }
            sequence_group->set_output_seq_len(matmul_gathering_is_available ? output_seq_len : num_scheduled_tokens);
        }
        
        // Note: A ireq will pre-allocate a USM for each model's input. For tensor optimization, we cache pre-allocated USM gotten from a ireq for these tensors.
        // Since these tensors(except score_aggregation_window) are gotten from a ireq, there's no need to set them again.
        // Score_aggregation_window might be not managed through the cached tensor system in some case as it is created unconditionally, and need to be set to a ireq.
        // To align these tensors' behavior, set each tensor when it is not cached.

        if (sequence_group_type == SequenceGroupType::TOKENS && !m_cached_input_ids) {
            m_request.set_tensor("input_ids", input_ids);
        }
        else if (sequence_group_type == SequenceGroupType::EMBEDDINGS) {
            if (!m_cached_inputs_embeds) {
                m_request.set_tensor("inputs_embeds", inputs_embeds);
            }
            if (have_token_type_ids && !m_cached_token_type_ids) {
                m_request.set_tensor("token_type_ids", token_type_ids);
            }
            
            if (deepstack_context.have_deepstack_visual_inputs) {
                if (!m_cached_deepstack_visual_embeds) {
                    m_request.set_tensor("deepstack_visual_embeds", deepstack_visual_embeds);
                }

                if (!m_cached_visual_pos_masks) {
                    m_request.set_tensor("visual_pos_masks", visual_pos_masks);
                }
            }

            if (per_layer_inputs_context.has_per_layer_inputs && !m_cached_per_layer_inputs) {
                m_request.set_tensor("per_layer_inputs", per_layer_inputs);
            }

            if (ngram_embeddings_context.has_ngram_embeddings && !m_cached_ngram_embeddings) {
                m_request.set_tensor("ngram_embeddings", ngram_embeddings);
            }
        }
        if (hidden_state_input && hidden_state_input.get_size() > 0) {
            m_request.set_tensor("hidden_states", hidden_state_input);
        }
        if (_is_hs_export_only() && m_has_qq_bias_input) {
            _set_query_to_query_tensors(sequence_groups, scheduler_output);
        }
        if (position_ids.get_shape().size() == 3 && position_ids.get_shape()[1] == 1) {
            // M-RoPE: squeeze pseudo-batch dim [N, 1, total_token_num] -> [N, total_token_num]
            // Validate that N is within expected range (3 for Qwen2/2.5/3-VL, 4 for Qwen3-Omni)
            const auto& position_ids_shape = position_ids.get_shape();
            OPENVINO_ASSERT(position_ids_shape[0] >= 3 && position_ids_shape[0] <= 4,
                            "M-RoPE position_ids first dimension must be 3 or 4, got ", position_ids_shape[0]);
            position_ids.set_shape({position_ids_shape[0], position_ids_shape[2]});
        }
        // typical LLM parameters
        if (!m_cached_position_ids) {
            m_request.set_tensor("position_ids", position_ids);
        }
        // PA specific parameters
        if (!m_cached_past_lens) {
            m_request.set_tensor("past_lens", past_lens);
        }
        if (!m_cached_subsequence_begins) {
            m_request.set_tensor("subsequence_begins", subsequence_begins);
        }

        _set_block_indices(sequence_groups, scheduler_output, seq_id_to_skipped_blocks_map);

        if (!m_cached_block_indices_begins) {
            m_request.set_tensor("block_indices_begins", block_indices_begins);
        }
        if (!m_cached_max_context_len) {
            m_request.set_tensor("max_context_len", max_context_len);
        }
        if (m_is_use_rotation_inputs) {
            m_request.set_tensor("model_rotation_trig_lut", m_cache_rotation_trig_lut);
            _set_cache_rotation_coefficients(sequence_groups, scheduler_output);
        }

        if (m_is_use_xattention_inputs) {
            _set_xattention_tensors(sequence_groups, scheduler_output, batch_size_in_sequences);
        }

        if (m_is_use_adaptive_rkv) {
            _set_adaptive_rkv_tensors(sequence_groups, scheduler_output, batch_size_in_sequences);
        }

        if (!m_linear_attention_paging_groups.empty() && scheduler_output.has_linear_attention_paging_data()) {
            _set_linear_attention_inputs(sequence_groups, scheduler_output, batch_size_in_sequences);
        }

        if (matmul_gathering_is_available) {
            // use pre-allocated tensor for gather_indices as well
            ov::Tensor gather_indices = m_request.get_tensor("sampled_tokens_indices");
            gather_indices.set_shape({gather_indices_values.size()});
            std::memcpy(gather_indices.data(), gather_indices_values.data(), gather_indices_values.size() * sizeof(int64_t));
        }

        if (m_is_aggregate_attention_scores && !m_cached_score_aggregation_window) {
            m_request.set_tensor("score_aggregation_window", score_aggregation_window);
        }

        {
            static ManualTimer timer("pure generate inference");
            timer.start();
            m_request.infer();
            timer.end();
        }

        if (m_collect_attention_scores) {
            _collect_attention_scores(sequence_groups, scheduler_output);
        }

        if (m_is_use_adaptive_rkv) {
            _collect_adaptive_rkv_block_diversities(sequence_groups, scheduler_output);
        }

        _reset_cache_rotation_coefficients();

        if (any_hidden_state_export) {
            m_hidden_states = m_request.get_tensor(_hidden_states_output_name());

            // Capture intermediate hidden states if available (Qwen3-Omni talker support)
            if (m_has_intermediate_hidden_states_output) {
                m_intermediate_hidden_states = m_request.get_tensor("intermediate_hidden_states");
            }

            for (size_t i = 0; i < num_sequence_groups; ++i) {
                if (hidden_state_exports[i] == HiddenStateExport::None) {
                    continue;
                }
                size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i];
                SequenceGroup::Ptr sequence_group = sequence_groups[seq_group_id];
                std::vector<Sequence::Ptr> running_sequences = sequence_group->get_running_sequences();
                for (size_t seq_idx = 0; seq_idx < running_sequences.size(); ++seq_idx) {
                    Sequence::Ptr sequence = running_sequences[seq_idx];
                    sequence->update_hidden_state(
                        _get_hidden_state(sequence_group->get_request_id(), sequence->get_grouped_id()),
                        sequence_group->get_num_processed_tokens());
                    if (hidden_state_exports[i] == HiddenStateExport::Accumulate) {
                        auto ihs = _get_intermediate_hidden_state(sequence_group->get_request_id(), sequence->get_grouped_id());
                        if (ihs.get_size() == 0) {
                            continue;
                        }
                        auto ihs_shape = ihs.get_shape();
                        size_t num_tokens = ihs_shape.at(0);
                        // The sampler has not advanced the processed count yet, so it is the position
                        // of the first token in this slice.
                        const size_t first_position = sequence_group->get_num_processed_tokens();
                        if (num_tokens > 1) {
                            // Prefill: slice the batch tensor into per-token tensors so that
                            // the accumulated vector is indexed by absolute token position.
                            for (size_t t = 0; t < num_tokens; ++t) {
                                const auto [start_coord, end_coord] = ov::genai::utils::make_roi(ihs_shape, 0, t, t + 1);
                                ov::Tensor token_hs(ihs, start_coord, end_coord);
                                sequence->set_intermediate_hidden_state(first_position + t, token_hs);
                                // A dropped row (cap or gap) drops every later position too.
                                if (sequence->get_all_intermediate_hidden_states().size() <= first_position + t) {
                                    break;
                                }
                            }
                        } else {
                            sequence->set_intermediate_hidden_state(first_position, ihs);
                        }
                    }
                }
            }
        }
        // return logits
        return m_request.get_tensor("logits");
    }

    /**
     * @brief Stores a ready-made input embedding [1, 1, hidden_size] for the last generated token of sequence, so
     * append_embeddings() does not embed that token id. Used when the next input is not the embedding of a token,
     * e.g. an LFM3-Omni speech frame.
     * @param position_ids Optional position ids of the token, copied; computed by the inputs embedder when absent.
     */
    void append_generated_embedding(const SequenceGroup::Ptr& sequence_group,
                                    const Sequence::Ptr& sequence,
                                    const ov::Tensor& embedding,
                                    const std::optional<ov::Tensor>& position_ids = std::nullopt) {
        const size_t token_idx = sequence->get_generated_ids_embeds().size();
        OPENVINO_ASSERT(token_idx + 1 == sequence->get_generated_len(),
                        "A generated embedding can only be set for the last generated token");
        const auto& embedding_shape = embedding.get_shape();
        const size_t hidden_size = sequence_group->get_hidden_size();
        OPENVINO_ASSERT(embedding_shape.size() == 3 && embedding_shape[0] == 1 && embedding_shape[1] == 1 &&
                            embedding_shape[2] == hidden_size,
                        "A generated embedding must have shape [1, 1, ",
                        hidden_size,
                        "], got ",
                        embedding_shape);
        if (position_ids) {
            const auto shape = position_ids->get_shape();
            OPENVINO_ASSERT(shape.size() == 2 || shape.size() == 3,
                            "Position ids of a generated embedding must be [1, 1] or [3, 1, 1], got rank ",
                            shape.size());
            // The last dimension is the token dimension that append_position_ids() splits on.
            OPENVINO_ASSERT(shape.back() == 1,
                            "Position ids of a generated embedding must cover one token, got ",
                            shape.back());
            // The caller may reuse its tensor for the next step, while the sequence replays these ids after preemption.
            ov::Tensor position_ids_copy(position_ids->get_element_type(), shape);
            position_ids->copy_to(position_ids_copy);
            sequence->append_position_ids(position_ids_copy);
        } else {
            const size_t position_id = token_idx + sequence_group->get_prompt_len();
            sequence->append_position_ids(
                m_inputs_embedder->get_generation_phase_position_ids(1, position_id, sequence->get_rope_delta()).first);
        }
        sequence->append_generated_ids_embeds(embedding);
    }

    bool _has_missing_generated_embeddings(const std::vector<SequenceGroup::Ptr>& sequence_groups,
                                           const ContinuousBatchingScheduler::Output& scheduler_output) const {
        for (size_t seq_group_id : scheduler_output.m_scheduled_sequence_groups_ids) {
            const SequenceGroup::CPtr sequence_group = sequence_groups[seq_group_id];
            for (const auto& seq : sequence_group->get_running_sequences()) {
                if (seq->get_generated_len() > seq->get_generated_ids_embeds().size()) {
                    return true;
                }
            }
        }
        return false;
    }

    void append_embeddings(const std::vector<SequenceGroup::Ptr> & sequence_groups, const ContinuousBatchingScheduler::Output& scheduler_output) {
        size_t num_sequence_groups = scheduler_output.m_scheduled_sequence_groups_ids.size();
        size_t num_generated_ids_without_embeddings = 0;
        OPENVINO_ASSERT(sequence_groups.size() > 0);

        // compute aggregated values
        for (size_t i = 0; i < num_sequence_groups; ++i) {
            size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i];
            SequenceGroup::CPtr sequence_group = sequence_groups[seq_group_id];
            size_t num_sequences = sequence_group->num_running_seqs();
            OPENVINO_ASSERT(sequence_group->get_sequence_group_type() == SequenceGroupType::EMBEDDINGS);
            for (auto seq: sequence_group->get_running_sequences()) {
                num_generated_ids_without_embeddings += seq->get_generated_len() - seq->get_generated_ids_embeds().size();
            }
        }
        size_t hidden_size = sequence_groups[0]->get_hidden_size();

        ov::Tensor generated_ids_embeds;
        float *generated_ids_embeds_data = nullptr;

        ov::Tensor generated_ids = ov::Tensor(ov::element::i64, {1, num_generated_ids_without_embeddings});

        int64_t *generated_ids_data = generated_ids.data<int64_t>();
        size_t pos = 0;
        for (size_t i = 0; i < num_sequence_groups; ++i) {
            size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i];
            SequenceGroup::Ptr sequence_group = sequence_groups[seq_group_id];
            for (auto seq: sequence_group->get_running_sequences()) {
                const auto& generated_ids = seq->get_generated_ids();
                for (size_t token_idx = seq->get_generated_ids_embeds().size(); token_idx < generated_ids.size(); token_idx++) {
                    generated_ids_data[pos] = generated_ids[token_idx];
                    pos++;

                    size_t position_id = token_idx + sequence_group->get_prompt_len();
                    auto new_position_ids = m_inputs_embedder->get_generation_phase_position_ids(1, position_id, seq->get_rope_delta()).first;
                    seq->append_position_ids(new_position_ids);
                }
            }
        }
        if (pos > 0) {
            CircularBufferQueueElementGuard<EmbeddingsRequest> embeddings_request_guard(m_embedding->get_request_queue().get());
            EmbeddingsRequest& req = embeddings_request_guard.get();
            generated_ids_embeds = m_embedding->infer(req, generated_ids);
            generated_ids_embeds_data = generated_ids_embeds.data<float>();
            size_t embeds_pos = 0;
            for (size_t i = 0; i < num_sequence_groups; ++i) {
                size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i];
                SequenceGroup::Ptr sequence_group = sequence_groups[seq_group_id];
                for (auto seq: sequence_group->get_running_sequences()) {
                    auto generated_ids = seq->get_generated_ids();
                    size_t new_embeds_count = seq->get_generated_len() - seq->get_generated_ids_embeds().size();
                    ov::Coordinate start{0, embeds_pos, 0};
                    ov::Coordinate end{1, embeds_pos + new_embeds_count, hidden_size};
                    ov::Tensor embedding(generated_ids_embeds, start, end);
                    seq->append_generated_ids_embeds(embedding);
                    embeds_pos += new_embeds_count;
                }
            }
        }
    }

private:
    ov::Tensor m_hidden_states;
    ov::Tensor m_intermediate_hidden_states;
    // Whether model has "hidden_states" vs "last_hidden_state" output name
    bool m_has_hidden_states_output = false;
    bool m_has_last_hidden_state_output = false;
    // Export "hidden_states" even without "intermediate_hidden_states" (set by a step hook).
    bool m_use_hidden_states_output = false;
    // Whether model has intermediate_hidden_states output (e.g., Qwen3-Omni)
    bool m_has_intermediate_hidden_states_output = false;
    // Whether model has next_hidden_states output (e.g., Qwen4Exp MTP draft)
    bool m_has_next_hidden_states_output = false;
    // Width of the hidden_states input, used instead of the token embeddings width with next_hidden_states
    size_t m_hidden_state_input_size = 0;
    // Whether position_ids input takes M-RoPE positions [N, total_num_tokens]
    bool m_has_mrope_position_ids = false;
    // Whether model has the Eagle3 "qq_bias_begins" input (tree-decoding query-to-query bias).
    // Guards _set_query_to_query_tensors so the HS_EXPORT flag does not bind an Eagle3-only tensor
    // on models without qq_bias_begins.
    bool m_has_qq_bias_input = false;

    bool m_dflash_draft = false;
    size_t m_dflash_candidate_position_offset = 1;
    size_t m_dflash_hidden_state_size = 0;

    // Fills the rows of one DFlash draft window starting at `first_row`: the request's stored target hidden
    // states go to the leading rows (token type 0) and the rest is the block (token type 1, hidden state
    // left zero). `token_type_ids_data` points at the window's first row. Returns the number of block rows
    // after the first `candidate_position_offset` ones; they are the window's last rows, so the gather keeps
    // them, and a window cut before them has none.
    size_t _fill_dflash_draft_rows(uint64_t request_id,
                                   size_t num_scheduled_tokens,
                                   size_t first_row,
                                   const ov::Tensor& hidden_state_input,
                                   int64_t* token_type_ids_data) {
        const auto it = m_initial_hidden_states.find(request_id);
        const ov::Tensor target_hidden_states = it != m_initial_hidden_states.end() ? it->second : ov::Tensor{};
        const size_t num_target_rows = target_hidden_states ? target_hidden_states.get_shape()[0] : 0;
        const size_t context_rows = std::min(num_scheduled_tokens, num_target_rows);
        const size_t block_rows = num_scheduled_tokens - context_rows;

        std::fill_n(token_type_ids_data, context_rows, 0);
        std::fill_n(token_type_ids_data + context_rows, block_rows, 1);
        if (context_rows > 0) {
            _copy_roi_between_tensors(target_hidden_states, 0, context_rows, hidden_state_input, first_row);
        }
        const size_t first_candidate = context_rows + m_dflash_candidate_position_offset;
        return num_scheduled_tokens > first_candidate ? num_scheduled_tokens - first_candidate : 0;
    }

    // Hidden state flags and helpers
    bool _is_hs_export()   const { return m_hidden_state_flags & HS_EXPORT; }
    bool _is_hs_import()   const { return m_hidden_state_flags & HS_IMPORT; }
    bool _is_hs_internal() const { return m_hidden_state_flags & HS_INTERNAL; }
    bool _is_hs_export_only() const {
        return (m_hidden_state_flags & (HS_EXPORT | HS_IMPORT | HS_INTERNAL)) == HS_EXPORT;
    }
    // "hidden_states" only with "intermediate_hidden_states" (Qwen3-Omni) or when a step hook asked for it, then
    // "next_hidden_states" (Qwen4Exp MTP draft), then "last_hidden_state"; nullptr when the model has none of them.
    const char* _hidden_states_output_name() const {
        if (m_has_hidden_states_output && (m_has_intermediate_hidden_states_output || m_use_hidden_states_output)) {
            return "hidden_states";
        }
        if (m_has_next_hidden_states_output) {
            return "next_hidden_states";
        }
        return m_has_last_hidden_state_output ? "last_hidden_state" : nullptr;
    }

    // Assumes only speculative pipelines set HS_EXPORT. Their runners get the policy too, so std::max still lets
    // a return_omni_outputs request Accumulate there.
    HiddenStateExport _hidden_state_export_of(const SequenceGroup& sequence_group) const {
        const HiddenStateExport by_flag = _is_hs_export() ? HiddenStateExport::Window : HiddenStateExport::None;
        return m_hidden_state_export_policy ? std::max(by_flag, m_hidden_state_export_policy(sequence_group)) : by_flag;
    }

    /**
     * @brief Prepares query-to-query bias tensors for Eagle3 tree decoding.
     *
     * Fills two model inputs:
     * - `qq_bias_begins`: prefix sums of flattened tree-mask lengths for scheduled sequence groups.
     * - `qq_bias`: flattened tree-mask data for scheduled groups that are in tree-decoding stage
     *   after the prompt has been fully processed.
     *
     * @param sequence_groups Full list of sequence groups; entries are accessed by scheduler IDs.
     * @param scheduler_output ContinuousBatchingScheduler result with ordered `m_scheduled_sequence_groups_ids`.
     */
    void _set_query_to_query_tensors(const std::vector<SequenceGroup::Ptr>& sequence_groups,
                                     const ContinuousBatchingScheduler::Output& scheduler_output) {
        static constexpr const char* k_qq_bias_name = "qq_bias";
        static constexpr const char* k_qq_bias_begins_name = "qq_bias_begins";

        const std::vector<uint64_t>& scheduled_ids = scheduler_output.m_scheduled_sequence_groups_ids;
        const size_t num_sequence_groups = scheduled_ids.size();

        size_t cumulative_mask_length = 0;
        ov::Tensor qq_bias_begin_tensor = m_request.get_tensor(k_qq_bias_begins_name);
        qq_bias_begin_tensor.set_shape({num_sequence_groups + 1});
        int32_t* qq_bias_begin_data = qq_bias_begin_tensor.data<int32_t>();
        qq_bias_begin_data[0] = 0;

        for (size_t i = 0; i < num_sequence_groups; ++i) {
            const size_t seq_group_id = scheduled_ids[i];
            SequenceGroup::CPtr sequence_group = sequence_groups[seq_group_id];
            OPENVINO_ASSERT(sequence_group->num_running_seqs() == 1, "only support 1 running sequence in eagle3 mode");

            // only count speculated tokens after the prompt for qq bias
            const size_t num_processed_tokens = sequence_group->get_num_processed_tokens();
            const auto& tree_mask = sequence_group->get_running_sequences()[0]->get_tree_metadata().tree_mask;
            const bool is_tree_decoding = !tree_mask.empty();
            if (is_tree_decoding && num_processed_tokens >= sequence_group->get_prompt_len()) {
                const size_t scheduled_tokens = sequence_group->get_num_scheduled_tokens();
                const size_t tree_mask_size = tree_mask.size();
                OPENVINO_ASSERT(scheduled_tokens == tree_mask_size,
                               "Scheduled tokens (", scheduled_tokens,
                               ") must match tree_mask size (", tree_mask_size, ")");
                cumulative_mask_length += tree_mask_size * tree_mask_size;
            }
            qq_bias_begin_data[i + 1] = static_cast<int32_t>(cumulative_mask_length);
        }

        if (cumulative_mask_length == 0) {
            // Keep qq_bias consistent with qq_bias_begins to avoid stale data from previous iterations.
            ov::Tensor qq_bias_tensor = m_request.get_tensor(k_qq_bias_name);
            qq_bias_tensor.set_shape({0});
            return;
        }

        ov::Tensor qq_bias_tensor = m_request.get_tensor(k_qq_bias_name);
        qq_bias_tensor.set_shape({cumulative_mask_length});
        uint8_t* tree_mask_data = qq_bias_tensor.data<uint8_t>();

        // fill in the tree mask tensor if speculative tokens exist
        for (size_t i = 0; i < num_sequence_groups; ++i) {
            const size_t seq_group_id = scheduled_ids[i];
            SequenceGroup::CPtr sequence_group = sequence_groups[seq_group_id];
            Sequence::CPtr sequence = sequence_group->get_running_sequences()[0];
            const auto& tree_mask = sequence->get_tree_metadata().tree_mask;
            const bool is_after_prompt = sequence_group->get_num_processed_tokens() >= sequence_group->get_prompt_len();
            if (tree_mask.empty() || !is_after_prompt) {
                continue;
            }

            const size_t tree_mask_rows = tree_mask.size();
            OPENVINO_ASSERT(tree_mask_rows > 0 && tree_mask_rows == tree_mask[0].size(),
                            "Eagle3 tree mask must be a non-empty square matrix. Got ",
                            tree_mask_rows, "x", tree_mask.empty() ? 0 : tree_mask[0].size());

            // Verify consistency with reservation phase
            const size_t scheduled_tokens = sequence_group->get_num_scheduled_tokens();
            OPENVINO_ASSERT(scheduled_tokens == tree_mask_rows,
                           "Scheduled tokens (", scheduled_tokens,
                           ") must match tree_mask dimensions (", tree_mask_rows, "x", tree_mask_rows, ")");

            const size_t offset = static_cast<size_t>(qq_bias_begin_data[i]);
            const size_t expected_end = offset + tree_mask_rows * tree_mask_rows;
            OPENVINO_ASSERT(expected_end <= cumulative_mask_length,
                           "Tree mask fill would overflow qq_bias tensor: offset=", offset,
                           ", mask_size=", tree_mask_rows, "x", tree_mask_rows,
                           ", cumulative_length=", cumulative_mask_length);

            for (size_t row = 0; row < tree_mask_rows; ++row) {
                OPENVINO_ASSERT(tree_mask[row].size() == tree_mask_rows,
                               "Row ", row, " has size ", tree_mask[row].size(),
                               " but expected ", tree_mask_rows);
                for (size_t col = 0; col < tree_mask_rows; ++col) {
                    tree_mask_data[offset + row * tree_mask_rows + col] = tree_mask[row][col];
                }
            }
        }
    }
    /// @brief Extract a per-sequence slice from a hidden states tensor using the sequence mapping.
    /// Returns an empty tensor if the tensor is empty or the sequence is not found.
    ov::Tensor _get_hidden_state_slice(const ov::Tensor& states_tensor,
                                       uint64_t request_id,
                                       uint64_t seq_grouped_id) const {
        if (states_tensor.get_size() == 0) {
            return ov::Tensor();
        }

        SequenceKey key{request_id, seq_grouped_id};
        const auto it = m_sequence_hidden_state_mapping.find(key);
        if (it == m_sequence_hidden_state_mapping.end()) {
            return ov::Tensor();
        }

        const size_t start_idx = it->second.start_token_idx;
        const size_t length = it->second.length;

        const auto shape = states_tensor.get_shape();
        OPENVINO_ASSERT(shape.size() >= 2, "Hidden states tensor rank is less than 2.");

        const auto [start_coord, end_coord] = ov::genai::utils::make_roi(shape, 0, start_idx, start_idx + length);
        return ov::Tensor(states_tensor, start_coord, end_coord);
    }

    ov::Tensor _get_hidden_state(uint64_t request_id, uint64_t seq_grouped_id) const {
        return _get_hidden_state_slice(m_hidden_states, request_id, seq_grouped_id);
    }

    /// @brief A sequence's hidden state is a view of the output of the forward that ran it, and the next inference
    /// writes that output again. A sequence that this forward does not schedule keeps a copy of its rows instead.
    void _preserve_hidden_states_of_unscheduled_sequences(
        const std::vector<SequenceGroup::Ptr>& sequence_groups,
        const ContinuousBatchingScheduler::Output& scheduler_output) const {
        if (!m_preserve_unscheduled_hidden_states || m_sequence_hidden_state_mapping.empty()) {
            return;
        }
        std::vector<bool> is_scheduled(sequence_groups.size(), false);
        for (size_t seq_group_id : scheduler_output.m_scheduled_sequence_groups_ids) {
            is_scheduled[seq_group_id] = true;
        }
        for (size_t seq_group_id = 0; seq_group_id < sequence_groups.size(); ++seq_group_id) {
            if (is_scheduled[seq_group_id]) {
                continue;
            }
            const SequenceGroup::Ptr& sequence_group = sequence_groups[seq_group_id];
            for (const auto& sequence : sequence_group->get_running_sequences()) {
                const SequenceKey key{sequence_group->get_request_id(), sequence->get_grouped_id()};
                const ov::Tensor view = sequence->get_hidden_state();
                if (!m_sequence_hidden_state_mapping.count(key) || !view) {
                    continue;
                }
                ov::Tensor rows(view.get_element_type(), view.get_shape());
                view.copy_to(rows);
                sequence->update_hidden_state(rows, sequence->get_hidden_state_first_position());
            }
        }
    }

    ov::Tensor _get_intermediate_hidden_state(uint64_t request_id, uint64_t seq_grouped_id) const {
        return _get_hidden_state_slice(m_intermediate_hidden_states, request_id, seq_grouped_id);
    }

    /**
     * @brief Prepares and returns a hidden state input tensor for the model.
     *
     * This function checks if hidden state input is required based on the internal flags.
     * If required, it determines the hidden size from the initial hidden states if not already provided.
     * It then creates and returns a tensor of shape [total_num_tokens, 1, hidden_size] initialized to zeros.
     *
     * @param total_num_tokens The total number of tokens for which the hidden state tensor is to be created.
     * @param hidden_size [in/out] The size of the hidden state. If set to 0, it will be inferred from the initial hidden states.
     * @return ov::Tensor The prepared hidden state tensor, or an empty tensor if not applicable.
     */
    ov::Tensor _prepare_hidden_state_input(size_t total_num_tokens,
                                           size_t& hidden_size /*in/out*/) {
        if (!(m_hidden_state_flags & (HS_IMPORT | HS_INTERNAL))) {
            return {};
        }

        if (hidden_size == 0) {
            for (const auto& kv : m_initial_hidden_states) {
                const auto& initial_hidden_states = kv.second;
                if (initial_hidden_states) {
                    auto hidden_states_shape = initial_hidden_states.get_shape();
                    OPENVINO_ASSERT(hidden_states_shape.size() >= 2,
                                    "Initial hidden states tensor rank is less than 2.");
                    hidden_size = hidden_states_shape.back();
                    break;
                }
            }
        }
        if (hidden_size == 0) {
            return {};
        }

        return _make_zeroed_hidden_state_input(total_num_tokens, hidden_size);
    }

    static ov::Tensor _make_zeroed_hidden_state_input(size_t total_num_tokens, size_t hidden_size) {
        ov::Tensor hs(ov::element::f32, {total_num_tokens, 1, hidden_size});
        std::memset(hs.data<float>(), 0, hs.get_byte_size());
        return hs;
    }

    // Common helper to copy a contiguous slice (first-dim range) from src to dst using ROI tensors.
    // src_start_idx: start index along src first dimension
    // copy_length: number of elements along first dim to copy
    // dst_base: destination base tensor (may be full buffer or a wrapper around a raw pointer)
    // dst_first_dim_start: start index in first dimension of dst_base where copy should be placed
    static void _copy_roi_between_tensors(const ov::Tensor& src,
                                         size_t src_start_idx,
                                         size_t copy_length,
                                         const ov::Tensor& dst_base,
                                         size_t dst_first_dim_start) {
        if (copy_length == 0) {
            return;
        }

        // prepare source ROI coords
        const auto src_shape = src.get_shape();
        OPENVINO_ASSERT(!src_shape.empty(), "source tensor rank is zero");
        auto [src_start, src_end] = ov::genai::utils::make_roi(src_shape, 0, src_start_idx, src_start_idx + copy_length);
        ov::Tensor src_roi(src, src_start, src_end);

        // prepare destination ROI coords
        const auto dst_shape = dst_base.get_shape();
        OPENVINO_ASSERT(!dst_shape.empty(), "destination tensor rank is zero");
        auto [tgt_start, tgt_end] = ov::genai::utils::make_roi(dst_shape, 0, dst_first_dim_start, dst_first_dim_start + copy_length);
        ov::Tensor tgt_roi(dst_base, tgt_start, tgt_end);

        // bulk copy
        src_roi.copy_to(tgt_roi);
    }

    ov::Tensor _get_or_resize_tensor(ov::Tensor& cached_tensor, 
                                   const std::string& tensor_name,
                                   const ov::Shape& required_shape,
                                   ov::element::Type element_type) {
       if (!cached_tensor) {
            // If cached tensor is not initialized, try to get the tensor from the m_request.
            try {
                cached_tensor = m_request.get_tensor(tensor_name);
            } catch (const ov::Exception&) {
                // Fall back to default construction methods when exception occurs.
                // For example, score_aggregation_window may not be used by a model but a Tensor is required for following operation.
                return ov::Tensor(element_type, required_shape);
            }
       }
       if (cached_tensor.get_shape() != required_shape) {
            try {
                cached_tensor.set_shape(required_shape);
            } catch (const ov::Exception& e) {
                OPENVINO_THROW("set_shape failed for tensor: ", tensor_name, ". Error: ", e.what());
            }
        }
        return cached_tensor;
    }

    // Fills indices for sequences in the order defined by scheduler_output
    void _fill_indices_from_block_tables(
        const std::vector<std::string>& dst_tensor_names,
        const std::vector<SequenceGroup::Ptr>& sequence_groups,
        const ContinuousBatchingScheduler::Output& scheduler_output,
        const std::vector<std::map<size_t, std::vector<size_t>>>& seq_id_to_select_logical_idx_maps) {
        OPENVINO_ASSERT(seq_id_to_select_logical_idx_maps.size() == dst_tensor_names.size() ||
                        (dst_tensor_names.size() == 1 && !m_use_per_layer_kv_block_indices) ||
                        seq_id_to_select_logical_idx_maps.empty());
        bool is_fill_all = seq_id_to_select_logical_idx_maps.empty();
        size_t num_sequence_groups = scheduler_output.m_scheduled_sequence_groups_ids.size();
        std::vector<size_t> filled_blocks_per_layer(dst_tensor_names.size(), 0);


        for (size_t layer_idx = 0; layer_idx < dst_tensor_names.size(); layer_idx++) {
            auto input_tensor = m_request.get_tensor(dst_tensor_names[layer_idx]);
            auto block_indices_data = input_tensor.data<int32_t>();
            for (size_t i = 0; i < num_sequence_groups; ++i) {
                size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i];
                SequenceGroup::CPtr sequence_group = sequence_groups[seq_group_id];
                std::vector<Sequence::CPtr> running_sequences = sequence_group->get_running_sequences();
                size_t num_running_sequences = running_sequences.size();

                for (size_t i = 0; i < num_running_sequences; ++i) {
                    Sequence::CPtr sequence = running_sequences[i];
                    size_t seq_id = sequence->get_id();

                    const auto& kv_blocks = scheduler_output.get_kv_block_tables(seq_id);

                    if (is_fill_all) {
                        const auto& block_table = kv_blocks[layer_idx];
                        const size_t num_blocks = block_table.size();
                        for (size_t block_id = 0; block_id < num_blocks; ++block_id) {
                            // In case no cache eviction is requested, all per-layer block tables are expected to be
                            // identical at all times
                            block_indices_data[block_id] = block_table[block_id]->get_index();
                        }
                        block_indices_data += num_blocks;
                        filled_blocks_per_layer[layer_idx] += num_blocks;
                    } else {
                        auto seq_id_to_select_logical_idx_map = seq_id_to_select_logical_idx_maps[layer_idx];
                        if (seq_id_to_select_logical_idx_map.find(seq_id) == seq_id_to_select_logical_idx_map.end()) {
                            continue;  // sequence not being present in layer-specific map means it should be skipped entirely
                        }

                        const auto& select_logical_idxs = seq_id_to_select_logical_idx_maps[layer_idx].at(seq_id);
                        const auto& block_table = kv_blocks[layer_idx];
                        size_t block_table_size = block_table.size();
                        for (size_t block_id = 0; block_id < select_logical_idxs.size(); ++block_id) {
                            size_t logical_block_idx = select_logical_idxs[block_id];
                            OPENVINO_ASSERT(logical_block_idx < block_table_size);
                            block_indices_data[block_id] = block_table[logical_block_idx]->get_index();
                        }
                        block_indices_data += select_logical_idxs.size();
                        filled_blocks_per_layer[layer_idx] += select_logical_idxs.size();
                    }
                }
            }
        }
        for (size_t layer_idx = 0; layer_idx < dst_tensor_names.size(); layer_idx++) {
            const auto& target_tensor_name = dst_tensor_names[layer_idx];
            size_t tensor_size = m_request.get_tensor(target_tensor_name).get_size();
            size_t last_filled_element_idx = filled_blocks_per_layer[layer_idx];
            OPENVINO_ASSERT(tensor_size == last_filled_element_idx, "did not fill tensor ", target_tensor_name, " completely, tensor size in elements ", tensor_size, ", last filled idx ", last_filled_element_idx);
        }
    }

    // Fills indices for sequences in the order defined by seq_id_to_select_logical_idx_maps
    // (i.e. ascending for an ordered map)
    void _fill_select_indices_from_block_tables(
        const std::vector<std::string>& dst_tensor_names,
        const ContinuousBatchingScheduler::Output& scheduler_output,
        const std::vector<std::map<size_t, std::vector<size_t>>>& seq_id_to_select_logical_idx_maps) {
        OPENVINO_ASSERT(seq_id_to_select_logical_idx_maps.size() == dst_tensor_names.size() ||
                        (dst_tensor_names.size() == 1 && !m_use_per_layer_kv_block_indices) ||
                        seq_id_to_select_logical_idx_maps.empty());
        std::vector<size_t> filled_blocks_per_layer(dst_tensor_names.size(), 0);

        for (size_t layer_idx = 0; layer_idx < dst_tensor_names.size(); layer_idx++) {
            auto input_tensor = m_request.get_tensor(dst_tensor_names[layer_idx]);
            auto block_indices_data = input_tensor.data<int32_t>();
            for (const auto& kv : seq_id_to_select_logical_idx_maps[layer_idx]) {
                size_t seq_id = kv.first;
                const auto& select_logical_idxs = kv.second;

                const auto& kv_blocks = scheduler_output.get_kv_block_tables(seq_id);
                const auto& block_table = kv_blocks[layer_idx];
                size_t block_table_size = block_table.size();
                for (size_t block_id = 0; block_id < select_logical_idxs.size(); ++block_id) {
                    size_t logical_block_idx = select_logical_idxs[block_id];
                    OPENVINO_ASSERT(logical_block_idx < block_table_size);
                    block_indices_data[block_id] = block_table[logical_block_idx]->get_index();
                }
                block_indices_data += select_logical_idxs.size();
                filled_blocks_per_layer[layer_idx] += select_logical_idxs.size();
            }
        }
        for (size_t layer_idx = 0; layer_idx < dst_tensor_names.size(); layer_idx++) {
            const auto& target_tensor_name = dst_tensor_names[layer_idx];
            size_t tensor_size = m_request.get_tensor(target_tensor_name).get_size();
            size_t last_filled_element_idx = filled_blocks_per_layer[layer_idx];
            OPENVINO_ASSERT(tensor_size == last_filled_element_idx, "did not fill tensor ", target_tensor_name, " completely, tensor size in elements ", tensor_size, ", last filled idx ", last_filled_element_idx);
        }
    }

    void _set_block_indices(const std::vector<SequenceGroup::Ptr>& sequence_groups,
                            const ContinuousBatchingScheduler::Output& scheduler_output,
                            const std::map<size_t, std::set<size_t>>& seq_id_to_skipped_blocks_map) {
        std::vector<std::string> tensor_names = {"block_indices"};

        size_t num_layers = 1;
        if (m_use_per_layer_kv_block_indices) {
            num_layers = m_num_decoder_layers;
            tensor_names.resize(m_num_decoder_layers);
            for (size_t i = 0; i < tensor_names.size(); i++) {
                tensor_names[i] = std::string("block_indices.") + std::to_string(i);
            }
        }


        std::vector<size_t> num_blocks_per_layer(num_layers);

        std::vector<std::map<size_t, std::vector<size_t>>> seq_id_to_select_logical_idx_map(m_num_decoder_layers);
        size_t num_sequence_groups = scheduler_output.m_scheduled_sequence_groups_ids.size();
        for (size_t layer_idx = 0; layer_idx < num_layers; layer_idx++) {
            for (size_t i = 0; i < num_sequence_groups; ++i) {
                size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i];
                SequenceGroup::CPtr sequence_group = sequence_groups[seq_group_id];
                std::vector<Sequence::CPtr> running_sequences = sequence_group->get_running_sequences();
                size_t num_running_sequences = running_sequences.size();
                for (size_t k = 0; k < num_running_sequences; ++k) {
                    Sequence::CPtr sequence = running_sequences[k];
                    size_t seq_id = sequence->get_id();
                    const auto& kv_blocks = scheduler_output.get_kv_block_tables(seq_id);
                    const auto& block_table = kv_blocks[layer_idx];
                    size_t num_blocks = block_table.size();
                    std::vector<size_t> remaining_logical_block_ids;
                    if (seq_id_to_skipped_blocks_map.find(seq_id) != seq_id_to_skipped_blocks_map.end()) {
                        const auto& skip_set = seq_id_to_skipped_blocks_map.at(seq_id);
                        OPENVINO_ASSERT(num_blocks >= skip_set.size());
                        remaining_logical_block_ids.reserve(num_blocks - skip_set.size());
                        for (size_t j = 0; j < num_blocks; j++) {
                            if (skip_set.find(j) == skip_set.end()) {
                                remaining_logical_block_ids.push_back(j);
                            }
                        }
                        seq_id_to_select_logical_idx_map[layer_idx][seq_id] = remaining_logical_block_ids;
                        num_blocks_per_layer[layer_idx] += remaining_logical_block_ids.size();
                    }
                    else
                    {
                        auto& vec = seq_id_to_select_logical_idx_map[layer_idx][seq_id];
                        vec.resize(num_blocks);
                        std::iota(vec.begin(), vec.end(), 0);
                        num_blocks_per_layer[layer_idx] += num_blocks;
                    }
                }

            }
        }

        for (size_t i = 0; i < num_layers; i++) {
            m_request.get_tensor(tensor_names[i]).set_shape({num_blocks_per_layer[i]});
        }

        _fill_indices_from_block_tables(tensor_names, sequence_groups, scheduler_output, seq_id_to_select_logical_idx_map);
    }

    void _set_cache_rotation_coefficients(const std::vector<SequenceGroup::Ptr>& sequence_groups,
                                          const ContinuousBatchingScheduler::Output& scheduler_output) {
        std::vector<std::string> rotation_indices_tensor_names(m_num_decoder_layers);
        for (size_t i = 0; i < m_num_decoder_layers; i++) {
            auto tensor_name = std::string("rotated_block_indices.") + std::to_string(i);
            rotation_indices_tensor_names[i] = tensor_name;
            size_t num_indices = 0;
            for (const auto& entry : m_rotated_block_logical_indices_per_sequence_for_each_layer[i]) {
                num_indices += entry.second.size();
            }
            auto rotated_block_indices_tensor = m_request.get_tensor(tensor_name);
            rotated_block_indices_tensor.set_shape({num_indices});
        }

        for (size_t i = 0; i < m_num_decoder_layers; i++) {
            auto tensor_name = std::string("rotation_deltas.") + std::to_string(i);
            m_request.set_tensor(tensor_name, m_cache_rotation_deltas_for_each_layer[i]);
        }


        // NB: the order of per-sequence index filling in the function below must be the same
        // as the order of `seq_id`s in which the "rotation_coefficients.N" inputs are filled
        // (i.e. ascending by seq_id values)
        _fill_select_indices_from_block_tables(rotation_indices_tensor_names,
                                               scheduler_output,
                                               m_rotated_block_logical_indices_per_sequence_for_each_layer);
    }

    void _reset_cache_rotation_coefficients() {
        m_cache_rotation_deltas_for_each_layer.clear();
        for (size_t i = 0; i < m_num_decoder_layers; i++) {
            m_cache_rotation_deltas_for_each_layer.push_back(ov::Tensor());
        }
    }

    void _collect_attention_scores(const std::vector<SequenceGroup::Ptr> & sequence_groups, const ContinuousBatchingScheduler::Output& scheduler_output) {
        m_last_attention_scores.clear();
        size_t num_sequence_groups = scheduler_output.m_scheduled_sequence_groups_ids.size();
        using IndexSpan = std::pair<size_t, size_t>;
        std::list<std::pair<size_t, IndexSpan>> running_sequence_group_ids_and_kvcache_spans;
        size_t offset = 0;
        for (size_t i = 0; i < num_sequence_groups; ++i) { size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i]; SequenceGroup::CPtr sequence_group = sequence_groups[seq_group_id]; std::vector<Sequence::CPtr> running_sequences = sequence_group->get_running_sequences();

            for (size_t seq_idx = 0; seq_idx < running_sequences.size(); ++seq_idx) {
                Sequence::CPtr sequence = running_sequences[seq_idx];
                size_t global_sequence_id = sequence->get_id();
                size_t subsequence_length = sequence_group->get_context_len() - sequence_group->get_num_evicted_tokens();
                if (scheduler_output.get_kv_paged_attention_global_data().apply_sparse_attention_mask) {
                    size_t num_past_blocks_to_discard = 0;
                    num_past_blocks_to_discard = scheduler_output.get_sparse_attention_skipped_logical_blocks(global_sequence_id).size();
                    subsequence_length -= num_past_blocks_to_discard * m_block_size;
                }

                IndexSpan span = {offset, offset + subsequence_length};
                offset += subsequence_length;


                bool is_prefill_finished = sequence_group->can_generate_tokens();
                bool has_snapkv_scores = scheduler_output.has_score_aggregation_window(global_sequence_id);
                if (is_prefill_finished || (!is_prefill_finished && has_snapkv_scores)) {
                    // During prompt phase, will only collect the scores for sequences that have been processed up to their SnapKV window size
                    // (this may happen across multiple scheduling iterations - assuming here that the code using the collected scores does simple aggregation
                    // such as addition and therefore does not need to know which part of the SnapKV window a given score vector belongs to).
                    //
                    // During generation phase, the scores may be either SnapKV-aggregated (if the phase included the very last part of the prompt) or
                    // not (regular non-aggregated single-token-position scores for the newly generated token), but this should also not matter to the simple aggregation
                    // code.
                    running_sequence_group_ids_and_kvcache_spans.emplace_back(global_sequence_id, span);
                }
            }
        }

        for (const auto& seq_id_and_score_span : running_sequence_group_ids_and_kvcache_spans) {
            auto attention_scores_across_decoder_layers_for_current_sequence = AttentionScoresForEachDecoderLayer(m_num_decoder_layers);
            size_t global_sequence_id = seq_id_and_score_span.first;
            IndexSpan span = seq_id_and_score_span.second;
            for (size_t decoder_layer_id = 0; decoder_layer_id < m_num_decoder_layers; decoder_layer_id++) {
                auto attention_score = m_request.get_tensor(get_paged_attention_score_output_for_decoder_layer(decoder_layer_id));
                auto scores_for_cache_of_current_sequence_group = ov::Tensor(attention_score, ov::Coordinate{span.first}, ov::Coordinate{span.second});
                auto copied_tensor = ov::Tensor(scores_for_cache_of_current_sequence_group.get_element_type(), ov::Shape{span.second - span.first});
                scores_for_cache_of_current_sequence_group.copy_to(copied_tensor);
                attention_scores_across_decoder_layers_for_current_sequence[decoder_layer_id] = scores_for_cache_of_current_sequence_group;
            }
            m_last_attention_scores[global_sequence_id] = attention_scores_across_decoder_layers_for_current_sequence;
        }
    }

    void _collect_adaptive_rkv_block_diversities(const std::vector<SequenceGroup::Ptr> & sequence_groups, const ContinuousBatchingScheduler::Output& scheduler_output) {
        m_last_block_diversities.clear();
        size_t num_sequence_groups = scheduler_output.m_scheduled_sequence_groups_ids.size();
        using IndexSpan = std::pair<size_t, size_t>;
        std::list<std::pair<size_t, IndexSpan>> running_seq_ids_and_kvcache_spans;
        size_t offset = 0;
        for (size_t i = 0; i < num_sequence_groups; ++i) {
            size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i];
            SequenceGroup::CPtr sequence_group = sequence_groups[seq_group_id];

            if (!sequence_group->can_generate_tokens()) {
                // As we only evict during generation phase, so will the similarity calculation will only be
                // scheduled after prefill is finished
                continue;
            }
            std::vector<Sequence::CPtr> running_sequences = sequence_group->get_running_sequences();

            for (size_t seq_idx = 0; seq_idx < running_sequences.size(); ++seq_idx) {
                Sequence::CPtr sequence = running_sequences[seq_idx];
                size_t global_sequence_id = sequence->get_id();
                if (!scheduler_output.has_adaptive_rkv_evictable_size(global_sequence_id)) {
                    // Adaptive R-KV diversity calculation was not scheduled for this sequence
                    continue;
                }

                // [eviction_size_in_tokens / block_size, eviction_size_in_tokens]
                size_t evictable_size = scheduler_output.get_adaptive_rkv_evictable_size(global_sequence_id);
                size_t num_diversity_values_calculated = evictable_size * evictable_size / m_block_size;
                IndexSpan span = {offset, offset + num_diversity_values_calculated};
                offset += num_diversity_values_calculated;
                running_seq_ids_and_kvcache_spans.emplace_back(global_sequence_id, span);
            }
        }

        for (const auto& seq_id_and_score_span : running_seq_ids_and_kvcache_spans) {
            auto block_diversities_across_decoder_layers_for_current_sequence = BlockDiversityForEachDecoderLayer(m_num_decoder_layers);
            size_t global_sequence_id = seq_id_and_score_span.first;
            IndexSpan span = seq_id_and_score_span.second;
            for (size_t decoder_layer_id = 0; decoder_layer_id < m_num_decoder_layers; decoder_layer_id++) {
                auto output_tensor_name = get_adaptive_rkv_diversity_score_output_for_decoder_layer(decoder_layer_id);
                auto diversities_in_this_layer = m_request.get_tensor(output_tensor_name);
                OPENVINO_ASSERT(diversities_in_this_layer.get_size() != 0, "Size of the output ", output_tensor_name, " may not be zero");
                OPENVINO_ASSERT(diversities_in_this_layer.get_size() >= span.second, "Size of the output ", output_tensor_name, " must be at least ", span.second);

                auto diversities_of_current_sequence_group = ov::Tensor(diversities_in_this_layer, ov::Coordinate{span.first}, ov::Coordinate{span.second});
                auto copied_tensor = ov::Tensor(diversities_of_current_sequence_group.get_element_type(), ov::Shape{span.second - span.first});
                diversities_of_current_sequence_group.copy_to(copied_tensor);
                block_diversities_across_decoder_layers_for_current_sequence[decoder_layer_id] = diversities_of_current_sequence_group;
            }
            m_last_block_diversities[global_sequence_id] = block_diversities_across_decoder_layers_for_current_sequence;
        }
    }

    void _set_xattention_tensors(const std::vector<SequenceGroup::Ptr>& sequence_groups,
                                 const ContinuousBatchingScheduler::Output& scheduler_output,
                                 size_t batch_size_in_sequences) {
        ov::Tensor xattention_block_size(ov::element::i32, {});
        ov::Tensor xattention_stride(ov::element::i32, {});
        const ContinuousBatchingScheduler::KVPagedAttentionGlobalData& kv_global_data = scheduler_output.get_kv_paged_attention_global_data();
        xattention_block_size.data<int32_t>()[0] = kv_global_data.xattention_block_size;
        xattention_stride.data<int32_t>()[0] = kv_global_data.xattention_stride;
        m_request.set_tensor("xattention_block_size", xattention_block_size);
        m_request.set_tensor("xattention_stride", xattention_stride);

        ov::Tensor xattention_thresholds(ov::element::f32, {batch_size_in_sequences});
        float* xattention_threshold_data = xattention_thresholds.data<float>();
        for (size_t i = 0; i < scheduler_output.m_scheduled_sequence_groups_ids.size(); i++) {
            size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i];
            SequenceGroup::CPtr sequence_group = sequence_groups[seq_group_id];
            std::vector<Sequence::CPtr> running_sequences = sequence_group->get_running_sequences();
            size_t num_running_sequences = running_sequences.size();
            for (size_t k = 0; k < num_running_sequences; ++k) {
                Sequence::CPtr sequence = running_sequences[k];
                size_t seq_id = sequence->get_id();

                float threshold = scheduler_output.get_xattention_threshold(seq_id);
                *xattention_threshold_data = threshold;
                xattention_threshold_data += 1;
            }
        }

        for (size_t i = 0; i < m_num_decoder_layers; i++) {
            auto tensor_name = std::string("xattention_threshold.") + std::to_string(i);
            m_request.set_tensor(tensor_name, xattention_thresholds);
        }

    }

    void _set_adaptive_rkv_tensors(const std::vector<SequenceGroup::Ptr>& sequence_groups,
                                   const ContinuousBatchingScheduler::Output& scheduler_output,
                                   size_t batch_size_in_sequences) {
        ov::Tensor adaptive_rkv_start_size(ov::element::i32, {});
        const ContinuousBatchingScheduler::KVPagedAttentionGlobalData& kv_global_data = scheduler_output.get_kv_paged_attention_global_data();
        adaptive_rkv_start_size.data<int32_t>()[0] = kv_global_data.adaptive_rkv_start_size;
        m_request.set_tensor("adaptive_rkv_start_size", adaptive_rkv_start_size);

        ov::Tensor adaptive_rkv_evictable_sizes(ov::element::i32, {batch_size_in_sequences});
        int32_t* adaptive_rkv_evictable_sizes_data = adaptive_rkv_evictable_sizes.data<int32_t>();
        std::vector<size_t> running_seq_ids;
        for (size_t i = 0; i < scheduler_output.m_scheduled_sequence_groups_ids.size(); i++) {
            size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i];
            SequenceGroup::CPtr sequence_group = sequence_groups[seq_group_id];
            std::vector<Sequence::CPtr> running_sequences = sequence_group->get_running_sequences();
            size_t num_running_sequences = running_sequences.size();
            for (size_t k = 0; k < num_running_sequences; ++k) {
                Sequence::CPtr sequence = running_sequences[k];
                size_t seq_id = sequence->get_id();
                running_seq_ids.push_back(seq_id);
            }
        }

        for (size_t seq_id : running_seq_ids) {
            size_t evictable_size = 0;

            evictable_size = scheduler_output.get_adaptive_rkv_evictable_size(seq_id);
            *adaptive_rkv_evictable_sizes_data = evictable_size;
            adaptive_rkv_evictable_sizes_data += 1;
        }

        m_request.set_tensor("adaptive_rkv_evictable_sizes", adaptive_rkv_evictable_sizes);

        bool has_diversity_block_sets = false;
        for (size_t seq_id : running_seq_ids) {
            if (!scheduler_output.get_adaptive_rkv_diversity_block_sets(seq_id).empty()) {
                has_diversity_block_sets = true;
                break;
            }
        }

        std::vector<size_t> num_diversity_set_blocks_per_layer(m_num_decoder_layers, 0);
        if (!has_diversity_block_sets) {
            // Set the auxiliary tensors to zero-shape if the scheduler did not provide information on which blocks of the
            // evictable area belong to the diversity subset
            for (size_t i = 0; i < m_num_decoder_layers; i++) {
                auto begins_name = std::string("adaptive_rkv_diversity_block_set_indices_begins.") + std::to_string(i);
                auto indices_name = std::string("adaptive_rkv_diversity_block_set_indices.") + std::to_string(i);
                ov::Tensor adaptive_rkv_diversity_block_set_begins(ov::element::i32, {0});
                ov::Tensor adaptive_rkv_diversity_block_set_indices(ov::element::i32, {0});
                m_request.set_tensor(begins_name, adaptive_rkv_diversity_block_set_begins);
                m_request.set_tensor(indices_name, adaptive_rkv_diversity_block_set_indices);
            }
        }
        else {
            // This will provide opportunity for optimization of the in-kernel diversity calculation by only computing the
            // diversity scores between the actual blocks of the "diversity" set and not among all of the evictable blocks,
            // which also include the blocks that will be necessarily kept as part of attention mass preservation.
            for (size_t i = 0; i < m_num_decoder_layers; i++) {
                ov::Tensor adaptive_rkv_diversity_block_set_begins(ov::element::i32, {batch_size_in_sequences + 1});
                OPENVINO_ASSERT(batch_size_in_sequences == running_seq_ids.size());
                auto begins_data = adaptive_rkv_diversity_block_set_begins.data<int32_t>();
                begins_data[0] = 0;
                begins_data += 1;

                auto begins_name = std::string("adaptive_rkv_diversity_block_set_indices_begins.") + std::to_string(i);
                for (size_t seq_id : running_seq_ids) {
                    const auto& diversity_block_sets = scheduler_output.get_adaptive_rkv_diversity_block_sets(seq_id);
                    OPENVINO_ASSERT(diversity_block_sets.size() == m_num_decoder_layers,
                                    "Adaptive R-KV diversity block sets for sequence ", seq_id,
                                    " must contain data for ", m_num_decoder_layers, " decoder layers, got ", diversity_block_sets.size());
                    size_t num_blocks = diversity_block_sets[i].size();
                    num_diversity_set_blocks_per_layer[i] += num_blocks;
                    *begins_data  = num_diversity_set_blocks_per_layer[i];
                    begins_data += 1;
                }
                m_request.set_tensor(begins_name, adaptive_rkv_diversity_block_set_begins);
            }

            std::vector<std::string> indices_tensor_names(m_num_decoder_layers);
            for (size_t i = 0; i < m_num_decoder_layers; i++) {
                auto indices_name = std::string("adaptive_rkv_diversity_block_set_indices.") + std::to_string(i);
                indices_tensor_names[i] = indices_name;
                auto indices_tensor = m_request.get_tensor(indices_name);
                indices_tensor.set_shape({num_diversity_set_blocks_per_layer[i]});
            }

            std::vector<size_t> filled_blocks_per_layer(m_num_decoder_layers, 0);
            for (size_t layer_idx = 0; layer_idx < m_num_decoder_layers; layer_idx++) {
                auto indices_tensor = m_request.get_tensor(indices_tensor_names[layer_idx]);
                int32_t* indices_data = indices_tensor.data<int32_t>();
                for (size_t seq_id : running_seq_ids) {
                    const auto& diversity_block_sets = scheduler_output.get_adaptive_rkv_diversity_block_sets(seq_id);
                    const auto& selected_logical_blocks = diversity_block_sets[layer_idx];
                    const auto& block_table = scheduler_output.get_kv_block_tables(seq_id)[layer_idx];
                    const size_t block_table_size = block_table.size();
                    for (size_t block_id = 0; block_id < selected_logical_blocks.size(); ++block_id) {
                        const size_t logical_block_idx = selected_logical_blocks[block_id];
                        OPENVINO_ASSERT(logical_block_idx < block_table_size,
                                        "Adaptive R-KV diversity block set contains out-of-range logical block index for sequence ",
                                        seq_id, ", layer ", layer_idx, ": logical_block_idx=", logical_block_idx,
                                        ", block_table_size=", block_table_size);
                        indices_data[block_id] = block_table[logical_block_idx]->get_index();
                    }
                    indices_data += selected_logical_blocks.size();
                    filled_blocks_per_layer[layer_idx] += selected_logical_blocks.size();
                }
                OPENVINO_ASSERT(indices_tensor.get_size() == filled_blocks_per_layer[layer_idx],
                                "did not fill tensor ", indices_tensor_names[layer_idx], " completely, tensor size in elements ",
                                indices_tensor.get_size(), ", last filled idx ", filled_blocks_per_layer[layer_idx]);
            }
        }
    }

    /**
     * @brief Fills paged_conv_* model inputs from the conv block tables in scheduler_output.
     *
     * Sets: paged_conv_block_indices, paged_conv_block_indices_begins,
     *        paged_conv_past_lens, paged_conv_cache_interval.
     */
    void _set_linear_attention_inputs(const std::vector<SequenceGroup::Ptr>& sequence_groups,
                                       const ContinuousBatchingScheduler::Output& scheduler_output,
                                       size_t batch_size_in_sequences) {
        const size_t num_sequence_groups = scheduler_output.m_scheduled_sequence_groups_ids.size();

        size_t total_block_indices = 0;
        for (size_t i = 0; i < num_sequence_groups; ++i) {
            size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i];
            SequenceGroup::CPtr sequence_group = sequence_groups[seq_group_id];
            std::vector<Sequence::CPtr> running_sequences = sequence_group->get_running_sequences();

            for (size_t seq_idx = 0; seq_idx < running_sequences.size(); ++seq_idx) {
                size_t seq_id = running_sequences[seq_idx]->get_id();
                total_block_indices += scheduler_output.get_linear_attention_paging_data(seq_id).block_indices.size();
            }
        }

        for (auto& pg : m_linear_attention_paging_groups) {
            ov::Tensor block_indices = _get_or_resize_tensor(
                pg.cached_block_indices, pg.prefix + "block_indices",
                {total_block_indices}, ov::element::i32);
            ov::Tensor block_indices_begins = _get_or_resize_tensor(
                pg.cached_block_indices_begins, pg.prefix + "block_indices_begins",
                {batch_size_in_sequences + 1}, ov::element::i32);
            ov::Tensor past_lens = _get_or_resize_tensor(
                pg.cached_past_lens, pg.prefix + "past_lens",
                {batch_size_in_sequences}, ov::element::i32);
            ov::Tensor cache_interval = _get_or_resize_tensor(
                pg.cached_cache_interval, pg.prefix + "cache_interval",
                {batch_size_in_sequences}, ov::element::i32);

            int32_t* block_indices_data = block_indices.data<int32_t>();
            int32_t* begins_data = block_indices_begins.data<int32_t>();
            int32_t* past_lens_data = past_lens.data<int32_t>();
            int32_t* interval_data = cache_interval.data<int32_t>();

            begins_data[0] = 0;
            size_t seq_offset = 0;
            size_t block_offset = 0;

            for (size_t i = 0; i < num_sequence_groups; ++i) {
                size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i];
                SequenceGroup::CPtr sequence_group = sequence_groups[seq_group_id];
                std::vector<Sequence::CPtr> running_sequences = sequence_group->get_running_sequences();

                for (size_t seq_idx = 0; seq_idx < running_sequences.size(); ++seq_idx) {
                    Sequence::CPtr sequence = running_sequences[seq_idx];
                    size_t seq_id = sequence->get_id();

                    const auto& paging_data = scheduler_output.get_linear_attention_paging_data(seq_id);
                    OPENVINO_ASSERT(!paging_data.block_indices.empty(),
                                    "Linear attention paging data empty for sequence ", seq_id);

                    for (size_t block_idx = 0; block_idx < paging_data.block_indices.size(); ++block_idx) {
                        block_indices_data[block_offset + block_idx] = paging_data.block_indices[block_idx];
                    }

                    begins_data[seq_offset + 1] = static_cast<int32_t>(block_offset + paging_data.block_indices.size());

                    past_lens_data[seq_offset] = paging_data.past_length;
                    interval_data[seq_offset] = paging_data.cache_interval;

                    seq_offset++;
                    block_offset += paging_data.block_indices.size();
                }
            }

            if (!pg.cached_block_indices) {
                m_request.set_tensor(pg.prefix + "block_indices", block_indices);
            }
            if (!pg.cached_block_indices_begins) {
                m_request.set_tensor(pg.prefix + "block_indices_begins", block_indices_begins);
            }
            if (!pg.cached_past_lens) {
                m_request.set_tensor(pg.prefix + "past_lens", past_lens);
            }
            if (!pg.cached_cache_interval) {
                m_request.set_tensor(pg.prefix + "cache_interval", cache_interval);
            }
        }
    }
};
}
