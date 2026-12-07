// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>
#include <cstdlib>
#include <set>

#include <openvino/runtime/infer_request.hpp>

#include "visual_language/embedding_model.hpp"
#include "visual_language/inputs_embedder.hpp"
#include "sequence_group.hpp"
#include "continuous_batching/scheduler.hpp"
#include "continuous_batching/timer.hpp"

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
        if (sequence_group->has_deepstack_visual_inputs()) {
            have_deepstack_visual_inputs = true;
            deepstack_group_data_list.reserve(num_sequence_groups);
        }

        if (!have_deepstack_visual_inputs) {
            return;
        }

        const size_t group_deepstack_layers = sequence_group->get_deepstack_layers_num();
        if (deepstack_layers_num == 0) {
            deepstack_layers_num = group_deepstack_layers;
        } else {
            OPENVINO_ASSERT(deepstack_layers_num == group_deepstack_layers,
                "Inconsistent number of deepstack layers across sequence groups");
        }

        // Count scheduled vision tokens based on visual_pos_masks to sync with deepstack_visual_embeds.
        // In generation phase (group_position_id >= prompt_len), zero vision tokens can be scheduled — skip O(prompt_len) scan.
        DeepstackGroupData deepstack_group_data{};
        const size_t num_scheduled_tokens = sequence_group->get_num_scheduled_tokens();
        const size_t group_position_id = sequence_group->get_num_processed_tokens();
        const size_t prompt_len = sequence_group->get_prompt_len();

        if (group_position_id < prompt_len) {
            if (const auto& mask = sequence_group->get_visual_pos_masks()) {
                // Count vision tokens within the scheduled window first
                for (size_t j = 0; j < num_scheduled_tokens; ++j) {
                    const size_t pos = group_position_id + j;
                    if (pos < prompt_len && pos < mask->size() && (*mask)[pos]) {
                        deepstack_group_data.scheduled_vision_tokens_num++;
                    }
                }

                if (deepstack_group_data.scheduled_vision_tokens_num > 0) {
                    // Count vision tokens before the scheduled window only when needed
                    for (size_t pos = 0; pos < group_position_id && pos < mask->size(); ++pos) {
                        if ((*mask)[pos]) {
                            deepstack_group_data.vision_tokens_offset++;
                        }
                    }
                    const size_t num_sequences = sequence_group->num_running_seqs();
                    total_scheduled_vision_tokens += deepstack_group_data.scheduled_vision_tokens_num * num_sequences;
                }
            }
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
    std::function<void(const ov::Tensor& input_ids, ov::Tensor& dst_output)> embeds_into_callback;
    ov::RemoteContext ple_remote_context;

    size_t filled_tokens_offset = 0;
    bool has_per_layer_inputs = false;

    void init(
        const SequenceGroup::CPtr& sequence_group,
        InputsEmbedder& inputs_embedder
    ) {
        if (!sequence_group->has_per_layer_inputs()) {
            return;
        }

        auto per_layer_embeddings_callback = inputs_embedder.get_per_layer_embeddings_callback();
        OPENVINO_ASSERT(per_layer_embeddings_callback,
            "per_layer_embeddings_callback is not set while per_layer_inputs is provided");

        num_hidden_layers = sequence_group->get_per_layer_inputs_num_layers();
        hidden_size = sequence_group->get_per_layer_inputs_hidden_size();
        per_token_size = num_hidden_layers * hidden_size;
        embeds_callback = std::move(per_layer_embeddings_callback);
        embeds_into_callback = inputs_embedder.get_per_layer_embeddings_into_callback();
        ple_remote_context = inputs_embedder.get_per_layer_embeddings_remote_context();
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
        const size_t num_scheduled_prompt_tokens =
            num_processed_tokens < prompt_len ? std::min(num_scheduled_tokens, prompt_len - num_processed_tokens) : 0;
        const size_t num_generated_tokens = num_scheduled_tokens - num_scheduled_prompt_tokens;

        float* dst = per_layer_inputs.data<float>() + filled_tokens_offset * per_token_size;

        // Initial per_layer_inputs and per_layer_inputs_callback output have shape [1, total_num_tokens, num_hidden_layers, hidden_size].
        // PA model expects [total_num_tokens, 1, num_hidden_layers, hidden_size] input shape.
        if (num_scheduled_prompt_tokens > 0) {
            // prompt phase: copy from stored per_layer_inputs
            const auto& initial_per_layer_inputs = sequence_group->get_per_layer_inputs();
            OPENVINO_ASSERT(initial_per_layer_inputs, "per_layer_inputs not stored for sequence group in prompt phase");
            OPENVINO_ASSERT(initial_per_layer_inputs.get_element_type() == ov::element::f32,
                "per_layer_inputs must have element type f32");
            OPENVINO_ASSERT(initial_per_layer_inputs.get_size() >= (num_processed_tokens + num_scheduled_prompt_tokens) * per_token_size,
                "stored per_layer_inputs is smaller than required scheduled window");
            const float* src = initial_per_layer_inputs.data<const float>() + num_processed_tokens * per_token_size;
            std::memcpy(dst, src, num_scheduled_prompt_tokens * per_token_size * sizeof(float));
        }

        if (num_generated_tokens > 0) {
            // generation phase (or tail of straddling window): call callback to get per-layer embeddings
            const auto& generated_ids = sequence->get_generated_ids();
            const size_t gen_offset = num_processed_tokens + num_scheduled_prompt_tokens - prompt_len;
            ov::Tensor input_ids(ov::element::i64, {1, num_generated_tokens});
            int64_t* input_ids_data = input_ids.data<int64_t>();
            for (size_t i = 0; i < num_generated_tokens; ++i) {
                input_ids_data[i] = generated_ids[gen_offset + i];
            }
            const ov::Tensor per_layer_embeds = embeds_callback(input_ids);
            OPENVINO_ASSERT(per_layer_embeds.get_element_type() == ov::element::f32,
                "per_layer_embeddings_callback must return a tensor with element type f32");
            OPENVINO_ASSERT(per_layer_embeds.get_size() >= num_generated_tokens * per_token_size,
                "per-layer embeddings tensor is smaller than required scheduled window");
            const float* src = per_layer_embeds.data<const float>();
            std::memcpy(dst + num_scheduled_prompt_tokens * per_token_size,
                        src,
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
        const SequenceGroup::CPtr& sequence_group,
        InputsEmbedder& inputs_embedder
    ) {
        if (!sequence_group->has_ngram_embeddings()) {
            return;
        }

        auto ngram_embeddings_callback = inputs_embedder.get_ngram_embeddings_callback();
        OPENVINO_ASSERT(ngram_embeddings_callback,
            "ngram_embeddings_callback is not set while ngram_embeddings are provided");

        num_layers = sequence_group->get_ngram_num_layers();
        embed_dim = sequence_group->get_ngram_embed_dim();
        per_token_size = num_layers * embed_dim;
        ngram_embeds_callback = std::move(ngram_embeddings_callback);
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
    ov::Tensor m_cached_sampled_tokens_indices;
    std::vector<ov::Tensor> m_cached_block_indices_tensors;

    // Dedicated small decode-stage tensors & GPU RemoteTensors to eliminate step-1 prefill buffer
    // retention and per-token GPU->CPU->GPU host roundtrips.
    static constexpr size_t kDecodeStagingTokens = 64;
    ov::RemoteContext m_remote_context;
    bool m_is_gpu_remote_context = false;
    bool m_can_chain_remote_embeds = true;
    bool m_can_chain_remote_ple = true;
    bool m_has_large_prefill_tensors = false;
    ov::Tensor m_decode_token_ids;
    ov::Tensor m_decode_inputs_embeds_remote;
    ov::Tensor m_decode_inputs_embeds_host;
    ov::Tensor m_decode_per_layer_inputs_remote;
    ov::Tensor m_decode_per_layer_inputs_host;
    ov::Tensor m_decode_position_ids;
    ov::Tensor m_decode_token_type_ids;
    size_t m_decode_token_type_ids_zeroed_cap = 0;
    ov::Tensor m_decode_deepstack_visual_embeds;
    size_t m_decode_deepstack_zeroed_cap = 0;
    ov::Tensor m_decode_visual_pos_masks;
    size_t m_decode_visual_pos_masks_zeroed_cap = 0;
    ov::Tensor m_decode_ngram_embeddings;

    bool m_has_token_type_ids_input = false;
    bool m_has_sampled_tokens_indices = false;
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
        for (const auto& output : compiled_model.outputs()) {
            const auto& name = output.get_any_name();
            if (name == "hidden_states") {
                m_has_hidden_states_output = true;
            } else if (name == "intermediate_hidden_states") {
                m_has_intermediate_hidden_states_output = true;
            } else if (name == "next_hidden_states") {
                m_has_next_hidden_states_output = true;
            }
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
            if (names.count("token_type_ids")) {
                m_has_token_type_ids_input = true;
            }
            if (names.count("sampled_tokens_indices")) {
                m_has_sampled_tokens_indices = true;
            }
        }

        try {
            m_remote_context = compiled_model.get_context();
            if (m_remote_context) {
                m_is_gpu_remote_context = m_remote_context.get_device_name().find("GPU") == 0;
            }
        } catch (const ov::Exception&) {
            m_remote_context = ov::RemoteContext{};
            m_is_gpu_remote_context = false;
        }
    }

    /**
     * @return The ov::InferRequest this ModelRunner is handling.
     */
    ov::InferRequest get_infer_request() {
        return m_request;
    }

    void enable_hidden_state_export(bool on)   { on ? m_hidden_state_flags |= HS_EXPORT   : m_hidden_state_flags &= ~HS_EXPORT; }
    void enable_hidden_state_import(bool on)   { on ? m_hidden_state_flags |= HS_IMPORT   : m_hidden_state_flags &= ~HS_IMPORT; }
    void enable_hidden_state_internal(bool on) { on ? m_hidden_state_flags |= HS_INTERNAL : m_hidden_state_flags &= ~HS_INTERNAL; }
    void enable_unscheduled_hidden_state_preservation(bool on) { m_preserve_unscheduled_hidden_states = on; }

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

        size_t batch_size_in_sequences = 0;
        size_t total_num_tokens = 0;
        size_t max_context_len_val = 0;
        size_t hidden_size = 0;
        bool have_token_type_ids = false;
        bool is_pure_generation_step = false;

        DeepstackContext deepstack_context;
        PerLayerInputsContext per_layer_inputs_context;
        NgramEmbeddingsContext ngram_embeddings_context;

        OPENVINO_ASSERT(sequence_groups.size() > 0);
        auto sequence_group_type = sequence_groups[0]->get_sequence_group_type();
        if (sequence_group_type == SequenceGroupType::EMBEDDINGS) {
            OPENVINO_ASSERT(m_inputs_embedder, "Inputs embedder is not set for embeddings-based model");

            hidden_size = sequence_groups[0]->get_hidden_size();
            is_pure_generation_step = (num_sequence_groups > 0);

            const size_t first_sequence_groups_id = scheduler_output.m_scheduled_sequence_groups_ids[0];
            per_layer_inputs_context.init(
                sequence_groups[first_sequence_groups_id],
                *m_inputs_embedder
            );
            ngram_embeddings_context.init(
                sequence_groups[first_sequence_groups_id],
                *m_inputs_embedder
            );
        }

        // compute aggregated values and initialize lazy/generation metadata
        for (size_t i = 0; i < num_sequence_groups; ++i) {
            size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i];
            SequenceGroup::Ptr& mutable_group = const_cast<SequenceGroup::Ptr&>(sequence_groups[seq_group_id]);
            SequenceGroup::CPtr sequence_group = mutable_group;
            size_t num_sequences = sequence_group->num_running_seqs();
            batch_size_in_sequences += num_sequences;
            total_num_tokens += sequence_group->get_num_scheduled_tokens() * num_sequences;
            max_context_len_val = std::max(max_context_len_val, sequence_group->get_context_len());

            if (sequence_group_type == SequenceGroupType::EMBEDDINGS) {
                _attach_embedding_helpers(mutable_group, hidden_size);
                if (sequence_group->get_num_processed_tokens() < sequence_group->get_prompt_len()) {
                    is_pure_generation_step = false;
                }
                if (sequence_group->has_token_type_ids()) {
                    have_token_type_ids = true;
                }
                deepstack_context.aggregate_deepstack_data(sequence_group, num_sequence_groups);
            }
        }

        if (sequence_group_type == SequenceGroupType::EMBEDDINGS) {
            // sequence_groups[0] has the highest priority in ContinuousBatchingScheduler and can never be
            // preempted by any lower-priority group (group_idx > 0). Once its prompt is committed in KV cache,
            // immediately reclaim its multi-hundred-MB / multi-GB prompt-only buffers before decode step 1.
            if (sequence_groups[0]->get_num_processed_tokens() >= sequence_groups[0]->get_prompt_len()) {
                _attach_embedding_helpers(const_cast<SequenceGroup::Ptr&>(sequence_groups[0]), hidden_size);
                sequence_groups[0]->release_prompt_memory();
            }
            if (is_pure_generation_step && m_has_large_prefill_tensors) {
                _release_prefill_staging_tensors();
            }
        }

        // PA specific small metadata parameters
        ov::Tensor past_lens = _get_or_resize_tensor(m_cached_past_lens, "past_lens",
            {batch_size_in_sequences}, ov::element::i32);
        ov::Tensor subsequence_begins = _get_or_resize_tensor(m_cached_subsequence_begins, "subsequence_begins", 
            {batch_size_in_sequences + 1}, ov::element::i32);
        ov::Tensor block_indices_begins = _get_or_resize_tensor(m_cached_block_indices_begins, "block_indices_begins", 
            {batch_size_in_sequences + 1}, ov::element::i32);
        ov::Tensor max_context_len = _get_or_resize_tensor(m_cached_max_context_len, "max_context_len", 
            {}, ov::element::i32);

        ov::Tensor score_aggregation_window;
        if (m_is_aggregate_attention_scores) {
            score_aggregation_window = _get_or_resize_tensor(m_cached_score_aggregation_window, "score_aggregation_window",
                {batch_size_in_sequences}, ov::element::i32);
        }

        size_t hidden_state_size = m_has_next_hidden_states_output && m_hidden_state_input_size ? m_hidden_state_input_size
                                                                                                : hidden_size;
        ov::Tensor hidden_state_input = m_dflash_draft
                                            ? _make_zeroed_hidden_state_input(total_num_tokens, m_dflash_hidden_state_size)
                                            : _prepare_hidden_state_input(total_num_tokens, hidden_state_size);

        float* hidden_state_data = nullptr;
        if (hidden_state_input) {
            hidden_state_data = hidden_state_input.data<float>();
        }

        max_context_len.data<int32_t>()[0] = max_context_len_val;

        ov::Tensor input_ids;
        ov::Tensor inputs_embeds;
        ov::Tensor token_type_ids;
        ov::Tensor deepstack_visual_embeds;
        ov::Tensor visual_pos_masks;
        ov::Tensor per_layer_inputs;
        ov::Tensor ngram_embeddings;
        ov::Tensor position_ids;
        ov::Tensor mixed_missing_gen_embeds;
        const float* mixed_missing_gen_embeds_ptr = nullptr;
        size_t mixed_missing_gen_embeds_cursor = 0;

        float *inputs_embeds_data = nullptr;
        int64_t *input_ids_data = nullptr;
        int64_t *token_type_ids_data = nullptr;
        int64_t *dflash_token_type_ids_data = nullptr;
        bool *visual_pos_masks_data = nullptr;
        size_t position_ids_dims = 1;

        if (sequence_group_type == SequenceGroupType::EMBEDDINGS) {
            if (!m_mtp_draft_positions) {
                position_ids_dims = sequence_groups[scheduler_output.m_scheduled_sequence_groups_ids[0]]
                                        ->get_running_sequences()[0]
                                        ->get_position_ids_dims();
                if (position_ids_dims > 1) {
                    OPENVINO_ASSERT(position_ids_dims >= 3 && position_ids_dims <= 4,
                                    "M-RoPE position_ids first dimension must be 3 or 4, got ", position_ids_dims);
                }
            }
            const ov::Shape position_ids_shape =
                position_ids_dims > 1 ? ov::Shape{position_ids_dims, total_num_tokens} : ov::Shape{total_num_tokens};

            if (is_pure_generation_step) {
                // Gather all scheduled generated token IDs into a persistent small USM host tensor [1, total_num_tokens]
                _ensure_decode_host_tensor(m_decode_token_ids, {1, total_num_tokens}, ov::element::i64, /*batch_axis=*/1);
                int64_t* decode_ids_ptr = m_decode_token_ids.data<int64_t>();
                size_t flat_idx = 0;
                for (size_t i = 0; i < num_sequence_groups; ++i) {
                    const SequenceGroup::CPtr& sg = sequence_groups[scheduler_output.m_scheduled_sequence_groups_ids[i]];
                    const size_t sg_pos = sg->get_num_processed_tokens();
                    const size_t sg_prompt_len = sg->get_prompt_len();
                    const size_t sg_sched = sg->get_num_scheduled_tokens();
                    for (const auto& seq : sg->get_running_sequences()) {
                        const auto& gen_ids = seq->get_generated_ids();
                        for (size_t t = 0; t < sg_sched; ++t) {
                            decode_ids_ptr[flat_idx++] = gen_ids[sg_pos + t - sg_prompt_len];
                        }
                    }
                }

                // 1) Zero-roundtrip GPU RemoteTensor chaining (or zero-copy host fallback) for inputs_embeds
                bool remote_embeds_bound = false;
                if (m_can_chain_remote_embeds && m_is_gpu_remote_context && m_embedding &&
                    m_embedding->get_remote_context() &&
                    m_embedding->get_remote_context().get_device_name() == m_remote_context.get_device_name()) {
                    try {
                        _ensure_decode_remote_tensor(m_decode_inputs_embeds_remote,
                                                     {1, total_num_tokens, hidden_size},
                                                     ov::element::f32,
                                                     /*batch_axis=*/1);
                        {
                            CircularBufferQueueElementGuard<EmbeddingsRequest> guard(m_embedding->get_request_queue().get());
                            m_embedding->infer_into(guard.get(), m_decode_token_ids, m_decode_inputs_embeds_remote);
                        }
                        m_decode_inputs_embeds_remote.set_shape({total_num_tokens, hidden_size});
                        m_request.set_tensor("inputs_embeds", m_decode_inputs_embeds_remote);
                        remote_embeds_bound = true;
                    } catch (const ov::Exception&) {
                        m_can_chain_remote_embeds = false;
                    }
                }
                if (!remote_embeds_bound) {
                    _ensure_decode_host_tensor(m_decode_inputs_embeds_host,
                                               {1, total_num_tokens, hidden_size},
                                               ov::element::f32,
                                               /*batch_axis=*/1);
                    {
                        CircularBufferQueueElementGuard<EmbeddingsRequest> guard(m_embedding->get_request_queue().get());
                        m_embedding->infer_into(guard.get(), m_decode_token_ids, m_decode_inputs_embeds_host);
                    }
                    m_decode_inputs_embeds_host.set_shape({total_num_tokens, hidden_size});
                    m_request.set_tensor("inputs_embeds", m_decode_inputs_embeds_host);
                }

                // 2) Zero-roundtrip GPU RemoteTensor chaining (or zero-alloc host fallback) for per_layer_inputs
                if (per_layer_inputs_context.has_per_layer_inputs) {
                    const size_t ple_layers = per_layer_inputs_context.num_hidden_layers;
                    const size_t ple_dim = per_layer_inputs_context.hidden_size;
                    bool remote_ple_bound = false;
                    if (m_can_chain_remote_ple && m_is_gpu_remote_context &&
                        per_layer_inputs_context.embeds_into_callback &&
                        per_layer_inputs_context.ple_remote_context &&
                        per_layer_inputs_context.ple_remote_context.get_device_name() == m_remote_context.get_device_name()) {
                        try {
                            _ensure_decode_remote_tensor(m_decode_per_layer_inputs_remote,
                                                         {1, total_num_tokens, ple_layers, ple_dim},
                                                         ov::element::f32,
                                                         /*batch_axis=*/1);
                            per_layer_inputs_context.embeds_into_callback(m_decode_token_ids, m_decode_per_layer_inputs_remote);
                            m_decode_per_layer_inputs_remote.set_shape({total_num_tokens, 1, ple_layers, ple_dim});
                            m_request.set_tensor("per_layer_inputs", m_decode_per_layer_inputs_remote);
                            remote_ple_bound = true;
                        } catch (const ov::Exception&) {
                            m_can_chain_remote_ple = false;
                        }
                    }
                    if (!remote_ple_bound) {
                        if (per_layer_inputs_context.embeds_into_callback) {
                            _ensure_decode_host_tensor(m_decode_per_layer_inputs_host,
                                                       {1, total_num_tokens, ple_layers, ple_dim},
                                                       ov::element::f32,
                                                       /*batch_axis=*/1);
                            per_layer_inputs_context.embeds_into_callback(m_decode_token_ids, m_decode_per_layer_inputs_host);
                            m_decode_per_layer_inputs_host.set_shape({total_num_tokens, 1, ple_layers, ple_dim});
                        } else {
                            _ensure_decode_host_tensor(m_decode_per_layer_inputs_host,
                                                       {total_num_tokens, 1, ple_layers, ple_dim},
                                                       ov::element::f32,
                                                       /*batch_axis=*/0);
                            const ov::Tensor ple_out = per_layer_inputs_context.embeds_callback(m_decode_token_ids);
                            OPENVINO_ASSERT(ple_out.get_element_type() == ov::element::f32 &&
                                            ple_out.get_size() >= total_num_tokens * per_layer_inputs_context.per_token_size);
                            std::memcpy(m_decode_per_layer_inputs_host.data<float>(),
                                        ple_out.data<const float>(),
                                        total_num_tokens * per_layer_inputs_context.per_token_size * sizeof(float));
                        }
                        m_request.set_tensor("per_layer_inputs", m_decode_per_layer_inputs_host);
                    }
                }

                // 3) Dedicated small decode tensors for position_ids & optional auxiliary VLM inputs
                _ensure_decode_host_tensor(m_decode_position_ids,
                                           position_ids_shape,
                                           ov::element::i64,
                                           position_ids_dims > 1 ? size_t(1) : size_t(0));
                position_ids = m_decode_position_ids;
                m_request.set_tensor("position_ids", position_ids);

                if (m_has_token_type_ids_input && (have_token_type_ids || m_dflash_draft)) {
                    size_t alloc_cap = 0;
                    _ensure_decode_host_tensor(m_decode_token_type_ids, {total_num_tokens, 1}, ov::element::i64, /*batch_axis=*/0, &alloc_cap);
                    token_type_ids = m_decode_token_type_ids;
                    if (m_dflash_draft) {
                        m_decode_token_type_ids_zeroed_cap = 0;
                        dflash_token_type_ids_data = token_type_ids.data<int64_t>();
                    } else if (alloc_cap > m_decode_token_type_ids_zeroed_cap) {
                        std::fill_n(token_type_ids.data<int64_t>(), token_type_ids.get_size(), int64_t(0));
                        m_decode_token_type_ids_zeroed_cap = token_type_ids.get_size();
                    }
                    m_request.set_tensor("token_type_ids", token_type_ids);
                }

                if (deepstack_context.have_deepstack_visual_inputs) {
                    const ov::Shape deepstack_embeds_shape{deepstack_context.deepstack_layers_num, 1, hidden_size};
                    size_t ds_cap = 0;
                    _ensure_decode_host_tensor(m_decode_deepstack_visual_embeds, deepstack_embeds_shape, ov::element::f32, /*batch_axis=*/1, &ds_cap);
                    if (ds_cap > m_decode_deepstack_zeroed_cap || m_decode_deepstack_zeroed_cap == 0) {
                        std::fill_n(m_decode_deepstack_visual_embeds.data<float>(), m_decode_deepstack_visual_embeds.get_size(), 0.0f);
                        m_decode_deepstack_zeroed_cap = m_decode_deepstack_visual_embeds.get_size();
                    }
                    deepstack_visual_embeds = m_decode_deepstack_visual_embeds;
                    m_request.set_tensor("deepstack_visual_embeds", deepstack_visual_embeds);

                    size_t mask_cap = 0;
                    _ensure_decode_host_tensor(m_decode_visual_pos_masks, {1, total_num_tokens}, ov::element::boolean, /*batch_axis=*/1, &mask_cap);
                    if (mask_cap > m_decode_visual_pos_masks_zeroed_cap || m_decode_visual_pos_masks_zeroed_cap == 0) {
                        std::fill_n(m_decode_visual_pos_masks.data<bool>(), m_decode_visual_pos_masks.get_size(), false);
                        m_decode_visual_pos_masks_zeroed_cap = m_decode_visual_pos_masks.get_size();
                    }
                    visual_pos_masks = m_decode_visual_pos_masks;
                    m_request.set_tensor("visual_pos_masks", visual_pos_masks);
                }

                if (ngram_embeddings_context.has_ngram_embeddings) {
                    _ensure_decode_host_tensor(m_decode_ngram_embeddings,
                        {total_num_tokens, 1, ngram_embeddings_context.num_layers, ngram_embeddings_context.embed_dim},
                        ov::element::f32,
                        /*batch_axis=*/0);
                    ngram_embeddings = m_decode_ngram_embeddings;
                    m_request.set_tensor("ngram_embeddings", ngram_embeddings);
                }
            } else {
                // Prefill or mixed prompt + generation step
                if (total_num_tokens > kDecodeStagingTokens) {
                    m_has_large_prefill_tensors = true;
                }
                inputs_embeds = _get_or_resize_managed_tensor(m_cached_inputs_embeds, "inputs_embeds",
                    {total_num_tokens, hidden_size}, ov::element::f32);
                inputs_embeds_data = inputs_embeds.data<float>();

                position_ids = _get_or_resize_managed_tensor(m_cached_position_ids, "position_ids",
                    position_ids_shape, ov::element::i64);

                if (m_has_token_type_ids_input && (have_token_type_ids || m_dflash_draft)) {
                    token_type_ids = _get_or_resize_managed_tensor(m_cached_token_type_ids, "token_type_ids",
                        {total_num_tokens, 1}, ov::element::i64);
                    token_type_ids_data = token_type_ids.data<int64_t>();
                    if (m_dflash_draft) {
                        dflash_token_type_ids_data = token_type_ids_data;
                    }
                }

                if (deepstack_context.have_deepstack_visual_inputs) {
                    const ov::Shape deepstack_embeds_shape{
                        deepstack_context.deepstack_layers_num,
                        std::max(deepstack_context.total_scheduled_vision_tokens, size_t(1)),
                        hidden_size
                    };
                    deepstack_visual_embeds = _get_or_resize_managed_tensor(m_cached_deepstack_visual_embeds, "deepstack_visual_embeds",
                        deepstack_embeds_shape, ov::element::f32);
                    std::fill_n(deepstack_visual_embeds.data<float>(), deepstack_visual_embeds.get_size(), 0.0f);

                    visual_pos_masks = _get_or_resize_managed_tensor(m_cached_visual_pos_masks, "visual_pos_masks",
                        {1, total_num_tokens}, ov::element::boolean);
                    visual_pos_masks_data = visual_pos_masks.data<bool>();
                    std::fill_n(visual_pos_masks_data, total_num_tokens, false);
                }

                if (per_layer_inputs_context.has_per_layer_inputs) {
                    per_layer_inputs = _get_or_resize_managed_tensor(m_cached_per_layer_inputs, "per_layer_inputs",
                        {total_num_tokens, 1, per_layer_inputs_context.num_hidden_layers, per_layer_inputs_context.hidden_size},
                        ov::element::f32);
                }

                if (ngram_embeddings_context.has_ngram_embeddings) {
                    ngram_embeddings = _get_or_resize_managed_tensor(m_cached_ngram_embeddings, "ngram_embeddings",
                        {total_num_tokens, 1, ngram_embeddings_context.num_layers, ngram_embeddings_context.embed_dim},
                        ov::element::f32);
                }

                // If a mixed step also schedules any generated tokens whose embeddings were not cached in
                // m_generated_ids_embeds, batch-compute them once on host.
                std::vector<int64_t> missing_gen_ids;
                for (size_t i = 0; i < num_sequence_groups; ++i) {
                    const SequenceGroup::CPtr& sg = sequence_groups[scheduler_output.m_scheduled_sequence_groups_ids[i]];
                    const size_t sg_pos = sg->get_num_processed_tokens();
                    const size_t sg_prompt_len = sg->get_prompt_len();
                    const size_t sg_sched = sg->get_num_scheduled_tokens();
                    if (sg_pos + sg_sched <= sg_prompt_len) {
                        continue;
                    }
                    for (const auto& seq : sg->get_running_sequences()) {
                        const auto& gen_ids = seq->get_generated_ids();
                        const size_t cached_embeds_cnt = seq->get_generated_ids_embeds().size();
                        for (size_t t = 0; t < sg_sched; ++t) {
                            const size_t pos = sg_pos + t;
                            if (pos >= sg_prompt_len && (pos - sg_prompt_len) >= cached_embeds_cnt) {
                                missing_gen_ids.push_back(gen_ids[pos - sg_prompt_len]);
                            }
                        }
                    }
                }
                if (!missing_gen_ids.empty()) {
                    ov::Tensor ids_tensor(ov::element::i64, {1, missing_gen_ids.size()});
                    std::memcpy(ids_tensor.data<int64_t>(), missing_gen_ids.data(), missing_gen_ids.size() * sizeof(int64_t));
                    CircularBufferQueueElementGuard<EmbeddingsRequest> guard(m_embedding->get_request_queue().get());
                    mixed_missing_gen_embeds = m_embedding->infer(guard.get(), ids_tensor, false);
                    mixed_missing_gen_embeds_ptr = mixed_missing_gen_embeds.data<const float>();
                }
            }
        } else if (sequence_group_type == SequenceGroupType::TOKENS) {
            input_ids = _get_or_resize_tensor(m_cached_input_ids, "input_ids", {total_num_tokens}, ov::element::i64);
            input_ids_data = input_ids.data<int64_t>();
            position_ids = _get_or_resize_tensor(m_cached_position_ids, "position_ids", {total_num_tokens}, ov::element::i64);
            if (m_dflash_draft && m_has_token_type_ids_input) {
                token_type_ids = _get_or_resize_tensor(m_cached_token_type_ids, "token_type_ids",
                    {total_num_tokens, 1}, ov::element::i64);
                dflash_token_type_ids_data = token_type_ids.data<int64_t>();
            }
        }

        int64_t
            * position_ids_data = position_ids.data<int64_t>();

        int32_t
            * past_lens_data = past_lens.data<int32_t>(),
            * subsequence_begins_data = subsequence_begins.data<int32_t>(),
            * block_indices_begins_data = block_indices_begins.data<int32_t>(),
            * score_aggregation_window_data = m_is_aggregate_attention_scores ? score_aggregation_window.data<int32_t>() : nullptr;

        // sub-sequence data starts with 0
        subsequence_begins_data[0] = 0;
        block_indices_begins_data[0] = 0;

        const bool matmul_gathering_is_available = m_has_sampled_tokens_indices;
        size_t gathering_current_index = 0;
        std::vector<int64_t> gather_indices_values;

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
                && !is_pure_generation_step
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
                    if (!is_pure_generation_step) {
                        // compute token_type_ids for current sequence
                        if (have_token_type_ids && token_type_ids_data) {
                            const auto& group_tt_ids = sequence_group->get_token_type_ids();
                            for (size_t j = 0; j < num_scheduled_tokens; ++j) {
                                size_t pos = group_position_id + j;
                                token_type_ids_data[j] = (group_tt_ids && pos < prompt_len) ? (*group_tt_ids)[pos] : 0;
                            }
                        }

                        if (deepstack_context.have_deepstack_visual_inputs && visual_pos_masks_data) {
                            const auto& mask = sequence_group->get_visual_pos_masks();
                            for (size_t j = 0; j < num_scheduled_tokens; ++j) {
                                size_t pos = group_position_id + j;
                                visual_pos_masks_data[j] = (mask && pos < mask->size()) ? (*mask)[pos] : false;
                            }
                        }

                        if (per_layer_inputs_context.has_per_layer_inputs) {
                            per_layer_inputs_context.fill_per_layer_inputs(per_layer_inputs, sequence_group, sequence);
                        }

                        // Contiguous bulk copy fast-path when the entire scheduled window lies within prompt embeddings
                        if (group_position_id + num_scheduled_tokens <= prompt_len) {
                            const float* prompt_src = sequence_group->get_input_embeds_data() + group_position_id * hidden_size;
                            std::memcpy(inputs_embeds_data, prompt_src, num_scheduled_tokens * hidden_size * sizeof(float));
                        }
                    }

                    if (ngram_embeddings_context.has_ngram_embeddings) {
                        ngram_embeddings_context.fill_ngram_embeddings(ngram_embeddings, sequence_group, sequence);
                    }
                }

                if (_is_hs_export()) {
                    size_t start_token_idx = current_token_idx;
                    size_t sequence_length = num_scheduled_tokens;

                    SequenceKey key{sequence_group->get_request_id(), sequence->get_grouped_id()};
                    m_sequence_hidden_state_mapping[key] = HiddenStateRange{start_token_idx, sequence_length};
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
                        if (!is_pure_generation_step && group_position_id + num_scheduled_tokens > prompt_len) {
                            const float* src = nullptr;
                            if (position_id < prompt_len) {
                                src = sequence_group->get_input_embeds_data() + position_id * hidden_size;
                            } else {
                                const auto& generated_embeds = sequence->get_generated_ids_embeds();
                                const size_t gen_idx = position_id - prompt_len;
                                if (gen_idx < generated_embeds.size()) {
                                    src = generated_embeds[gen_idx].data();
                                } else {
                                    OPENVINO_ASSERT(mixed_missing_gen_embeds_ptr != nullptr);
                                    src = mixed_missing_gen_embeds_ptr + (mixed_missing_gen_embeds_cursor++) * hidden_size;
                                }
                            }
                            std::copy_n(src, hidden_size, inputs_embeds_data + token_id * hidden_size);
                        }

                        if (m_mtp_draft_positions) {
                            position_ids_data[position_ids_idx] = position_id;
                        } else {
                            const auto& tree_pos_ids = sequence->get_tree_metadata().tree_position_ids;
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
                            }
                            if (position_ids_dims == 1) {
                                sequence->write_position_id_values(effective_position_id,
                                                                   prompt_len,
                                                                   position_ids_data + position_ids_idx);
                            } else {
                                int64_t pos_vals[4];
                                sequence->write_position_id_values(effective_position_id, prompt_len, pos_vals);
                                for (size_t d = 0; d < position_ids_dims; ++d) {
                                    position_ids_data[d * total_num_tokens + position_ids_idx] = pos_vals[d];
                                }
                            }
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
                } else if (sequence_group_type == SequenceGroupType::EMBEDDINGS && !is_pure_generation_step) {
                    inputs_embeds_data += num_scheduled_tokens * hidden_size;

                    if (have_token_type_ids && token_type_ids_data)
                        token_type_ids_data += num_scheduled_tokens;
                    
                    if (deepstack_context.have_deepstack_visual_inputs && visual_pos_masks_data) {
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
                    score_aggregation_window_data += 1;
                }
                current_token_idx += num_scheduled_tokens;
                past_lens_data += 1;
                subsequence_begins_data += 1;
                block_indices_begins_data += 1;
            }
            sequence_group->set_output_seq_len(matmul_gathering_is_available ? output_seq_len : num_scheduled_tokens);
        }

        if (sequence_group_type == SequenceGroupType::TOKENS) {
            if (!m_cached_input_ids) {
                m_request.set_tensor("input_ids", input_ids);
            }
            if (m_dflash_draft && m_has_token_type_ids_input && !m_cached_token_type_ids) {
                m_request.set_tensor("token_type_ids", token_type_ids);
            }
            if (!m_cached_position_ids) {
                m_request.set_tensor("position_ids", position_ids);
            }
        }
        if (hidden_state_input && hidden_state_input.get_size() > 0) {
            m_request.set_tensor("hidden_states", hidden_state_input);
        }
        if (_is_hs_export_only() && m_has_qq_bias_input) {
            _set_query_to_query_tensors(sequence_groups, scheduler_output);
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
            if (!m_cached_sampled_tokens_indices) {
                m_cached_sampled_tokens_indices = m_request.get_tensor("sampled_tokens_indices");
            }
            if (m_cached_sampled_tokens_indices.get_shape() != ov::Shape{gather_indices_values.size()}) {
                m_cached_sampled_tokens_indices.set_shape({gather_indices_values.size()});
            }
            if (!gather_indices_values.empty()) {
                std::memcpy(m_cached_sampled_tokens_indices.data(),
                            gather_indices_values.data(),
                            gather_indices_values.size() * sizeof(int64_t));
            }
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

        if (_is_hs_export()) {
            // Use "hidden_states" output only when the model also exports "intermediate_hidden_states"
            // (Qwen3-Omni pattern). Otherwise prefer "last_hidden_state" to preserve existing behavior
            // for speculative decoding and other models.
            // Use "next_hidden_states" for model which has it, e.g., Qwen4Exp MTP draft use it between draft model iterations.
            m_hidden_states = (m_has_hidden_states_output && m_has_intermediate_hidden_states_output)
                ? m_request.get_tensor("hidden_states")
                : m_has_next_hidden_states_output ? m_request.get_tensor("next_hidden_states")
                                                  : m_request.get_tensor("last_hidden_state");

            // Capture intermediate hidden states if available (Qwen3-Omni talker support)
            if (m_has_intermediate_hidden_states_output) {
                m_intermediate_hidden_states = m_request.get_tensor("intermediate_hidden_states");
            }

            for (size_t i = 0; i < num_sequence_groups; ++i) {
                size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i];
                SequenceGroup::Ptr sequence_group = sequence_groups[seq_group_id];
                std::vector<Sequence::Ptr> running_sequences = sequence_group->get_running_sequences();
                for (size_t seq_idx = 0; seq_idx < running_sequences.size(); ++seq_idx) {
                    Sequence::Ptr sequence = running_sequences[seq_idx];
                    sequence->update_hidden_state(
                        _get_hidden_state(sequence_group->get_request_id(), sequence->get_grouped_id()),
                        sequence_group->get_num_processed_tokens());
                    if (m_has_intermediate_hidden_states_output) {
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
        OPENVINO_ASSERT(sequence_groups.size() > 0);
        const size_t hidden_size = sequence_groups[0]->get_hidden_size();
        const size_t num_sequence_groups = scheduler_output.m_scheduled_sequence_groups_ids.size();

        // Generation embeddings & position_ids are computed zero-roundtrip directly inside ModelRunner::forward
        // (and lazily materialized in Sequence::_make_hash only if prefix-cache block hashing is invoked).
        for (size_t i = 0; i < num_sequence_groups; ++i) {
            size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i];
            SequenceGroup::Ptr& sequence_group = const_cast<SequenceGroup::Ptr&>(sequence_groups[seq_group_id]);
            OPENVINO_ASSERT(sequence_group->get_sequence_group_type() == SequenceGroupType::EMBEDDINGS);
            _attach_embedding_helpers(sequence_group, hidden_size);
        }
    }

private:
    ov::Tensor m_hidden_states;
    ov::Tensor m_intermediate_hidden_states;
    // Whether model has "hidden_states" vs "last_hidden_state" output name
    bool m_has_hidden_states_output = false;
    // Whether model has intermediate_hidden_states output (e.g., Qwen3-Omni)
    bool m_has_intermediate_hidden_states_output = false;
    // Whether model has next_hidden_states output (e.g., Qwen4Exp MTP draft)
    bool m_has_next_hidden_states_output = false;
    // Width of the hidden_states input, used instead of the token embeddings width with next_hidden_states
    size_t m_hidden_state_input_size = 0;
    // Whether position_ids input takes M-RoPE positions [N, total_num_tokens]
    bool m_has_mrope_position_ids = false;
    // Whether model has the Eagle3 "qq_bias_begins" input (tree-decoding query-to-query bias).
    // Guards _set_query_to_query_tensors so the HS_EXPORT flag, which Qwen3-Omni also reuses to
    // collect thinker hidden states, does not trigger an Eagle3-only tensor bind on Omni models.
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

    void _attach_embedding_helpers(SequenceGroup::Ptr& sequence_group, size_t hidden_size) {
        if (m_embedding && !sequence_group->has_lazy_embedder()) {
            sequence_group->set_lazy_embedder(
                [embedding = m_embedding, hidden_size](const TokenIds& gen_ids,
                                                       std::vector<std::vector<float>>& gen_embeds,
                                                       size_t target_count) {
                    if (gen_embeds.size() >= target_count) {
                        return;
                    }
                    const size_t start_idx = gen_embeds.size();
                    const size_t count = target_count - start_idx;
                    ov::Tensor ids_tensor(ov::element::i64, {1, count});
                    std::copy_n(gen_ids.data() + start_idx, count, ids_tensor.data<int64_t>());
                    CircularBufferQueueElementGuard<EmbeddingsRequest> guard(embedding->get_request_queue().get());
                    ov::Tensor embeds = embedding->infer(guard.get(), ids_tensor, false);
                    const float* embeds_ptr = embeds.data<const float>();
                    gen_embeds.resize(target_count);
                    for (size_t i = 0; i < count; ++i) {
                        gen_embeds[start_idx + i].assign(embeds_ptr + i * hidden_size,
                                                         embeds_ptr + (i + 1) * hidden_size);
                    }
                });
        }
        if (m_inputs_embedder) {
            const size_t prompt_len = sequence_group->get_prompt_len();
            for (auto& seq : sequence_group->get_sequences()) {
                if (!seq->has_generation_pos_base()) {
                    const ov::Tensor probe = m_inputs_embedder->get_generation_phase_position_ids(
                        1, std::max<size_t>(prompt_len, 1), seq->get_rope_delta()).first;
                    seq->init_generation_pos_base(probe);
                }
            }
        }
    }

    void _release_prefill_staging_tensors() {
        m_cached_inputs_embeds = ov::Tensor();
        m_cached_per_layer_inputs = ov::Tensor();
        m_cached_position_ids = ov::Tensor();
        m_cached_token_type_ids = ov::Tensor();
        m_cached_deepstack_visual_embeds = ov::Tensor();
        m_cached_visual_pos_masks = ov::Tensor();
        m_cached_ngram_embeddings = ov::Tensor();
        m_has_large_prefill_tensors = false;
    }

    void _ensure_decode_remote_tensor(ov::Tensor& tensor,
                                      const ov::Shape& target_shape,
                                      ov::element::Type element_type,
                                      size_t batch_axis) {
        if (!tensor) {
            ov::Shape alloc_shape = target_shape;
            if (batch_axis < alloc_shape.size()) {
                alloc_shape[batch_axis] = std::max(alloc_shape[batch_axis], kDecodeStagingTokens);
            }
            tensor = m_remote_context.create_tensor(element_type, alloc_shape);
            if (alloc_shape != target_shape) {
                tensor.set_shape(target_shape);
            }
            return;
        }
        if (tensor.get_shape() != target_shape) {
            tensor.set_shape(target_shape);
        }
    }

    void _ensure_decode_host_tensor(ov::Tensor& tensor,
                                    const ov::Shape& target_shape,
                                    ov::element::Type element_type,
                                    size_t batch_axis,
                                    size_t* allocated_elems_out = nullptr) {
        if (!tensor) {
            ov::Shape alloc_shape = target_shape;
            if (batch_axis < alloc_shape.size()) {
                alloc_shape[batch_axis] = std::max(alloc_shape[batch_axis], kDecodeStagingTokens);
            }
            tensor = m_remote_context ? m_remote_context.create_host_tensor(element_type, alloc_shape)
                                      : ov::Tensor(element_type, alloc_shape);
            if (allocated_elems_out) {
                *allocated_elems_out = ov::shape_size(alloc_shape);
                if (m_remote_context) {
                    std::memset(tensor.data(), 0, tensor.get_byte_size());
                }
            }
            if (alloc_shape != target_shape) {
                tensor.set_shape(target_shape);
            }
            return;
        }
        if (tensor.get_shape() != target_shape) {
            tensor.set_shape(target_shape);
        }
        if (allocated_elems_out) {
            *allocated_elems_out = tensor.get_size();
        }
    }

    // Allocates/resizes a caller-owned host/USMHost tensor and binds it to m_request so that
    // m_request never retains an internal PLUGIN-owned reference when prefill staging is released.
    ov::Tensor _get_or_resize_managed_tensor(ov::Tensor& cached_tensor,
                                             const std::string& tensor_name,
                                             const ov::Shape& required_shape,
                                             ov::element::Type element_type) {
        if (!cached_tensor) {
            cached_tensor = m_remote_context ? m_remote_context.create_host_tensor(element_type, required_shape)
                                             : ov::Tensor(element_type, required_shape);
        } else if (cached_tensor.get_shape() != required_shape) {
            cached_tensor.set_shape(required_shape);
        }
        m_request.set_tensor(tensor_name, cached_tensor);
        return cached_tensor;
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

    void _ensure_block_indices_tensors_cached() {
        const size_t num_layers = m_use_per_layer_kv_block_indices ? m_num_decoder_layers : size_t(1);
        if (m_cached_block_indices_tensors.size() == num_layers) {
            return;
        }
        m_cached_block_indices_tensors.resize(num_layers);
        if (m_use_per_layer_kv_block_indices) {
            for (size_t i = 0; i < num_layers; ++i) {
                m_cached_block_indices_tensors[i] = m_request.get_tensor("block_indices." + std::to_string(i));
            }
        } else {
            m_cached_block_indices_tensors[0] = m_request.get_tensor("block_indices");
        }
    }

    // Fills indices for sequences in the order defined by scheduler_output
    void _fill_indices_from_block_tables(
        std::vector<ov::Tensor>& dst_tensors,
        const std::vector<SequenceGroup::Ptr>& sequence_groups,
        const ContinuousBatchingScheduler::Output& scheduler_output,
        const std::vector<std::map<size_t, std::vector<size_t>>>& seq_id_to_select_logical_idx_maps) {
        OPENVINO_ASSERT(seq_id_to_select_logical_idx_maps.size() == dst_tensors.size() ||
                        (dst_tensors.size() == 1 && !m_use_per_layer_kv_block_indices) ||
                        seq_id_to_select_logical_idx_maps.empty());
        bool is_fill_all = seq_id_to_select_logical_idx_maps.empty();
        size_t num_sequence_groups = scheduler_output.m_scheduled_sequence_groups_ids.size();
        std::vector<size_t> filled_blocks_per_layer(dst_tensors.size(), 0);


        for (size_t layer_idx = 0; layer_idx < dst_tensors.size(); layer_idx++) {
            auto block_indices_data = dst_tensors[layer_idx].data<int32_t>();
            for (size_t i = 0; i < num_sequence_groups; ++i) {
                size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i];
                SequenceGroup::CPtr sequence_group = sequence_groups[seq_group_id];
                std::vector<Sequence::CPtr> running_sequences = sequence_group->get_running_sequences();
                size_t num_running_sequences = running_sequences.size();

                for (size_t k = 0; k < num_running_sequences; ++k) {
                    Sequence::CPtr sequence = running_sequences[k];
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
                        const auto& seq_id_to_select_logical_idx_map = seq_id_to_select_logical_idx_maps[layer_idx];
                        auto sel_it = seq_id_to_select_logical_idx_map.find(seq_id);
                        if (sel_it == seq_id_to_select_logical_idx_map.end()) {
                            continue;  // sequence not being present in layer-specific map means it should be skipped entirely
                        }

                        const auto& select_logical_idxs = sel_it->second;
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
        for (size_t layer_idx = 0; layer_idx < dst_tensors.size(); layer_idx++) {
            size_t tensor_size = dst_tensors[layer_idx].get_size();
            size_t last_filled_element_idx = filled_blocks_per_layer[layer_idx];
            OPENVINO_ASSERT(tensor_size == last_filled_element_idx, "did not fill block_indices tensor at layer ", layer_idx, " completely, tensor size in elements ", tensor_size, ", last filled idx ", last_filled_element_idx);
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
        _ensure_block_indices_tensors_cached();
        const size_t num_layers = m_cached_block_indices_tensors.size();
        const size_t num_sequence_groups = scheduler_output.m_scheduled_sequence_groups_ids.size();

        if (seq_id_to_skipped_blocks_map.empty()) {
            // Fast path (no sparse block skipping): zero std::map / std::vector / std::iota heap churn
            for (size_t layer_idx = 0; layer_idx < num_layers; ++layer_idx) {
                size_t total_blocks = 0;
                for (size_t i = 0; i < num_sequence_groups; ++i) {
                    const SequenceGroup::CPtr& sequence_group = sequence_groups[scheduler_output.m_scheduled_sequence_groups_ids[i]];
                    for (const auto& sequence : sequence_group->get_running_sequences()) {
                        total_blocks += scheduler_output.get_kv_block_tables(sequence->get_id())[layer_idx].size();
                    }
                }
                auto& blk_tensor = m_cached_block_indices_tensors[layer_idx];
                if (blk_tensor.get_shape() != ov::Shape{total_blocks}) {
                    blk_tensor.set_shape({total_blocks});
                }
            }
            static const std::vector<std::map<size_t, std::vector<size_t>>> empty_maps;
            _fill_indices_from_block_tables(m_cached_block_indices_tensors, sequence_groups, scheduler_output, empty_maps);
            return;
        }

        std::vector<size_t> num_blocks_per_layer(num_layers, 0);
        std::vector<std::map<size_t, std::vector<size_t>>> seq_id_to_select_logical_idx_map(m_num_decoder_layers);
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
                    auto skip_it = seq_id_to_skipped_blocks_map.find(seq_id);
                    if (skip_it != seq_id_to_skipped_blocks_map.end()) {
                        const auto& skip_set = skip_it->second;
                        OPENVINO_ASSERT(num_blocks >= skip_set.size());
                        std::vector<size_t> remaining_logical_block_ids;
                        remaining_logical_block_ids.reserve(num_blocks - skip_set.size());
                        for (size_t j = 0; j < num_blocks; j++) {
                            if (skip_set.find(j) == skip_set.end()) {
                                remaining_logical_block_ids.push_back(j);
                            }
                        }
                        num_blocks_per_layer[layer_idx] += remaining_logical_block_ids.size();
                        seq_id_to_select_logical_idx_map[layer_idx][seq_id] = std::move(remaining_logical_block_ids);
                    } else {
                        auto& vec = seq_id_to_select_logical_idx_map[layer_idx][seq_id];
                        vec.resize(num_blocks);
                        std::iota(vec.begin(), vec.end(), 0);
                        num_blocks_per_layer[layer_idx] += num_blocks;
                    }
                }
            }
        }

        for (size_t i = 0; i < num_layers; i++) {
            if (m_cached_block_indices_tensors[i].get_shape() != ov::Shape{num_blocks_per_layer[i]}) {
                m_cached_block_indices_tensors[i].set_shape({num_blocks_per_layer[i]});
            }
        }

        _fill_indices_from_block_tables(m_cached_block_indices_tensors, sequence_groups, scheduler_output, seq_id_to_select_logical_idx_map);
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
        for (size_t i = 0; i < num_sequence_groups; ++i) {
            size_t seq_group_id = scheduler_output.m_scheduled_sequence_groups_ids[i];
            SequenceGroup::CPtr sequence_group = sequence_groups[seq_group_id];
            std::vector<Sequence::CPtr> running_sequences = sequence_group->get_running_sequences();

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
