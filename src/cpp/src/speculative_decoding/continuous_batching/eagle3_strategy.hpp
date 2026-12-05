// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <future>

#include "fast_draft_strategy.hpp"
#include "openvino/op/constant.hpp"

namespace ov::genai {
class KVUpdateWrapper {
public:
    KVUpdateWrapper() = default;
    explicit KVUpdateWrapper(const ov::genai::ModelDesc& kv_model_desc);
    ~KVUpdateWrapper() = default;
    void infer(const ov::Tensor& block_indices,
                          const ov::Tensor& block_indices_begins,
                          const ov::Tensor& block_update_indices,
                          const ov::Tensor& block_update_indices_begins,
                          const std::vector<ov::Tensor>& key_caches,
                          const std::vector<ov::Tensor>& value_caches) {
                            // set input tensors
                            m_request.set_tensor("block_indices", block_indices);
                            m_request.set_tensor("block_indices_begins", block_indices_begins);
                            m_request.set_tensor("block_update_indices", block_update_indices);
                            m_request.set_tensor("block_update_indices_begins", block_update_indices_begins);
                            for (size_t i = 0; i < key_caches.size(); ++i) {
                                m_request.set_tensor("key_cache." + std::to_string(i), key_caches[i]);
                            }
                            for (size_t i = 0; i < value_caches.size(); ++i) {
                                m_request.set_tensor("value_cache." + std::to_string(i), value_caches[i]);
                            }
                            // infer and get output tensors
                            m_request.infer();
                        }

    const ov::CompiledModel& get_compiled_model() const {
        return m_compiled_model;
    }

private:
    ov::CompiledModel m_compiled_model;
    mutable ov::InferRequest m_request;
};
class ContinuousBatchingPipeline::Eagle3DecodingImpl : public ContinuousBatchingPipeline::SpeculativeDecodingImpl {
public:
    Eagle3DecodingImpl(const ov::genai::ModelDesc& main_model_desc, const ov::genai::ModelDesc& draft_model_desc, const std::vector<int>& hidden_layers_to_abstract);

    std::vector<EncodedGenerationResult>
    generate(const std::vector<ov::Tensor>& input_ids,
             const std::vector<GenerationConfig>& sampling_params,
             const StreamerVariant& streamer,
             const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids = std::nullopt,
             const std::optional<std::vector<ov::Tensor>>& prompt_ids = std::nullopt,
             const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list = std::nullopt) override;

    void step() override;

    GenerationHandle add_request(uint64_t request_id,
                                 const ov::Tensor& input_ids,
                                 const ov::genai::GenerationConfig& sampling_params,
                                 std::optional<ov::Tensor> prompt_ids = std::nullopt,
                                 std::optional<std::unordered_map<std::string, ov::Tensor>> lm_extra_inputs = std::nullopt) override;

    GenerationHandle add_request(uint64_t request_id,
                                 const std::string& prompt,
                                 const ov::genai::GenerationConfig& sampling_params) override;

    ~Eagle3DecodingImpl();

protected:
    /// @brief Moves the accepted rows of one tree window to their final positions in the main KV cache; it runs on
    /// a worker thread, between the end of a main step and the next main forward.
    using KVReorder =
        std::function<void(const ov::Tensor& block_update_indices, const ov::Tensor& block_update_indices_begins)>;

    /// @brief Runs a core main with draft behind a DraftPipelineHook.
    Eagle3DecodingImpl(std::shared_ptr<ContinuousBatchingImpl> main,
                       std::shared_ptr<ContinuousBatchingForEagle3DecodingImpl> draft,
                       const std::shared_ptr<ov::op::v0::Constant>& d2t,
                       KVReorder kv_reorder);
    // Restores and rewinds the awaiting draft copy to the processed prefix it shares with main_request; returns it.
    size_t align_restored_prefix(const SequenceGroup::Ptr& main_request);
    void prepare_inputs_embedder(const GenerationConfig& sampling_params) const override;
    std::unordered_map<std::string, ov::Tensor> prepare_lm_extra_inputs(
        std::unordered_map<std::string, ov::Tensor> lm_extra_inputs) const override;
    ov::Tensor create_draft_input(const ov::Tensor& original_input);
    // Creates draft model input by removing the first token from the original input sequence.
    ov::Tensor create_draft_input_ids(const ov::Tensor& original_input_ids);
    ov::Tensor create_draft_input_embeddings(const ov::Tensor& original_input_embeddings);
    static ov::Tensor trim_first_token_sequence_tensor(const ov::Tensor& tensor, const char* tensor_name);

    // A linear-attention main with prefix caching may restore a shorter prefix than the aligned one, and the draft
    // would then import fewer hidden rows than it schedules tokens.
    bool m_main_may_restore_below_aligned_prefix = false;

private:
    struct Eagle3Pipelines {
        std::shared_ptr<ContinuousBatchingImpl> main;
        std::shared_ptr<ContinuousBatchingForEagle3DecodingImpl> draft;
        std::shared_ptr<ov::op::v0::Constant> d2t;
        KVReorder kv_reorder;
        bool main_may_restore_below_aligned_prefix = false;
    };

    explicit Eagle3DecodingImpl(Eagle3Pipelines pipelines);
    static Eagle3Pipelines create_pipelines(const ov::genai::ModelDesc& main_model_desc,
                                            const ov::genai::ModelDesc& draft_model_desc,
                                            const std::vector<int>& hidden_layers);
    // The draft reads the main hidden rows on its first forward of a step and its own rows on the later ones.
    static void configure_draft(ContinuousBatchingForEagle3DecodingImpl& draft,
                                const std::shared_ptr<ov::op::v0::Constant>& d2t);
    // True when the request gets no draft copy. It rejects duplicate draft requests and drafting on a main that may
    // restore below the aligned prefix.
    bool runs_main_only(uint64_t request_id, const GenerationConfig& sampling_params);
    // Starts the KV reorder of the tree window in result, if the accepted path moved any row.
    void launch_kv_reorder(const SpeculationStepResult& result);
    // Waits for the reorder in flight and rethrows its error.
    void join_kv_reorder();

    KVReorder m_kv_reorder;
    // The reorder in flight; it runs between the end of a main step and the next main forward.
    std::future<void> m_kv_reorder_future;
};
}
