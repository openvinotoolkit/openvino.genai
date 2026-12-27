// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <exception>
#include <future>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "fast_draft_strategy.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/tensor.hpp"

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

namespace detail {

// The next step mutates requests before waiting for this future. Read the pipeline only on the
// decoding thread and pass the worker the update vectors and tensor handles it needs for inference.
template <class Pipeline, class Wrapper>
std::future<void> launch_eagle3_kv_update(const std::shared_ptr<Pipeline>& pipeline,
                                         const std::shared_ptr<Wrapper>& wrapper) {
    try {
        const auto requests = pipeline->get_generated_requests();
        std::vector<int32_t> indices, begins;
        pipeline->collect_block_update_info(requests, indices, begins);
        if (indices.empty()) {
            return {};
        }

        auto blocks = pipeline->get_tensor_by_name("block_indices");
        auto block_begins = pipeline->get_tensor_by_name("block_indices_begins");
        std::vector<ov::Tensor> keys, values;
        for (const auto& input : wrapper->get_compiled_model().inputs()) {
            const auto name = input.get_any_name();
            if (name.find("key_cache.") != 0) {
                continue;
            }
            const auto layer = std::stoul(name.substr(std::string("key_cache.").size()));
            if (layer >= keys.size()) {
                keys.resize(layer + 1);
                values.resize(layer + 1);
            }
            keys[layer] = pipeline->get_tensor_by_name(name);
            values[layer] = pipeline->get_tensor_by_name("value_cache." + std::to_string(layer));
        }

        return std::async(std::launch::async,
                          [wrapper, blocks, block_begins, indices = std::move(indices), begins = std::move(begins),
                           keys = std::move(keys), values = std::move(values)]() mutable {
                              ov::Tensor update_indices(ov::element::i32, {indices.size()}, indices.data());
                              ov::Tensor update_begins(ov::element::i32, {begins.size()}, begins.data());
                              wrapper->infer(blocks, block_begins, update_indices, update_begins, keys, values);
                          });
    } catch (...) {
        // Report preparation errors at the same synchronization point as inference errors.
        std::promise<void> failed_update;
        failed_update.set_exception(std::current_exception());
        return failed_update.get_future();
    }
}

}  // namespace detail

class ContinuousBatchingPipeline::Eagle3DecodingImpl : public ContinuousBatchingPipeline::SpeculativeDecodingImpl {
public:
    template<class Impl>
    friend std::vector<EncodedGenerationResult> generate_common(
        Impl*,
        const std::vector<ov::Tensor>&,
        const std::vector<GenerationConfig>&,
        const StreamerVariant&,
        std::optional<std::vector<ov::Tensor>>,
        std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>,
        std::optional<std::vector<ov::Tensor>>,
        const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>&,
        GenerateStrategy&);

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
protected:
    void align_request_pair_processed_prefix(uint64_t request_id) override;
    void validate_awaiting_requests(const std::vector<SequenceGroup::Ptr>& main_awaiting_requests,
                                    const std::vector<SequenceGroup::Ptr>& draft_awaiting_requests) const override;
    void update_eagle_pipeline_params(const std::shared_ptr<ov::op::v0::Constant>& d2t_tensor);
    void prepare_inputs_embedder(const GenerationConfig& sampling_params) const override;
    std::unordered_map<std::string, ov::Tensor> prepare_lm_extra_inputs(
        std::unordered_map<std::string, ov::Tensor> lm_extra_inputs) const override;
    ov::Tensor create_draft_input(const ov::Tensor& original_input);
    // Creates draft model input by removing the first token from the original input sequence.
    ov::Tensor create_draft_input_ids(const ov::Tensor& original_input_ids);
    // the wrapper for executing kv cache update model in eagle3 pipeline
    std::shared_ptr<KVUpdateWrapper> m_kv_update_wrapper;
    ov::Tensor create_draft_input_embeddings(const ov::Tensor& original_input_embeddings);
    static ov::Tensor trim_first_token_sequence_tensor(const ov::Tensor& tensor, const char* tensor_name);
};
}
