// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "continuous_batching/pipeline_impl.hpp"
#include "npu_paged_kernel.hpp"
#include "utils.hpp"
#include "visual_language/inputs_embedder.hpp"

namespace ov::genai {

// A model with paged attention in its own NPU kernel has static inputs and returns one row of logits, so it runs one
// request at a time with one sequence.
class ContinuousBatchingPipeline::ContinuousBatchingImpl::NpuPagedKernel
    : public ContinuousBatchingPipeline::ContinuousBatchingImpl {
public:
    using ContinuousBatchingImpl::add_request;
    using ContinuousBatchingImpl::ContinuousBatchingImpl;

    GenerationHandle add_request(uint64_t request_id,
                                 const ov::Tensor& input_ids,
                                 const GenerationConfig& sampling_params,
                                 std::optional<ov::Tensor> prompt_ids,
                                 std::optional<std::unordered_map<std::string, ov::Tensor>> lm_extra_inputs) override {
        // Refused here: an error in step() fails every later request of the pipeline.
        OPENVINO_ASSERT(!sampling_params.echo && sampling_params.num_beams == 1 &&
                            sampling_params.num_return_sequences == 1 && !sampling_params.is_tree_search(),
                        "This model returns the logits of one token per step: echo, beam search, tree search and "
                        "several return sequences are not supported");
        OPENVINO_ASSERT(!lm_extra_inputs || lm_extra_inputs->count("token_type_ids") == 0,
                        "The NPU paged-kernel model does not take the token_type_ids of its embedding models");
        // M-RoPE embedders give [3 or 4, 1, tokens]
        OPENVINO_ASSERT(
            !m_inputs_embedder ||
                m_inputs_embedder->get_position_ids(input_ids.get_shape().at(1), 0).first.get_shape().size() < 3,
            "The NPU paged-kernel model takes one position per token, its embedding models give multimodal positions");
        return ContinuousBatchingImpl::add_request(request_id,
                                                   input_ids,
                                                   sampling_params,
                                                   std::move(prompt_ids),
                                                   std::move(lm_extra_inputs));
    }

    // Restored cached blocks are pinned, so a request restores them when it is admitted, not while it waits.
    void initialize_prefix_cache(const SequenceGroup::Ptr&) override {}

protected:
    // dynamic_split_fuse does not enforce max_num_seqs, so admission does.
    void _pull_awaiting_requests() override {
        std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
        if (m_requests.empty() && !m_awaiting_requests.empty()) {
            const SequenceGroup::Ptr group = m_awaiting_requests.front();
            ContinuousBatchingImpl::initialize_prefix_cache(group);
            group->set_num_prefix_cache_hit_tokens(group->get_num_processed_tokens());
            m_requests.push_back(group);
            m_awaiting_requests.erase(m_awaiting_requests.begin());
        }
        m_pipeline_metrics.requests = m_requests.size();
    }
};

std::shared_ptr<ContinuousBatchingPipeline::ContinuousBatchingImpl>
ContinuousBatchingPipeline::ContinuousBatchingImpl::create(const std::shared_ptr<ov::Model>& model,
                                                           std::shared_ptr<InputsEmbedder> inputs_embedder,
                                                           const Tokenizer& tokenizer,
                                                           const SchedulerConfig& scheduler_config,
                                                           const std::string& device,
                                                           const ov::AnyMap& properties,
                                                           const GenerationConfig& generation_config) {
    if (utils::is_npu_paged_kernel(model)) {
        OPENVINO_ASSERT(!inputs_embedder || !utils::has_input(model, "per_layer_inputs") ||
                            inputs_embedder->get_per_layer_embeddings_callback(),
                        "The model takes per_layer_inputs, which the embedding models of this VLM do not produce");
        return inputs_embedder ? std::make_shared<NpuPagedKernel>(model,
                                                                  inputs_embedder,
                                                                  tokenizer,
                                                                  scheduler_config,
                                                                  device,
                                                                  properties,
                                                                  generation_config)
                               : std::make_shared<NpuPagedKernel>(model,
                                                                  tokenizer,
                                                                  scheduler_config,
                                                                  device,
                                                                  properties,
                                                                  generation_config);
    }
    return inputs_embedder ? std::make_shared<ContinuousBatchingImpl>(model,
                                                                      inputs_embedder,
                                                                      tokenizer,
                                                                      scheduler_config,
                                                                      device,
                                                                      properties,
                                                                      generation_config)
                           : std::make_shared<ContinuousBatchingImpl>(model,
                                                                      tokenizer,
                                                                      scheduler_config,
                                                                      device,
                                                                      properties,
                                                                      generation_config);
}

}  // namespace ov::genai
