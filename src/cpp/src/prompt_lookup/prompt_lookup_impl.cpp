// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "prompt_lookup/prompt_lookup_impl.hpp"

namespace ov::genai {

namespace {

void assert_prompt_lookup(const GenerationConfig& config) {
    OPENVINO_ASSERT(config.is_prompt_lookup(),
                    "`max_ngram_size` && `num_assistant_tokens` should be specified for `prompt lookup decoding`");
}

}  // namespace

ContinuousBatchingPipeline::PromptLookupImpl::PromptLookupImpl(const std::shared_ptr<ov::Model>& model,
                                                               const Tokenizer& tokenizer,
                                                               const SchedulerConfig& scheduler_config,
                                                               const std::string& device,
                                                               const ov::AnyMap& properties,
                                                               const ov::genai::GenerationConfig& generation_config)
    : m_hook{std::make_shared<PromptLookupHook>()},
      m_pipeline{std::make_shared<ContinuousBatchingImpl>(model,
                                                          tokenizer,
                                                          scheduler_config,
                                                          device,
                                                          properties,
                                                          generation_config,
                                                          true)} {
    m_tokenizer = tokenizer;
    m_pipeline->set_speculation_hook(m_hook);
}

ContinuousBatchingPipeline::PromptLookupImpl::PromptLookupImpl(const std::shared_ptr<ov::Model>& model,
                                                               const std::shared_ptr<InputsEmbedder>& embedder,
                                                               const Tokenizer& tokenizer,
                                                               const SchedulerConfig& scheduler_config,
                                                               const std::string& device,
                                                               const ov::AnyMap& properties,
                                                               const ov::genai::GenerationConfig& generation_config)
    : m_hook{std::make_shared<PromptLookupHook>()},
      m_pipeline{std::make_shared<ContinuousBatchingImpl>(model,
                                                          embedder,
                                                          tokenizer,
                                                          scheduler_config,
                                                          device,
                                                          properties,
                                                          generation_config,
                                                          true)} {
    m_tokenizer = tokenizer;
    m_inputs_embedder = embedder;
    m_model_input_type = ModelInputType::EMBEDDINGS;
    m_embeddings_registry = std::make_shared<EmbeddingsRegistry>();
    m_pipeline->set_speculation_hook(m_hook);
}

GenerationHandle
ContinuousBatchingPipeline::PromptLookupImpl::add_request(uint64_t request_id,
                                                          const ov::Tensor& input_ids,
                                                          const ov::genai::GenerationConfig& sampling_params,
                                                          std::optional<ov::Tensor> prompt_ids,
                                                          std::optional<std::unordered_map<std::string, ov::Tensor>> lm_extra_inputs) {
    assert_prompt_lookup(sampling_params);
    return m_pipeline->add_request(request_id,
                                   input_ids,
                                   sampling_params,
                                   prompt_ids,
                                   lm_extra_inputs);
}

GenerationHandle
ContinuousBatchingPipeline::PromptLookupImpl::add_request(uint64_t request_id,
                                                          const std::string& prompt,
                                                          const ov::genai::GenerationConfig& sampling_params) {
    assert_prompt_lookup(sampling_params);
    return m_pipeline->add_request(request_id, prompt, sampling_params);
}

bool ContinuousBatchingPipeline::PromptLookupImpl::has_non_finished_requests() {
    return m_pipeline->has_non_finished_requests();
}

void ContinuousBatchingPipeline::PromptLookupImpl::step() {
    m_pipeline->step();
    m_pipeline_metrics = m_pipeline->get_metrics();
}

std::vector<EncodedGenerationResult>
ContinuousBatchingPipeline::PromptLookupImpl::generate(const std::vector<ov::Tensor>& input_ids,
                                                       const std::vector<GenerationConfig>& sampling_params,
                                                       const StreamerVariant& streamer,
                                                       const std::optional<std::vector<std::pair<ov::Tensor, std::optional<int64_t>>>>& position_ids,
                                                       const std::optional<std::vector<ov::Tensor>>& prompt_ids,
                                                       const std::optional<std::vector<std::unordered_map<std::string, ov::Tensor>>>& lm_extra_inputs_list) {
    // Requests added by the delegated generate bypass this class's add_request and its check.
    for (const GenerationConfig& config : sampling_params) {
        assert_prompt_lookup(config);
    }
    std::vector<EncodedGenerationResult> results =
        m_pipeline->generate(input_ids, sampling_params, streamer, position_ids, prompt_ids, lm_extra_inputs_list);
    m_pipeline_metrics = m_pipeline->get_metrics();
    return results;
}

SpeculativeDecodingMetrics ContinuousBatchingPipeline::PromptLookupImpl::get_metrics() const {
    return m_hook->get_metrics();
}

}  // namespace ov::genai
