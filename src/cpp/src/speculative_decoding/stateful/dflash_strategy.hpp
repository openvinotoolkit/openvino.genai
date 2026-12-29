// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>

#include "model_desc.hpp"
#include "openvino/genai/streamer_base.hpp"
#include "openvino/runtime/infer_request.hpp"
#include "sampling/sampler.hpp"
#include "sequence_group.hpp"
#include "utils.hpp"
#include "visual_language/embedding_model.hpp"

namespace ov {
namespace genai {

/**
 * @brief DFlash speculative decoding with stateful models on NPU, the target and the draft both run by NPUW LLM.
 *
 * The target verifies the anchor and the drafted tokens in one step (NPUW_EAGLE). The draft reads the target's hidden
 * states and predicts a block of tokens at once; its lm_head is a copy of the target's, and the Markov head runs on
 * CPU. Sampling, stop criteria and streaming go through the caller's Sampler and SequenceGroup.
 */
class StatefulDFlash {
public:
    StatefulDFlash(const std::shared_ptr<ov::Model>& target,
                   ov::AnyMap target_properties,
                   const utils::KVAxesPosition& kv_pos,
                   ModelDesc draft,
                   EmbeddingsModel::Ptr embedding);

    ov::CompiledModel compiled_target() const {
        return m_compiled_target;
    }

    ov::InferRequest target_request() const {
        return m_target;
    }

    size_t max_prompt_len() const {
        return m_max_prompt_len;
    }

    /// @brief Greedy generation for one request whose prompt is given as embeddings.
    utils::GenerationFinishInfo generate(const ov::Tensor& inputs_embeds,
                                         const SequenceGroup::Ptr& sequence_group,
                                         Sampler& sampler,
                                         const std::shared_ptr<StreamerBase>& streamer);

private:
    struct TargetOutput {
        ov::Tensor logits;  // [1, min(rows, block), vocab] of the last rows
        ov::Tensor hidden;  // [1, rows, width]
    };

    TargetOutput run_target(const ov::Tensor& embeds, size_t start);
    ov::Tensor run_draft(const ov::Tensor& context, const ov::Tensor& block_embeds);
    std::vector<int64_t> draft_candidates(const ov::Tensor& context, int64_t anchor);
    ov::Tensor embed(const std::vector<int64_t>& token_ids);

    EmbeddingsModel::Ptr m_embedding;
    ov::CompiledModel m_compiled_target;
    ov::InferRequest m_target;
    ov::InferRequest m_draft;
    ov::InferRequest m_lm_head;
    ov::InferRequest m_markov;
    int64_t m_mask_token_id = 0;
    size_t m_block_size = 0;  // the anchor and up to block_size - 1 drafted tokens
    size_t m_candidate_offset = 1;
    size_t m_max_prompt_len = 0;
    size_t m_target_capacity = 0;  // past tokens the KV caches hold
    size_t m_draft_capacity = 0;
    size_t m_draft_filled = 0;
};

}  // namespace genai
}  // namespace ov
