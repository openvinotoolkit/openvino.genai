// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "continuous_batching/speculation_hook.hpp"
#include "speculative_decoding/speculative_decoding_metrics.hpp"

namespace ov::genai {

/// @brief The tokens after the first earlier match of the longest trailing n-gram, at most max_candidates.
TokenIds find_prompt_lookup_candidates(const TokenIds& input_ids, size_t max_candidates, size_t max_ngram_size);

/// @brief Proposes candidates by n-gram lookup in the prompt and generated tokens, and records window acceptance.
class PromptLookupHook final : public ISpeculationHook {
public:
    // Linear attention needs a static window width.
    bool pads_short_proposals() const override {
        return true;
    }
    void on_step_result(const SequenceGroup::Ptr& request, const SpeculationStepResult& result) override;
    void on_request_removed(uint64_t request_id, GenerationStatus status) override;
    SpeculationProposal propose_candidates(const SequenceGroup::Ptr& request,
                                           const Sequence::Ptr& sequence,
                                           size_t max_candidates) override;
    SpeculativeDecodingMetrics get_metrics() const;

private:
    SpeculativeDecodingMetrics m_metrics;
};

}  // namespace ov::genai
