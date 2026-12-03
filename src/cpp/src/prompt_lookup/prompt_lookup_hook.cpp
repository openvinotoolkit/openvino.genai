// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "prompt_lookup/prompt_lookup_hook.hpp"

#include <algorithm>

namespace ov::genai {

TokenIds find_prompt_lookup_candidates(const TokenIds& input_ids, size_t max_candidates, size_t max_ngram_size) {
    if (max_candidates == 0) {
        return {};
    }
    const size_t input_length = input_ids.size();
    if (max_ngram_size >= input_length) {
        // Longer n-grams would overlap their own match.
        max_ngram_size = input_length / 2;
    }
    for (size_t ngram_size = max_ngram_size; ngram_size > 0; --ngram_size) {
        const auto ngram_begin = input_ids.cend() - static_cast<std::ptrdiff_t>(ngram_size);
        for (size_t start = 0; start + ngram_size < input_length; ++start) {
            if (!std::equal(ngram_begin, input_ids.cend(), input_ids.cbegin() + static_cast<std::ptrdiff_t>(start))) {
                continue;
            }
            const size_t candidates_begin = start + ngram_size;
            const size_t num_candidates = std::min(input_length - candidates_begin, max_candidates);
            const auto first = input_ids.cbegin() + static_cast<std::ptrdiff_t>(candidates_begin);
            return TokenIds(first, first + static_cast<std::ptrdiff_t>(num_candidates));
        }
    }
    return {};
}

void PromptLookupHook::on_step_result(const SequenceGroup::Ptr& request, const SpeculationStepResult& result) {
    const SamplerOutput::ValidatedWindow& window = result.window;
    if (window.num_candidates == 0) {
        return;
    }
    const int64_t request_id = static_cast<int64_t>(request->get_request_id());
    m_metrics.update_acceptance_rate(
        request_id,
        100.f * static_cast<float>(window.num_accepted) / static_cast<float>(window.num_candidates));
    m_metrics.update_draft_accepted_tokens(request_id, window.num_accepted);
}

void PromptLookupHook::on_request_removed(uint64_t request_id, GenerationStatus /*status*/) {
    m_metrics.remove_request(static_cast<int64_t>(request_id));
}

SpeculationProposal PromptLookupHook::propose_candidates(const SequenceGroup::Ptr& request,
                                                         const Sequence::Ptr& sequence,
                                                         size_t max_candidates) {
    TokenIds input_ids = request->get_prompt_ids();
    const TokenIds& generated_ids = sequence->get_generated_ids();
    input_ids.insert(input_ids.end(), generated_ids.begin(), generated_ids.end());
    return {find_prompt_lookup_candidates(input_ids, max_candidates, request->get_sampling_parameters().max_ngram_size)};
}

SpeculativeDecodingMetrics PromptLookupHook::get_metrics() const {
    return m_metrics;
}

}  // namespace ov::genai
