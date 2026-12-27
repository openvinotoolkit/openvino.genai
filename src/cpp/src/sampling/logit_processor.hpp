// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cmath>
#include <map>
#include <optional>

#include "openvino/genai/generation_config.hpp"
#include "sampling/logit_transformers.hpp"
#include "sampling/structured_output/structured_output_controller.hpp"

namespace ov::genai {
class LogitProcessor {
protected:
    std::vector<std::shared_ptr<LogitTransformers::ILogitTransformer>> m_logit_transformers;
    std::vector<std::shared_ptr<LogitTransformers::IStatefulLogitTransformer>> m_stateful_logit_transformers;

    std::shared_ptr<std::map<int64_t, size_t>> m_unique_generated_token_ids = std::shared_ptr<std::map<int64_t, size_t>>(new std::map<int64_t, size_t>);
    std::shared_ptr<std::set<int64_t>> m_unique_prompt_token_ids = std::shared_ptr<std::set<int64_t>>(new std::set<int64_t>);
    // m_unique_generated_token_ids counts the tokens of the active sequence. The parallel samples of a request
    // (num_return_sequences > 1) share the logit processor, so the counts of the other sequences are kept here.
    std::optional<uint64_t> m_active_sequence_id;
    std::map<uint64_t, std::map<int64_t, size_t>> m_inactive_generated_token_ids;
    size_t m_generated_tokens = 0;
    // The prompt followed by the generated tokens of the sequence sampled next. Set only for the n-gram ban.
    std::shared_ptr<LogitTransformers::TokenIds> m_token_ids = nullptr;
    size_t m_prompt_len = 0;

    // speculative decoding parameters
    float m_assistant_confidence_threshold = 0.f;


public:
    LogitProcessor(const ov::genai::GenerationConfig& sampling_params,
                   const LogitTransformers::TokenIds& input_ids,
                   std::shared_ptr<ov::genai::StructuredOutputController> structured_output_controller = nullptr,
                   const std::set<int64_t>& suppressed_token_ids = {}
    ) {
        for (const auto& input_id : input_ids) {
            // a negative id is a placeholder of an image embedding, not a token to penalize
            if (input_id >= 0) {
                m_unique_prompt_token_ids->insert(input_id);
            }
        }

        // When logprobs > 0: snapshot the full-vocab log-partition function (LSE) and copy
        // all logits to m_vector BEFORE any transform runs.  This keeps m_data pristine so
        // returned log-probabilities are normalised over the raw model output:
        //   log p_i = m_data[i] − m_full_vocab_log_sum_exp
        // All subsequent transforms (EOSPenalty, grammar, penalties, TopK/Temp/TopP) operate
        // on m_vector because is_vector_initialized() will be true from this point on.
        if ((sampling_params.is_multinomial() || sampling_params.is_greedy_decoding()) && sampling_params.logprobs > 0) {
            m_logit_transformers.push_back(std::make_shared<LogitTransformers::FullVocabLogSumExpTransform>());
            m_logit_transformers.push_back(std::make_shared<LogitTransformers::CopyLogitsToVectorTransform>());
        }

        if (!suppressed_token_ids.empty()) {
            m_logit_transformers.push_back(
                std::make_shared<LogitTransformers::SuppressTokensTransform>(suppressed_token_ids));
        }

        if (sampling_params.min_new_tokens > 0) {
            m_logit_transformers.push_back(std::make_shared<LogitTransformers::EOSPenaltyTransform>(
                sampling_params.stop_token_ids, sampling_params.min_new_tokens));
        }

        OPENVINO_ASSERT(structured_output_controller != nullptr || !sampling_params.is_structured_output_generation(), "Structured output controller is not set for structured output generation");
        if (sampling_params.is_structured_output_generation() && structured_output_controller != nullptr) {
            auto transformer = structured_output_controller->get_logits_transformer(sampling_params);
            m_logit_transformers.push_back(transformer);
            m_stateful_logit_transformers.emplace_back(std::dynamic_pointer_cast<LogitTransformers::IStatefulLogitTransformer>(transformer));
        }

        if (sampling_params.is_multinomial() || sampling_params.is_greedy_decoding()) {
            if (sampling_params.repetition_penalty != 1.0f) {
                auto transformer = std::make_shared<LogitTransformers::RepetitionPenaltyTransform>(sampling_params.repetition_penalty);
                transformer->set_unique_prompt_token_ids(m_unique_prompt_token_ids);
                transformer->set_unique_generated_token_ids(m_unique_generated_token_ids);
                m_logit_transformers.push_back(transformer);
            }
            if (sampling_params.presence_penalty != 0.0f) {
                auto transformer = std::make_shared<LogitTransformers::PresencePenaltyTransform>(sampling_params.presence_penalty);
                transformer->set_unique_generated_token_ids(m_unique_generated_token_ids);
                m_logit_transformers.push_back(transformer);
            }
            if (sampling_params.frequency_penalty != 0.0f) {
                auto transformer = std::make_shared<LogitTransformers::FrequencyPenaltyTransform>(sampling_params.frequency_penalty);
                transformer->set_unique_generated_token_ids(m_unique_generated_token_ids);
                m_logit_transformers.push_back(transformer);
            }
            // 0 disables the n-gram ban, as in Hugging Face
            if (sampling_params.no_repeat_ngram_size > 0 &&
                sampling_params.no_repeat_ngram_size != std::numeric_limits<size_t>::max()) {
                m_token_ids = std::make_shared<LogitTransformers::TokenIds>(input_ids);
                m_prompt_len = input_ids.size();
                auto transformer =
                    std::make_shared<LogitTransformers::NoRepeatNgramTransform>(sampling_params.no_repeat_ngram_size);
                transformer->set_token_ids(m_token_ids);
                m_logit_transformers.push_back(transformer);
            }

            if (sampling_params.is_multinomial()) {
                // Order: top_k → temperature → min_p → top_p
                //
                // top_k first: temperature scaling only changes magnitude, we would pick same K tokens
                // regardless of temperature and if we filter top_k first, temperature scaling runs on smaller vector
                //
                // min_p / top_p: by the time they run, m_vector holds normalised probabilities from temperature transform

                const bool top_k_active = (sampling_params.top_k > 0 &&
                                           sampling_params.top_k < std::numeric_limits<size_t>::max());
                if (top_k_active) {
                    m_logit_transformers.push_back(std::make_shared<LogitTransformers::TopKFilter>(sampling_params.top_k));
                }
                // Defer expf to the draw step (fused CDF scan) only when ALL conditions hold:
                //   1. top_k > 0: TopKFilter already populated m_vector with K candidates
                //      in arbitrary order (not sorted).
                //   2. top_p == 1.0: TopPFilter will NOT run (it requires normalised probs).
                //   3. min_p == 0.0: MinPFilter will NOT run (it also requires normalised probs).
                // When deferred, TemperatureLogitTransform only scales logits by 1/T;
                // SamplingDistribution computes the expf.
                const bool min_p_active = (sampling_params.min_p > 0.0f);
                const bool defer_expf = top_k_active && (sampling_params.top_p == 1.0f) && !min_p_active;
                m_logit_transformers.push_back(std::make_shared<LogitTransformers::TemperatureLogitTransform>(
                    sampling_params.temperature, defer_expf));
                if (min_p_active) {
                    m_logit_transformers.push_back(std::make_shared<LogitTransformers::MinPFilter>(sampling_params.min_p));
                }
                if (sampling_params.top_p != 1.0f) {
                    m_logit_transformers.push_back(std::make_shared<LogitTransformers::TopPFilter>(sampling_params.top_p));
                }
            }
            if (sampling_params.assistant_confidence_threshold > 0) {
                m_assistant_confidence_threshold = sampling_params.assistant_confidence_threshold;
            }

            // Reasoning budget must run last: upstream filters (top_k/top_p/min_p) have already
            // truncated the candidate set, and force-closing replaces the whole set with the
            // end-of-reasoning token so it is drawable even if the filters would drop it.
            if (sampling_params.is_reasoning_budget_enabled()) {
                auto transformer = std::make_shared<LogitTransformers::ThinkingBudgetTransform>(
                    sampling_params.reasoning_config->budget,
                    sampling_params.reasoning_config->end_token_id);
                m_logit_transformers.push_back(transformer);
                m_stateful_logit_transformers.emplace_back(transformer);
            }
        }
    }

    float get_assistant_confidence_threshold() {
        return m_assistant_confidence_threshold;
    }

    void apply(Logits& logits) {
        for (const auto& transformer : m_logit_transformers) {
            if (transformer->is_applicable(m_generated_tokens)) {
                transformer->apply(logits);
            }
        }
    }

    // Makes the penalties and register_new_generated_token() use the generated tokens of the given sequence. A sequence
    // seen for the first time starts with the tokens of the sequence it was forked from, if any.
    void set_active_sequence(uint64_t sequence_id, std::optional<uint64_t> parent_sequence_id = std::nullopt) {
        if (!m_active_sequence_id) {
            // The tokens registered so far belong to the first sequence.
            m_active_sequence_id = sequence_id;
            return;
        }
        if (*m_active_sequence_id == sequence_id) {
            return;
        }
        std::map<int64_t, size_t> token_ids;
        if (auto it = m_inactive_generated_token_ids.find(sequence_id); it != m_inactive_generated_token_ids.end()) {
            token_ids = std::move(it->second);
            m_inactive_generated_token_ids.erase(it);
        } else if (parent_sequence_id && *parent_sequence_id == *m_active_sequence_id) {
            token_ids = *m_unique_generated_token_ids;
        } else if (parent_sequence_id) {
            if (auto parent = m_inactive_generated_token_ids.find(*parent_sequence_id);
                parent != m_inactive_generated_token_ids.end()) {
                token_ids = parent->second;
            }
        }
        m_inactive_generated_token_ids[*m_active_sequence_id] = std::move(*m_unique_generated_token_ids);
        *m_unique_generated_token_ids = std::move(token_ids);
        m_active_sequence_id = sequence_id;
    }

    void update_generated_len(size_t updated_len) {
        m_generated_tokens = updated_len;
    }

    // Sets the sequence sampled next: its first generated_len generated tokens precede the logits passed to apply().
    void update_generated_ids(const LogitTransformers::TokenIds& generated_ids, size_t generated_len) {
        update_generated_len(generated_len);
        if (m_token_ids) {
            OPENVINO_ASSERT(generated_len <= generated_ids.size());
            m_token_ids->resize(m_prompt_len);
            m_token_ids->insert(m_token_ids->end(), generated_ids.begin(), generated_ids.begin() + generated_len);
        }
    }

    size_t get_generated_len() {
        return m_generated_tokens;
    }

    void register_new_generated_token(int64_t new_token_id) {
        auto it = m_unique_generated_token_ids->find(new_token_id);
        if (it == m_unique_generated_token_ids->end()) {
            m_unique_generated_token_ids->insert({new_token_id, 1});
        } else {
            it->second++;
        }
        for (const auto& transformer : m_stateful_logit_transformers) {
            if (transformer->is_applicable(m_generated_tokens)) {
                transformer->accept_tokens({new_token_id});
            }
        }
    }

    void decrease_generated_token_occurrence(int64_t token_id) {
        auto it = m_unique_generated_token_ids->find(token_id);
        OPENVINO_ASSERT(it != m_unique_generated_token_ids->end() && it->second > 0);
        // Repetition and presence penalties apply to every token in the map, whatever its count.
        if (--it->second == 0) {
            m_unique_generated_token_ids->erase(it);
        }
    }

};

} // namespace ov::genai
