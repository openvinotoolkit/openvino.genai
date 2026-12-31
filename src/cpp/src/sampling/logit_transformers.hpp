// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cmath>
#include <deque>
#include <functional>
#include <optional>
#include <set>

#include "openvino/genai/generation_config.hpp"

namespace ov::genai {

struct Token {
    float m_log_prob = 0.;
    int64_t m_index = 0;

    Token(float log_prob, int64_t index) : m_log_prob(log_prob), m_index(index) {}
    Token() = default;
};

struct Logits {
    float * m_data = nullptr;
    size_t m_size;
    // Late initialized for top_p or top_k transforms
    std::vector<Token> m_vector;
    // Set by TemperatureLogitTransform when top_k > 0 AND top_p == 1.0.
    // When true, m_vector contains K elements in arbitrary heap order (same on both the
    // fast path and the logprobs path — TopKFilter always uses heap selection) with either:
    //   - raw logits unchanged         (T == 1.0 — TemperatureLogitTransform is a no-op)
    //   - logits scaled by 1/T         (T != 1.0 — pure multiply, no max subtraction)
    // SamplingDistribution owns the max scan and the expf().
    bool m_defer_expf = false;

    // Set when logprobs > 0 by FullVocabLogSumExpTransform, or before it by get_position_logprobs() of the sampler.
    // Holds log(Σ exp(raw_logit_i)) over ALL N vocabulary tokens computed from the original
    // model output, before any penalty, filter, or temperature transform.
    //
    // After sampling selects token index `idx`, SamplingDistribution reads the unchanged
    // raw logit from m_data[idx] and computes:
    //   log p_i = m_data[idx] − m_full_vocab_log_sum_exp
    //
    // NaN (default) means logprobs were not requested; sampler uses the post-filter logprob.
    float m_full_vocab_log_sum_exp = std::numeric_limits<float>::quiet_NaN();

    // Set by the softmax of TemperatureLogitTransform: the largest probability, 1 / Σ exp. TopPFilter starts its
    // threshold from it; NaN (default) means it is not known.
    float m_max_probability = std::numeric_limits<float>::quiet_NaN();

    Logits(float* data, size_t size): m_data(data), m_size(size) {}


    void initialize_vector() {
        OPENVINO_ASSERT(m_vector.size() == 0, "Logits vector already initialized");
        m_vector.reserve(m_size);
        for (size_t i = 0; i < m_size; i++)
            m_vector.emplace_back(m_data[i], i);
    }

    bool is_vector_initialized() const {
        return m_vector.size() > 0;
    }

    void resize(size_t new_size) {
        m_size = new_size;
        m_vector.resize(new_size);
    }
};

// exp(x) for x <= 0 is flushed to zero below EXP_TAIL_CUTOFF. Smaller terms cannot change a float sum that includes
// the top term (1.0), the normalised result stays a normal float for any vocabulary, and expf is very slow when its
// result is denormal.
inline constexpr float EXP_TAIL_CUTOFF = -64.0f;

inline float exp_flush_tail(float x) {
    return x < EXP_TAIL_CUTOFF ? 0.0f : expf(x);
}

namespace LogitTransformers {

using TokenIds = std::vector<int64_t>;

class ILogitTransformer {
public:
    virtual void apply(Logits& logits) = 0;

    virtual bool is_applicable(size_t generated_tokens_cnt = 0) {
        return true;
    }
};

/**
 * @brief Interface for logit transformers that maintain state across token generations.
 * 
 * ILogitTransformer interface is used for logit transformers that do not maintain state across token generations.
 * accept_tokens method is used to accept a sequence of token ids, which can be used to update the internal state of the transformer.
 */
class IStatefulLogitTransformer: public ILogitTransformer {
public:
    virtual void accept_tokens(const TokenIds& input_ids) = 0;
};

// Ties are ordered by index, so the order does not depend on the sort implementation.
inline bool is_more_likely(const Token& lhs, const Token& rhs) {
    return lhs.m_log_prob > rhs.m_log_prob || (lhs.m_log_prob == rhs.m_log_prob && lhs.m_index < rhs.m_index);
}


// The nucleus is the shortest prefix of the tokens sorted by descending probability whose mass exceeds top_p, or every
// token if no prefix does. The tokens with p >= threshold form a prefix of the same order, so once their mass exceeds
// top_p they contain the nucleus and only they need sorting. The threshold starts 10 nats below the most likely token
// and is lowered until that holds, so no pass builds or sorts the whole vocabulary.
class TopPFilter : public ILogitTransformer {
public:
    TopPFilter(double top_p) : m_top_p(top_p) {}

    void apply(Logits& logits) override {
        // Probabilities are normalised (Temperature has run): in m_data on the fast path, otherwise in m_vector (after
        // top_k or min_p, or the full-vocabulary copy when logprobs are requested).
        // Note: TopPFilter truncates but does NOT renormalize — the retained probabilities sum to at most top_p < 1.
        // SamplingDistribution accounts for this by scaling the random draw by the total mass (not assuming sum == 1).
        const size_t size = logits.m_size;
        const bool from_data = !logits.is_vector_initialized();
        // Only the number of rounds depends on the max, so any value gives the nucleus, even NaN, which fails every
        // threshold until the last round.
        float max_probability = logits.m_max_probability;
        if (std::isnan(max_probability)) {
            const auto by_probability = [](const Token& lhs, const Token& rhs) {
                return lhs.m_log_prob < rhs.m_log_prob;
            };
            max_probability = from_data
                ? *std::max_element(logits.m_data, logits.m_data + size)
                : std::max_element(logits.m_vector.begin(), logits.m_vector.end(), by_probability)->m_log_prob;
        }

        // Copies of the tokens above the threshold; m_vector stays intact for the next round.
        std::vector<Token> selected;
        for (float nats = 10.0f;; nats *= 2.0f) {
            // The last round takes every token with a probability (NaN fails every comparison).
            const bool last_round = nats > 40.0f;
            const float threshold = last_round ? 0.0f : max_probability * std::exp(-nats);
            selected.clear();
            if (from_data) {
                for (size_t i = 0; i < size; ++i)
                    if (logits.m_data[i] >= threshold)
                        selected.emplace_back(logits.m_data[i], static_cast<int64_t>(i));
            } else {
                for (size_t i = 0; i < size; ++i)
                    if (logits.m_vector[i].m_log_prob >= threshold)
                        selected.push_back(logits.m_vector[i]);
            }
            // Ties are ordered by index, so the nucleus and the sampled token do not depend on the sort implementation.
            std::sort(selected.begin(), selected.end(), is_more_likely);
            float sum = 0.0f;
            for (size_t i = 0; i < selected.size(); ++i) {
                sum += selected[i].m_log_prob;
                if (sum > m_top_p) {
                    selected.resize(i + 1);
                    keep(logits, selected);
                    return;
                }
            }
            if (last_round || selected.size() == size)
                break;
        }
        // No prefix exceeds top_p: keep every token, the ones without a probability last.
        for (size_t i = 0; i < size; ++i) {
            if (from_data && !(logits.m_data[i] >= 0.0f))
                selected.emplace_back(logits.m_data[i], static_cast<int64_t>(i));
            else if (!from_data && !(logits.m_vector[i].m_log_prob >= 0.0f))
                selected.push_back(logits.m_vector[i]);
        }
        keep(logits, selected);
    }

private:
    static void keep(Logits& logits, std::vector<Token>& selected) {
        if (logits.is_vector_initialized()) {
            std::copy(selected.begin(), selected.end(), logits.m_vector.begin());
            logits.resize(selected.size());
        } else {
            logits.m_vector = std::move(selected);
            logits.m_size = logits.m_vector.size();
        }
    }

protected:
    double m_top_p = 0.f;
};

// Min-P sampling (Nguyen et al., arXiv 2407.01082, ICLR 2025): keep tokens whose probability is at least min_p * p_max,
// where p_max is the probability of the most likely token after Temperature.
//
// This runs AFTER TemperatureLogitTransform (which normalises m_vector to probabilities)
// and BEFORE TopPFilter (which applies nucleus truncation on the surviving set).
//
// m_vector must hold normalised probabilities when this runs — defer_expf must be false
// whenever min_p is active (enforced in LogitProcessor).
class MinPFilter : public ILogitTransformer {
public:
    MinPFilter(double min_p) : m_min_p(min_p) {}

    void apply(Logits& logits) override {
        if (!logits.is_vector_initialized()) {
            // Fast path (logprobs == 0): Temperature ran directly on m_data; collect only the passing tokens.
            float max_prob = 0.0f;
            size_t argmax_idx = 0;
            for (size_t i = 0; i < logits.m_size; ++i) {
                if (logits.m_data[i] > max_prob) {
                    max_prob = logits.m_data[i];
                    argmax_idx = i;
                }
            }
            const float threshold = static_cast<float>(m_min_p) * max_prob;
            for (size_t i = 0; i < logits.m_size; ++i) {
                if (logits.m_data[i] >= threshold)
                    logits.m_vector.emplace_back(logits.m_data[i], static_cast<int64_t>(i));
            }
            // Same NaN fallback as below.
            if (logits.m_vector.empty())
                logits.m_vector.emplace_back(logits.m_data[argmax_idx], static_cast<int64_t>(argmax_idx));
            logits.m_size = logits.m_vector.size();
            return;
        }
        // m_vector holds normalised probabilities (Temperature has run).
        // Find p_max in a single O(N) pass, tracking the argmax index as a fallback.
        float max_prob = 0.0f;
        size_t argmax_idx = 0;
        for (size_t i = 0; i < logits.m_size; ++i) {
            if (logits.m_vector[i].m_log_prob > max_prob) {
                max_prob = logits.m_vector[i].m_log_prob;
                argmax_idx = i;
            }
        }

        const float threshold = static_cast<float>(m_min_p) * max_prob;

        // Partition in-place: compact passing tokens to the front without sorting.
        // Normally, the top token satisfies p_max >= min_p * p_max (since min_p < 1), so at least
        // one token always survives.  Guard against the degenerate case where all probabilities are
        // NaN (e.g. Temperature received all-masked logits): NaN comparisons silently yield false,
        // leaving new_size==0 and crashing the sampler.  Keep the argmax token as a safe fallback.
        size_t new_size = 0;
        for (size_t i = 0; i < logits.m_size; ++i) {
            if (logits.m_vector[i].m_log_prob >= threshold)
                logits.m_vector[new_size++] = logits.m_vector[i];
        }
        if (new_size == 0) {
            logits.m_vector[0] = logits.m_vector[argmax_idx];
            new_size = 1;
        }
        logits.resize(new_size);
    }

protected:
    double m_min_p = 0.0;
};

class TopKFilter : public ILogitTransformer {
public:
    TopKFilter(size_t top_k) : m_top_k(top_k) {}

    void apply(Logits& logits) override {

        if (m_top_k >= logits.m_size)
            return;

        // Build a K-element min-heap in one sequential O(N log K) pass, regardless of whether
        // m_vector is already initialised (logprobs path) or not (fast path).
        //
        // Algorithm:
        //   1. Seed m_vector with the first K elements; build a min-heap (smallest at root).
        //   2. For each remaining element: if it beats the current min, replace the root and
        //      restore heap order (pop_heap + push_heap = two O(log K) sifts).
        //   3. m_vector ends up with the top_k values in arbitrary heap order.
        //
        // Downstream code (TemperatureLogitTransform, TopPFilter, SamplingDistribution)
        // must NOT assume m_vector[0] is the maximum — they all do their own O(K) max scan.
        static const auto min_cmp = [](const Token& a, const Token& b) {
            return a.m_log_prob > b.m_log_prob;  // inverted: makes std::*_heap a min-heap
        };

        if (logits.is_vector_initialized()) {
            // logprobs path: m_vector has N elements; run heap selection in-place.
            // Seed heap from the first K elements already in m_vector.
            std::make_heap(logits.m_vector.begin(), logits.m_vector.begin() + m_top_k, min_cmp);
            for (size_t i = m_top_k; i < logits.m_size; i++) {
                if (logits.m_vector[i].m_log_prob > logits.m_vector[0].m_log_prob) {
                    std::pop_heap(logits.m_vector.begin(), logits.m_vector.begin() + m_top_k, min_cmp);
                    logits.m_vector[m_top_k - 1] = logits.m_vector[i];
                    std::push_heap(logits.m_vector.begin(), logits.m_vector.begin() + m_top_k, min_cmp);
                }
            }
            logits.m_vector.resize(m_top_k);
        } else {
            // Fast path: m_vector not yet allocated; build heap directly from m_data to avoid
            // a full initialize_vector() alloc+write of N elements that would be mostly discarded.
            logits.m_vector.resize(m_top_k);
            for (size_t i = 0; i < m_top_k; i++)
                logits.m_vector[i] = Token(logits.m_data[i], static_cast<int64_t>(i));
            std::make_heap(logits.m_vector.begin(), logits.m_vector.end(), min_cmp);

            for (size_t i = m_top_k; i < logits.m_size; i++) {
                if (logits.m_data[i] > logits.m_vector[0].m_log_prob) {
                    std::pop_heap(logits.m_vector.begin(), logits.m_vector.end(), min_cmp);
                    logits.m_vector.back() = Token(logits.m_data[i], static_cast<int64_t>(i));
                    std::push_heap(logits.m_vector.begin(), logits.m_vector.end(), min_cmp);
                }
            }
        }
        logits.m_size = m_top_k;
    }

protected:
    size_t m_top_k = 0;
};

// log(Σ exp(logit_i)) of the model output of one position.
inline float log_sum_exp(const float* logits, size_t size) {
    const float max_logit = *std::max_element(logits, logits + size);
    float sum = 0.0f;
    for (size_t i = 0; i < size; ++i)
        sum += exp_flush_tail(logits[i] - max_logit);
    return logf(sum) + max_logit;
}

// Computes log(Σ exp(raw_logit_i)) over the full vocabulary and stores it in
// Logits::m_full_vocab_log_sum_exp.  Must run first, before m_data is modified or m_vector
// is created, so it captures the original model logits.
//
// After sampling selects a token index `idx`, SamplingDistribution reads m_data[idx] (always the
// original raw logit as long as downstream transforms operate on m_vector, not m_data) and computes:
//   log p_i = m_data[idx] − m_full_vocab_log_sum_exp
//
// Only inserted into the pipeline when logprobs > 0.
class FullVocabLogSumExpTransform : public ILogitTransformer {
public:
    FullVocabLogSumExpTransform() = default;

    void apply(Logits& logits) override {
        OPENVINO_ASSERT(!logits.is_vector_initialized(),
            "FullVocabLogSumExpTransform must run before any transform that modifies m_data or creates m_vector");
        // The sampler has already computed it if it also returns top_logprobs or logprob_token_ids results.
        if (std::isnan(logits.m_full_vocab_log_sum_exp)) {
            logits.m_full_vocab_log_sum_exp = log_sum_exp(logits.m_data, logits.m_size);
        }
    }
};

// Copies all logits from m_data into m_vector, leaving m_data untouched.
//
// When logprobs > 0, this runs as the second transform (after FullVocabLogSumExpTransform)
// before any penalty or filtering transform.  All downstream transforms use m_vector once it
// is initialised, so m_data remains the original model logits throughout — available at
// sampling time for correct raw log-probability reporting.
class CopyLogitsToVectorTransform : public ILogitTransformer {
public:
    CopyLogitsToVectorTransform() = default;

    void apply(Logits& logits) override {
        logits.initialize_vector();
    }
};

class TemperatureLogitTransform : public ILogitTransformer {
public:
    TemperatureLogitTransform(double temperature, bool defer_expf = false)
        : m_temperature(temperature), m_defer_expf(defer_expf) {}

    void apply(Logits& logits) override {
        if (m_defer_expf && logits.is_vector_initialized()) {
            // Deferred expf, only apply logits scaling at this moment.
            // Guard on is_vector_initialized(): TopKFilter skips when top_k >= vocab_size,
            // leaving m_vector empty. In that case fall through to the standard softmax path.
            if (m_temperature != 1.0f) {
                const float scaling_factor = 1.0f / m_temperature;
                if (logits.is_vector_initialized()) {
                    for (size_t i = 0; i < logits.m_size; i++)
                        logits.m_vector[i].m_log_prob *= scaling_factor;
                } else {
                    for (size_t i = 0; i < logits.m_size; i++)
                        logits.m_data[i] *= scaling_factor;
                }
            }
            logits.m_defer_expf = true;
        } else {
            // Standard path: compute softmax(logits / T) in place.
            // TopPFilter follows and requires normalised probabilities.
            if (logits.is_vector_initialized()) {
                // m_vector holds K raw logits in arbitrary heap order (TopKFilter always uses
                // heap selection on both paths). Temperature does its own max scan so order
                // does not matter.
                float max_logit = logits.m_vector[0].m_log_prob;
                for (size_t i = 1; i < logits.m_size; i++)
                    if (logits.m_vector[i].m_log_prob > max_logit)
                        max_logit = logits.m_vector[i].m_log_prob;
                // 1 / T is exactly 1 at T = 1, so one loop serves both.
                const float scaling_factor = 1.0f / m_temperature;
                float norm_sum = 0.0f;
                for (size_t i = 0; i < logits.m_size; i++) {
                    logits.m_vector[i].m_log_prob =
                        exp_flush_tail((logits.m_vector[i].m_log_prob - max_logit) * scaling_factor);
                    norm_sum += logits.m_vector[i].m_log_prob;
                }
                for (size_t i = 0; i < logits.m_size; i++)
                    logits.m_vector[i].m_log_prob /= norm_sum;
                // The top token's exp is exactly 1.
                logits.m_max_probability = 1.0f / norm_sum;
            } else {
                // No effective top_k filtering: expf on all m_data elements directly.
                float max_logit = *std::max_element(logits.m_data, logits.m_data + logits.m_size);
                const float scaling_factor = 1.0f / m_temperature;
                float norm_sum = 0.0f;
                for (size_t i = 0; i < logits.m_size; i++) {
                    logits.m_data[i] = exp_flush_tail((logits.m_data[i] - max_logit) * scaling_factor);
                    norm_sum += logits.m_data[i];
                }
                // Normalization required for TopPFilter correctness (cumulative prob comparison).
                for (size_t i = 0; i < logits.m_size; i++)
                    logits.m_data[i] /= norm_sum;
                logits.m_max_probability = 1.0f / norm_sum;
            }
        }
    }

protected:
    float m_temperature = 0.f;
    bool  m_defer_expf  = false;
};


class IPenaltyTransformer : public ILogitTransformer {
public:
    void set_unique_generated_token_ids(const std::shared_ptr<std::map<int64_t, size_t>>& unique_generated_token_ids) {
        if (unique_generated_token_ids != nullptr) {
            m_unique_generated_token_ids = unique_generated_token_ids;
        } else {
            m_unique_generated_token_ids = std::shared_ptr<std::map<int64_t, size_t>>(new std::map<int64_t, size_t>);
        }
    }

    void extract_generated_tokens(const TokenIds& input_ids) {
        set_unique_generated_token_ids(m_unique_generated_token_ids);

        for (const auto& input_id : input_ids) {
            if (m_unique_generated_token_ids->count(input_id)) {
                m_unique_generated_token_ids->at(input_id)++;
            } else {
                m_unique_generated_token_ids->insert({input_id, 1});
            }
        }
    }

protected:
    std::shared_ptr<std::map<int64_t, size_t>> m_unique_generated_token_ids = nullptr;
    double m_penalty = 0.f;
};

class RepetitionPenaltyTransform : public IPenaltyTransformer {
public:
    RepetitionPenaltyTransform(double repetition_penalty) {
        m_penalty = repetition_penalty;
    };

    void apply(Logits& logits) override {
        size_t vocab_size = logits.m_size;
        // When m_vector is initialised (logprobs > 0), operate on m_vector so m_data
        // stays as original model logits.  m_vector[i].m_index == i holds for the
        // full-vocab copy created by CopyLogitsToVectorTransform, so direct index is valid.
        auto logit_ref = [&](int64_t id) -> float& {
            return logits.is_vector_initialized() ? logits.m_vector[id].m_log_prob : logits.m_data[id];
        };
        for (const auto& prompt_id : *m_unique_prompt_token_ids) {
            OPENVINO_ASSERT((prompt_id >= 0) && (prompt_id < vocab_size), "input_ids token out of bounds");
            auto& val = logit_ref(prompt_id);
            if (val >= 0) val /= m_penalty; else val *= m_penalty;
        }
        for (const auto& input_id_pair : *m_unique_generated_token_ids) {
            const auto& input_id = input_id_pair.first;
            if (1 == m_unique_prompt_token_ids->count(input_id)) {
                // repetition_penalty was already accounted by the for
                // loop above.
                continue;
            }
            OPENVINO_ASSERT((input_id >= 0) && (input_id < vocab_size), "input_ids token out of bounds");
            auto& val = logit_ref(input_id);
            if (val >= 0) val /= m_penalty; else val *= m_penalty;
        }
    }

    void apply(Logits& logits, const TokenIds& input_ids) {
        set_unique_prompt_token_ids(nullptr);
        extract_generated_tokens(input_ids);
        apply(logits);
    }

    void set_unique_prompt_token_ids(const std::shared_ptr<std::set<int64_t>>& unique_prompt_token_ids) {
        if (unique_prompt_token_ids != nullptr) {
            m_unique_prompt_token_ids = unique_prompt_token_ids;
        } else {
            m_unique_prompt_token_ids = std::shared_ptr<std::set<int64_t>>(new std::set<int64_t>);
        }
    }

protected:
    std::shared_ptr<std::set<int64_t>> m_unique_prompt_token_ids = nullptr;
};

// Penalizes each distinct id among the last window_size accepted tokens, as RepetitionPenaltyTransform does, but
// without the prompt and without the ignored ids, e.g. a placeholder that a step hook forces.
class WindowedRepetitionPenaltyTransform : public IStatefulLogitTransformer {
public:
    WindowedRepetitionPenaltyTransform(double repetition_penalty, size_t window_size, std::set<int64_t> ignored_token_ids)
        : m_penalty(repetition_penalty),
          m_window_size(window_size),
          m_ignored_token_ids(std::move(ignored_token_ids)) {}

    void apply(Logits& logits) override {
        auto logit_ref = [&](int64_t id) -> float& {
            return logits.is_vector_initialized() ? logits.m_vector[id].m_log_prob : logits.m_data[id];
        };
        const std::set<int64_t> unique_ids(m_history.begin(), m_history.end());
        for (const int64_t token_id : unique_ids) {
            OPENVINO_ASSERT(token_id >= 0 && static_cast<size_t>(token_id) < logits.m_size,
                            "Repetition window token id is out of vocabulary range: ",
                            token_id);
            auto& value = logit_ref(token_id);
            if (value >= 0) value /= m_penalty; else value *= m_penalty;
        }
    }

    void accept_tokens(const TokenIds& input_ids) override {
        for (const int64_t token_id : input_ids) {
            if (m_ignored_token_ids.count(token_id)) {
                continue;
            }
            m_history.push_back(token_id);
            if (m_history.size() > m_window_size) {
                m_history.pop_front();
            }
        }
    }

private:
    double m_penalty;
    size_t m_window_size;
    std::set<int64_t> m_ignored_token_ids;
    std::deque<int64_t> m_history;
};

class EOSPenaltyTransform : public ILogitTransformer {
public:
    EOSPenaltyTransform(const std::set<int64_t>& stop_token_ids, size_t min_generated_tokens) :
        m_stop_token_ids(stop_token_ids), m_applicable_tensor_len(min_generated_tokens) {}

    void apply(Logits& logits) override {
        // When logprobs > 0 (multinomial), CopyLogitsToVectorTransform runs before this
        // transform, so m_vector is already initialised.  Otherwise (fast path / greedy)
        // m_vector is empty and we write directly to m_data.
        // Set -inf so the stop token gets exactly zero probability mass.
        const size_t vocab_size = logits.m_size;
        for (const int64_t stop_token_id : m_stop_token_ids) {
            OPENVINO_ASSERT(stop_token_id >= 0 && stop_token_id < vocab_size,
                            "'stop_token_ids' value is out of vocabulary range: ",
                            stop_token_id);
            if (logits.is_vector_initialized())
                logits.m_vector[stop_token_id].m_log_prob = -std::numeric_limits<float>::infinity();
            else
                logits.m_data[stop_token_id] = -std::numeric_limits<float>::infinity();
        }
    }


    bool is_applicable(size_t generated_tokens_cnt = 0) override {
        return generated_tokens_cnt < m_applicable_tensor_len;
    }

protected:
    size_t m_applicable_tensor_len = std::numeric_limits<size_t>::max();
    std::set<int64_t> m_stop_token_ids;
};

/// @brief Leaves only the token a callback returns, so the later rules and the draw can pick nothing else.
class ForcedTokenTransform : public ILogitTransformer {
public:
    explicit ForcedTokenTransform(std::function<std::optional<int64_t>()> forced_token)
        : m_forced_token(std::move(forced_token)) {}

    void apply(Logits& logits) override {
        const std::optional<int64_t> token = m_forced_token();
        if (!token) {
            return;
        }
        OPENVINO_ASSERT(*token >= 0 && *token < static_cast<int64_t>(logits.m_size),
                        "Forced token id is out of vocabulary range: ",
                        *token);
        constexpr float masked = -std::numeric_limits<float>::infinity();
        if (logits.is_vector_initialized()) {
            // The log-probability snapshot copied the whole vocabulary in order; no filter has run yet.
            OPENVINO_ASSERT(logits.m_vector.size() == logits.m_size, "A forced token must precede the top_k filter");
            for (auto& candidate : logits.m_vector) {
                candidate.m_log_prob = masked;
            }
            logits.m_vector[*token].m_log_prob = 0.0f;
        } else {
            std::fill_n(logits.m_data, logits.m_size, masked);
            logits.m_data[*token] = 0.0f;
        }
    }

private:
    std::function<std::optional<int64_t>()> m_forced_token;
};

/// Caps the reasoning (thinking) section at `budget` generated tokens: once the budget is
/// spent and the end-of-reasoning token has not been generated, every logit except
/// `end_token_id` is suppressed so the reasoning section is force-closed and the model
/// continues with the visible answer.
///
/// The count starts with the first generated token, NOT with a reasoning-opening tag:
/// some models reason without emitting the opening tag (abliterated weights) and a
/// prefilled closed reasoning block in the prompt does not stop them from rambling
/// (see https://github.com/openvinotoolkit/openvino.genai/issues/4368), so relying on
/// tag detection would miss exactly the pathological cases the budget exists for.
///
/// Must be the last transform in the pipeline: by then filters like top_k/top_p have
/// already truncated the candidate set (m_vector), so the forced token replaces the
/// candidates rather than being masked away by them.
class ThinkingBudgetTransform : public IStatefulLogitTransformer {
public:
    ThinkingBudgetTransform(size_t budget, int64_t end_token_id) :
        m_budget(budget), m_end_token_id(end_token_id) {
        OPENVINO_ASSERT(end_token_id >= 0, "ThinkingBudgetTransform requires a non-negative end_token_id");
    }

    // Notified with every newly generated token while the transform is applicable.
    void accept_tokens(const TokenIds& input_ids) override {
        for (const auto token_id : input_ids) {
            if (token_id == m_end_token_id) {
                // The reasoning section closed naturally within the budget: never intervene.
                m_closed = true;
                return;
            }
        }
    }

    void apply(Logits& logits) override {
        if (m_generated_tokens_cnt < m_budget) {
            return;  // still within the budget, do not touch the logits
        }
        // Force-close: only the end-of-reasoning token can be generated this step.
        if (logits.is_vector_initialized()) {
            // The candidate set was truncated by upstream filters (top_k/top_p), so replace
            // it: the end token must be drawable even if the filters would have dropped it.
            logits.m_vector[0] = Token(1.0f, m_end_token_id);
            logits.resize(1);
        } else {
            const float minus_inf = -std::numeric_limits<float>::infinity();
            for (size_t i = 0; i < logits.m_size; ++i) {
                logits.m_data[i] = minus_inf;
            }
            logits.m_data[m_end_token_id] = 1.0f;
        }
    }

    // Called with the engine's count of already generated tokens before every apply()
    // and before every accept_tokens(); stash it since apply() does not receive the count.
    bool is_applicable(size_t generated_tokens_cnt) override {
        m_generated_tokens_cnt = generated_tokens_cnt;
        return !m_closed;  // stay applicable to keep receiving accept_tokens while active
    }

protected:
    size_t m_budget;
    int64_t m_end_token_id;
    bool m_closed = false;
    size_t m_generated_tokens_cnt = 0;
};

class SuppressTokensTransform : public ILogitTransformer {
public:
    explicit SuppressTokensTransform(const std::set<int64_t>& token_ids) : m_token_ids(token_ids) {}

    void apply(Logits& logits) override {
        for (const int64_t token_id : m_token_ids) {
            OPENVINO_ASSERT(token_id >= 0 && token_id < static_cast<int64_t>(logits.m_size),
                            "Suppressed token id is out of vocabulary range: ",
                            token_id);
            if (logits.is_vector_initialized())
                logits.m_vector[token_id].m_log_prob = -std::numeric_limits<float>::infinity();
            else
                logits.m_data[token_id] = -std::numeric_limits<float>::infinity();
        }
    }

protected:
    std::set<int64_t> m_token_ids;
};

// Bans the tokens that would complete an n-gram that already occurs in the prompt or the generated tokens.
class NoRepeatNgramTransform : public ILogitTransformer {
public:
    NoRepeatNgramTransform(size_t ngram_size) : m_ngram_size(ngram_size) {}

    // The prompt followed by the generated tokens of the sequence sampled next.
    void set_token_ids(const std::shared_ptr<const TokenIds>& token_ids) {
        m_token_ids = token_ids;
    }

    void apply(Logits& logits) override {
        OPENVINO_ASSERT(m_token_ids != nullptr, "Token ids are not set for the n-gram ban");
        const TokenIds& token_ids = *m_token_ids;
        if (token_ids.size() + 1 < m_ngram_size) {
            return;
        }
        // The last ngram_size - 1 tokens followed by a banned token would repeat an earlier n-gram.
        const size_t prefix_size = m_ngram_size - 1;
        const auto prefix = token_ids.end() - prefix_size;
        for (size_t start = 0; start + prefix_size < token_ids.size(); ++start) {
            const auto ngram = token_ids.begin() + start;
            if (std::equal(prefix, token_ids.end(), ngram)) {
                const int64_t token_id = *(ngram + prefix_size);
                // a negative id is a placeholder of an image embedding, not a token to ban
                if (token_id < 0) {
                    continue;
                }
                OPENVINO_ASSERT(token_id < static_cast<int64_t>(logits.m_size), "input_ids token out of bounds");
                if (logits.is_vector_initialized())
                    logits.m_vector[token_id].m_log_prob = -std::numeric_limits<float>::infinity();
                else
                    logits.m_data[token_id] = -std::numeric_limits<float>::infinity();
            }
        }
    }

protected:
    size_t m_ngram_size;
    std::shared_ptr<const TokenIds> m_token_ids = nullptr;
};

class FrequencyPenaltyTransform : public IPenaltyTransformer {
public:
    FrequencyPenaltyTransform(double value) {
        m_penalty = value;
    };

    void apply(Logits& logits) override {
        size_t vocab_size = logits.m_size;
        auto logit_ref = [&](int64_t id) -> float& {
            return logits.is_vector_initialized() ? logits.m_vector[id].m_log_prob : logits.m_data[id];
        };
        for (const auto& input_id_pair : *m_unique_generated_token_ids) {
            const auto& input_id = input_id_pair.first;
            OPENVINO_ASSERT((input_id >= 0) && (input_id < vocab_size), "input_ids token out of bounds");
            auto& val = logit_ref(input_id);
            if (val >= 0) val -= m_penalty * input_id_pair.second;
            else          val += m_penalty * input_id_pair.second;
        }
    }

    void apply(Logits& logits, const TokenIds& input_ids) {
        extract_generated_tokens(input_ids);
        apply(logits);
    }
};

class PresencePenaltyTransform : public IPenaltyTransformer {
public:
    PresencePenaltyTransform(double value) {
        m_penalty = value;
    };

    void apply(Logits& logits) override {
        size_t vocab_size = logits.m_size;
        auto logit_ref = [&](int64_t id) -> float& {
            return logits.is_vector_initialized() ? logits.m_vector[id].m_log_prob : logits.m_data[id];
        };
        for (const auto& input_id_pair : *m_unique_generated_token_ids) {
            const auto& input_id = input_id_pair.first;
            OPENVINO_ASSERT((input_id >= 0) && (input_id < vocab_size), "input_ids token out of bounds");
            auto& val = logit_ref(input_id);
            if (val >= 0) val -= m_penalty;
            else          val += m_penalty;
        }
    }

    void apply(Logits& logits, const TokenIds& input_ids) {
        extract_generated_tokens(input_ids);
        apply(logits);
    }
};

} // namespace LogitTransformers
} // namespace ov::genai
