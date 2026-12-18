// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <limits>
#include <memory>
#include <openvino/core/except.hpp>
#include <openvino/runtime/tensor.hpp>
#include <random>
#include <string>
#include <vector>

#include "sampling/logit_processor.hpp"
#include "sampling/sampler.hpp"
#include "sampling/sampling_distribution.hpp"

using namespace ov::genai;
using namespace ov::genai::LogitTransformers;

TEST(ThinkingBudgetTransformTest, ConstructorRejectsNegativeEndTokenId) {
    EXPECT_THROW(ThinkingBudgetTransform(4, -1), ov::Exception);
}

TEST(ThinkingBudgetTransformTest, WithinBudgetLeavesLogitsUntouched) {
    float input[]{1.0f, 3.0f, 2.0f};
    const std::vector<float> expected(input, input + 3);
    Logits logits(input, 3);
    ThinkingBudgetTransform transform(3, 2);
    for (size_t generated = 0; generated < 3; ++generated) {
        transform.is_applicable(generated);
        transform.apply(logits);
        for (size_t i = 0; i < 3; ++i)
            EXPECT_EQ(logits.m_data[i], expected[i]) << "token " << i << " at step " << generated;
    }
}

TEST(ThinkingBudgetTransformTest, BudgetExhaustedForcesEndTokenOnDataPath) {
    float input[]{1.0f, 3.0f, 2.0f};
    const std::vector<float> original(input, input + 3);
    Logits logits(input, 3);
    ThinkingBudgetTransform transform(3, 2);
    transform.is_applicable(3);
    transform.apply(logits);
    ASSERT_TRUE(logits.is_vector_initialized());
    ASSERT_EQ(logits.m_size, 1u);
    ASSERT_EQ(logits.m_vector.size(), 1u);
    EXPECT_EQ(logits.m_vector[0].m_index, 2);
    EXPECT_FLOAT_EQ(logits.m_vector[0].m_log_prob, 1.0f);
    for (size_t i = 0; i < 3; ++i) {
        EXPECT_EQ(logits.m_data[i], original[i]) << "token " << i;
    }
}

// The forced token must replace the candidate set even when upstream filters
// (top_k/top_p) had already dropped it from the truncated m_vector.
TEST(ThinkingBudgetTransformTest, BudgetExhaustedForcesEndTokenDroppedByFilters) {
    float input[]{1.0f, 3.0f, 2.0f};
    Logits logits(input, 3);
    // top_k=1 keeps only the most probable token (index 1), the end token (index 2) is dropped.
    TopKFilter(1).apply(logits);
    ASSERT_EQ(logits.m_vector.size(), 1u);
    EXPECT_EQ(logits.m_vector[0].m_index, 1);

    ThinkingBudgetTransform transform(3, 2);
    transform.is_applicable(3);
    transform.apply(logits);
    ASSERT_EQ(logits.m_size, 1u);
    ASSERT_EQ(logits.m_vector.size(), 1u);
    EXPECT_EQ(logits.m_vector[0].m_index, 2);
    EXPECT_FLOAT_EQ(logits.m_vector[0].m_log_prob, 1.0f);
}

TEST(ThinkingBudgetTransformTest, BudgetExhaustedForcesEndTokenOnInitializedVector) {
    float input[]{1.0f, 3.0f, 2.0f};
    Logits logits(input, 3);
    logits.initialize_vector();

    ThinkingBudgetTransform transform(3, 2);
    transform.is_applicable(3);
    transform.apply(logits);
    ASSERT_EQ(logits.m_size, 1u);
    ASSERT_EQ(logits.m_vector.size(), 1u);
    EXPECT_EQ(logits.m_vector[0].m_index, 2);
    EXPECT_FLOAT_EQ(logits.m_vector[0].m_log_prob, 1.0f);
}

// Once the end-of-reasoning token was generated naturally, the transform must
// stay inapplicable and never touch the logits again.
TEST(ThinkingBudgetTransformTest, NaturalClosureDisablesIntervention) {
    float input[]{1.0f, 3.0f, 2.0f};
    const std::vector<float> expected(input, input + 3);
    Logits logits(input, 3);
    ThinkingBudgetTransform transform(3, 2);

    transform.is_applicable(0);
    transform.accept_tokens({1, 2, 0});  // reasoning closed naturally at token 2
    EXPECT_FALSE(transform.is_applicable(1));
    // apply() runs only while the transform is applicable, as LogitProcessor gates it.
    if (transform.is_applicable(10)) {
        transform.apply(logits);
    }
    for (size_t i = 0; i < 3; ++i)
        EXPECT_EQ(logits.m_data[i], expected[i]) << "token " << i;
}

TEST(ThinkingBudgetTransformTest, IsApplicableStaysTrueWhileOpen) {
    ThinkingBudgetTransform transform(3, 2);
    for (size_t generated = 0; generated < 100; ++generated)
        EXPECT_TRUE(transform.is_applicable(generated));
    transform.accept_tokens({2});
    EXPECT_FALSE(transform.is_applicable(0));
}

TEST(LogitProcessorThinkingBudgetTest, GreedyForceCloseAfterBudget) {
    GenerationConfig config;
    config.reasoning_config = ReasoningConfig{2, 2};
    LogitProcessor processor(config, {});
    float input[]{1.0f, 3.0f, 2.0f};

    // Step 0: no tokens generated yet, logits untouched.
    processor.update_generated_len(0);
    {
        Logits logits(input, 3);
        processor.apply(logits);
    }
    EXPECT_EQ(input[1], 3.0f);
    processor.register_new_generated_token(1);

    // Step 1: still within the budget of 2.
    processor.update_generated_len(1);
    {
        Logits logits(input, 3);
        processor.apply(logits);
    }
    EXPECT_EQ(input[1], 3.0f);
    processor.register_new_generated_token(1);

    // Step 2: budget exhausted, only the end-of-reasoning token can be drawn.
    processor.update_generated_len(2);
    {
        Logits logits(input, 3);
        processor.apply(logits);
        ASSERT_TRUE(logits.is_vector_initialized());
        ASSERT_EQ(logits.m_size, 1u);
        EXPECT_EQ(logits.m_vector[0].m_index, 2);
        EXPECT_FLOAT_EQ(logits.m_vector[0].m_log_prob, 1.0f);
    }
}

TEST(LogitProcessorThinkingBudgetTest, NaturalClosureStopsIntervention) {
    GenerationConfig config;
    config.reasoning_config = ReasoningConfig{2, 2};
    LogitProcessor processor(config, {});
    float input[]{1.0f, 3.0f, 2.0f};

    // Step 0: the end-of-reasoning token is drawn naturally within the budget.
    processor.update_generated_len(0);
    {
        Logits logits(input, 3);
        processor.apply(logits);
    }
    EXPECT_EQ(input[1], 3.0f);
    processor.register_new_generated_token(2);

    // Past the budget the logits must stay untouched: reasoning closed on its own.
    processor.update_generated_len(5);
    {
        Logits logits(input, 3);
        processor.apply(logits);
    }
    EXPECT_EQ(input[0], 1.0f);
    EXPECT_EQ(input[1], 3.0f);
    EXPECT_EQ(input[2], 2.0f);
}

// Multinomial path: top_k truncates m_vector first, the budget transform then
// replaces the truncated candidate set with the end-of-reasoning token.
TEST(LogitProcessorThinkingBudgetTest, MultinomialForceCloseAfterBudget) {
    GenerationConfig config;
    config.do_sample = true;
    config.top_k = 1;
    config.temperature = 0.7f;
    config.reasoning_config = ReasoningConfig{2, 2};
    LogitProcessor processor(config, {});
    float input[]{1.0f, 3.0f, 2.0f};

    // Step 0: within budget, top_k keeps the best token (index 1).
    processor.update_generated_len(0);
    {
        Logits logits(input, 3);
        processor.apply(logits);
        ASSERT_TRUE(logits.is_vector_initialized());
        ASSERT_EQ(logits.m_size, 1u);
        EXPECT_EQ(logits.m_vector[0].m_index, 1);
    }
    processor.register_new_generated_token(1);

    // Step 1: still within budget.
    processor.update_generated_len(1);
    {
        Logits logits(input, 3);
        processor.apply(logits);
        ASSERT_EQ(logits.m_size, 1u);
        EXPECT_EQ(logits.m_vector[0].m_index, 1);
    }
    processor.register_new_generated_token(1);

    // Step 2: budget exhausted, the candidate set is replaced with the end token
    // even though top_k would have kept token 1.
    processor.update_generated_len(2);
    {
        Logits logits(input, 3);
        processor.apply(logits);
        ASSERT_EQ(logits.m_size, 1u);
        EXPECT_EQ(logits.m_vector[0].m_index, 2);
    }
}

// Default multinomial sampling leaves m_vector uninitialized because neither top_k, top_p,
// nor min_p runs; TemperatureLogitTransform normalizes m_data to probabilities in place.
// Once the budget expires, SamplingDistribution must still place all mass on end_token_id
// rather than summing -inf entries and falling back to uniform draws over the vocabulary.
TEST(LogitProcessorThinkingBudgetTest, MultinomialUnfilteredDistributionPutsFullMassOnEndToken) {
    constexpr size_t vocab_size = 64;
    constexpr int64_t end_token_id = 7;

    GenerationConfig config;
    config.do_sample = true;
    config.temperature = 0.7f;
    config.reasoning_config = ReasoningConfig{2, end_token_id};
    LogitProcessor processor(config, {});
    processor.update_generated_len(2);

    std::vector<float> input(vocab_size, 0.0f);
    input[3] = 20.0f;
    Logits logits(input.data(), input.size());
    processor.apply(logits);

    const SamplingDistribution distribution(logits);
    EXPECT_TRUE(distribution.is_sparse());
    EXPECT_EQ(distribution.size(), 1u);
    EXPECT_FLOAT_EQ(distribution.probability_of(end_token_id), 1.0f);
    EXPECT_FLOAT_EQ(distribution.probability_of(3), 0.0f);

    for (uint32_t seed = 0; seed < 16; ++seed) {
        std::mt19937 rng(seed);
        const Token sampled = distribution.sample(rng);
        EXPECT_EQ(sampled.m_index, end_token_id) << "seed " << seed;
        EXPECT_FLOAT_EQ(sampled.m_log_prob, 0.0f) << "seed " << seed;
    }

    // Even if model logits are NaN on the budget step, force-closing must emit end_token_id.
    std::vector<float> nan_input(vocab_size, std::numeric_limits<float>::quiet_NaN());
    Logits nan_logits(nan_input.data(), nan_input.size());
    processor.apply(nan_logits);

    const SamplingDistribution nan_distribution(nan_logits);
    EXPECT_FLOAT_EQ(nan_distribution.probability_of(end_token_id), 1.0f);
    std::mt19937 rng(42);
    EXPECT_EQ(nan_distribution.sample(rng).m_index, end_token_id);
}

struct SamplerThinkingBudgetCase {
    std::string name;
    bool do_sample = false;
    float temperature = 1.0f;
    size_t top_k = std::numeric_limits<size_t>::max();
    float top_p = 1.0f;
    float min_p = 0.0f;
    size_t logprobs = 0;
};

class SamplerThinkingBudgetTest : public testing::TestWithParam<SamplerThinkingBudgetCase> {};

TEST_P(SamplerThinkingBudgetTest, ForceCloseAndResumeAcrossDecodingConfigs) {
    constexpr size_t vocab_size = 64;
    constexpr int64_t pre_budget_token = 3;
    constexpr int64_t end_token_id = 7;
    constexpr int64_t post_budget_token = 5;
    constexpr size_t budget = 2;
    constexpr size_t total_steps = 5;

    const auto& param = GetParam();
    GenerationConfig config;
    config.max_new_tokens = total_steps;
    config.ignore_eos = true;
    config.do_sample = param.do_sample;
    config.temperature = param.temperature;
    config.top_k = param.top_k;
    config.top_p = param.top_p;
    config.min_p = param.min_p;
    config.logprobs = param.logprobs;
    config.rng_seed = 42;
    config.reasoning_config = ReasoningConfig{budget, end_token_id};

    std::vector<int64_t> prompt{0, 1};
    ov::Tensor input_tensor(ov::element::i64, ov::Shape{1, prompt.size()}, prompt.data());
    auto group = std::make_shared<SequenceGroup>(0, input_tensor, config);
    Sampler sampler;

    std::vector<float> forced_step_raw_logits;
    for (size_t step = 0; step < total_steps; ++step) {
        group->schedule_tokens(step == 0 ? prompt.size() : 1);
        if (step == 0) {
            group->set_output_seq_len(1);
        }
        std::vector<float> logits(vocab_size, 0.0f);
        const int64_t dominant_token = (step <= budget) ? pre_budget_token : post_budget_token;
        logits[static_cast<size_t>(dominant_token)] = 20.0f;
        if (step == budget) {
            forced_step_raw_logits = logits;
        }
        sampler.sample({group}, ov::Tensor(ov::element::f32, ov::Shape{1, 1, vocab_size}, logits.data()));
    }

    const auto sequence = group->get_sequences().front();
    const TokenIds expected{pre_budget_token, pre_budget_token, end_token_id, post_budget_token, post_budget_token};
    EXPECT_EQ(sequence->get_generated_ids(), expected);

    const auto& generated_log_probs = sequence->get_generated_log_probs();
    ASSERT_EQ(generated_log_probs.size(), total_steps);
    if (param.logprobs > 0) {
        const float expected_lse = log_sum_exp(forced_step_raw_logits.data(), forced_step_raw_logits.size());
        const float expected_raw_log_prob = forced_step_raw_logits[static_cast<size_t>(end_token_id)] - expected_lse;
        EXPECT_NEAR(generated_log_probs[budget], expected_raw_log_prob, 1e-4f);
    } else {
        EXPECT_FLOAT_EQ(generated_log_probs[budget], 0.0f);
    }
}

INSTANTIATE_TEST_SUITE_P(
    DecodingConfigs,
    SamplerThinkingBudgetTest,
    testing::Values(
        SamplerThinkingBudgetCase{"MultinomialDefault", true, 0.7f},
        SamplerThinkingBudgetCase{"MultinomialTopKAtLeastVocab", true, 0.7f, 1000},
        SamplerThinkingBudgetCase{"MultinomialTopKDeferredExpf", true, 0.7f, 4},
        SamplerThinkingBudgetCase{"MultinomialTopP", true, 0.7f, std::numeric_limits<size_t>::max(), 0.5f},
        SamplerThinkingBudgetCase{"MultinomialMinP", true, 0.7f, std::numeric_limits<size_t>::max(), 1.0f, 0.2f},
        SamplerThinkingBudgetCase{"MultinomialDefaultWithLogprobs",
                                  true,
                                  0.7f,
                                  std::numeric_limits<size_t>::max(),
                                  1.0f,
                                  0.0f,
                                  1},
        SamplerThinkingBudgetCase{"Greedy", false},
        SamplerThinkingBudgetCase{"GreedyWithLogprobs",
                                  false,
                                  1.0f,
                                  std::numeric_limits<size_t>::max(),
                                  1.0f,
                                  0.0f,
                                  1}),
    [](const testing::TestParamInfo<SamplerThinkingBudgetCase>& info) {
        return info.param.name;
    });
