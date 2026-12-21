// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

#include "openvino/op/constant.hpp"
#include "sampling/candidates_validation.hpp"
#include "sampling/sampler.hpp"
#include "sampling/sampling_distribution.hpp"
#include "sequence_group.hpp"

using namespace ov::genai;

namespace {
SequenceGroup::Ptr make_group(const GenerationConfig& config, uint64_t request_id = 0, size_t prompt_len = 5) {
    std::vector<int64_t> prompt(prompt_len);
    for (size_t i = 0; i < prompt_len; ++i) {
        prompt[i] = static_cast<int64_t>(i);
    }
    ov::Tensor input(ov::element::i64, ov::Shape{1, prompt_len}, prompt.data());
    return std::make_shared<SequenceGroup>(request_id, input, config);
}

// Emulates a processed prompt followed by the main model's token 0, then appends the draft candidates with the
// distributions they were drafted from and schedules them for validation.
Sequence::Ptr add_candidates(SequenceGroup::Ptr group,
                             const std::vector<int64_t>& candidates,
                             const std::vector<DraftProposal>& proposals) {
    auto sequence = group->get_sequences().front();
    sequence->append_token(0, 0.f);
    group->update_processed_tokens_num(group->get_prompt_len());
    for (size_t i = 0; i < candidates.size(); ++i) {
        sequence->append_token(candidates[i], 0.f);
        sequence->set_draft_proposal(sequence->get_generated_len() - 1, proposals[i]);
    }
    group->set_num_validated_tokens(candidates.size());
    group->schedule_tokens(group->get_num_available_tokens_for_batching());
    return sequence;
}

ov::Tensor logits_tensor(std::vector<float>& values, size_t num_rows) {
    return ov::Tensor(ov::element::f32, ov::Shape{num_rows, 1, values.size() / num_rows}, values.data());
}

// Logits on the m_vector path as the logit processor leaves them: the surviving candidates holding scaled raw
// logits when expf is deferred, otherwise probabilities (top_p truncates without renormalising).
Logits candidate_logits(std::vector<Token> candidates, bool defer_expf) {
    Logits logits(nullptr, candidates.size());
    logits.m_vector = std::move(candidates);
    logits.m_defer_expf = defer_expf;
    return logits;
}

// validate_draft_proposal checks only the shape of a proposal; the draft sampler must record a distribution.
void expect_distribution(const DraftProposal& proposal) {
    EXPECT_NO_THROW(detail::validate_draft_proposal(proposal));
    EXPECT_TRUE(std::all_of(proposal.token_ids.begin(), proposal.token_ids.end(), [](int64_t token_id) {
        return token_id >= 0;
    }));
    EXPECT_TRUE(std::all_of(proposal.probabilities.begin(), proposal.probabilities.end(), [](float probability) {
        return probability >= 0.0f && std::isfinite(probability);
    }));
    EXPECT_NEAR(std::accumulate(proposal.probabilities.begin(), proposal.probabilities.end(), 0.0), 1.0, 1e-3);
}

float total_variation_distance(const std::vector<float>& a, const std::vector<float>& b) {
    float distance = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        distance += std::abs(a[i] - b[i]);
    }
    return 0.5f * distance;
}

// Frequencies of the token emitted at the validated position when the main model with target p verifies a
// single candidate drawn from q.
std::vector<float> emitted_frequencies(const std::vector<float>& p,
                                       const std::vector<float>& q,
                                       size_t top_k,
                                       size_t trials) {
    std::mt19937 draft_rng(12345);
    std::discrete_distribution<int64_t> draw_from_q(q.begin(), q.end());
    std::vector<float> frequencies(p.size(), 0.0f);
    Sampler sampler;
    for (size_t trial = 0; trial < trials; ++trial) {
        GenerationConfig config;
        config.max_new_tokens = 30;
        config.do_sample = true;
        config.rng_seed = trial + 1;
        if (top_k > 0) {
            config.top_k = top_k;
        }
        auto group = make_group(config, trial, 4);
        auto sequence = add_candidates(group, {draw_from_q(draft_rng)}, {DraftProposal{{}, q}});
        std::vector<float> logits;
        for (float probability : p) {
            logits.push_back(std::log(probability));
        }
        logits.resize(2 * p.size(), 0.0f);
        sampler.sample({group}, logits_tensor(logits, 2), true);
        frequencies.at(static_cast<size_t>(sequence->get_generated_ids().at(1))) += 1.0f / trials;
        sampler.clear_request_info(trial);
    }
    return frequencies;
}
}  // namespace

TEST(RejectionSampling, SamplesExactResidualOutsideRejectedProposalMass) {
    const DraftProposal proposal{{1}, {1.0f}};
    ASSERT_FLOAT_EQ(detail::proposal_probability(proposal, 1), 1.0f);
    ASSERT_FLOAT_EQ(detail::proposal_probability(proposal, 0), 0.0f);

    std::mt19937 rng(0);
    std::vector<float> p{0.25f, 0.75f};
    const Logits target(p.data(), p.size());
    const auto sampled = detail::sample_residual(SamplingDistribution(target), proposal, rng);
    ASSERT_EQ(sampled.m_index, 0);
    ASSERT_NEAR(std::exp(sampled.m_log_prob), 0.25f, 1e-6f);
}

TEST(RejectionSampling, SparseResidualUsesTargetIdsAcrossDifferentDraftSpans) {
    // The last mapped id is absent from the target, whether the mapping is compact or very sparse.
    const auto row = candidate_logits({{0.25f, 7}, {0.25f, 2}, {0.5f, 40}}, false);
    const SamplingDistribution target(row);
    std::mt19937 rng(42);
    for (const int64_t last : {11, 1000000000}) {
        const DraftProposal proposal{{7, last, 2}, {0.25f, 0.5f, 0.25f}};
        EXPECT_EQ(detail::sample_residual(target, proposal, rng).m_index, 40);
    }
}

// With q == p the residual has no mass, so the replacement is drawn from p itself.
TEST(RejectionSampling, FallsBackToTargetWhenResidualIsDegenerate) {
    std::vector<float> p{0.1f, 0.2f, 0.3f, 0.4f};
    const DraftProposal proposal{{}, p};
    const Logits logits(p.data(), p.size());
    const SamplingDistribution target(logits);
    std::mt19937 rng(7);
    std::vector<float> frequencies(p.size(), 0.0f);
    constexpr size_t trials = 40000;
    for (size_t trial = 0; trial < trials; ++trial) {
        frequencies.at(detail::sample_residual(target, proposal, rng).m_index) += 1.0f / trials;
    }
    EXPECT_LT(total_variation_distance(frequencies, p), 0.02f);
}

// Every tail token is below half a float ulp of the residual mass before it, so a float sum never reaches the tail.
// The tail holds 1.6% of the residual, about 8 of the 500 draws.
TEST(RejectionSampling, SamplesTheResidualTailOfADenseTarget) {
    constexpr size_t tail_size = 400000;
    constexpr float tail_probability = 2.5e-8f;
    std::vector<float> p(2 + tail_size, tail_probability);
    p[1] = 0.6f;
    p[0] = 1.0f - p[1] - tail_size * tail_probability;
    const DraftProposal proposal{{0}, {1.0f}};
    const Logits logits(p.data(), p.size());
    const SamplingDistribution target(logits);
    std::mt19937 rng(11);
    size_t tail_draws = 0;
    for (size_t trial = 0; trial < 500; ++trial) {
        tail_draws += detail::sample_residual(target, proposal, rng).m_index > 1;
    }
    EXPECT_GT(tail_draws, 0u);
}

// A draft draws its candidates with the multinomial sampler, which must reach the same kind of tail: the proposal
// recorded for this row gives the tail 1% of the mass, and a float running sum never gets there. The sampler draws
// from probabilities in m_data, or in m_vector when logprobs are requested.
TEST(RejectionSampling, DrawsTheDenseTailItsProposalRecords) {
    constexpr size_t tail_size = 400000;
    constexpr float tail_probability = 2.5e-8f;
    constexpr size_t num_draws = 10000;
    std::vector<float> probabilities(2 + tail_size, tail_probability);
    probabilities[0] = 0.39f;
    probabilities[1] = 0.6f;
    const Logits row(probabilities.data(), probabilities.size());
    const auto proposal = detail::make_draft_proposal(SamplingDistribution(row));
    ASSERT_TRUE(proposal.is_dense());
    const double recorded_tail_mass =
        std::accumulate(proposal.probabilities.begin() + 2, proposal.probabilities.end(), 0.0);
    std::vector<float> logits;
    for (const float probability : probabilities) {
        logits.push_back(std::log(probability));
    }

    const auto tail_frequency = [&](const GenerationConfig& config) {
        auto group = std::make_shared<SequenceGroup>(0, TokenIds{0}, config);
        group->schedule_tokens(1);
        group->set_output_seq_len(1);
        std::vector<float> row = logits;
        Sampler sampler;
        sampler.sample({group}, logits_tensor(row, 1));
        EXPECT_EQ(group->num_running_seqs(), num_draws);
        size_t tail_draws = 0;
        for (const auto& sequence : group->get_sequences()) {
            tail_draws += sequence->get_generated_ids().back() > 1;
        }
        return static_cast<double>(tail_draws) / num_draws;
    };
    GenerationConfig config;
    config.max_new_tokens = 8;
    config.do_sample = true;
    config.num_return_sequences = num_draws;
    EXPECT_NEAR(tail_frequency(config), recorded_tail_mass, 0.004) << "probabilities in m_data";
    config.logprobs = 1;
    EXPECT_NEAR(tail_frequency(config), recorded_tail_mass, 0.004) << "probabilities in m_vector";
}

TEST(RejectionSampling, RejectsMalformedProposals) {
    EXPECT_THROW(detail::validate_draft_proposal(DraftProposal{}), ov::Exception);
    EXPECT_THROW(detail::validate_draft_proposal(DraftProposal{{0, 1}, {1.0f}}), ov::Exception);
}

TEST(RejectionSampling, DenseDrawSkipsEmptyBlocksAndKeepsTheLastPositiveWeight) {
    std::vector<float> weights(2049);
    weights[511] = weights[1536] = 1.0f;
    const Logits row(weights.data(), weights.size());
    const SamplingDistribution distribution(row);
    EXPECT_EQ(distribution.draw(0.0), 511u);
    EXPECT_EQ(distribution.draw(0.5), 1536u);
    EXPECT_EQ(distribution.draw(1.0), 1536u);

    weights.back() = std::numeric_limits<float>::quiet_NaN();
    const SamplingDistribution invalid(row);
    EXPECT_EQ(invalid.draw(0.5), weights.size() / 2);
    invalid.write_probabilities(weights.data());
    EXPECT_FLOAT_EQ(weights.front(), 1.0f / weights.size());
    EXPECT_EQ(weights.front(), weights.back());
}

TEST(RejectionSampling, FusedDraftMatchesSerialWeightsAndDrawsAcrossWorkerCounts) {
    constexpr size_t width = 131073;  // partial last block
    ThreadPool pool(4);
    std::vector<float> logits(width, -12.f);
    logits[511] = logits[width - 1] = 0.f;
    logits[512] = -std::numeric_limits<float>::infinity();
    auto serial = logits;
    Logits serial_row(serial.data(), width);
    Logits parallel_row(logits.data(), width);
    const SamplingDistribution reference(serial_row, 0.7f, nullptr);
    const SamplingDistribution parallel(parallel_row, 0.7f, &pool);
    for (double u : {0., 0.01, 0.5, 0.99, 1.})
        EXPECT_EQ(reference.draw(u), parallel.draw(u));
    EXPECT_EQ(parallel.draw(1.), width - 1);
    const auto proposal = detail::make_draft_proposal(parallel);
    expect_distribution(proposal);
    EXPECT_EQ(proposal.probabilities, detail::make_draft_proposal(reference).probabilities);
    const double tail = std::exp(-12.f / 0.7f);
    EXPECT_NEAR(proposal.probabilities[511], 1. / (2. + (width - 3) * tail), 1e-6);
    EXPECT_EQ(proposal.probabilities[512], 0.f);
}

TEST(RejectionSampling, BusyPoolSkipsLookaheadButRunsMandatoryWork) {
    ThreadPool pool(2);
    pool.parallel_for(2, [&](size_t) {
        EXPECT_FALSE(pool.try_parallel_for(2, [](size_t) {
            ADD_FAILURE() << "A busy pool must not run speculative work serially";
        }));
        size_t calls = 0;
        pool.parallel_for(2, [&](size_t) {
            ++calls;
        });
        EXPECT_EQ(calls, 2u);
    });
}

TEST(RejectionSampling, ParallelValidationPreservesOrderedAcceptanceAndSeededDraws) {
    constexpr size_t width = 32769;
    constexpr size_t candidates = 6;
    const auto validate = [&](size_t threads, const std::vector<size_t>& accepted) {
        GenerationConfig config;
        config.do_sample = true;
        config.max_new_tokens = 12;
        config.top_k = 8;
        config.top_p = 0.95f;
        std::vector<SequenceGroup::Ptr> groups;
        std::vector<float> values(accepted.size() * (candidates + 1) * width, 0.f);
        for (size_t i = 0; i < accepted.size(); ++i) {
            config.rng_seed = 42 + i;
            groups.push_back(make_group(config, i));
            add_candidates(groups.back(),
                           TokenIds(candidates, 1),
                           std::vector<DraftProposal>(candidates, DraftProposal{{1}, {1.f}}));
            auto* rows = values.data() + i * (candidates + 1) * width;
            for (size_t row = 0; row < accepted[i]; ++row)
                rows[row * width + 1] = 100.f;
            // A forced rejection or the bonus row: draw among eight tokens outside the proposal.
            std::fill_n(rows + accepted[i] * width + 2, 8, 10.f);
        }
        Sampler sampler(threads);
        sampler.sample(groups, logits_tensor(values, groups.size() * (candidates + 1)), true);
        std::vector<TokenIds> outputs;
        for (size_t i = 0; i < groups.size(); ++i) {
            outputs.push_back(groups[i]->get_sequences().front()->get_generated_ids());
            EXPECT_EQ(outputs.back().size(), accepted[i] + 2);
            EXPECT_NE(outputs.back().back(), 1);
        }
        return outputs;
    };
    for (const auto& accepted : {std::vector<size_t>{candidates}, std::vector<size_t>{1, 4, 0, candidates, 1, 2}})
        EXPECT_EQ(validate(1, accepted), validate(4, accepted));
}

TEST(RejectionSampling, UsesUniformFallbackForInvalidSamplingLogits) {
    float values[] = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
    const Logits logits(values, 2);
    const SamplingDistribution distribution(logits);

    const auto proposal = detail::make_draft_proposal(distribution);
    ASSERT_TRUE(proposal.is_dense());
    ASSERT_EQ(proposal.probabilities.size(), 2);
    EXPECT_FLOAT_EQ(proposal.probabilities[0], 0.5f);
    EXPECT_FLOAT_EQ(proposal.probabilities[1], 0.5f);
    EXPECT_FLOAT_EQ(distribution.probability_of(1), 0.5f);
    EXPECT_FLOAT_EQ(distribution.log_probability(1), std::log(0.5f));
}

// One likely token and a vocabulary-sized tail of equal probabilities: float sums over it drift by more than the
// proposal tolerance, since the rounding of equal terms does not cancel.
TEST(RejectionSampling, NormalizesFullVocabularyProposalsWithEqualTails) {
    constexpr size_t vocab_size = 151936;
    std::vector<float> probabilities(vocab_size, 1.0f);
    probabilities[0] = std::exp(12.25f);
    double total = 0.0;
    for (const float probability : probabilities) {
        total += probability;
    }
    for (auto& probability : probabilities) {
        probability = static_cast<float>(probability / total);
    }
    const Logits logits(probabilities.data(), vocab_size);
    const SamplingDistribution distribution(logits);

    const auto proposal = detail::make_draft_proposal(distribution);
    ASSERT_TRUE(proposal.is_dense());
    expect_distribution(proposal);
    EXPECT_NEAR(distribution.probability_of(0), proposal.probabilities[0], 1e-6f);
}

// The same row as a candidate list, as top-p or min-p without top-k can leave it.
TEST(RejectionSampling, NormalizesLargeCandidateProposalsWithEqualTails) {
    constexpr size_t vocab_size = 151936;
    const double total = std::exp(12.25) + static_cast<double>(vocab_size - 1);
    std::vector<Token> candidates{Token(static_cast<float>(std::exp(12.25) / total), 0)};
    for (size_t i = 1; i < vocab_size; ++i) {
        candidates.emplace_back(static_cast<float>(1.0 / total), static_cast<int64_t>(i));
    }
    const Logits logits = candidate_logits(std::move(candidates), false);
    const SamplingDistribution distribution(logits);

    const auto proposal = detail::make_draft_proposal(distribution);
    ASSERT_FALSE(proposal.is_dense());
    expect_distribution(proposal);
    EXPECT_NEAR(distribution.probability_of(0), proposal.probabilities[0], 1e-6f);
}

TEST(RejectionSampling, CapturesTheDistributionUsedToSampleDraftTokens) {
    GenerationConfig config;
    config.do_sample = true;
    config.max_new_tokens = 8;
    auto sequence_group = std::make_shared<SequenceGroup>(1, TokenIds{0}, config);
    sequence_group->update_processed_tokens_num(1);
    sequence_group->schedule_tokens(1);

    std::vector<float> values{0.0f, 1.0f, 2.0f};
    Sampler sampler;
    sampler.set_collect_draft_proposals(true);
    sampler.sample({sequence_group}, logits_tensor(values, 1));

    const auto sequence = (*sequence_group)[0];
    ASSERT_EQ(sequence->get_generated_len(), 1);
    const auto& proposal = sequence->get_draft_proposal(0);
    ASSERT_TRUE(proposal.is_dense());
    expect_distribution(proposal);
    EXPECT_GT(proposal.probabilities[2], proposal.probabilities[1]);
    EXPECT_GT(proposal.probabilities[1], proposal.probabilities[0]);
}

namespace {
// Samples one token for request 0 from logits {0, 1, 2, 3} with T = 0.5, top_k = 2 and logprobs = 1. Post-filter,
// tokens 3 and 2 remain with scaled logits 6 and 4.
Sequence::Ptr sample_one_top_k_token(Sampler& sampler) {
    GenerationConfig config;
    config.max_new_tokens = 10;
    config.do_sample = true;
    config.temperature = 0.5f;
    config.top_k = 2;
    config.logprobs = 1;
    auto group = std::make_shared<SequenceGroup>(0, TokenIds{7}, config);
    group->update_processed_tokens_num(1);
    group->schedule_tokens(1);

    std::vector<float> logits = {0.0f, 1.0f, 2.0f, 3.0f};
    sampler.sample({group}, logits_tensor(logits, 1));
    return group->get_sequences().front();
}

std::shared_ptr<ov::op::v0::Constant> d2t_mapping(const std::vector<int64_t>& d2t) {
    return std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{d2t.size()}, d2t);
}
}  // namespace

// Regular generation keeps no proposals; a draft keeps a sparse q(.) over the candidates surviving top_k.
TEST(RejectionSampling, RecordsSparseProposalsOnlyForDraftPipelines) {
    Sampler regular_sampler;
    EXPECT_TRUE(sample_one_top_k_token(regular_sampler)->get_draft_proposals().empty());

    Sampler draft_sampler;
    draft_sampler.set_collect_draft_proposals(true);
    const auto sequence = sample_one_top_k_token(draft_sampler);
    const auto& proposal = sequence->get_draft_proposal(0);
    ASSERT_FALSE(proposal.is_dense());
    const float q3 = 1.0f / (1.0f + std::exp(-2.0f));
    EXPECT_NEAR(detail::proposal_probability(proposal, 3), q3, 1e-6f);
    EXPECT_NEAR(detail::proposal_probability(proposal, 2), 1.0f - q3, 1e-6f);
    EXPECT_EQ(proposal.token_ids.size(), 2u);
}

// An EAGLE draft samples over its own vocabulary, where draft id i is target id i + d2t[i]. It records q(.) by
// target ids, the space of the emitted token and of the main model's p(.).
TEST(RejectionSampling, RecordsEagleDraftProposalsInTargetVocabulary) {
    Sampler draft_sampler;
    draft_sampler.set_d2t_for_decoding(d2t_mapping({0, 2, 3, 5}));  // draft ids 0..3 -> target ids 0, 3, 5, 8
    draft_sampler.set_collect_draft_proposals(true);
    const auto sequence = sample_one_top_k_token(draft_sampler);

    const int64_t token = sequence->get_generated_ids().back();
    ASSERT_TRUE(token == 5 || token == 8) << "token " << token;
    const auto& proposal = sequence->get_draft_proposal(0);
    const float q8 = 1.0f / (1.0f + std::exp(-2.0f));
    EXPECT_NEAR(detail::proposal_probability(proposal, 8), q8, 1e-6f);
    EXPECT_NEAR(detail::proposal_probability(proposal, 5), 1.0f - q8, 1e-6f);
    EXPECT_FLOAT_EQ(detail::proposal_probability(proposal, 3), 0.0f);
}

// Every draft logit is read as a draft id and mapped through d2t.
TEST(RejectionSampling, RejectsDraftLogitsWiderThanTheEagleMapping) {
    Sampler draft_sampler;
    draft_sampler.set_d2t_for_decoding(d2t_mapping({0, 2, 3}));
    EXPECT_THROW(sample_one_top_k_token(draft_sampler), ov::Exception);
}

// A proposal holds one probability per target id, so sampled drafting needs d2t to keep the draft tokens apart.
// Greedy drafting records no proposal and maps tokens as before.
TEST(RejectionSampling, RejectsSampledEagleDraftingWhenDraftTokensShareATargetId) {
    const auto shared_target = d2t_mapping({0, 2, 1, 5});  // draft ids 0..3 -> target ids 0, 3, 3, 8
    Sampler sampled_draft_sampler;
    sampled_draft_sampler.set_d2t_for_decoding(shared_target);
    sampled_draft_sampler.set_collect_draft_proposals(true);
    EXPECT_THROW(sample_one_top_k_token(sampled_draft_sampler), ov::Exception);

    GenerationConfig config;
    config.max_new_tokens = 10;
    auto group = std::make_shared<SequenceGroup>(0, TokenIds{7}, config);
    group->update_processed_tokens_num(1);
    group->schedule_tokens(1);
    std::vector<float> logits = {0.0f, 1.0f, 2.0f, 3.0f};
    Sampler greedy_draft_sampler;
    greedy_draft_sampler.set_d2t_for_decoding(shared_target);
    greedy_draft_sampler.set_collect_draft_proposals(true);
    greedy_draft_sampler.sample({group}, logits_tensor(logits, 1));
    EXPECT_EQ(group->get_sequences().front()->get_generated_ids().back(), 8);
}

TEST(RejectionSampling, RejectsSampledSpeculationWithoutCompleteProposalRows) {
    GenerationConfig config;
    config.do_sample = true;
    config.max_new_tokens = 8;
    auto sequence_group = std::make_shared<SequenceGroup>(1, TokenIds{0}, config);
    (*sequence_group)[0]->append_token(1, 0.0f);
    sequence_group->update_processed_tokens_num(1);
    sequence_group->schedule_tokens(2);
    sequence_group->set_num_validated_tokens(1);

    std::vector<float> values{0.0f, 1.0f, 2.0f, 0.0f, 1.0f, 2.0f};
    Sampler sampler;
    EXPECT_THROW(sampler.sample({sequence_group}, logits_tensor(values, 2), true), ov::Exception);
}

// The target is on the deferred top_k path with logits that overflow a naive expf; the draft holds top_p-truncated
// probabilities. The emitted tokens follow the target softmax (Leviathan et al., 2023, Theorem 1).
TEST(RejectionSampling, RecoversTheTargetDistributionOverFilteredCandidates) {
    constexpr size_t vocab_size = 6;
    const std::vector<Token> target_candidates = {{120.0f, 4}, {119.0f, 1}, {117.0f, 3}};
    const auto target = candidate_logits(target_candidates, true);
    const auto draft = candidate_logits({{0.4f, 1}, {0.2f, 3}, {0.2f, 4}, {0.1f, 0}}, false);
    const auto proposal = detail::make_draft_proposal(SamplingDistribution(draft));
    ASSERT_FALSE(proposal.is_dense());
    expect_distribution(proposal);

    std::vector<float> reference(vocab_size, 0.0f);
    double total = 0.0;
    for (const auto& candidate : target_candidates) {
        total += std::exp(static_cast<double>(candidate.m_log_prob) - 120.0);
    }
    for (const auto& candidate : target_candidates) {
        const double weight = std::exp(static_cast<double>(candidate.m_log_prob) - 120.0);
        reference[candidate.m_index] = static_cast<float>(weight / total);
    }

    std::mt19937 rng(42);
    std::discrete_distribution<size_t> draw_from_q(proposal.probabilities.begin(), proposal.probabilities.end());
    std::vector<float> frequencies(vocab_size, 0.0f);
    constexpr size_t trials = 200'000;
    for (size_t trial = 0; trial < trials; ++trial) {
        const int64_t draft_token = proposal.token_ids[draw_from_q(rng)];
        const auto verdict = detail::verify_draft_token(target, draft_token, proposal, rng);
        frequencies.at(static_cast<size_t>(verdict.token.m_index)) += 1.0f / trials;
    }

    // Token 0 is proposed by the draft but removed by the target's top_k, so it must never be emitted.
    EXPECT_EQ(frequencies[0], 0.0f);
    EXPECT_LT(total_variation_distance(frequencies, reference), 0.01f);
}

// The target accepts candidates 1 and 2, rejects 3 in favour of 4, and the rejected token leaves the KV cache. With
// max_new_tokens = 4 the candidates fill the budget exactly, so the replacement is the last token.
TEST(RejectionSampling, ReplacesRejectedCandidateAndRollsBackTheCache) {
    for (const size_t max_new_tokens : {30u, 4u}) {
        GenerationConfig config;
        config.max_new_tokens = max_new_tokens;
        config.do_sample = true;
        // top_k = 1 makes every target distribution one-hot, so acceptance and resampling are deterministic.
        config.top_k = 1;
        auto group = make_group(config);
        auto sequence = add_candidates(group, {1, 2, 3}, {{{1}, {1.f}}, {{2}, {1.f}}, {{3}, {1.f}}});
        std::vector<float> logits = {
            0, 1.f, 0, 0, 0,
            0, 0, 1.f, 0, 0,
            0, 0, 0, 0, 1.f,
            1.f, 0, 0, 0, 0,
        };
        Sampler sampler;
        sampler.sample({group}, logits_tensor(logits, 4), true);

        EXPECT_EQ(sequence->get_generated_ids(), (TokenIds{0, 1, 2, 4})) << "max_new_tokens " << max_new_tokens;
        EXPECT_EQ(group->get_num_processed_tokens(), 5u + 3u);
        for (size_t i = 0; i < sequence->get_generated_len(); ++i) {
            EXPECT_TRUE(sequence->get_draft_proposal(i).empty()) << "position " << i;
        }
    }
}

// p(1) = 0.6 >= q(1) = 0.5, so candidate 1 is accepted without a random draw, and it reports log p(1).
TEST(RejectionSampling, AcceptedCandidateReportsItsTargetLogProb) {
    GenerationConfig config;
    config.max_new_tokens = 30;
    config.do_sample = true;
    config.top_k = 2;
    auto group = make_group(config);
    auto sequence = add_candidates(group, {1}, {{{}, {0, 0.5f, 0.5f, 0, 0}}});
    std::vector<float> logits = {
        -10.f, std::log(0.6f), std::log(0.4f), -10.f, -10.f,
        0.f, 0.f, 0.f, 5.f, 0.f,
    };
    Sampler sampler;
    sampler.sample({group}, logits_tensor(logits, 2), true);

    ASSERT_GE(sequence->get_generated_len(), 2u);
    ASSERT_EQ(sequence->get_generated_ids()[1], 1);
    EXPECT_NEAR(std::exp(sequence->get_generated_log_probs()[1]), 0.6f, 1e-4f);
}

// With logprobs > 0, an accepted candidate the target would rarely sample itself and the replacement of a rejected
// candidate both report the raw target log-prob of their position, and the score sums the reported log-probs.
TEST(RejectionSampling, ReportsRawTargetLogProbsWhenRequested) {
    GenerationConfig config;
    config.max_new_tokens = 30;
    config.do_sample = true;
    config.top_k = 2;
    config.logprobs = 1;
    auto group = make_group(config);
    // Candidate 1 is accepted, as p(1) = 1 / (1 + e^10) exceeds q(1). Candidate 3 is outside the target's top_k, so it
    // is rejected and replaced by 0 or 1.
    auto sequence = add_candidates(group, {1, 3}, {{{0, 1}, {1.f - 1e-5f, 1e-5f}}, {{3}, {1.f}}});
    constexpr size_t vocab_size = 5;
    std::vector<float> logits = {
        10.f, 0, -10.f, -10.f, -10.f,
        1.f, 0.5f, 0, 0, 0,
        0, 0, 0, 0, 0,
    };
    Sampler sampler;
    sampler.sample({group}, logits_tensor(logits, 3), true);

    const auto raw_log_prob = [&](size_t position, int64_t token) {
        float sum = 0.f;
        for (size_t i = 0; i < vocab_size; ++i) {
            sum += std::exp(logits[position * vocab_size + i]);
        }
        return logits[position * vocab_size + token] - std::log(sum);
    };
    const auto& ids = sequence->get_generated_ids();
    const auto& log_probs = sequence->get_generated_log_probs();
    ASSERT_EQ(ids.size(), 3u);
    EXPECT_EQ(ids[1], 1);
    ASSERT_TRUE(ids[2] == 0 || ids[2] == 1) << "replacement " << ids[2];
    EXPECT_NEAR(log_probs[1], raw_log_prob(0, 1), 1e-4f);
    EXPECT_NEAR(log_probs[2], raw_log_prob(1, ids[2]), 1e-4f);
    EXPECT_NEAR(sequence->get_cumulative_log_prob(), log_probs[0] + log_probs[1] + log_probs[2], 1e-4f);
}

// The draft logits may be wider than the target's, e.g. by a padding row as for Qwen2.5-0.5B and Qwen2.5-7B, so q(.)
// covers an id the target cannot emit, which has p = 0. They may also be narrower, so target ids beyond them have
// q = 0.
TEST(RejectionSampling, ToleratesDraftLogitsOfAnotherWidth) {
    const std::vector<DraftProposal> proposals = {{{}, {0, 0, 0, 0.5f, 0, 0.5f}}, {{}, {0, 0, 0, 1.f}}};
    for (const auto& proposal : proposals) {
        GenerationConfig config;
        config.max_new_tokens = 30;
        config.do_sample = true;
        config.top_k = 1;
        auto group = make_group(config);
        auto sequence = add_candidates(group, {3}, {proposal});
        std::vector<float> logits = {
            0, 0, 0, 0, 1.f,
            1.f, 0, 0, 0, 0,
        };
        Sampler sampler;
        EXPECT_NO_THROW(sampler.sample({group}, logits_tensor(logits, 2), true));
        EXPECT_EQ(sequence->get_generated_ids(), (TokenIds{0, 4})) << "draft width " << proposal.probabilities.size();
    }
}

// The token emitted for a validated position follows the target distribution p, whatever q is.
TEST(RejectionSampling, EmittedTokensFollowTheTargetDistribution) {
    const std::vector<float> p{0.1f, 0.2f, 0.3f, 0.4f};
    const auto frequencies = emitted_frequencies(p, {0.4f, 0.3f, 0.2f, 0.1f}, 0, 20000);
    for (size_t token = 0; token < p.size(); ++token) {
        EXPECT_NEAR(frequencies[token], p[token], 0.02f) << "token " << token;
    }
}

TEST(RejectionSampling, EmittedTokensFollowTheTopKTargetDistribution) {
    const std::vector<float> p{0.1f, 0.2f, 0.3f, 0.4f};
    const auto frequencies = emitted_frequencies(p, {0.4f, 0.3f, 0.2f, 0.1f}, 3, 20000);
    const std::vector<float> expected{0.0f, 0.2f / 0.9f, 0.3f / 0.9f, 0.4f / 0.9f};
    for (size_t token = 0; token < p.size(); ++token) {
        EXPECT_NEAR(frequencies[token], expected[token], 0.02f) << "token " << token;
    }
}

// A window of two candidates and the bonus token, where the target at each position depends on the tokens emitted
// before it: each row follows the token before it (a Markov chain), and presence_penalty follows every token generated
// so far. The emitted tokens, completed to three tokens by the same conditionals, must follow the joint distribution of
// target-only sampling over the 27 sequences, whether they end with a replacement or the bonus token.
TEST(RejectionSampling, EmittedWindowsFollowTheTargetJointDistribution) {
    constexpr size_t vocab_size = 3;
    constexpr int64_t first_token = 0;
    constexpr float temperature = 0.8f;
    constexpr float presence_penalty = 1.0f;
    // Raw target logits of the token after token s; positive, so presence_penalty subtracts from them.
    const std::vector<std::vector<float>> target_logits = {{4.0f, 5.0f, 3.0f}, {3.5f, 3.0f, 5.0f}, {5.0f, 3.5f, 4.0f}};
    const std::vector<std::vector<float>> draft = {{0.2f, 0.6f, 0.2f}, {0.2f, 0.2f, 0.6f}, {0.4f, 0.3f, 0.3f}};

    // Target distribution of the token after `generated`, which starts with first_token.
    const auto target = [&](const std::vector<int64_t>& generated) {
        std::vector<double> weights(vocab_size);
        for (size_t token = 0; token < vocab_size; ++token) {
            const bool is_generated =
                std::find(generated.begin(), generated.end(), static_cast<int64_t>(token)) != generated.end();
            const float logit = target_logits[generated.back()][token] - (is_generated ? presence_penalty : 0.0f);
            weights[token] = std::exp(static_cast<double>(logit) / temperature);
        }
        const double total = std::accumulate(weights.begin(), weights.end(), 0.0);
        for (auto& weight : weights) {
            weight /= total;
        }
        return weights;
    };
    std::vector<double> expected(vocab_size * vocab_size * vocab_size);
    for (int64_t a = 0; a < 3; ++a) {
        for (int64_t b = 0; b < 3; ++b) {
            for (int64_t c = 0; c < 3; ++c) {
                expected[9 * a + 3 * b + c] = target({first_token})[a] * target({first_token, a})[b] *
                                              target({first_token, a, b})[c];
            }
        }
    }

    constexpr size_t trials = 60000;
    std::mt19937 test_rng(2024);
    std::vector<double> frequencies(expected.size(), 0.0);
    size_t num_bonus_tokens = 0;
    Sampler sampler;
    for (size_t trial = 0; trial < trials; ++trial) {
        GenerationConfig config;
        config.max_new_tokens = 30;
        config.do_sample = true;
        config.temperature = temperature;
        config.presence_penalty = presence_penalty;
        config.rng_seed = trial + 1;
        auto group = make_group(config, trial, vocab_size);
        sampler.create_logit_processor(trial, config, group->get_prompt_ids());
        sampler.get_logit_processor(trial).register_new_generated_token(first_token);

        std::discrete_distribution<int64_t> draw_first(draft[first_token].begin(), draft[first_token].end());
        const int64_t candidate_1 = draw_first(test_rng);
        std::discrete_distribution<int64_t> draw_second(draft[candidate_1].begin(), draft[candidate_1].end());
        const int64_t candidate_2 = draw_second(test_rng);
        auto sequence = add_candidates(group,
                                       {candidate_1, candidate_2},
                                       {DraftProposal{{}, draft[first_token]}, DraftProposal{{}, draft[candidate_1]}});
        std::vector<float> logits;
        for (const int64_t previous : {first_token, candidate_1, candidate_2}) {
            logits.insert(logits.end(), target_logits[previous].begin(), target_logits[previous].end());
        }
        sampler.sample({group}, logits_tensor(logits, 3), true);
        sampler.clear_request_info(trial);

        std::vector<int64_t> generated = sequence->get_generated_ids();
        num_bonus_tokens += generated.size() == 4;
        while (generated.size() < 4) {
            const auto p = target(generated);
            std::discrete_distribution<int64_t> draw_next(p.begin(), p.end());
            generated.push_back(draw_next(test_rng));
        }
        frequencies[9 * generated[1] + 3 * generated[2] + generated[3]] += 1.0 / trials;
    }

    double distance = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        distance += std::abs(frequencies[i] - expected[i]);
    }
    EXPECT_LT(0.5 * distance, 0.02);
    EXPECT_GT(num_bonus_tokens, trials / 10);
    EXPECT_LT(num_bonus_tokens, trials * 9 / 10);
}

// The second and third rows would otherwise be prepared together. Accepting token 1 at the second
// position must lower its logit from 5 to -5 at the third, forcing a replacement by token 2.
TEST(RejectionSampling, PenalizesCandidatesAcceptedEarlierInTheWindow) {
    GenerationConfig config;
    config.max_new_tokens = 30;
    config.do_sample = true;
    config.top_k = 1;
    config.presence_penalty = 10.0f;
    auto group = make_group(config);
    auto sequence = add_candidates(group, {3, 1, 1}, {{{3}, {1.f}}, {{1}, {1.f}}, {{1}, {1.f}}});
    constexpr size_t width = 32769;
    std::vector<float> logits(4 * width);
    logits[3] = logits[width + 1] = logits[2 * width + 1] = 5.f;
    logits[2 * width + 2] = 4.f;
    Sampler sampler(4);
    sampler.sample({group}, logits_tensor(logits, 4), true);

    EXPECT_EQ(sequence->get_generated_ids(), (TokenIds{0, 3, 1, 2}));
    EXPECT_EQ(group->get_num_processed_tokens(), group->get_prompt_len() + 3);
}

// The draft may propose EOS before the target allows it. Both acceptance and replacement
// discard the trailing candidates, but only acceptance finishes the sequence.
TEST(RejectionSampling, TargetEnforcesMinNewTokensOnDraftedStopToken) {
    GenerationConfig config;
    config.max_new_tokens = 30;
    config.do_sample = true;
    config.top_k = 1;
    config.stop_token_ids = {4};
    for (size_t minimum : {2u, 3u}) {
        config.min_new_tokens = minimum;
        auto group = make_group(config);
        auto sequence = add_candidates(group, {1, 4, 2}, {{{1}, {1.f}}, {{4}, {1.f}}, {{2}, {1.f}}});
        std::vector<float> logits = {
            0, 5.f, 0, 0, 0,
            0, 0, 0, 4.f, 5.f,
            0, 0, 5.f, 0, 0,
            5.f, 0, 0, 0, 0,
        };
        Sampler sampler;
        sampler.sample({group}, logits_tensor(logits, 4), true);
        EXPECT_EQ(sequence->get_generated_ids(), (TokenIds{0, 1, minimum == 2 ? 4 : 3}));
        EXPECT_EQ(sequence->has_finished(), minimum == 2);
    }
}
