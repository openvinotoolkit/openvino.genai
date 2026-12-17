// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <ostream>
#include <string>
#include <tuple>
#include <vector>

#include "helper.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/pass/sdpa_to_paged_attention.hpp"
#include "speculation_hook_fixture.hpp"
#include "utils.hpp"

using namespace ov::genai;
using namespace speculation_hook_test;
using testing::HasSubstr;
using testing::ThrowsMessage;

namespace {

std::shared_ptr<ov::Model> make_stateful_sdpa_model() {
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 2});
    input_ids->set_friendly_name("input_ids");
    input_ids->output(0).set_names({"input_ids"});
    auto embedding_weights =
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{16, 4}, std::vector<float>(16 * 4, 1.0f));
    auto embeddings =
        std::make_shared<ov::op::v8::Gather>(embedding_weights,
                                             input_ids,
                                             ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
    auto beam_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
    beam_idx->set_friendly_name("beam_idx");
    beam_idx->output(0).set_names({"beam_idx"});
    auto gather_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto reshape_pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 0, 1, -1});
    auto transpose_order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});

    auto make_cache = [&](const std::string& variable_id) {
        auto variable = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{ov::PartialShape::dynamic(4), ov::element::f32, variable_id});
        auto initial = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 1, 4}, {0.0f});
        auto read = std::make_shared<ov::op::v6::ReadValue>(initial, variable);
        auto past = std::make_shared<ov::op::v8::Gather>(read, beam_idx, gather_axis);
        auto current = std::make_shared<ov::op::v1::Reshape>(embeddings, reshape_pattern, true);
        auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past, current}, 1);
        auto assign = std::make_shared<ov::op::v6::Assign>(concat, variable);
        auto transposed = std::make_shared<ov::op::v1::Transpose>(concat, transpose_order);
        return std::make_tuple(transposed, assign);
    };

    auto [key, key_assign] = make_cache("payloads_test_key_cache");
    auto [value, value_assign] = make_cache("payloads_test_value_cache");
    auto query =
        std::make_shared<ov::op::v0::Unsqueeze>(embeddings,
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1}));
    auto mask = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 2, 3}, {0.0f});
    auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(query, key, value, mask, false);

    auto attention_transposed = std::make_shared<ov::op::v1::Transpose>(sdpa, transpose_order);
    auto attention_hidden =
        std::make_shared<ov::op::v1::Reshape>(attention_transposed,
                                              ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {0, 0, -1}),
                                              true);
    auto bias = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 4}, {1.0f});
    auto decoder_layer = std::make_shared<ov::op::v1::Add>(embeddings, attention_hidden);
    auto final_norm = std::make_shared<ov::op::v1::Multiply>(decoder_layer, bias);
    auto lm_head_weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4, 8}, {1.0f});
    auto lm_head = std::make_shared<ov::op::v0::MatMul>(final_norm, lm_head_weights);

    auto logits_result = std::make_shared<ov::op::v0::Result>(lm_head);
    logits_result->output(0).set_names({"logits"});
    return std::make_shared<ov::Model>(ov::ResultVector{logits_result},
                                       ov::SinkVector{key_assign, value_assign},
                                       ov::ParameterVector{input_ids, beam_idx});
}

size_t count_inputs_named(const std::shared_ptr<ov::Model>& model, const std::string& name) {
    const auto& inputs = model->inputs();
    return static_cast<size_t>(std::count_if(inputs.begin(), inputs.end(), [&name](const ov::Output<ov::Node>& input) {
        return input.get_names().count(name) > 0;
    }));
}

template <typename TValue>
std::vector<TValue> values(const ov::Tensor& tensor) {
    const TValue* data = tensor.data<const TValue>();
    return std::vector<TValue>(data, data + tensor.get_size());
}

GenerationConfig make_tree_config(size_t max_new_tokens) {
    GenerationConfig config = make_config(max_new_tokens);
    config.tree_depth = 1;
    config.branching_factor = 2;
    return config;
}

// Two depth-1 branches under the base token: node 1 matches the model's prediction, node 2 does not.
std::shared_ptr<const TreeMetaData> make_tree() {
    TreeMetaData tree;
    tree.tree_mask = {{1, 0, 0}, {1, 1, 0}, {1, 0, 1}};
    tree.retrieve_indices = {{0, 1}, {0, 2}};
    tree.tree_position_ids = {0, 1, 1};
    return std::make_shared<const TreeMetaData>(std::move(tree));
}

void expect_tree_metadata(const TreeMetaData& actual,
                          const TreeMetaData& proposed,
                          const std::vector<size_t>& validated_indices) {
    EXPECT_EQ(actual.tree_mask, proposed.tree_mask);
    EXPECT_EQ(actual.retrieve_indices, proposed.retrieve_indices);
    EXPECT_EQ(actual.tree_position_ids, proposed.tree_position_ids);
    EXPECT_EQ(actual.validated_indices, validated_indices);
}

struct HiddenRowsCase {
    std::string name;
    bool needs_hidden_states;
    // One shape per step; an empty shape means no rows.
    std::vector<ov::Shape> shapes;
    // Only for the steps that have rows.
    std::vector<size_t> first_positions;
};

void PrintTo(const HiddenRowsCase& test_case, std::ostream* os) {
    *os << test_case.name;
}

struct MismatchCase {
    std::string name;
    GenerationConfig config;
    std::function<void(FakeSpeculationHook&)> set_payload;
    std::vector<std::string> message_parts;
};

void PrintTo(const MismatchCase& test_case, std::ostream* os) {
    *os << test_case.name;
}

struct BoundCase {
    size_t max_new_tokens;
    std::string event;
};

void PrintTo(const BoundCase& test_case, std::ostream* os) {
    *os << "max_new_tokens=" << test_case.max_new_tokens;
}

}  // namespace

class TestSpeculationHookPayloads : public TestSpeculationHook {
protected:
    void propose_tree() {
        hook->proposal = {PREDICTED_TOKEN, DRAFT_TOKEN};
        hook->proposal_tree = make_tree();
    }
};

TEST_F(TestSpeculationHookPayloads, step_result_hidden_rows_are_owned_copies) {
    hook->hidden_states = true;
    PipelineTestInstance pipeline(hook,
                                  {PREDICTED_TOKEN, PREDICTED_TOKEN, PREDICTED_TOKEN},
                                  8,
                                  false,
                                  "last_hidden_state");
    const SequenceGroup::Ptr request = pipeline.add_test_request(0, {1}, make_config(8));

    pipeline.step();

    ASSERT_EQ(hook->step_results.size(), 1);
    ASSERT_EQ(hook->step_results[0].sequences.size(), 1);
    const ov::Tensor recorded = hook->step_results[0].sequences[0].hidden_states;
    ASSERT_TRUE(recorded);
    ASSERT_EQ(recorded.get_shape(), ov::Shape({1, 1, 2}));
    EXPECT_EQ(values<float>(recorded), std::vector<float>({1.0f, 1.0f}));
    ov::Tensor view = request->get_sequences().front()->get_hidden_state();
    ASSERT_TRUE(view);
    EXPECT_NE(recorded.data(), view.data());

    // The next forward overwrites the infer request output that the sequence's rows view.
    std::fill_n(view.data<float>(), view.get_size(), 5.0f);

    EXPECT_EQ(values<float>(recorded), std::vector<float>({1.0f, 1.0f}));
}

class TestSpeculationHookPayloadsHiddenRows : public TestSpeculationHook,
                                              public testing::WithParamInterface<HiddenRowsCase> {};

TEST_P(TestSpeculationHookPayloadsHiddenRows, reports_rows_and_first_position) {
    hook->hidden_states = GetParam().needs_hidden_states;
    hook->proposal = {DRAFT_TOKEN};
    PipelineTestInstance pipeline(hook,
                                  {PREDICTED_TOKEN, PREDICTED_TOKEN, PREDICTED_TOKEN},
                                  8,
                                  false,
                                  "last_hidden_state");
    pipeline.add_test_request(0, {1}, make_config(8));

    pipeline.step();
    pipeline.step();

    ASSERT_EQ(hook->step_results.size(), 2);
    std::vector<ov::Shape> shapes;
    std::vector<size_t> first_positions;
    for (const SpeculationStepResult& result : hook->step_results) {
        ASSERT_EQ(result.sequences.size(), 1);
        const SpeculationSequenceResult& sequence = result.sequences[0];
        shapes.push_back(sequence.hidden_states ? sequence.hidden_states.get_shape() : ov::Shape{});
        if (sequence.hidden_states) {
            first_positions.push_back(sequence.hidden_states_first_position);
        }
    }
    EXPECT_EQ(shapes, GetParam().shapes);
    EXPECT_EQ(first_positions, GetParam().first_positions);
    // A linear window has no tree indices to report.
    EXPECT_EQ(hook->step_results[1].window.num_candidates, NUM_ASSISTANT_TOKENS);
    EXPECT_TRUE(hook->step_results[1].sequences[0].validated_indices.empty());
}

// The window step runs the base token and the padded proposal {DRAFT_TOKEN, PADDING}.
INSTANTIATE_TEST_SUITE_P(NeedsHiddenStates,
                         TestSpeculationHookPayloadsHiddenRows,
                         testing::Values(HiddenRowsCase{"needs_hidden_states",
                                                        true,
                                                        {ov::Shape{1, 1, 2}, ov::Shape{3, 1, 2}},
                                                        {0, 1}},
                                         HiddenRowsCase{"no_hidden_states", false, {ov::Shape{}, ov::Shape{}}, {}}),
                         [](const testing::TestParamInfo<HiddenRowsCase>& info) {
                             return info.param.name;
                         });

TEST_F(TestSpeculationHookPayloads, tree_window_reports_validated_indices_and_tree_inputs) {
    PipelineTestInstance pipeline(hook, {PREDICTED_TOKEN, PREDICTED_TOKEN, PREDICTED_TOKEN}, 8, false, "", true);
    propose_tree();
    const SequenceGroup::Ptr request = pipeline.add_test_request(0, {1}, make_tree_config(8));

    pipeline.step();

    const Sequence::Ptr sequence = request->get_sequences().front();
    EXPECT_EQ(generated_ids(request), TokenIds({PREDICTED_TOKEN, PREDICTED_TOKEN, DRAFT_TOKEN}));
    EXPECT_EQ(request->get_num_tokens_to_validate(), 2);
    expect_tree_metadata(sequence->get_tree_metadata(), *hook->proposal_tree, {});

    pipeline.step();

    // The window starts at position 1 and both branches sit at depth 1.
    EXPECT_EQ(values<int64_t>(pipeline.get_tensor_by_name("position_ids")), std::vector<int64_t>({1, 2, 2}));
    EXPECT_EQ(values<uint8_t>(pipeline.get_tensor_by_name("qq_bias")),
              std::vector<uint8_t>({1, 0, 0, 1, 1, 0, 1, 0, 1}));
    EXPECT_EQ(values<int32_t>(pipeline.get_tensor_by_name("qq_bias_begins")), std::vector<int32_t>({0, 9}));
    ASSERT_EQ(hook->step_results.size(), 2);
    const SpeculationStepResult& result = hook->step_results[1];
    EXPECT_EQ(result.window.num_candidates, 2);
    EXPECT_EQ(result.window.num_accepted, 1);
    EXPECT_EQ(result.num_processed_tokens, 3);
    ASSERT_EQ(result.sequences.size(), 1);
    EXPECT_EQ(result.sequences[0].validated_indices, std::vector<size_t>({0, 1}));
    // Base, accepted node 1 and the bonus token, then the next proposal.
    EXPECT_EQ(generated_ids(request),
              TokenIds({PREDICTED_TOKEN, PREDICTED_TOKEN, PREDICTED_TOKEN, PREDICTED_TOKEN, DRAFT_TOKEN}));
    expect_tree_metadata(sequence->get_tree_metadata(), *hook->proposal_tree, {0, 1});
}

TEST_F(TestSpeculationHookPayloads, step_without_window_reports_no_validated_indices) {
    PipelineTestInstance pipeline(hook, {PREDICTED_TOKEN, PREDICTED_TOKEN, PREDICTED_TOKEN}, 8, false, "", true);
    propose_tree();
    const SequenceGroup::Ptr request = pipeline.add_test_request(0, {1}, make_tree_config(8));
    pipeline.step();
    // The tree window runs in step 2 and proposes nothing, so step 3 has no window.
    hook->pads = false;
    hook->proposal.clear();
    hook->proposal_tree.reset();

    pipeline.step();
    pipeline.step();

    // verify_draft_tree leaves the indices of the last window in the metadata until a new tree replaces them.
    ASSERT_EQ(request->get_sequences().front()->get_tree_metadata().validated_indices, std::vector<size_t>({0, 1}));
    ASSERT_EQ(hook->step_results.size(), 3);
    const SpeculationStepResult& result = hook->step_results[2];
    EXPECT_EQ(result.window.num_candidates, 0);
    ASSERT_EQ(result.sequences.size(), 1);
    EXPECT_TRUE(result.sequences[0].validated_indices.empty());
}

TEST_F(TestSpeculationHookPayloads, proposal_payloads_land_on_sequence) {
    PipelineTestInstance pipeline(hook);
    const auto draft_proposal = std::make_shared<const DraftProposal>(DraftProposal{{DRAFT_TOKEN}, {0.5f}});
    hook->proposal = {DRAFT_TOKEN, DRAFT_TOKEN};
    hook->proposal_log_probs = {-0.5f, -0.25f};
    // An empty proposal records no distribution, so the sequence keeps none for that token.
    hook->proposal_draft_proposals = {std::make_shared<const DraftProposal>(), draft_proposal};
    const SequenceGroup::Ptr request = pipeline.add_test_request(0, {1}, make_config(8));

    pipeline.step();

    const Sequence::Ptr sequence = request->get_sequences().front();
    EXPECT_EQ(generated_ids(request), TokenIds({PREDICTED_TOKEN, DRAFT_TOKEN, DRAFT_TOKEN}));
    const auto& log_probs = sequence->get_generated_log_probs();
    ASSERT_EQ(log_probs.size(), 3);
    EXPECT_EQ(log_probs[1], -0.5f);
    EXPECT_EQ(log_probs[2], -0.25f);
    const std::vector<DraftProposalPtr>& draft_proposals = sequence->get_draft_proposals();
    ASSERT_EQ(draft_proposals.size(), 3);
    EXPECT_EQ(draft_proposals[0], nullptr);
    EXPECT_EQ(draft_proposals[1], nullptr);
    EXPECT_EQ(draft_proposals[2], draft_proposal);
}

class TestSpeculationHookPayloadsMismatch : public TestSpeculationHook,
                                            public testing::WithParamInterface<MismatchCase> {};

// Sequence ids come from a global counter, so only the request id is pinned.
TEST_P(TestSpeculationHookPayloadsMismatch, fails_naming_request) {
    PipelineTestInstance pipeline(hook);
    GetParam().set_payload(*hook);
    pipeline.queue_request(3, {1}, GetParam().config);

    const std::exception_ptr failure = capture_failure([&pipeline] {
        pipeline.step();
    });

    for (const std::string& part : GetParam().message_parts) {
        expect_ov_failure_mentioning(failure, part);
    }
    EXPECT_EQ(pipeline.handle(3)->get_status(), GenerationStatus::FAILED);
}

INSTANTIATE_TEST_SUITE_P(
    PayloadSize,
    TestSpeculationHookPayloadsMismatch,
    testing::Values(MismatchCase{"log_probs",
                                 make_config(8),
                                 [](FakeSpeculationHook& fake) {
                                     fake.proposal = {DRAFT_TOKEN, DRAFT_TOKEN};
                                     fake.proposal_log_probs = {-0.5f};
                                 },
                                 {"1 log-probs for 2 candidates", "of request 3"}},
                    MismatchCase{"draft_proposals",
                                 make_config(8),
                                 [](FakeSpeculationHook& fake) {
                                     fake.proposal = {DRAFT_TOKEN, DRAFT_TOKEN};
                                     fake.proposal_draft_proposals = {
                                         std::make_shared<const DraftProposal>(DraftProposal{{DRAFT_TOKEN}, {0.5f}})};
                                 },
                                 {"1 draft proposals for 2 candidates", "of request 3"}}),
    [](const testing::TestParamInfo<MismatchCase>& info) {
        return info.param.name;
    });

INSTANTIATE_TEST_SUITE_P(
    Tree,
    TestSpeculationHookPayloadsMismatch,
    testing::Values(MismatchCase{"tree_without_tree_search",
                                 make_config(8),
                                 [](FakeSpeculationHook& fake) {
                                     fake.proposal = {PREDICTED_TOKEN, DRAFT_TOKEN};
                                     fake.proposal_tree = make_tree();
                                 },
                                 {"proposed a tree for sequence", "of request 3, which does not use tree search"}},
                    // Without padding the window has 1 candidate, but the tree has 3 rows.
                    MismatchCase{"tree_mask_rows",
                                 make_tree_config(8),
                                 [](FakeSpeculationHook& fake) {
                                     fake.pads = false;
                                     fake.proposal = {PREDICTED_TOKEN};
                                     fake.proposal_tree = make_tree();
                                 },
                                 {"has 3 rows, but the window has 2 tokens", "of request 3"}},
                    MismatchCase{"tree_position_ids",
                                 make_tree_config(8),
                                 [](FakeSpeculationHook& fake) {
                                     TreeMetaData tree = *make_tree();
                                     tree.tree_position_ids = {0, 1};
                                     fake.proposal = {PREDICTED_TOKEN, DRAFT_TOKEN};
                                     fake.proposal_tree = std::make_shared<const TreeMetaData>(std::move(tree));
                                 },
                                 {"has 2 position ids, but the window has 3 tokens", "of request 3"}},
                    MismatchCase{"tree_search_without_tree",
                                 make_tree_config(8),
                                 [](FakeSpeculationHook& fake) {
                                     fake.proposal = {PREDICTED_TOKEN, DRAFT_TOKEN};
                                 },
                                 {"proposed 2 candidates without a tree for tree-search sequence", "of request 3"}}),
    [](const testing::TestParamInfo<MismatchCase>& info) {
        return info.param.name;
    });

TEST_F(TestSpeculationHookPayloads, prepare_runs_once_before_any_proposal) {
    PipelineTestInstance pipeline(hook);
    hook->proposal = {DRAFT_TOKEN};
    pipeline.add_test_request(0, {1}, make_config(8));
    pipeline.add_test_request(1, {1}, make_config(8));

    pipeline.step();
    pipeline.step();

    EXPECT_EQ(hook->calls,
              Events({"prepare 0 1", "propose 0", "propose 1", "prepare 0 1", "propose 0", "propose 1"}));
}

class TestSpeculationHookPayloadsBound : public TestSpeculationHook,
                                         public testing::WithParamInterface<BoundCase> {};

TEST_P(TestSpeculationHookPayloadsBound, confidence_threshold_bound) {
    PipelineTestInstance pipeline(hook);
    hook->proposal = {DRAFT_TOKEN};
    GenerationConfig config = make_config(GetParam().max_new_tokens);
    config.num_assistant_tokens = std::nullopt;
    config.assistant_confidence_threshold = 0.5f;
    const SequenceGroup::Ptr request = pipeline.add_test_request(0, {1}, config);

    pipeline.step();

    EXPECT_EQ(hook->events, Events({GetParam().event}));
    // Threshold mode has no num_assistant_tokens to pad to.
    EXPECT_EQ(generated_ids(request), TokenIds({PREDICTED_TOKEN, DRAFT_TOKEN}));
    EXPECT_EQ(request->get_num_tokens_to_validate(), 1);
}

// max_num_batched_tokens (8) fits a base token and 7 candidates; 4 new tokens leave room for 2 after the base token.
INSTANTIATE_TEST_SUITE_P(MaxNewTokens,
                         TestSpeculationHookPayloadsBound,
                         testing::Values(BoundCase{20, "propose 0 7"}, BoundCase{4, "propose 0 2"}),
                         [](const testing::TestParamInfo<BoundCase>& info) {
                             return "max_new_tokens_" + std::to_string(info.param.max_new_tokens);
                         });

TEST_F(TestSpeculationHookPayloads, tree_bound_ignores_remaining_tokens) {
    PipelineTestInstance pipeline(hook, {PREDICTED_TOKEN, PREDICTED_TOKEN, PREDICTED_TOKEN}, 8, false, "", true);
    propose_tree();
    const SequenceGroup::Ptr request = pipeline.add_test_request(0, {1}, make_tree_config(3));

    pipeline.step();

    EXPECT_EQ(hook->events, Events({"propose 0 2"}));
    EXPECT_EQ(generated_ids(request), TokenIds({PREDICTED_TOKEN, PREDICTED_TOKEN, DRAFT_TOKEN}));

    pipeline.step();

    // verify_draft_tree stops at max_new_tokens: the accepted node and the bonus token make 3 tokens.
    EXPECT_EQ(generated_ids(request), TokenIds({PREDICTED_TOKEN, PREDICTED_TOKEN, PREDICTED_TOKEN}));
    EXPECT_TRUE(request->has_finished());
}

TEST_F(TestSpeculationHookPayloads, proposals_only_for_requests_scheduled_this_step) {
    PipelineTestInstance pipeline(hook, {PREDICTED_TOKEN, PREDICTED_TOKEN, PREDICTED_TOKEN}, 2);
    // Padding fills even a zero bound, which would leave request 1 a pending window.
    hook->pads = false;
    hook->proposal = {DRAFT_TOKEN};
    GenerationConfig windowed = make_config(8);
    windowed.num_assistant_tokens = 1;
    // One token left after the first, so the request never gets a window.
    GenerationConfig windowless = make_config(2);
    windowless.num_assistant_tokens = 1;
    pipeline.add_test_request(0, {1}, windowed);
    pipeline.add_test_request(1, {1}, windowless);
    pipeline.step();
    hook->lifecycle.clear();

    pipeline.step();

    // The generate phase schedules requests in order, so request 0's 2-token window takes the whole budget.
    EXPECT_EQ(hook->lifecycle, Events({"before_forward", "step_result 0 1/0 2 0", "prepare 0"}));
}

TEST_F(TestSpeculationHookPayloads, prepare_model_skips_converted_model_keeping_qq_bias) {
    const std::shared_ptr<ov::Model> model = make_stateful_sdpa_model();
    // The conversion a speculative strategy applies to an Eagle3 tree main model.
    ov::pass::SDPAToPagedAttention(false,
                                   false,
                                   /*allow_score_aggregation=*/true,
                                   false,
                                   false,
                                   false,
                                   /*allow_qq_bias=*/true)
        .run_on_model(model);
    utils::apply_gather_before_matmul_transformation(model);
    const size_t num_ops = model->get_ops().size();

    EXPECT_NO_THROW(prepare_model_for_paged_attention(model, SchedulerConfig{}));

    EXPECT_EQ(model->get_ops().size(), num_ops);
    EXPECT_EQ(count_inputs_named(model, "qq_bias"), 1);
    EXPECT_EQ(count_inputs_named(model, "qq_bias_begins"), 1);
    EXPECT_EQ(count_inputs_named(model, "sampled_tokens_indices"), 1);
}

TEST_F(TestSpeculationHookPayloads, get_tensor_by_name_needs_model_runner) {
    BareInstance pipeline(true);

    EXPECT_THAT([&pipeline] { std::ignore = pipeline.get_tensor_by_name("logits"); },
                ThrowsMessage<ov::Exception>(HasSubstr("without a model runner")));
}
