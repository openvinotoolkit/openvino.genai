// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <functional>
#include <map>
#include <numeric>

#include "openvino/runtime/core.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"

#include "visual_language/inputs_embedder.hpp"
#include "continuous_batching/hidden_state_export.hpp"
#include "continuous_batching/model_runner.hpp"
#include "continuous_batching/cache/block_manager.hpp"
#include "utils.hpp"

using namespace ov::genai;

namespace {

std::shared_ptr<ov::Model> create_dummy_la_paging_model() {
    ov::ParameterVector params;

    auto add_input = [&](const std::string& name, const ov::element::Type& type, const ov::PartialShape& pshape) {
        auto p = std::make_shared<ov::op::v0::Parameter>(type, pshape);
        p->output(0).get_tensor().set_names({name});
        params.push_back(p);
    };

    add_input("input_ids", ov::element::i64, ov::PartialShape::dynamic(1));
    add_input("position_ids", ov::element::i64, ov::PartialShape::dynamic(1));
    add_input("past_lens", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("subsequence_begins", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("block_indices", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("block_indices_begins", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("max_context_len", ov::element::i32, ov::PartialShape{});

    // Linear attention paging inputs with "paged_conv_" prefix.
    add_input("paged_conv_block_indices", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("paged_conv_block_indices_begins", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("paged_conv_past_lens", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("paged_conv_cache_interval", ov::element::i32, ov::PartialShape::dynamic(1));

    auto logits = ov::op::v0::Constant::create(ov::element::f32, {1, 1, 8}, {0.0f});
    logits->output(0).get_tensor().set_names({"logits"});

    return std::make_shared<ov::Model>(ov::OutputVector{logits}, params);
}

ContinuousBatchingScheduler::Output make_output_for_single_sequence(uint64_t seq_id,
                                                  size_t num_scheduled_tokens,
                                                  const BlocksPerLayer& la_blocks) {
    ContinuousBatchingScheduler::Output out;
    out.m_scheduled_sequence_groups_ids = {0};
    out.m_total_num_scheduled_tokens = num_scheduled_tokens;

    // ModelRunner expects one KV block table per decoder layer. Use a single layer for tests.
    out.set_kv_block_tables(seq_id, {BlocksPerLayer{std::make_shared<CacheBlock>(0)}});
    ContinuousBatchingScheduler::Output::LinearAttentionPagingData paging_data;
    for (const auto& block : la_blocks) {
        paging_data.block_indices.push_back(static_cast<int32_t>(block->get_index()));
    }
    out.set_linear_attention_paging_data(seq_id, std::move(paging_data));
    return out;
}

ContinuousBatchingScheduler::Output make_output_for_sequences(
    const std::vector<std::pair<uint64_t, ContinuousBatchingScheduler::Output::LinearAttentionPagingData>>& sequence_blocks,
    size_t total_num_scheduled_tokens) {
    ContinuousBatchingScheduler::Output out;
    out.m_total_num_scheduled_tokens = total_num_scheduled_tokens;

    for (size_t group_idx = 0; group_idx < sequence_blocks.size(); ++group_idx) {
        const auto& [seq_id, paging_data] = sequence_blocks[group_idx];
        out.m_scheduled_sequence_groups_ids.push_back(group_idx);
        out.set_kv_block_tables(seq_id, {BlocksPerLayer{std::make_shared<CacheBlock>(0)}});
        ContinuousBatchingScheduler::Output::LinearAttentionPagingData paging_data_copy = paging_data;
        out.set_linear_attention_paging_data(seq_id, std::move(paging_data_copy));
    }

    return out;
}

std::vector<int32_t> tensor_to_i32_vector(const ov::Tensor& tensor) {
    const int32_t* data = tensor.data<const int32_t>();
    return std::vector<int32_t>(data, data + tensor.get_size());
}

}  // namespace

TEST(TestModelRunnerLinearAttentionPaging, prefill_uses_read_plus_interval_write_blocks_layout) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(create_dummy_la_paging_model(), "CPU").create_infer_request();
    ModelRunner runner(request, /*block_size=*/4, /*num_decoder_layers=*/1);

    std::vector<uint64_t> prompt_tokens(260);
    std::iota(prompt_tokens.begin(), prompt_tokens.end(), 0);
    auto sequence_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {prompt_tokens.size()}, prompt_tokens.data()),
        utils::get_greedy_config());
    sequence_group->schedule_tokens(prompt_tokens.size());

    const auto seq_id = sequence_group->get_running_sequences()[0]->get_id();

    // Target layout for prefill with cache_interval=128 and scheduled=260:
    // [read_init, write_0, write_1, write_2], where the initial zero-state read
    // reuses the first write block by default.
    auto out = make_output_for_single_sequence(
        seq_id,
        prompt_tokens.size(),
        BlocksPerLayer{
            std::make_shared<CacheBlock>(10),
            std::make_shared<CacheBlock>(10),
            std::make_shared<CacheBlock>(11),
            std::make_shared<CacheBlock>(12)});
    ContinuousBatchingScheduler::Output::LinearAttentionPagingData paging_data = out.get_linear_attention_paging_data(seq_id);
    paging_data.cache_interval = 128;
    out.set_linear_attention_paging_data(seq_id, std::move(paging_data));

    std::ignore = runner.forward({sequence_group}, out);

    auto ireq = runner.get_infer_request();

    const auto la_indices = ireq.get_tensor("paged_conv_block_indices");
    const auto la_begins = ireq.get_tensor("paged_conv_block_indices_begins");
    const auto la_past_lens = ireq.get_tensor("paged_conv_past_lens");
    const auto la_interval = ireq.get_tensor("paged_conv_cache_interval");

    EXPECT_EQ(tensor_to_i32_vector(la_indices), (std::vector<int32_t>{10, 10, 11, 12}));
    EXPECT_EQ(tensor_to_i32_vector(la_begins), (std::vector<int32_t>{0, 4}));
    EXPECT_EQ(tensor_to_i32_vector(la_past_lens), (std::vector<int32_t>{0}));
    EXPECT_EQ(tensor_to_i32_vector(la_interval), (std::vector<int32_t>{128}));
}

TEST(TestModelRunnerLinearAttentionPaging, generation_within_interval_reuses_write_block_and_reports_total_processed_past_lens) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(create_dummy_la_paging_model(), "CPU").create_infer_request();
    ModelRunner runner(request, /*block_size=*/4, /*num_decoder_layers=*/1);

    std::vector<uint64_t> prompt_tokens = {0, 1, 2, 3};
    auto sequence_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {prompt_tokens.size()}, prompt_tokens.data()),
        utils::get_greedy_config());

    // Simulate generation step after prompt processing.
    sequence_group->update_processed_tokens_num(prompt_tokens.size());
    auto running_sequence = sequence_group->get_running_sequences()[0];
    running_sequence->append_token(42, 0.9f);
    sequence_group->schedule_tokens(1);

    const auto seq_id = running_sequence->get_id();
    auto out = make_output_for_single_sequence(
        seq_id,
        /*num_scheduled_tokens=*/1,
        BlocksPerLayer{
            std::make_shared<CacheBlock>(20),
            std::make_shared<CacheBlock>(21)});
    ContinuousBatchingScheduler::Output::LinearAttentionPagingData paging_data;
    paging_data.block_indices = {20, 20};
    paging_data.past_length = 4;
    paging_data.cache_interval = 128;
    out.set_linear_attention_paging_data(seq_id, std::move(paging_data));

    std::ignore = runner.forward({sequence_group}, out);

    auto ireq = runner.get_infer_request();

    const auto la_indices = ireq.get_tensor("paged_conv_block_indices");
    const auto la_begins = ireq.get_tensor("paged_conv_block_indices_begins");
    const auto la_past_lens = ireq.get_tensor("paged_conv_past_lens");
    const auto la_interval = ireq.get_tensor("paged_conv_cache_interval");

    EXPECT_EQ(tensor_to_i32_vector(la_indices), (std::vector<int32_t>{20, 20}));
    EXPECT_EQ(tensor_to_i32_vector(la_begins), (std::vector<int32_t>{0, 2}));
    EXPECT_EQ(tensor_to_i32_vector(la_past_lens), (std::vector<int32_t>{4}));
    EXPECT_EQ(tensor_to_i32_vector(la_interval), (std::vector<int32_t>{128}));
}

TEST(TestModelRunnerLinearAttentionPaging, mixed_legacy_and_prefix_modes_can_share_the_same_batch) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(create_dummy_la_paging_model(), "CPU").create_infer_request();
    ModelRunner runner(request, /*block_size=*/4, /*num_decoder_layers=*/1);

    std::vector<uint64_t> prompt_tokens = {0, 1, 2, 3};

    auto legacy_sequence_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {prompt_tokens.size()}, prompt_tokens.data()),
        utils::get_greedy_config());
    legacy_sequence_group->update_processed_tokens_num(prompt_tokens.size());
    auto legacy_sequence = legacy_sequence_group->get_running_sequences()[0];
    legacy_sequence->append_token(100, 0.9f);
    legacy_sequence_group->schedule_tokens(1);

    auto prefix_sequence_group = std::make_shared<SequenceGroup>(
        1,
        ov::Tensor(ov::element::i64, {prompt_tokens.size()}, prompt_tokens.data()),
        utils::get_greedy_config());
    prefix_sequence_group->update_processed_tokens_num(prompt_tokens.size());
    auto prefix_sequence = prefix_sequence_group->get_running_sequences()[0];
    prefix_sequence->append_token(200, 0.9f);
    prefix_sequence_group->schedule_tokens(1);

    auto out = make_output_for_sequences(
        {
            {legacy_sequence->get_id(), ContinuousBatchingScheduler::Output::LinearAttentionPagingData{{30, 30}, 4, 0}},
            {prefix_sequence->get_id(), ContinuousBatchingScheduler::Output::LinearAttentionPagingData{{40, 40}, 4, 128}}
        },
        /*total_num_scheduled_tokens=*/2);

    std::ignore = runner.forward({legacy_sequence_group, prefix_sequence_group}, out);

    auto ireq = runner.get_infer_request();

    const auto la_indices = ireq.get_tensor("paged_conv_block_indices");
    const auto la_begins = ireq.get_tensor("paged_conv_block_indices_begins");
    const auto la_past_lens = ireq.get_tensor("paged_conv_past_lens");
    const auto la_interval = ireq.get_tensor("paged_conv_cache_interval");

    EXPECT_EQ(tensor_to_i32_vector(la_indices), (std::vector<int32_t>{30, 30, 40, 40}));
    EXPECT_EQ(tensor_to_i32_vector(la_begins), (std::vector<int32_t>{0, 2, 4}));
    EXPECT_EQ(tensor_to_i32_vector(la_past_lens), (std::vector<int32_t>{4, 4}));
    EXPECT_EQ(tensor_to_i32_vector(la_interval), (std::vector<int32_t>{0, 128}));
}

namespace {

constexpr size_t DFLASH_HIDDEN_SIZE = 2;

std::shared_ptr<ov::Model> create_dummy_dflash_draft_model() {
    ov::ParameterVector params;
    auto add_input = [&](const std::string& name, const ov::element::Type& type, const ov::PartialShape& pshape) {
        auto p = std::make_shared<ov::op::v0::Parameter>(type, pshape);
        p->output(0).get_tensor().set_names({name});
        params.push_back(p);
    };
    add_input("input_ids", ov::element::i64, ov::PartialShape::dynamic(1));
    add_input("position_ids", ov::element::i64, ov::PartialShape::dynamic(1));
    add_input("past_lens", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("subsequence_begins", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("block_indices", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("block_indices_begins", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("max_context_len", ov::element::i32, ov::PartialShape{});
    add_input("token_type_ids", ov::element::i64, ov::PartialShape{-1, 1});
    add_input("hidden_states", ov::element::f32, ov::PartialShape{-1, 1, static_cast<int64_t>(DFLASH_HIDDEN_SIZE)});
    add_input("sampled_tokens_indices", ov::element::i64, ov::PartialShape{-1});

    auto logits = ov::op::v0::Constant::create(ov::element::f32, {1, 1, 8}, {0.0f});
    logits->output(0).get_tensor().set_names({"logits"});
    return std::make_shared<ov::Model>(ov::OutputVector{logits}, params);
}

// A draft group with seed 7 and 3 masks whose first `window_rows` positions are scheduled as one window.
SequenceGroup::Ptr make_dflash_window_group(const std::vector<int64_t>& prompt_tokens,
                                            size_t window_rows,
                                            uint64_t request_id = 0) {
    auto group = std::make_shared<SequenceGroup>(
        request_id,
        ov::Tensor(ov::element::i64, {prompt_tokens.size()}, const_cast<int64_t*>(prompt_tokens.data())),
        utils::get_greedy_config());
    for (int64_t token : {7, 99, 99, 99}) {
        group->get_running_sequences()[0]->append_token(token, 0.0f);
    }
    group->schedule_tokens(window_rows);
    return group;
}

ov::Tensor make_dflash_hidden_rows(size_t rows) {
    ov::Tensor hidden(ov::element::f32, {rows, 1, DFLASH_HIDDEN_SIZE});
    std::iota(hidden.data<float>(), hidden.data<float>() + hidden.get_size(), 1.0f);
    return hidden;
}

template <typename T>
std::vector<T> tensor_values(const ov::Tensor& tensor) {
    const T* data = tensor.data<const T>();
    return std::vector<T>(data, data + tensor.get_size());
}

}  // namespace

TEST(TestModelRunnerDFlashDraft, deepspec_gathers_from_the_seed_row) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(create_dummy_dflash_draft_model(), "CPU").create_infer_request();
    ModelRunner runner(request, /*block_size=*/4, /*num_decoder_layers=*/1);
    runner.enable_dflash_draft(/*candidate_position_offset=*/0);

    // 8 target rows, then the block [seed, mask, mask]
    const std::vector<int64_t> prompt_tokens = {0, 1, 2, 3, 4, 5, 6, 7};
    auto group = make_dflash_window_group(prompt_tokens, 11);
    runner.set_initial_hidden_state(0, make_dflash_hidden_rows(8));
    const auto seq_id = group->get_running_sequences()[0]->get_id();
    std::ignore = runner.forward({group}, make_output_for_single_sequence(seq_id, 11, BlocksPerLayer{std::make_shared<CacheBlock>(0)}));

    EXPECT_EQ(tensor_values<int64_t>(runner.get_infer_request().get_tensor("sampled_tokens_indices")),
              (std::vector<int64_t>{8, 9, 10}));
}

TEST(TestModelRunnerDFlashDraft, context_only_window_gathers_nothing) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(create_dummy_dflash_draft_model(), "CPU").create_infer_request();
    ModelRunner runner(request, /*block_size=*/4, /*num_decoder_layers=*/1);
    runner.enable_dflash_draft(/*candidate_position_offset=*/1);

    // a prefill chunk: only target rows, no block
    const std::vector<int64_t> prompt_tokens = {0, 1, 2, 3, 4, 5, 6, 7};
    auto group = make_dflash_window_group(prompt_tokens, 4);
    runner.set_initial_hidden_state(0, make_dflash_hidden_rows(4));
    const auto seq_id = group->get_running_sequences()[0]->get_id();
    std::ignore = runner.forward({group}, make_output_for_single_sequence(seq_id, 4, BlocksPerLayer{std::make_shared<CacheBlock>(0)}));

    EXPECT_EQ(tensor_values<int64_t>(runner.get_infer_request().get_tensor("token_type_ids")), (std::vector<int64_t>{0, 0, 0, 0}));
    EXPECT_EQ(runner.get_infer_request().get_tensor("sampled_tokens_indices").get_size(), 0);
    EXPECT_EQ(group->get_output_seq_len(), 0);
}

TEST(TestModelRunnerDFlashDraft, batched_windows_use_their_own_rows) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(create_dummy_dflash_draft_model(), "CPU").create_infer_request();
    ModelRunner runner(request, /*block_size=*/4, /*num_decoder_layers=*/1);
    runner.enable_dflash_draft(/*candidate_position_offset=*/1);

    // request 0: 8 target rows + block; request 1: 2 target rows + block, starting at batch row 12
    const std::vector<int64_t> first_prompt = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<int64_t> second_prompt = {0, 1};
    auto first = make_dflash_window_group(first_prompt, 12, /*request_id=*/0);
    auto second = make_dflash_window_group(second_prompt, 6, /*request_id=*/1);
    runner.set_initial_hidden_state(0, make_dflash_hidden_rows(8));
    runner.set_initial_hidden_state(1, make_dflash_hidden_rows(2));
    const ContinuousBatchingScheduler::Output::LinearAttentionPagingData no_linear_attention;
    std::ignore = runner.forward({first, second},
                                 make_output_for_sequences({{first->get_running_sequences()[0]->get_id(), no_linear_attention},
                                                            {second->get_running_sequences()[0]->get_id(), no_linear_attention}},
                                                           18));

    auto ireq = runner.get_infer_request();
    EXPECT_EQ(tensor_values<int64_t>(ireq.get_tensor("token_type_ids")),
              (std::vector<int64_t>{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1}));
    std::vector<float> expected_hidden(18 * DFLASH_HIDDEN_SIZE, 0.0f);
    std::iota(expected_hidden.begin(), expected_hidden.begin() + 8 * DFLASH_HIDDEN_SIZE, 1.0f);
    std::iota(expected_hidden.begin() + 12 * DFLASH_HIDDEN_SIZE, expected_hidden.begin() + 14 * DFLASH_HIDDEN_SIZE, 1.0f);
    EXPECT_EQ(tensor_values<float>(ireq.get_tensor("hidden_states")), expected_hidden);
    EXPECT_EQ(tensor_values<int64_t>(ireq.get_tensor("sampled_tokens_indices")),
              (std::vector<int64_t>{9, 10, 11, 15, 16, 17}));
    EXPECT_EQ(first->get_output_seq_len(), 3);
    EXPECT_EQ(second->get_output_seq_len(), 3);
}

namespace {

// The 7 paged-attention inputs and a constant "logits" output; make_hidden_outputs maps the f32 token ids of
// input_ids to the hidden-state outputs.
std::shared_ptr<ov::Model> create_token_id_model(
    const std::function<ov::OutputVector(const ov::Output<ov::Node>&)>& make_hidden_outputs) {
    ov::ParameterVector params;
    auto add_input = [&](const std::string& name, const ov::element::Type& type, const ov::PartialShape& pshape) {
        auto p = std::make_shared<ov::op::v0::Parameter>(type, pshape);
        p->output(0).get_tensor().set_names({name});
        params.push_back(p);
    };
    add_input("input_ids", ov::element::i64, ov::PartialShape::dynamic(1));
    add_input("position_ids", ov::element::i64, ov::PartialShape::dynamic(1));
    add_input("past_lens", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("subsequence_begins", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("block_indices", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("block_indices_begins", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("max_context_len", ov::element::i32, ov::PartialShape{});

    auto logits = ov::op::v0::Constant::create(ov::element::f32, {1, 1, 8}, {0.0f});
    logits->output(0).get_tensor().set_names({"logits"});
    ov::OutputVector outputs{logits};
    for (const auto& output : make_hidden_outputs(std::make_shared<ov::op::v0::Convert>(params[0], ov::element::f32))) {
        outputs.push_back(output);
    }
    return std::make_shared<ov::Model>(outputs, params);
}

// One [1, 1] row per token, exported under name.
ov::Output<ov::Node> make_named_rows(const ov::Output<ov::Node>& values, const std::string& name) {
    auto rows = std::make_shared<ov::op::v1::Reshape>(
        values, ov::op::v0::Constant::create(ov::element::i64, {3}, {-1, 1, 1}), false);
    rows->output(0).get_tensor().set_names({name});
    return rows;
}

// A target that exports the id of every scheduled token as its hidden row.
std::shared_ptr<ov::Model> create_dummy_hidden_state_export_model() {
    return create_token_id_model([](const ov::Output<ov::Node>& ids) {
        return ov::OutputVector{make_named_rows(ids, "last_hidden_state")};
    });
}

constexpr float INTERMEDIATE_ROW_OFFSET = 100.0f;

// Exports token ids as "hidden_states" and ids shifted by INTERMEDIATE_ROW_OFFSET as "intermediate_hidden_states".
std::shared_ptr<ov::Model> create_dummy_intermediate_hidden_state_model() {
    return create_token_id_model([](const ov::Output<ov::Node>& ids) {
        auto shifted = std::make_shared<ov::op::v1::Add>(
            ids, ov::op::v0::Constant::create(ov::element::f32, {1}, {INTERMEDIATE_ROW_OFFSET}));
        return ov::OutputVector{make_named_rows(ids, "hidden_states"),
                                make_named_rows(shifted, "intermediate_hidden_states")};
    });
}

// Forwards the scheduled groups among `groups` (single-sequence groups only), then advances them as the sampler would.
void forward_scheduled(ModelRunner& runner, const std::vector<SequenceGroup::Ptr>& groups) {
    ContinuousBatchingScheduler::Output out;
    for (size_t idx = 0; idx < groups.size(); ++idx) {
        if (!groups[idx]->is_scheduled()) {
            continue;
        }
        out.m_scheduled_sequence_groups_ids.push_back(idx);
        out.m_total_num_scheduled_tokens += groups[idx]->get_num_scheduled_tokens();
        out.set_kv_block_tables(groups[idx]->get_running_sequences()[0]->get_id(),
                                {BlocksPerLayer{std::make_shared<CacheBlock>(0)}});
    }
    std::ignore = runner.forward(groups, out);
    for (const auto& group : groups) {
        group->finish_iteration();
    }
}

const std::string NO_EXPORT_OUTPUT_MESSAGE =
    "Request 0 asks for hidden states, but the language model has no output to export them from";
const std::string NO_INTERMEDIATE_OUTPUT_SUFFIX = " (accumulating them needs an intermediate_hidden_states output)";

}  // namespace

TEST(TestModelRunnerHiddenStateExport, hidden_states_output_is_found_by_alias) {
    auto model = create_dummy_hidden_state_export_model();
    // "decoder_output" sorts first, so get_any_name() does not return "hidden_states".
    model->outputs()[1].get_tensor().set_names({"decoder_output", "hidden_states"});
    ov::Core core;
    ModelRunner runner(core.compile_model(model, "CPU").create_infer_request(), /*block_size=*/4,
                       /*num_decoder_layers=*/1);
    EXPECT_NO_THROW(runner.use_hidden_states_output());
}

TEST(TestModelRunnerHiddenStateExport, last_hidden_state_output_is_accepted) {
    ov::Core core;
    ModelRunner runner(core.compile_model(create_dummy_hidden_state_export_model(), "CPU").create_infer_request(),
                       /*block_size=*/4,
                       /*num_decoder_layers=*/1);
    EXPECT_NO_THROW(runner.use_hidden_states_output());
}

TEST(TestModelRunnerHiddenStateExport, model_without_hidden_state_output_is_rejected) {
    auto model = create_dummy_hidden_state_export_model();
    model->outputs()[1].get_tensor().set_names({"decoder_output"});
    ov::Core core;
    ModelRunner runner(core.compile_model(model, "CPU").create_infer_request(), /*block_size=*/4,
                       /*num_decoder_layers=*/1);
    EXPECT_THROW(runner.use_hidden_states_output(), ov::Exception);
}

TEST(TestModelRunnerHiddenStateExport, unscheduled_sequence_keeps_its_rows) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(create_dummy_hidden_state_export_model(), "CPU").create_infer_request();
    ModelRunner runner(request, /*block_size=*/4, /*num_decoder_layers=*/1);
    runner.enable_hidden_state_export(true);
    runner.enable_unscheduled_hidden_state_preservation(true);

    const std::vector<int64_t> first_prompt = {1, 2, 3};
    const std::vector<int64_t> second_prompt = {4, 5, 6};
    auto first = std::make_shared<SequenceGroup>(
        0, ov::Tensor(ov::element::i64, {3}, const_cast<int64_t*>(first_prompt.data())), utils::get_greedy_config());
    auto second = std::make_shared<SequenceGroup>(
        1, ov::Tensor(ov::element::i64, {3}, const_cast<int64_t*>(second_prompt.data())), utils::get_greedy_config());
    const auto first_sequence = first->get_running_sequences()[0];
    const auto second_sequence = second->get_running_sequences()[0];
    first->schedule_tokens(3);
    second->schedule_tokens(3);
    const ContinuousBatchingScheduler::Output::LinearAttentionPagingData no_linear_attention;
    std::ignore = runner.forward(
        {first, second},
        make_output_for_sequences({{first_sequence->get_id(), no_linear_attention},
                                   {second_sequence->get_id(), no_linear_attention}},
                                  6));
    first->finish_iteration();
    second->finish_iteration();

    // the next forward runs only the second request, into the output the first request's rows came from
    second_sequence->append_token(9, 0.0f);
    second->schedule_tokens(1);
    ContinuousBatchingScheduler::Output second_only;
    second_only.m_scheduled_sequence_groups_ids = {1};
    second_only.m_total_num_scheduled_tokens = 1;
    second_only.set_kv_block_tables(second_sequence->get_id(), {BlocksPerLayer{std::make_shared<CacheBlock>(0)}});
    std::ignore = runner.forward({first, second}, second_only);

    EXPECT_EQ(tensor_values<float>(first_sequence->get_hidden_state()), (std::vector<float>{1, 2, 3}));
    EXPECT_EQ(first_sequence->get_hidden_state_first_position(), 0);
    EXPECT_EQ(tensor_values<float>(second_sequence->get_hidden_state()), (std::vector<float>{9}));
    EXPECT_EQ(second_sequence->get_hidden_state_first_position(), 3);
}

TEST(TestModelRunnerHiddenStateExport, policy_window_exports_only_its_request) {
    ov::Core core;
    ModelRunner runner(core.compile_model(create_dummy_hidden_state_export_model(), "CPU").create_infer_request(),
                       /*block_size=*/4,
                       /*num_decoder_layers=*/1);
    size_t policy_calls = 0;
    runner.set_hidden_state_export_policy([&policy_calls](const SequenceGroup& group) {
        ++policy_calls;
        return group.get_request_id() == 1 ? HiddenStateExport::Window : HiddenStateExport::None;
    });

    auto first = std::make_shared<SequenceGroup>(0, TokenIds{1, 2, 3}, utils::get_greedy_config());
    auto second = std::make_shared<SequenceGroup>(1, TokenIds{4, 5, 6}, utils::get_greedy_config());
    const auto first_sequence = first->get_running_sequences()[0];
    const auto second_sequence = second->get_running_sequences()[0];
    first->schedule_tokens(3);
    second->schedule_tokens(3);
    forward_scheduled(runner, {first, second});

    // The exporting request comes second, so its rows prove the offset skips a non-exporting group.
    EXPECT_FALSE(first_sequence->get_hidden_state());
    EXPECT_EQ(tensor_values<float>(second_sequence->get_hidden_state()), (std::vector<float>{4, 5, 6}));
    EXPECT_EQ(second_sequence->get_hidden_state_first_position(), 0);
    // Both loops in forward() read one cached answer, so a stateful policy cannot answer twice per group.
    EXPECT_EQ(policy_calls, 2);

    first_sequence->append_token(7, 0.0f);
    second_sequence->append_token(9, 0.0f);
    first->schedule_tokens(1);
    second->schedule_tokens(1);
    forward_scheduled(runner, {first, second});

    EXPECT_FALSE(first_sequence->get_hidden_state());
    EXPECT_EQ(tensor_values<float>(second_sequence->get_hidden_state()), (std::vector<float>{9}));
    EXPECT_EQ(second_sequence->get_hidden_state_first_position(), 3);
    EXPECT_EQ(policy_calls, 4);
}

TEST(TestModelRunnerHiddenStateExport, runner_flag_exports_window_when_policy_says_none) {
    ov::Core core;
    ModelRunner runner(core.compile_model(create_dummy_intermediate_hidden_state_model(), "CPU").create_infer_request(),
                       /*block_size=*/4,
                       /*num_decoder_layers=*/1);
    runner.enable_hidden_state_export(true);
    runner.set_hidden_state_export_policy([](const SequenceGroup&) {
        return HiddenStateExport::None;
    });

    auto first = std::make_shared<SequenceGroup>(0, TokenIds{1, 2, 3}, utils::get_greedy_config());
    auto second = std::make_shared<SequenceGroup>(1, TokenIds{4, 5, 6}, utils::get_greedy_config());
    const auto first_sequence = first->get_running_sequences()[0];
    const auto second_sequence = second->get_running_sequences()[0];
    first->schedule_tokens(3);
    second->schedule_tokens(3);
    forward_scheduled(runner, {first, second});

    EXPECT_EQ(tensor_values<float>(first_sequence->get_hidden_state()), (std::vector<float>{1, 2, 3}));
    EXPECT_EQ(first_sequence->get_hidden_state_first_position(), 0);
    EXPECT_EQ(tensor_values<float>(second_sequence->get_hidden_state()), (std::vector<float>{4, 5, 6}));
    EXPECT_EQ(second_sequence->get_hidden_state_first_position(), 0);
    // The flag means Window, so a model with an intermediate output still keeps no per-token rows.
    EXPECT_TRUE(first_sequence->get_all_intermediate_hidden_states().empty());
    EXPECT_TRUE(second_sequence->get_all_intermediate_hidden_states().empty());
}

TEST(TestModelRunnerHiddenStateExport, policy_accumulate_fills_intermediate_rows_of_its_request) {
    ov::Core core;
    ModelRunner runner(core.compile_model(create_dummy_intermediate_hidden_state_model(), "CPU").create_infer_request(),
                       /*block_size=*/4,
                       /*num_decoder_layers=*/1);
    runner.set_hidden_state_export_policy([](const SequenceGroup& group) {
        return group.get_request_id() == 0 ? HiddenStateExport::Accumulate : HiddenStateExport::Window;
    });

    auto first = std::make_shared<SequenceGroup>(0, TokenIds{1, 2, 3}, utils::get_greedy_config());
    auto second = std::make_shared<SequenceGroup>(1, TokenIds{4, 5, 6}, utils::get_greedy_config());
    const auto first_sequence = first->get_running_sequences()[0];
    const auto second_sequence = second->get_running_sequences()[0];
    auto intermediate_values = [](const Sequence::Ptr& sequence) {
        std::vector<float> values;
        for (const ov::Tensor& row : sequence->get_all_intermediate_hidden_states()) {
            const std::vector<float> row_values = tensor_values<float>(row);
            values.insert(values.end(), row_values.begin(), row_values.end());
        }
        return values;
    };

    first->schedule_tokens(3);
    second->schedule_tokens(3);
    forward_scheduled(runner, {first, second});

    ASSERT_EQ(first_sequence->get_all_intermediate_hidden_states().size(), 3);
    for (const ov::Tensor& row : first_sequence->get_all_intermediate_hidden_states()) {
        EXPECT_EQ(row.get_shape(), (ov::Shape{1, 1, 1}));
    }
    EXPECT_EQ(intermediate_values(first_sequence),
              (std::vector<float>{1 + INTERMEDIATE_ROW_OFFSET,
                                  2 + INTERMEDIATE_ROW_OFFSET,
                                  3 + INTERMEDIATE_ROW_OFFSET}));
    EXPECT_TRUE(second_sequence->get_all_intermediate_hidden_states().empty());
    EXPECT_EQ(tensor_values<float>(first_sequence->get_hidden_state()), (std::vector<float>{1, 2, 3}));
    EXPECT_EQ(first_sequence->get_hidden_state_first_position(), 0);
    EXPECT_EQ(tensor_values<float>(second_sequence->get_hidden_state()), (std::vector<float>{4, 5, 6}));
    EXPECT_EQ(second_sequence->get_hidden_state_first_position(), 0);

    first_sequence->append_token(7, 0.0f);
    second_sequence->append_token(9, 0.0f);
    first->schedule_tokens(1);
    second->schedule_tokens(1);
    forward_scheduled(runner, {first, second});

    // Earlier rows are copies, so they survive the forward that overwrites the output buffer.
    EXPECT_EQ(intermediate_values(first_sequence),
              (std::vector<float>{1 + INTERMEDIATE_ROW_OFFSET,
                                  2 + INTERMEDIATE_ROW_OFFSET,
                                  3 + INTERMEDIATE_ROW_OFFSET,
                                  7 + INTERMEDIATE_ROW_OFFSET}));
    EXPECT_EQ(tensor_values<float>(first_sequence->get_hidden_state()), (std::vector<float>{7}));
    EXPECT_EQ(first_sequence->get_hidden_state_first_position(), 3);
    EXPECT_TRUE(second_sequence->get_all_intermediate_hidden_states().empty());
    EXPECT_EQ(tensor_values<float>(second_sequence->get_hidden_state()), (std::vector<float>{9}));
    EXPECT_EQ(second_sequence->get_hidden_state_first_position(), 3);
}

TEST(TestModelRunnerHiddenStateExport, policy_none_for_every_request_exports_nothing) {
    ov::Core core;
    ModelRunner runner(core.compile_model(create_dummy_intermediate_hidden_state_model(), "CPU").create_infer_request(),
                       /*block_size=*/4,
                       /*num_decoder_layers=*/1);
    size_t policy_calls = 0;
    runner.set_hidden_state_export_policy([&policy_calls](const SequenceGroup&) {
        ++policy_calls;
        return HiddenStateExport::None;
    });

    auto first = std::make_shared<SequenceGroup>(0, TokenIds{1, 2, 3}, utils::get_greedy_config());
    auto second = std::make_shared<SequenceGroup>(1, TokenIds{4, 5, 6}, utils::get_greedy_config());
    const auto first_sequence = first->get_running_sequences()[0];
    const auto second_sequence = second->get_running_sequences()[0];
    first->schedule_tokens(3);
    second->schedule_tokens(3);
    forward_scheduled(runner, {first, second});

    EXPECT_FALSE(first_sequence->get_hidden_state());
    EXPECT_FALSE(second_sequence->get_hidden_state());
    EXPECT_TRUE(first_sequence->get_all_intermediate_hidden_states().empty());
    EXPECT_TRUE(second_sequence->get_all_intermediate_hidden_states().empty());
    EXPECT_EQ(policy_calls, 2);
}

TEST(TestModelRunnerHiddenStateExport, unscheduled_sequence_keeps_its_rows_under_a_policy) {
    ov::Core core;
    ModelRunner runner(core.compile_model(create_dummy_hidden_state_export_model(), "CPU").create_infer_request(),
                       /*block_size=*/4,
                       /*num_decoder_layers=*/1);
    runner.enable_unscheduled_hidden_state_preservation(true);
    size_t policy_calls = 0;
    runner.set_hidden_state_export_policy([&policy_calls](const SequenceGroup&) {
        ++policy_calls;
        return HiddenStateExport::Window;
    });

    auto first = std::make_shared<SequenceGroup>(0, TokenIds{1, 2, 3}, utils::get_greedy_config());
    auto second = std::make_shared<SequenceGroup>(1, TokenIds{4, 5, 6}, utils::get_greedy_config());
    const auto first_sequence = first->get_running_sequences()[0];
    const auto second_sequence = second->get_running_sequences()[0];
    first->schedule_tokens(3);
    second->schedule_tokens(3);
    forward_scheduled(runner, {first, second});

    // The second forward runs only the second request, into the buffer the first request's rows came from.
    second_sequence->append_token(9, 0.0f);
    second->schedule_tokens(1);
    forward_scheduled(runner, {first, second});

    EXPECT_EQ(tensor_values<float>(first_sequence->get_hidden_state()), (std::vector<float>{1, 2, 3}));
    EXPECT_EQ(first_sequence->get_hidden_state_first_position(), 0);
    EXPECT_EQ(tensor_values<float>(second_sequence->get_hidden_state()), (std::vector<float>{9}));
    EXPECT_EQ(second_sequence->get_hidden_state_first_position(), 3);
    EXPECT_EQ(policy_calls, 3);
}

TEST(TestModelRunnerHiddenStateExport, policy_none_after_window_drops_stale_rows) {
    ov::Core core;
    ModelRunner runner(core.compile_model(create_dummy_hidden_state_export_model(), "CPU").create_infer_request(),
                       /*block_size=*/4,
                       /*num_decoder_layers=*/1);
    HiddenStateExport answer = HiddenStateExport::Window;
    runner.set_hidden_state_export_policy([&answer](const SequenceGroup&) {
        return answer;
    });
    auto group = std::make_shared<SequenceGroup>(0, TokenIds{1, 2, 3}, utils::get_greedy_config());
    const auto sequence = group->get_running_sequences()[0];
    group->schedule_tokens(3);
    forward_scheduled(runner, {group});
    ASSERT_EQ(tensor_values<float>(sequence->get_hidden_state()), (std::vector<float>{1, 2, 3}));

    // The old view points into the output buffer this forward writes again.
    answer = HiddenStateExport::None;
    sequence->append_token(7, 0.0f);
    group->schedule_tokens(1);
    forward_scheduled(runner, {group});

    EXPECT_FALSE(sequence->get_hidden_state());
}

TEST(TestModelRunnerHiddenStateExport, export_without_hidden_state_output_names_the_problem) {
    auto model = create_dummy_hidden_state_export_model();
    model->outputs()[1].get_tensor().set_names({"decoder_output"});
    ov::Core core;
    ModelRunner runner(core.compile_model(model, "CPU").create_infer_request(), /*block_size=*/4,
                       /*num_decoder_layers=*/1);
    runner.set_hidden_state_export_policy([](const SequenceGroup&) {
        return HiddenStateExport::Window;
    });
    auto group = std::make_shared<SequenceGroup>(0, TokenIds{1, 2, 3}, utils::get_greedy_config());
    group->schedule_tokens(3);

    const auto forward_group = [&runner, &group] {
        forward_scheduled(runner, {group});
    };
    EXPECT_THAT(forward_group,
                testing::ThrowsMessage<ov::Exception>(
                    testing::AllOf(testing::HasSubstr(NO_EXPORT_OUTPUT_MESSAGE),
                                   testing::Not(testing::HasSubstr("accumulating")))));
}

// Without an intermediate output Accumulate must not quietly degrade to Window rows.
TEST(TestModelRunnerHiddenStateExport, accumulate_without_intermediate_output_names_the_problem) {
    ov::Core core;
    ModelRunner runner(core.compile_model(create_dummy_hidden_state_export_model(), "CPU").create_infer_request(),
                       /*block_size=*/4,
                       /*num_decoder_layers=*/1);
    runner.set_hidden_state_export_policy([](const SequenceGroup&) {
        return HiddenStateExport::Accumulate;
    });
    auto group = std::make_shared<SequenceGroup>(0, TokenIds{1, 2, 3}, utils::get_greedy_config());
    const auto sequence = group->get_running_sequences()[0];
    group->schedule_tokens(3);

    const auto forward_group = [&runner, &group] {
        forward_scheduled(runner, {group});
    };
    EXPECT_THAT(forward_group,
                testing::ThrowsMessage<ov::Exception>(
                    testing::HasSubstr(NO_EXPORT_OUTPUT_MESSAGE + NO_INTERMEDIATE_OUTPUT_SUFFIX)));
    EXPECT_FALSE(sequence->get_hidden_state());
}

namespace {

// Each hidden-state output adds its own offset to the token ids, so an exported row names the output it came from.
const std::map<std::string, float> HIDDEN_OUTPUT_ROW_OFFSETS{{"hidden_states", 1000.0f},
                                                              {"next_hidden_states", 2000.0f},
                                                              {"last_hidden_state", 3000.0f},
                                                              {"intermediate_hidden_states", 4000.0f}};

struct HiddenStateSelectionCase {
    std::string label;
    std::vector<std::string> outputs;
    bool use_hidden_states_output;
    // Empty when no output can be exported.
    std::string exported_output;
    bool can_accumulate;
};

void PrintTo(const HiddenStateSelectionCase& test_case, std::ostream* os) {
    *os << test_case.label;
}

std::shared_ptr<ov::Model> create_hidden_output_model(const std::vector<std::string>& output_names) {
    return create_token_id_model([&output_names](const ov::Output<ov::Node>& ids) {
        ov::OutputVector outputs;
        for (const std::string& name : output_names) {
            auto shifted = std::make_shared<ov::op::v1::Add>(
                ids, ov::op::v0::Constant::create(ov::element::f32, {1}, {HIDDEN_OUTPUT_ROW_OFFSETS.at(name)}));
            outputs.push_back(make_named_rows(shifted, name));
        }
        return outputs;
    });
}

}  // namespace

class TestModelRunnerHiddenStateSelection : public testing::TestWithParam<HiddenStateSelectionCase> {};

TEST_P(TestModelRunnerHiddenStateSelection, can_export_agrees_with_exported_output) {
    const HiddenStateSelectionCase& test_case = GetParam();
    ov::Core core;
    ModelRunner runner(core.compile_model(create_hidden_output_model(test_case.outputs), "CPU").create_infer_request(),
                       /*block_size=*/4,
                       /*num_decoder_layers=*/1);
    if (test_case.use_hidden_states_output) {
        runner.use_hidden_states_output();
    }
    runner.set_hidden_state_export_policy([](const SequenceGroup&) {
        return HiddenStateExport::Window;
    });
    auto group = std::make_shared<SequenceGroup>(0, TokenIds{1, 2, 3}, utils::get_greedy_config());
    const auto sequence = group->get_running_sequences()[0];
    group->schedule_tokens(3);

    EXPECT_EQ(runner.can_export(HiddenStateExport::Window), !test_case.exported_output.empty());
    EXPECT_EQ(runner.can_export(HiddenStateExport::Accumulate), test_case.can_accumulate);
    if (test_case.exported_output.empty()) {
        const auto forward_group = [&runner, &group] {
            forward_scheduled(runner, {group});
        };
        EXPECT_THAT(forward_group,
                    testing::ThrowsMessage<ov::Exception>(
                        testing::AllOf(testing::HasSubstr(NO_EXPORT_OUTPUT_MESSAGE),
                                       testing::Not(testing::HasSubstr("accumulating")))));
        return;
    }
    forward_scheduled(runner, {group});
    const float offset = HIDDEN_OUTPUT_ROW_OFFSETS.at(test_case.exported_output);
    EXPECT_EQ(tensor_values<float>(sequence->get_hidden_state()),
              (std::vector<float>{1 + offset, 2 + offset, 3 + offset}));
}

INSTANTIATE_TEST_SUITE_P(
    OutputSets,
    TestModelRunnerHiddenStateSelection,
    testing::Values(
        HiddenStateSelectionCase{"last", {"last_hidden_state"}, false, "last_hidden_state", false},
        HiddenStateSelectionCase{"next", {"next_hidden_states"}, false, "next_hidden_states", false},
        HiddenStateSelectionCase{"hidden_alone", {"hidden_states"}, false, "", false},
        HiddenStateSelectionCase{"hidden_when_asked", {"hidden_states"}, true, "hidden_states", false},
        HiddenStateSelectionCase{"hidden_and_last", {"hidden_states", "last_hidden_state"}, false,
                                 "last_hidden_state", false},
        HiddenStateSelectionCase{"hidden_and_last_when_asked", {"hidden_states", "last_hidden_state"}, true,
                                 "hidden_states", false},
        HiddenStateSelectionCase{"hidden_and_intermediate", {"hidden_states", "intermediate_hidden_states"}, false,
                                 "hidden_states", true},
        HiddenStateSelectionCase{"next_and_last", {"next_hidden_states", "last_hidden_state"}, false,
                                 "next_hidden_states", false}),
    [](const testing::TestParamInfo<HiddenStateSelectionCase>& info) {
        return info.param.label;
    });

namespace {

constexpr size_t GENERATED_EMBEDDING_HIDDEN_SIZE = 4;

ov::Tensor make_position_ids(const ov::Shape& shape, int64_t value) {
    ov::Tensor position_ids(ov::element::i64, shape);
    std::fill_n(position_ids.data<int64_t>(), position_ids.get_size(), value);
    return position_ids;
}

class TestModelRunnerGeneratedEmbedding : public testing::Test {
protected:
    // Explicit position ids bypass the inputs embedder, so the runner is left without one.
    TestModelRunnerGeneratedEmbedding()
        : m_runner(m_core.compile_model(create_dummy_hidden_state_export_model(), "CPU").create_infer_request(),
                   /*block_size=*/4,
                   /*num_decoder_layers=*/1) {
        ov::Tensor prompt_embeds(ov::element::f32, {1, 2, GENERATED_EMBEDDING_HIDDEN_SIZE});
        std::iota(prompt_embeds.data<float>(), prompt_embeds.data<float>() + prompt_embeds.get_size(), 0.0f);
        m_group = std::make_shared<SequenceGroup>(0, prompt_embeds, utils::get_greedy_config());
        m_sequence = m_group->get_running_sequences()[0];
        m_sequence->append_token(5, 0.0f);
    }

    void append_with_position_ids(const ov::Tensor& position_ids) {
        ov::Tensor embedding(ov::element::f32, {1, 1, GENERATED_EMBEDDING_HIDDEN_SIZE});
        std::fill_n(embedding.data<float>(), embedding.get_size(), 0.5f);
        m_runner.append_generated_embedding(m_group, m_sequence, embedding, position_ids);
    }

    ov::Core m_core;
    ModelRunner m_runner;
    SequenceGroup::Ptr m_group;
    Sequence::Ptr m_sequence;
};

class TestModelRunnerGeneratedEmbeddingRejection : public TestModelRunnerGeneratedEmbedding,
                                                   public testing::WithParamInterface<ov::Shape> {};

}  // namespace

TEST_F(TestModelRunnerGeneratedEmbedding, position_ids_override_is_copied) {
    auto position_ids = make_position_ids({1, 1}, 42);

    append_with_position_ids(position_ids);
    position_ids.data<int64_t>()[0] = 7;

    const auto& stored_position_ids = m_sequence->get_position_ids_list();
    ASSERT_EQ(stored_position_ids.size(), 1);
    EXPECT_EQ(stored_position_ids.back().get_shape(), ov::Shape({1, 1}));
    EXPECT_EQ(stored_position_ids.back().data<const int64_t>()[0], 42);
    EXPECT_EQ(m_sequence->get_generated_ids_embeds().size(), 1);
}

TEST_F(TestModelRunnerGeneratedEmbedding, mrope_position_ids_are_stored) {
    append_with_position_ids(make_position_ids({3, 1, 1}, 42));

    const auto& stored_position_ids = m_sequence->get_position_ids_list();
    ASSERT_EQ(stored_position_ids.size(), 1);
    EXPECT_EQ(stored_position_ids.back().get_shape(), ov::Shape({3, 1, 1}));
    EXPECT_EQ(m_sequence->get_generated_ids_embeds().size(), 1);
}

TEST_P(TestModelRunnerGeneratedEmbeddingRejection, rejects_bad_position_ids) {
    EXPECT_THROW(append_with_position_ids(make_position_ids(GetParam(), 42)), ov::Exception);

    // A rejected token must leave the sequence as it was, so a retry can still append it.
    EXPECT_TRUE(m_sequence->get_generated_ids_embeds().empty());
    EXPECT_TRUE(m_sequence->get_position_ids_list().empty());
}

// [1, 2] covers two tokens; [1] has no token dimension.
INSTANTIATE_TEST_SUITE_P(BadShapes,
                         TestModelRunnerGeneratedEmbeddingRejection,
                         testing::Values(ov::Shape{1, 2}, ov::Shape{1}));

class TestModelRunnerGeneratedEmbeddingShape : public TestModelRunnerGeneratedEmbedding,
                                              public testing::WithParamInterface<ov::Shape> {};

TEST_P(TestModelRunnerGeneratedEmbeddingShape, rejects_bad_embedding_before_appending_position_ids) {
    const auto position_ids = make_position_ids({1, 1}, 42);
    const ov::Tensor embedding(ov::element::f32, GetParam());
    EXPECT_THROW(m_runner.append_generated_embedding(m_group, m_sequence, embedding, position_ids), ov::Exception);
    EXPECT_TRUE(m_sequence->get_generated_ids_embeds().empty());
    EXPECT_TRUE(m_sequence->get_position_ids_list().empty());

    append_with_position_ids(position_ids);
    EXPECT_EQ(m_sequence->get_generated_ids_embeds().size(), 1);
    EXPECT_EQ(m_sequence->get_position_ids_list().size(), 1);
}

INSTANTIATE_TEST_SUITE_P(BadShapes,
                         TestModelRunnerGeneratedEmbeddingShape,
                         testing::Values(ov::Shape{GENERATED_EMBEDDING_HIDDEN_SIZE},
                                         ov::Shape{1, GENERATED_EMBEDDING_HIDDEN_SIZE},
                                         ov::Shape{1, 1, GENERATED_EMBEDDING_HIDDEN_SIZE, 1}));
