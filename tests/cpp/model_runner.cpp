// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <numeric>

#include "openvino/runtime/core.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"

#include "visual_language/inputs_embedder.hpp"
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

// A target that exports the id of every scheduled token as its hidden row.
std::shared_ptr<ov::Model> create_dummy_hidden_state_export_model() {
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
    auto rows = std::make_shared<ov::op::v0::Convert>(params[0], ov::element::f32);
    auto hidden = std::make_shared<ov::op::v1::Reshape>(
        rows, ov::op::v0::Constant::create(ov::element::i64, {3}, {-1, 1, 1}), false);
    hidden->output(0).get_tensor().set_names({"last_hidden_state"});
    return std::make_shared<ov::Model>(ov::OutputVector{logits, hidden}, params);
}

}  // namespace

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

namespace {

std::shared_ptr<ov::Model> create_dummy_eviction_outputs_model(bool with_adaptive_rkv) {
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
    if (with_adaptive_rkv) {
        add_input("adaptive_rkv_start_size", ov::element::i32, ov::PartialShape{});
        add_input("adaptive_rkv_evictable_sizes", ov::element::i32, ov::PartialShape::dynamic(1));
        add_input("adaptive_rkv_diversity_block_set_indices_begins.0", ov::element::i32, ov::PartialShape::dynamic(1));
        add_input("adaptive_rkv_diversity_block_set_indices.0", ov::element::i32, ov::PartialShape::dynamic(1));
    }

    auto logits = ov::op::v0::Constant::create(ov::element::f32, {1, 1, 8}, {0.0f});
    logits->output(0).get_tensor().set_names({"logits"});
    auto scores = ov::op::v0::Constant::create(ov::element::f32, {4}, {1.0f, 2.0f, 3.0f, 4.0f});
    scores->output(0).get_tensor().set_names({"scores.0"});

    ov::OutputVector outputs{logits, scores};
    if (with_adaptive_rkv) {
        auto diversities = ov::op::v0::Constant::create(ov::element::f32, {4}, {10.0f, 20.0f, 30.0f, 40.0f});
        diversities->output(0).get_tensor().set_names({"adaptive_rkv_diversity.0"});
        outputs.push_back(diversities);
    }
    return std::make_shared<ov::Model>(outputs, params);
}

}  // namespace

TEST(TestModelRunnerEvictionOutputs, attention_scores_are_copied_from_request_output) {
    ov::Core core;
    ov::InferRequest request =
        core.compile_model(create_dummy_eviction_outputs_model(/*with_adaptive_rkv=*/false), "CPU").create_infer_request();
    ModelRunner runner(request,
                       /*block_size=*/4,
                       /*num_decoder_layers=*/1,
                       /*collect_attention_scores=*/true);

    const std::vector<int64_t> prompt_tokens = {1, 2, 3, 4};
    auto group = std::make_shared<SequenceGroup>(
        0, ov::Tensor(ov::element::i64, {prompt_tokens.size()}, const_cast<int64_t*>(prompt_tokens.data())), utils::get_greedy_config());
    group->schedule_tokens(prompt_tokens.size());
    const auto seq_id = group->get_running_sequences()[0]->get_id();

    auto out = make_output_for_single_sequence(seq_id, prompt_tokens.size(), BlocksPerLayer{std::make_shared<CacheBlock>(0)});
    out.set_score_aggregation_window(seq_id, 1);

    std::ignore = runner.forward({group}, out);

    const ov::Tensor stored_scores = runner.get_last_attention_scores().at(seq_id).at(0);
    ASSERT_EQ(tensor_values<float>(stored_scores), (std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}));

    ov::Tensor request_scores = runner.get_infer_request().get_tensor("scores.0");
    request_scores.data<float>()[0] = 999.0f;

    EXPECT_NE(stored_scores.data<const float>(), request_scores.data<const float>());
    EXPECT_EQ(tensor_values<float>(stored_scores), (std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}));
}

TEST(TestModelRunnerEvictionOutputs, adaptive_rkv_diversities_are_copied_from_request_output) {
    ov::Core core;
    ov::InferRequest request =
        core.compile_model(create_dummy_eviction_outputs_model(/*with_adaptive_rkv=*/true), "CPU").create_infer_request();
    ModelRunner runner(request,
                       /*block_size=*/4,
                       /*num_decoder_layers=*/1,
                       /*collect_attention_scores=*/false,
                       /*use_per_layer_kv_block_indices=*/false,
                       /*is_use_rotation_inputs=*/false,
                       /*is_aggregate_attention_scores=*/false,
                       /*is_use_xattention_inputs=*/false,
                       /*is_use_adaptive_rkv_inputs=*/true);

    const std::vector<int64_t> prompt_tokens = {1, 2, 3};
    auto group = std::make_shared<SequenceGroup>(
        0, ov::Tensor(ov::element::i64, {prompt_tokens.size()}, const_cast<int64_t*>(prompt_tokens.data())), utils::get_greedy_config());
    group->update_processed_tokens_num(prompt_tokens.size());
    auto running_sequence = group->get_running_sequences()[0];
    running_sequence->append_token(4, 0.0f);
    group->schedule_tokens(1);
    const auto seq_id = running_sequence->get_id();

    auto out = make_output_for_single_sequence(seq_id, /*num_scheduled_tokens=*/1, BlocksPerLayer{std::make_shared<CacheBlock>(0)});
    out.set_adaptive_rkv_evictable_size(seq_id, /*evictable_size=*/4);

    std::ignore = runner.forward({group}, out);

    const ov::Tensor stored_diversities = runner.get_last_block_diversities().at(seq_id).at(0);
    ASSERT_EQ(tensor_values<float>(stored_diversities), (std::vector<float>{10.0f, 20.0f, 30.0f, 40.0f}));

    ov::Tensor request_diversities = runner.get_infer_request().get_tensor("adaptive_rkv_diversity.0");
    request_diversities.data<float>()[0] = 999.0f;

    EXPECT_NE(stored_diversities.data<const float>(), request_diversities.data<const float>());
    EXPECT_EQ(tensor_values<float>(stored_diversities), (std::vector<float>{10.0f, 20.0f, 30.0f, 40.0f}));
}
