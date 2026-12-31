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

// Without the DFlash inputs (token_type_ids, sampled_tokens_indices) it is an Eagle3 or MTP draft.
std::shared_ptr<ov::Model> create_dummy_draft_model(bool dflash = true, size_t hidden_size = DFLASH_HIDDEN_SIZE) {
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
    add_input("hidden_states", ov::element::f32, ov::PartialShape{-1, 1, static_cast<int64_t>(hidden_size)});
    if (dflash) {
        add_input("token_type_ids", ov::element::i64, ov::PartialShape{-1, 1});
        add_input("sampled_tokens_indices", ov::element::i64, ov::PartialShape{-1});
    }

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

ov::Tensor make_hidden_rows(size_t rows, float first_value = 1.0f, size_t hidden_size = DFLASH_HIDDEN_SIZE) {
    ov::Tensor hidden(ov::element::f32, {rows, 1, hidden_size});
    std::iota(hidden.data<float>(), hidden.data<float>() + hidden.get_size(), first_value);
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
    ov::InferRequest request = core.compile_model(create_dummy_draft_model(), "CPU").create_infer_request();
    ModelRunner runner(request, /*block_size=*/4, /*num_decoder_layers=*/1);
    runner.enable_dflash_draft(/*candidate_position_offset=*/0);

    // 8 target rows, then the block [seed, mask, mask]
    const std::vector<int64_t> prompt_tokens = {0, 1, 2, 3, 4, 5, 6, 7};
    auto group = make_dflash_window_group(prompt_tokens, 11);
    runner.set_initial_hidden_state(0, make_hidden_rows(8));
    const auto seq_id = group->get_running_sequences()[0]->get_id();
    std::ignore = runner.forward({group}, make_output_for_single_sequence(seq_id, 11, BlocksPerLayer{std::make_shared<CacheBlock>(0)}));

    EXPECT_EQ(tensor_values<int64_t>(runner.get_infer_request().get_tensor("sampled_tokens_indices")),
              (std::vector<int64_t>{8, 9, 10}));
}

TEST(TestModelRunnerDFlashDraft, context_only_window_gathers_nothing) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(create_dummy_draft_model(), "CPU").create_infer_request();
    ModelRunner runner(request, /*block_size=*/4, /*num_decoder_layers=*/1);
    runner.enable_dflash_draft(/*candidate_position_offset=*/1);

    // a prefill chunk: only target rows, no block
    const std::vector<int64_t> prompt_tokens = {0, 1, 2, 3, 4, 5, 6, 7};
    auto group = make_dflash_window_group(prompt_tokens, 4);
    runner.set_initial_hidden_state(0, make_hidden_rows(4));
    const auto seq_id = group->get_running_sequences()[0]->get_id();
    std::ignore = runner.forward({group}, make_output_for_single_sequence(seq_id, 4, BlocksPerLayer{std::make_shared<CacheBlock>(0)}));

    EXPECT_EQ(tensor_values<int64_t>(runner.get_infer_request().get_tensor("token_type_ids")), (std::vector<int64_t>{0, 0, 0, 0}));
    EXPECT_EQ(runner.get_infer_request().get_tensor("sampled_tokens_indices").get_size(), 0);
    EXPECT_EQ(group->get_output_seq_len(), 0);
}

TEST(TestModelRunnerDFlashDraft, batched_windows_use_their_own_rows) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(create_dummy_draft_model(), "CPU").create_infer_request();
    ModelRunner runner(request, /*block_size=*/4, /*num_decoder_layers=*/1);
    runner.enable_dflash_draft(/*candidate_position_offset=*/1);

    // request 0: 8 target rows + block; request 1: 2 target rows + block, starting at batch row 12
    const std::vector<int64_t> first_prompt = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<int64_t> second_prompt = {0, 1};
    auto first = make_dflash_window_group(first_prompt, 12, /*request_id=*/0);
    auto second = make_dflash_window_group(second_prompt, 6, /*request_id=*/1);
    runner.set_initial_hidden_state(0, make_hidden_rows(8));
    runner.set_initial_hidden_state(1, make_hidden_rows(2));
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

    // Follow-up steps reuse the kept tensor (below 32 MiB) and must overwrite prior step rows with new rows and zeros.
    const void* kept_data = ireq.get_tensor("hidden_states").data();
    uint64_t next_id = 2;
    const auto check_step = [&](size_t target_rows, bool with_block, float first_value) {
        const std::vector<int64_t> prompt(target_rows, 0);
        const size_t window_rows = target_rows + (with_block ? 4 : 0);
        auto group = make_dflash_window_group(prompt, window_rows, next_id);
        runner.set_initial_hidden_state(next_id++, make_hidden_rows(target_rows, first_value));
        const auto seq_id = group->get_running_sequences()[0]->get_id();
        std::ignore = runner.forward(
            {group},
            make_output_for_single_sequence(seq_id, window_rows, BlocksPerLayer{std::make_shared<CacheBlock>(0)}));
        const ov::Tensor hidden_states = ireq.get_tensor("hidden_states");
        EXPECT_EQ(hidden_states.get_shape(), (ov::Shape{window_rows, 1, DFLASH_HIDDEN_SIZE}));
        EXPECT_EQ(hidden_states.data(), kept_data);
        std::vector<float> expected(window_rows * DFLASH_HIDDEN_SIZE, 0.0f);
        std::iota(expected.begin(), expected.begin() + target_rows * DFLASH_HIDDEN_SIZE, first_value);
        EXPECT_EQ(tensor_values<float>(hidden_states), expected);
    };
    check_step(2, /*with_block=*/true, /*first_value=*/50.0f);   // block zeros overwrite prior target rows
    check_step(4, /*with_block=*/false, /*first_value=*/80.0f);  // context-only prefill overwrites prior block zeros
    check_step(1, /*with_block=*/false, /*first_value=*/90.0f);  // >10x shrink below 32 MiB stays reused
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

SequenceGroup::Ptr make_scheduled_group(uint64_t request_id, const std::vector<int64_t>& prompt_tokens) {
    auto group = std::make_shared<SequenceGroup>(
        request_id,
        ov::Tensor(ov::element::i64, {prompt_tokens.size()}, const_cast<int64_t*>(prompt_tokens.data())),
        utils::get_greedy_config());
    group->schedule_tokens(prompt_tokens.size());
    return group;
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
    auto first = make_scheduled_group(0, first_prompt);
    auto second = make_scheduled_group(1, second_prompt);
    const auto first_sequence = first->get_running_sequences()[0];
    const auto second_sequence = second->get_running_sequences()[0];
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

// The kept hidden_states input is reused across Eagle3/MTP import and internal draft steps, overwritten on every step,
// and reclaimed when a buffer over 32 MiB shrinks by more than 10x.
TEST(TestModelRunnerHiddenStateImport, reuses_overwrites_and_reclaims_hidden_states) {
    ov::Core core;
    ov::InferRequest request =
        core.compile_model(create_dummy_draft_model(/*dflash=*/false), "CPU").create_infer_request();
    ModelRunner runner(request, /*block_size=*/4, /*num_decoder_layers=*/1);
    runner.enable_hidden_state_import(true);

    const ContinuousBatchingScheduler::Output::LinearAttentionPagingData no_linear_attention;
    uint64_t request_id = 0;
    ov::Tensor six_row_tensor;
    const void* eight_row_data = nullptr;
    for (const std::vector<size_t>& rows_per_request : {std::vector<size_t>{6}, {2, 3}, {8}}) {
        std::vector<std::vector<int64_t>> prompts;
        std::vector<SequenceGroup::Ptr> groups;
        std::vector<std::pair<uint64_t, ContinuousBatchingScheduler::Output::LinearAttentionPagingData>> sequences;
        std::vector<float> expected;
        size_t num_rows = 0;
        for (size_t rows : rows_per_request) {
            const ov::Tensor hidden_rows = make_hidden_rows(rows, 100.0f * (request_id + 1));
            prompts.emplace_back(rows, 0);
            groups.push_back(make_scheduled_group(request_id, prompts.back()));
            sequences.push_back({groups.back()->get_running_sequences()[0]->get_id(), no_linear_attention});
            runner.set_initial_hidden_state(request_id++, hidden_rows);
            const auto values = tensor_values<float>(hidden_rows);
            expected.insert(expected.end(), values.begin(), values.end());
            num_rows += rows;
        }
        std::ignore = runner.forward(groups, make_output_for_sequences(sequences, num_rows));
        const ov::Tensor hidden_states = runner.get_infer_request().get_tensor("hidden_states");
        if (num_rows == 6) {
            six_row_tensor = hidden_states;
        } else if (num_rows == 5) {
            EXPECT_EQ(hidden_states.data(), six_row_tensor.data());
        } else if (num_rows == 8) {
            EXPECT_NE(hidden_states.data(), six_row_tensor.data());
            eight_row_data = hidden_states.data();
        }
        EXPECT_EQ(tensor_values<float>(hidden_states), expected);
    }

    // Draft step after import: reuses the 8-row buffer; one sequence reads its last hidden row, the other reads zeros.
    runner.enable_hidden_state_import(false);
    runner.enable_hidden_state_internal(true);
    const std::vector<int64_t> one_token = {0};
    auto with_hidden_state = make_scheduled_group(request_id++, one_token);
    auto without_hidden_state = make_scheduled_group(request_id++, one_token);
    with_hidden_state->get_running_sequences()[0]->update_hidden_state(make_hidden_rows(3, 10.0f));
    std::ignore = runner.forward(
        {with_hidden_state, without_hidden_state},
        make_output_for_sequences({{with_hidden_state->get_running_sequences()[0]->get_id(), no_linear_attention},
                                   {without_hidden_state->get_running_sequences()[0]->get_id(), no_linear_attention}},
                                  2));
    const ov::Tensor internal_hidden = runner.get_infer_request().get_tensor("hidden_states");
    EXPECT_EQ(internal_hidden.data(), eight_row_data);
    EXPECT_EQ(tensor_values<float>(internal_hidden), (std::vector<float>{14.0f, 15.0f, 0.0f, 0.0f}));

    // Reclaim when a >32 MiB buffer (2049 * 4096 * 4 B = 32.02 MiB) shrinks by >10x, but keep it at <=10x.
    constexpr size_t large_hidden = 4096;
    ov::InferRequest large_request =
        core.compile_model(create_dummy_draft_model(/*dflash=*/false, large_hidden), "CPU").create_infer_request();
    ModelRunner large_runner(large_request, /*block_size=*/4, /*num_decoder_layers=*/1);
    large_runner.enable_hidden_state_import(true);
    uint64_t large_req_id = 0;
    const auto forward_large = [&](size_t rows, float first_value) {
        const std::vector<int64_t> prompt(rows, 0);
        auto group = make_scheduled_group(large_req_id, prompt);
        const ov::Tensor hidden = make_hidden_rows(rows, first_value, large_hidden);
        large_runner.set_initial_hidden_state(large_req_id++, hidden);
        std::ignore = large_runner.forward(
            {group},
            make_output_for_sequences({{group->get_running_sequences()[0]->get_id(), no_linear_attention}}, rows));
        return std::make_pair(large_runner.get_infer_request().get_tensor("hidden_states"), hidden);
    };

    const ov::Tensor large_tensor = forward_large(2049, 1.0f).first;
    // 205 * 10 >= 2049: kept (not reclaimed)
    EXPECT_EQ(forward_large(205, 2.0f).first.data(), large_tensor.data());
    // 1 * 10 < 2049 and >32 MiB: reclaimed
    const auto [small_tensor, one_row] = forward_large(1, 5.0f);
    EXPECT_NE(small_tensor.data(), large_tensor.data());
    EXPECT_EQ(tensor_values<float>(small_tensor), tensor_values<float>(one_row));
}
