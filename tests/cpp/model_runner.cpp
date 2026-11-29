// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <algorithm>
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

std::shared_ptr<ov::Model> create_dummy_la_paging_model(bool embedding_input = false) {
    ov::ParameterVector params;

    auto add_input = [&](const std::string& name, const ov::element::Type& type, const ov::PartialShape& pshape) {
        auto p = std::make_shared<ov::op::v0::Parameter>(type, pshape);
        p->output(0).get_tensor().set_names({name});
        params.push_back(p);
    };

    add_input("input_ids", ov::element::i64, ov::PartialShape::dynamic(1));
    if (embedding_input) {
        add_input("inputs_embeds", ov::element::f32, ov::PartialShape{-1, 2});
    }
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

TEST(TestModelRunnerExternalEmbeddings, forwards_prefill_without_inputs_embedder) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(create_dummy_la_paging_model(true), "CPU").create_infer_request();
    ModelRunner runner(request, 4, 1);
    ov::Tensor embeddings(ov::element::f32, {1, 1, 2});
    embeddings.data<float>()[0] = 1.0f;
    embeddings.data<float>()[1] = 2.0f;
    ov::Tensor positions(ov::element::i64, {1, 1});
    positions.data<int64_t>()[0] = 7;
    auto group = std::make_shared<SequenceGroup>(0, embeddings, utils::get_greedy_config(), std::nullopt, positions);
    group->schedule_tokens(1);
    const auto sequence_id = group->get_running_sequences()[0]->get_id();
    auto output = make_output_for_single_sequence(sequence_id, 1, {std::make_shared<CacheBlock>(0)});

    ASSERT_NO_THROW(runner.forward({group}, output));
    const ov::Tensor forwarded_embeddings = runner.get_infer_request().get_tensor("inputs_embeds");
    EXPECT_EQ(forwarded_embeddings.data<const float>()[0], 1.0f);
    EXPECT_EQ(forwarded_embeddings.data<const float>()[1], 2.0f);
    const ov::Tensor forwarded_positions = runner.get_infer_request().get_tensor("position_ids");
    EXPECT_EQ(forwarded_positions.data<const int64_t>()[0], 7);
}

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
