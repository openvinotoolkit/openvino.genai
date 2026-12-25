// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <numeric>

#include "openvino/runtime/core.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/unsqueeze.hpp"

#include "visual_language/inputs_embedder.hpp"
#include "visual_language/qwen4/classes.hpp"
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

// Deterministic 3-gram function mirroring Qwen4Exp's causal ngram_history (width 2) + input_ids lookup.
ov::Tensor eval_synthetic_3gram(const ov::Tensor& input_ids, const ov::Tensor& ngram_history, size_t embed_dim = 2) {
    const size_t seq_len = input_ids.get_shape()[1];
    const size_t hist_len = ngram_history.get_shape()[1];
    const int64_t* ids = input_ids.data<const int64_t>();
    const int64_t* hist = ngram_history.data<const int64_t>();
    std::vector<int64_t> full;
    full.reserve(hist_len + seq_len);
    full.insert(full.end(), hist, hist + hist_len);
    full.insert(full.end(), ids, ids + seq_len);

    ov::Tensor out(ov::element::f32, {1, seq_len, 1, embed_dim});
    float* dst = out.data<float>();
    for (size_t t = 0; t < seq_len; ++t) {
        const float code = static_cast<float>(full[t] * 10000 + full[t + 1] * 100 + full[t + 2]);
        for (size_t d = 0; d < embed_dim; ++d) {
            dst[t * embed_dim + d] = code + static_cast<float>(d) * 0.5f;
        }
    }
    return out;
}

std::shared_ptr<ov::Model> make_synthetic_3gram_model(size_t embed_dim = 4) {
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    input_ids->output(0).get_tensor().set_names({"input_ids"});
    auto ngram_history = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1, 2});
    ngram_history->output(0).get_tensor().set_names({"ngram_history"});

    auto full = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{ngram_history, input_ids}, 1);
    auto ids_shape = std::make_shared<ov::op::v3::ShapeOf>(input_ids, ov::element::i64);
    auto c0 = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
    auto c1 = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
    auto c2 = ov::op::v0::Constant::create(ov::element::i64, {1}, {2});
    auto seq_len_1d = std::make_shared<ov::op::v8::Slice>(ids_shape, c1, c2, c1, c0);
    auto seq_plus_1 = std::make_shared<ov::op::v1::Add>(seq_len_1d, c1);
    auto seq_plus_2 = std::make_shared<ov::op::v1::Add>(seq_len_1d, c2);

    auto s0 = std::make_shared<ov::op::v8::Slice>(full, c0, seq_len_1d, c1, c1);
    auto s1 = std::make_shared<ov::op::v8::Slice>(full, c1, seq_plus_1, c1, c1);
    auto s2 = std::make_shared<ov::op::v8::Slice>(full, c2, seq_plus_2, c1, c1);
    auto new_hist = std::make_shared<ov::op::v8::Slice>(full, seq_len_1d, seq_plus_2, c1, c1);
    new_hist->output(0).get_tensor().set_names({"new_ngram_history"});

    auto code0 = std::make_shared<ov::op::v1::Multiply>(s0, ov::op::v0::Constant::create(ov::element::i64, {}, {10000}));
    auto code1 = std::make_shared<ov::op::v1::Multiply>(s1, ov::op::v0::Constant::create(ov::element::i64, {}, {100}));
    auto code = std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Add>(code0, code1), s2);
    auto code_f32 = std::make_shared<ov::op::v0::Convert>(code, ov::element::f32);
    auto code_4d = std::make_shared<ov::op::v0::Unsqueeze>(
        code_f32, ov::op::v0::Constant::create(ov::element::i64, {2}, {2, 3}));

    std::vector<float> offsets(embed_dim);
    for (size_t d = 0; d < embed_dim; ++d) {
        offsets[d] = static_cast<float>(d) * 0.5f;
    }
    auto offset_const = ov::op::v0::Constant::create(ov::element::f32, {1, 1, 1, embed_dim}, offsets);
    auto embeds = std::make_shared<ov::op::v1::Add>(code_4d, offset_const);
    embeds->output(0).get_tensor().set_names({"ngram_embeddings"});
    return std::make_shared<ov::Model>(ov::OutputVector{embeds, new_hist}, ov::ParameterVector{input_ids, ngram_history});
}

}  // namespace

TEST(TestModelRunnerLazyNgramEmbeddings, ChunkedAndPrefixCachedPromptMatchesEager) {
    constexpr size_t prompt_len = 8;
    constexpr size_t hidden_size = 4;
    constexpr size_t embed_dim = 2;
    const std::vector<int64_t> prompt_vec = {10, 20, 30, 40, 50, 60, 70, 80};
    const std::vector<int64_t> init_hist_vec = {99, 98};
    const std::vector<int64_t> end_hist_vec = {70, 80};

    ov::Tensor prompt_embeds(ov::element::f32, {1, prompt_len, hidden_size});
    std::fill_n(prompt_embeds.data<float>(), prompt_embeds.get_size(), 1.0f);
    ov::Tensor prompt_ids(ov::element::i64, {1, prompt_len});
    std::copy_n(prompt_vec.begin(), prompt_len, prompt_ids.data<int64_t>());
    ov::Tensor init_hist(ov::element::i64, {1, 2});
    std::copy_n(init_hist_vec.begin(), 2, init_hist.data<int64_t>());
    ov::Tensor end_hist(ov::element::i64, {1, 2});
    std::copy_n(end_hist_vec.begin(), 2, end_hist.data<int64_t>());

    const ov::Tensor eager_full = eval_synthetic_3gram(prompt_ids, init_hist, embed_dim);

    std::unordered_map<std::string, ov::Tensor> eager_extras{
        {"ngram_embeddings", eager_full},
        {"ngram_history", end_hist},
    };
    auto eager_group = std::make_shared<SequenceGroup>(
        0, prompt_embeds, utils::get_greedy_config(), eager_extras, std::nullopt, std::nullopt, prompt_ids);

    std::unordered_map<std::string, ov::Tensor> lazy_extras{
        {"ngram_embeddings", ov::Tensor(ov::element::f32, {1, 0, 1, embed_dim})},
        {"ngram_history", end_hist},
        {"ngram_prompt_initial_history", init_hist},
    };
    auto lazy_group = std::make_shared<SequenceGroup>(
        1, prompt_embeds, utils::get_greedy_config(), lazy_extras, std::nullopt, std::nullopt, prompt_ids);
    ASSERT_TRUE(static_cast<bool>(lazy_group->get_ngram_embeddings()));
    EXPECT_EQ(lazy_group->get_ngram_embeddings().get_size(), 0u);
    EXPECT_EQ(lazy_group->get_ngram_embeddings().get_shape(), (ov::Shape{1, 0, 1, embed_dim}));

    std::vector<size_t> callback_chunk_sizes;
    auto make_ctx = [&](const SequenceGroup::CPtr& group) {
        NgramEmbeddingsContext ctx;
        ctx.init(group->get_ngram_embeddings(), [&](const ov::Tensor& ids, const ov::Tensor& hist) {
            callback_chunk_sizes.push_back(ids.get_shape()[1]);
            return eval_synthetic_3gram(ids, hist, embed_dim);
        });
        EXPECT_TRUE(ctx.has_ngram_embeddings);
        return ctx;
    };

    // 1. Chunked cold prefill [0..3), [3..6), [6..8) must match eager bit-for-bit.
    for (size_t chunk_len : {size_t{3}, size_t{3}, size_t{2}}) {
        eager_group->schedule_tokens(chunk_len);
        lazy_group->schedule_tokens(chunk_len);

        ov::Tensor eager_out(ov::element::f32, {chunk_len, 1, 1, embed_dim});
        ov::Tensor lazy_out(ov::element::f32, {chunk_len, 1, 1, embed_dim});
        auto eager_ctx = make_ctx(eager_group);
        auto lazy_ctx = make_ctx(lazy_group);
        eager_ctx.fill_ngram_embeddings(eager_out, eager_group, eager_group->get_running_sequences()[0]);
        lazy_ctx.fill_ngram_embeddings(lazy_out, lazy_group, lazy_group->get_running_sequences()[0]);

        EXPECT_EQ(tensor_values<float>(lazy_out), tensor_values<float>(eager_out));
        eager_group->finish_iteration();
        lazy_group->finish_iteration();
    }
    EXPECT_EQ(callback_chunk_sizes, (std::vector<size_t>{3, 3, 2}));

    // 2. Generated token after lazy prompt matches eager bit-for-bit.
    eager_group->get_running_sequences()[0]->append_token(90, 0.0f);
    lazy_group->get_running_sequences()[0]->append_token(90, 0.0f);
    eager_group->schedule_tokens(1);
    lazy_group->schedule_tokens(1);
    {
        ov::Tensor eager_gen(ov::element::f32, {1, 1, 1, embed_dim});
        ov::Tensor lazy_gen(ov::element::f32, {1, 1, 1, embed_dim});
        auto eager_ctx = make_ctx(eager_group);
        auto lazy_ctx = make_ctx(lazy_group);
        eager_ctx.fill_ngram_embeddings(eager_gen, eager_group, eager_group->get_running_sequences()[0]);
        lazy_ctx.fill_ngram_embeddings(lazy_gen, lazy_group, lazy_group->get_running_sequences()[0]);
        EXPECT_EQ(tensor_values<float>(lazy_gen), tensor_values<float>(eager_gen));
    }

    // 3. Prefix-cached prompt (6 of 8 tokens restored): callback runs ONLY on the 2 uncached tail tokens.
    auto cached_group = std::make_shared<SequenceGroup>(
        2, prompt_embeds, utils::get_greedy_config(), lazy_extras, std::nullopt, std::nullopt, prompt_ids);
    cached_group->update_processed_tokens_num(6);
    cached_group->schedule_tokens(2);
    callback_chunk_sizes.clear();
    ov::Tensor cached_tail_out(ov::element::f32, {2, 1, 1, embed_dim});
    auto cached_ctx = make_ctx(cached_group);
    cached_ctx.fill_ngram_embeddings(cached_tail_out, cached_group, cached_group->get_running_sequences()[0]);
    EXPECT_EQ(callback_chunk_sizes, (std::vector<size_t>{2}));

    const float* eager_ptr = eager_full.data<const float>() + 6 * embed_dim;
    const std::vector<float> expected_tail(eager_ptr, eager_ptr + 2 * embed_dim);
    EXPECT_EQ(tensor_values<float>(cached_tail_out), expected_tail);
}

TEST(TestModelRunnerLazyNgramEmbeddings, Synthetic3GramModelChunkParity) {
    // Verify the exact causal chunk invariance property on a compiled OpenVINO 3-gram model:
    // running [start, start + len) with fill_ngram_history() matches full-prompt inference bit-for-bit.
    ov::Core core;
    auto compiled = core.compile_model(make_synthetic_3gram_model(4), "CPU");
    auto ireq = compiled.create_infer_request();

    const std::vector<int64_t> prompt_vec = {5, 11, 17, 23, 29, 31, 37};
    const std::vector<int64_t> init_hist_vec = {2, 3};
    ov::Tensor full_ids(ov::element::i64, {1, prompt_vec.size()});
    std::copy_n(prompt_vec.begin(), prompt_vec.size(), full_ids.data<int64_t>());
    ov::Tensor init_hist(ov::element::i64, {1, 2});
    std::copy_n(init_hist_vec.begin(), 2, init_hist.data<int64_t>());

    ireq.set_tensor("input_ids", full_ids);
    ireq.set_tensor("ngram_history", init_hist);
    ireq.infer();
    const auto full_embeds = tensor_values<float>(ireq.get_tensor("ngram_embeddings"));
    const auto full_new_hist = tensor_values<int64_t>(ireq.get_tensor("new_ngram_history"));
    EXPECT_EQ(full_new_hist, (std::vector<int64_t>{31, 37}));

    // Slice [4, 7) with fill_ngram_history must match full_embeds[4*4 .. 7*4).
    ov::Tensor tail_ids(ov::element::i64, {1, 3});
    std::copy_n(prompt_vec.begin() + 4, 3, tail_ids.data<int64_t>());
    ov::Tensor tail_hist(ov::element::i64, {1, 2});
    fill_ngram_history(init_hist, prompt_vec, 4, tail_hist.data<int64_t>());
    ireq.set_tensor("input_ids", tail_ids);
    ireq.set_tensor("ngram_history", tail_hist);
    ireq.infer();
    const auto tail_embeds = tensor_values<float>(ireq.get_tensor("ngram_embeddings"));
    EXPECT_EQ(tail_embeds, std::vector<float>(full_embeds.begin() + 4 * 4, full_embeds.end()));
}
