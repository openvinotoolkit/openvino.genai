// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <future>
#include <iterator>
#include <numeric>
#include <set>
#include "openvino/runtime/core.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "openvino/genai/generation_config.hpp"
#include "sequence_group.hpp"
#include "continuous_batching/scheduler.hpp"
#include "continuous_batching/model_runner.hpp"
#include "continuous_batching/pipeline_impl.hpp"
#include "continuous_batching/cache/cache_orchestrator.hpp"
#include "continuous_batching/cache/kv_cache_manager.hpp"
#include "continuous_batching/cache/linear_attention_cache_manager.hpp"
#include "sampling/sampler.hpp"
#include "speculative_decoding/continuous_batching/eagle3_strategy.hpp"
#include "speculative_decoding/continuous_batching/fast_draft_strategy.hpp"
#include "helper.hpp"
#include "scheduler_test_utils.hpp"
#include "utils.hpp"

using namespace ov::genai;

void clear_finished_sequences(std::vector<SequenceGroup::Ptr>& requests) {
    auto new_end = std::remove_if(requests.begin(), requests.end(), [] (SequenceGroup::CPtr seq_group) -> bool {
            return seq_group->has_finished();
    });
    requests.erase(new_end, requests.end());
}

static constexpr size_t TEST_NUM_DECODER_LAYERS = 12;
static constexpr size_t TEST_DEFAULT_CACHE_INTERVAL = TEST_BLOCK_SIZE * DEFAULT_LINEAR_ATTENTION_CACHE_INTERVAL_MULTIPLIER;
static constexpr size_t TEST_CUSTOM_CACHE_INTERVAL_MULTIPLIER = 16;
static constexpr size_t TEST_CUSTOM_CACHE_INTERVAL = TEST_BLOCK_SIZE * TEST_CUSTOM_CACHE_INTERVAL_MULTIPLIER;

size_t get_test_cache_interval(const SchedulerConfig& scheduler_config, size_t kv_block_size = TEST_BLOCK_SIZE) {
    return scheduler_config.get_cache_interval(kv_block_size);
}

std::shared_ptr<CacheOrchestrator> init_cache_orchestrator(SchedulerConfig scheduler_config, size_t block_size, size_t num_layers) {
    ov::Core core = ov::Core();
    ov::InferRequest request = core.compile_model(get_dummy_model(core, TEST_NUM_DECODER_LAYERS)).create_infer_request();
    auto cache_manager = std::make_unique<KVCacheManager>(request);
    auto block_manager = std::make_unique<BlockManager>(scheduler_config.num_kv_blocks, scheduler_config.enable_prefix_caching, block_size, num_layers);
    auto orchestrator = std::make_shared<CacheOrchestrator>();
    orchestrator->register_cache_type(CacheType::KV_CACHE, std::move(cache_manager), std::move(block_manager));
    return orchestrator;
}

// cap_la_pool mirrors an explicitly configured LA block ceiling.
std::shared_ptr<CacheOrchestrator> init_hybrid_cache_orchestrator(SchedulerConfig scheduler_config,
                                                                   size_t kv_block_size,
                                                                   size_t kv_num_layers,
                                                                   size_t la_num_layers,
                                                                   bool cap_la_pool) {
    ov::Core core = ov::Core();
    ov::InferRequest request = core.compile_model(get_dummy_hybrid_model(core, kv_num_layers, la_num_layers)).create_infer_request();

    auto kv_cache_manager = std::make_unique<KVCacheManager>(request);
    auto kv_block_manager = std::make_unique<BlockManager>(scheduler_config.num_kv_blocks,
                                                           scheduler_config.enable_prefix_caching,
                                                           kv_block_size,
                                                           kv_num_layers);

    auto la_cache_manager = std::make_unique<LinearAttentionCacheManager>(request);
    std::unique_ptr<BlockManager> la_block_manager;
    if (scheduler_config.enable_prefix_caching) {
        la_block_manager = std::make_unique<BlockManager>(scheduler_config.num_linear_attention_blocks,
                                                          true,
                                                          get_test_cache_interval(scheduler_config, kv_block_size),
                                                          1,
                                                          0,
                                                          true,
                                                          cap_la_pool ? scheduler_config.num_linear_attention_blocks : 0);
    } else {
        const size_t num_la_blocks = scheduler_config.num_linear_attention_blocks > 0
                                         ? scheduler_config.num_linear_attention_blocks
                                         : (scheduler_config.num_kv_blocks > 0 ? scheduler_config.max_num_seqs : 0);
        // One live row per sequence, mirroring CacheOrchestrator::register_linear_attention_cache.
        // One latest row per sequence; speculative scratch is borrowed per step.
        la_block_manager = std::make_unique<BlockManager>(num_la_blocks,
                                                          false,
                                                          1,
                                                          1,  // one logical block table for all LA layers
                                                          /*fixed_blocks_per_sequence=*/1,
                                                          /*restore_latest_prefix_block_only=*/false,
                                                          /*max_total_blocks=*/cap_la_pool ? num_la_blocks : 0);
    }

    auto orchestrator = std::make_shared<CacheOrchestrator>();
    orchestrator->register_cache_type(CacheType::KV_CACHE, std::move(kv_cache_manager), std::move(kv_block_manager));

    orchestrator->register_cache_type(CacheType::LINEAR_ATTENTION_CACHE,
                                      std::move(la_cache_manager),
                                      std::move(la_block_manager));
    return orchestrator;
}


std::shared_ptr<CacheOrchestrator> init_linear_attention_cache_orchestrator(SchedulerConfig scheduler_config,
                                                                            size_t la_num_layers = 1) {
    ov::Core core = ov::Core();
    ov::InferRequest request = core.compile_model(get_dummy_hybrid_model(core, 0, la_num_layers)).create_infer_request();

    auto la_cache_manager = std::make_unique<LinearAttentionCacheManager>(request);
    auto la_block_manager = std::make_unique<BlockManager>(scheduler_config.num_linear_attention_blocks,
                                                           false,
                                                           1,
                                                           1,
                                                           1);

    auto orchestrator = std::make_shared<CacheOrchestrator>();
    orchestrator->register_cache_type(CacheType::LINEAR_ATTENTION_CACHE,
                                      std::move(la_cache_manager),
                                      std::move(la_block_manager));
    return orchestrator;
}

struct HybridCreateContext {
    ov::InferRequest request;
    size_t kv_block_size = 0;
    size_t kv_block_size_in_bytes = 0;
    size_t la_block_size_in_bytes = 0;
};

HybridCreateContext create_hybrid_create_context(size_t kv_num_layers = 1, size_t la_num_layers = 1) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(get_dummy_hybrid_model(core, kv_num_layers, la_num_layers)).create_infer_request();
    auto kv_cache_manager = std::make_shared<KVCacheManager>(request);
    auto la_cache_manager = std::make_shared<LinearAttentionCacheManager>(request);
    return {
        request,
        kv_cache_manager->get_block_size(),
        kv_cache_manager->get_block_size_in_bytes(),
        la_cache_manager->get_block_size_in_bytes(),
    };
}

ov::Tensor embeds_matrix_to_tensor(std::vector<std::vector<float>> vec) {
    size_t hidden_size = vec[0].size();
    ov::Tensor res = ov::Tensor(ov::element::f32, {1, vec.size(), hidden_size});
    auto res_data = res.data<float>();
    size_t pos = 0;
    for (size_t i = 0; i < vec.size(); i ++) {
        for (size_t j = 0; j < hidden_size; j++) {
            res_data[pos++] = vec[i][j];
        }
    }
    return res;
}

TEST(TestScheduler, adaptive_rkv_zero_size_is_not_marked_available) {
    ContinuousBatchingScheduler::Output output;
    const uint64_t seq_id = 42;

    EXPECT_FALSE(output.has_adaptive_rkv_evictable_size(seq_id));
    EXPECT_EQ(output.get_adaptive_rkv_evictable_size(seq_id), 0);

    output.set_adaptive_rkv_evictable_size(seq_id, 0);
    EXPECT_FALSE(output.has_adaptive_rkv_evictable_size(seq_id));
    EXPECT_EQ(output.get_adaptive_rkv_evictable_size(seq_id), 0);

    output.set_adaptive_rkv_evictable_size(seq_id, 3);
    EXPECT_TRUE(output.has_adaptive_rkv_evictable_size(seq_id));
    EXPECT_EQ(output.get_adaptive_rkv_evictable_size(seq_id), 3);

    output.set_adaptive_rkv_evictable_size(seq_id, 0);
    EXPECT_FALSE(output.has_adaptive_rkv_evictable_size(seq_id));
    EXPECT_EQ(output.get_adaptive_rkv_evictable_size(seq_id), 0);
}

TEST(TestScheduler, output_keeps_shared_kv_global_data_alive) {
    ContinuousBatchingScheduler::Output output;
    auto mutable_global_data = std::make_shared<ContinuousBatchingScheduler::KVPagedAttentionGlobalData>();
    mutable_global_data->xattention_block_size = 17;
    mutable_global_data->xattention_stride = 5;
    mutable_global_data->adaptive_rkv_start_size = 3;

    std::shared_ptr<const ContinuousBatchingScheduler::KVPagedAttentionGlobalData> global_data = mutable_global_data;
    output.set_kv_paged_attention_global_data(global_data);
    mutable_global_data.reset();
    global_data.reset();

    const ContinuousBatchingScheduler::KVPagedAttentionGlobalData& output_global_data = output.get_kv_paged_attention_global_data();
    EXPECT_EQ(output_global_data.xattention_block_size, 17);
    EXPECT_EQ(output_global_data.xattention_stride, 5);
    EXPECT_EQ(output_global_data.adaptive_rkv_start_size, 3);
}

TEST(TestScheduler, general_test) {
    std::array<SchedulerConfig, 2> configs = {SchedulerConfig(), SchedulerConfig()};
    configs.at(0).max_num_batched_tokens = 32;
    configs.at(0).num_kv_blocks = 6;
    configs.at(0).dynamic_split_fuse = false;
    configs.at(0).max_num_seqs = 5;
    configs.at(1).max_num_batched_tokens = 32;
    configs.at(1).num_kv_blocks = 6;
    configs.at(1).dynamic_split_fuse = true;
    configs.at(1).max_num_seqs = 5;
    for (auto scheduler_config: configs) {
        std::vector<uint64_t> tokens = {0,1,2,3,4,5,6,7};
        SequenceGroup::Ptr sequence_group1 = std::make_shared<SequenceGroup>(0, ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                                utils::get_greedy_config());
        auto idx0 = (*sequence_group1)[0]->get_id();
        SequenceGroup::Ptr sequence_group2 = std::make_shared<SequenceGroup>(1, ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                                utils::get_greedy_config());
        auto idx1 = (*sequence_group2)[0]->get_id();
        SequenceGroup::Ptr sequence_group3 = std::make_shared<SequenceGroup>(1, ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                                utils::get_greedy_config());
        auto idx2 = (*sequence_group3)[0]->get_id();
        std::vector<SequenceGroup::Ptr> requests = {sequence_group1, sequence_group2, sequence_group3};

        // schedule 3 sequence groups that use 6 kv blocks
        ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(init_cache_orchestrator(scheduler_config), scheduler_config);
        auto out1 = scheduler.schedule(requests);

        std::vector<uint64_t> ref_ids = {0, 1, 2};
        EXPECT_EQ(out1.m_scheduled_sequence_groups_ids, ref_ids);
        EXPECT_EQ(out1.get_kv_block_tables(idx0)[0].size(), 2);
        EXPECT_EQ(out1.get_kv_block_tables(idx1)[0].size(), 2);
        EXPECT_EQ(out1.get_kv_block_tables(idx2)[0].size(), 2);
        // tokens.size() * 2 tokens should be scheduled on prompt phase, corresponding to first three sequences
        EXPECT_EQ(out1.m_total_num_scheduled_tokens, tokens.size() * 3);
        EXPECT_EQ(out1.is_prompt, !scheduler_config.dynamic_split_fuse);

        for (auto seq: requests) {
            std::vector<Sequence::Ptr> running_sequences = seq->get_running_sequences();
            // prompt phase
            seq->finish_iteration();
        }

        // at this point we scheduled all available kv blocks

        // sequence_group3 should be evicted
        auto out3 = scheduler.schedule(requests);

        for (auto seq: requests) {
            std::vector<Sequence::Ptr> running_sequences = seq->get_running_sequences();
            // generate phase, append a token to each sequence
            running_sequences[0]->append_token(16, 0.9);
            seq->finish_iteration();
        }

        std::vector<uint64_t> ref_ids2 = {0, 1};
        EXPECT_EQ(out3.m_scheduled_sequence_groups_ids, ref_ids2);
        EXPECT_EQ(out3.get_kv_block_tables(idx0)[0].size(), 3);
        EXPECT_EQ(out3.get_kv_block_tables(idx1)[0].size(), 3);
        // 2 tokens should be scheduled on generate phase for "0" and "1" sequence, "2" sequence should be preempted
        EXPECT_EQ(out3.m_total_num_scheduled_tokens, 2);
        EXPECT_FALSE(out3.is_prompt);

        // check that scheduler has no block table for sequence_group3
        EXPECT_FALSE(scheduler.has_block_table(idx2));

        // finish first sequence
        requests[0]->get_running_sequences()[0]->set_status(SequenceStatus::FINISHED);
        scheduler.free_sequence(idx0);
        clear_finished_sequences(requests);
        // KV blocks 0,1,5 are free now


        auto out4 = scheduler.schedule(requests);

        // check that sequence_group3 is fully scheduled
        EXPECT_EQ(out4.get_kv_block_tables(idx2)[0].size(), 2);
        EXPECT_FALSE(out4.get_kv_block_tables(idx2)[0][0]->is_free());
        EXPECT_EQ(out4.get_kv_block_tables(idx2)[0][0]->get_index(), 0);
        EXPECT_FALSE(out4.get_kv_block_tables(idx2)[0][1]->is_free());
        EXPECT_EQ(out4.get_kv_block_tables(idx2)[0][1]->get_index(), 1);

        // requests1[1] should be fully scheduled plus 1 slot for requests[0] for generate phase
        EXPECT_EQ(out4.m_total_num_scheduled_tokens, requests[1]->get_context_len() + 1);
        EXPECT_EQ(out4.is_prompt, false);

        for (auto& req : requests) {
            for (auto& seq : req->get_sequences()) {
                scheduler.free_sequence(seq->get_id());
            }
        }
    }

}

TEST(TestScheduler, hybrid_output_fills_linear_attention_block_table_in_prompt_and_generate) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.num_kv_blocks = 8;
    scheduler_config.num_linear_attention_blocks = 8;
    scheduler_config.dynamic_split_fuse = true;
    scheduler_config.max_num_seqs = 8;

    std::vector<uint64_t> tokens = {0, 1, 2, 3};
    SequenceGroup::Ptr seq_group1 = std::make_shared<SequenceGroup>(0,
                                                                     ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                     utils::get_greedy_config());
    SequenceGroup::Ptr seq_group2 = std::make_shared<SequenceGroup>(1,
                                                                     ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                     utils::get_greedy_config());
    auto seq_id1 = seq_group1->get_running_sequences()[0]->get_id();
    auto seq_id2 = seq_group2->get_running_sequences()[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {seq_group1, seq_group2};

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config,
                                                       TEST_BLOCK_SIZE,
                                                       /*kv_num_layers=*/1,
                                                       /*la_num_layers=*/3);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);
    auto prompt_out = scheduler.schedule(requests);

    EXPECT_EQ(orchestrator->get_cache_manager(CacheType::LINEAR_ATTENTION_CACHE).get_num_layers(), 3);
    EXPECT_EQ(orchestrator->get_cache_manager(CacheType::LINEAR_ATTENTION_CACHE).get_num_cache_tensors(), 6);
    ASSERT_EQ(prompt_out.get_kv_block_tables(seq_id1).size(), 1);
    ASSERT_EQ(prompt_out.get_kv_block_tables(seq_id2).size(), 1);
    EXPECT_EQ(prompt_out.get_kv_block_tables(seq_id1)[0].size(), 1);
    EXPECT_EQ(prompt_out.get_kv_block_tables(seq_id2)[0].size(), 1);
    EXPECT_TRUE(prompt_out.has_linear_attention_paging_data(seq_id1));
    EXPECT_TRUE(prompt_out.has_linear_attention_paging_data(seq_id2));
    EXPECT_EQ(prompt_out.get_linear_attention_paging_data(seq_id1).block_indices.size(), 2);
    EXPECT_EQ(prompt_out.get_linear_attention_paging_data(seq_id1).block_indices[0], prompt_out.get_linear_attention_paging_data(seq_id1).block_indices[1]);
    EXPECT_EQ(prompt_out.get_linear_attention_paging_data(seq_id2).block_indices.size(), 2);
    EXPECT_EQ(prompt_out.get_linear_attention_paging_data(seq_id2).block_indices[0], prompt_out.get_linear_attention_paging_data(seq_id2).block_indices[1]);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(seq_id1).size(), 1);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(seq_id2).size(), 1);

    for (auto& req : requests) {
        auto running = req->get_running_sequences();
        running[0]->append_token(42, 0.9f);
        req->finish_iteration();
    }

    auto gen_out = scheduler.schedule(requests);
    EXPECT_TRUE(gen_out.has_linear_attention_paging_data(seq_id1));
    EXPECT_TRUE(gen_out.has_linear_attention_paging_data(seq_id2));
    EXPECT_EQ(gen_out.get_linear_attention_paging_data(seq_id1).block_indices.size(), 2);
    EXPECT_EQ(gen_out.get_linear_attention_paging_data(seq_id1).block_indices[0], gen_out.get_linear_attention_paging_data(seq_id1).block_indices[1]);
    EXPECT_EQ(gen_out.get_linear_attention_paging_data(seq_id2).block_indices.size(), 2);
    EXPECT_EQ(gen_out.get_linear_attention_paging_data(seq_id2).block_indices[0], gen_out.get_linear_attention_paging_data(seq_id2).block_indices[1]);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(seq_id1).size(), 1);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(seq_id2).size(), 1);

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, hybrid_prefix_linear_attention_verify_retains_next_window_headroom) {
    for (const size_t accepted_depth : {1u, 2u, 3u, 4u}) {
        SCOPED_TRACE(accepted_depth);
        constexpr size_t num_tokens_to_validate = 3;
        SchedulerConfig scheduler_config;
        scheduler_config.max_num_batched_tokens = 32;
        scheduler_config.num_kv_blocks = 32;
        scheduler_config.num_linear_attention_blocks = 6;
        scheduler_config.cache_interval_multiplier = 1;
        scheduler_config.enable_prefix_caching = true;
        scheduler_config.dynamic_split_fuse = false;
        scheduler_config.max_num_seqs = 4;

        std::vector<uint64_t> tokens = {0, 1, 2, 3};
        SequenceGroup::Ptr sequence_group = std::make_shared<SequenceGroup>(
            0,
            ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
            utils::get_greedy_config());
        const uint64_t seq_id = sequence_group->get_running_sequences()[0]->get_id();
        std::vector<SequenceGroup::Ptr> requests = {sequence_group};

        auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
        ContinuousBatchingScheduler scheduler(orchestrator, scheduler_config);
        std::ignore = scheduler.schedule(requests);
        sequence_group->finish_iteration();
        scheduler.publish_completed_blocks(sequence_group->get_running_sequences()[0], 0, tokens.size());
        sequence_group->get_running_sequences()[0]->append_token(42, 0.9f);
        sequence_group->update_processed_tokens_num(tokens.size());
        sequence_group->set_num_validated_tokens(num_tokens_to_validate);
        auto& la_block_manager = orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE);
        const size_t block_table_size_before = orchestrator->get_linear_attention_block_table(seq_id).size();
        auto output = scheduler.schedule(requests);
        ASSERT_EQ(output.m_total_num_scheduled_tokens, 4u);
        const auto& paging = output.get_linear_attention_paging_data(seq_id);
        ASSERT_TRUE(paging.is_speculative);
        ASSERT_EQ(paging.block_indices.size(), 5u);
        EXPECT_EQ(orchestrator->get_linear_attention_block_table(seq_id).size(), block_table_size_before);
        auto& kv_manager = orchestrator->get_block_manager(CacheType::KV_CACHE);
        EXPECT_FALSE(kv_manager.get_block_tables(seq_id).front().back()->has_published_hash());
        auto& lease = output.m_linear_attention_scratch_leases.at(seq_id);
        const size_t accepted_row = lease->commit(accepted_depth);
        EXPECT_EQ(accepted_row, static_cast<size_t>(paging.block_indices[accepted_depth]));
        output.m_linear_attention_scratch_leases.clear();
        sequence_group->update_processed_tokens_num(4 + accepted_depth);
        sequence_group->clear_scheduled_tokens();
        for (size_t token = 1; token < accepted_depth; ++token) {
            sequence_group->get_sequences().front()->append_token(42, 0.9f);
        }
        scheduler.publish_completed_blocks(sequence_group->get_sequences().front(), 4, 4 + accepted_depth);
        EXPECT_FALSE(la_block_manager.has_temporary_blocks(seq_id));
        EXPECT_EQ(la_block_manager.get_num_sequences_with_temporary_blocks(), 0u);
        EXPECT_EQ(la_block_manager.num_free_blocks(), 1u);
        auto competitor = std::make_shared<SequenceGroup>(
            1, std::vector<int64_t>{7, 8, 9, 10}, utils::get_greedy_config());
        competitor->schedule_tokens(4);
        la_block_manager.append_slots(competitor);
        EXPECT_EQ(la_block_manager.num_free_blocks(), 0u);
        ASSERT_TRUE(orchestrator->can_reserve_linear_attention_temporary_blocks(seq_id, 4));
        auto next = orchestrator->prepare_linear_attention_scratch(seq_id, 4);
        EXPECT_EQ(next.block_indices().size(), 4u);
        next.abort();
        la_block_manager.free_sequence(competitor->get_sequences().front()->get_id());
        scheduler.free_sequence(seq_id);
        EXPECT_EQ(la_block_manager.num_free_blocks(), 6u);
    }
}

TEST(TestScheduler, hybrid_non_prefix_linear_attention_returns_aliased_read_write_blocks) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.num_kv_blocks = 8;
    scheduler_config.num_linear_attention_blocks = 8;
    scheduler_config.enable_prefix_caching = false;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 8;

    std::vector<uint64_t> tokens = {0, 1, 2, 3};
    SequenceGroup::Ptr seq_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto seq_id = seq_group->get_running_sequences()[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {seq_group};

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);
    auto out = scheduler.schedule(requests);

    ASSERT_TRUE(out.has_linear_attention_paging_data(seq_id));
    const auto& paging_data = out.get_linear_attention_paging_data(seq_id);
    ASSERT_EQ(paging_data.block_indices.size(), 2);
    EXPECT_EQ(paging_data.block_indices[0], paging_data.block_indices[1]);
    EXPECT_EQ(paging_data.cache_interval, 0);
    EXPECT_EQ(paging_data.past_length, 0);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(seq_id).size(), 1);
    EXPECT_EQ(orchestrator->get_linear_attention_latest_row(seq_id),
              orchestrator->get_linear_attention_block_table(seq_id).at(0)->get_index());
    EXPECT_FALSE(orchestrator->is_linear_attention_latest_row_shared(seq_id));

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, hybrid_non_prefix_linear_attention_speculative_window_is_atomic_or_deferred_under_megabatch_pressure) {
    // The megabatch fits one full validation window; the second must defer rather than run partially.
    constexpr size_t N = 3;
    constexpr size_t WINDOW = N + 1;  // 4
    SchedulerConfig scheduler_config;
    // Budget fits one full window (4) plus a partial second (2) -- never the full second window.
    scheduler_config.max_num_batched_tokens = WINDOW + (WINDOW - 2);  // 6
    scheduler_config.num_kv_blocks = 32;
    scheduler_config.num_linear_attention_blocks = 16;
    scheduler_config.enable_prefix_caching = false;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 4;

    std::vector<uint64_t> tokens = {0, 1, 2, 3};
    SequenceGroup::Ptr seq_group_a = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    SequenceGroup::Ptr seq_group_b = std::make_shared<SequenceGroup>(
        1,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto seq_id_a = seq_group_a->get_running_sequences()[0]->get_id();
    const auto seq_id_b = seq_group_b->get_running_sequences()[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {seq_group_a, seq_group_b};

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config,
                                                       TEST_BLOCK_SIZE,
                                                       /*kv_num_layers=*/1,
                                                       /*la_num_layers=*/1);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);
    // Two latest rows plus one concurrent window.
    scheduler.ensure_linear_attention_pool_blocks(2 + (1 + N));

    // Process both prompts before testing validation-window scheduling.
    while (seq_group_a->get_num_processed_tokens() < tokens.size() ||
           seq_group_b->get_num_processed_tokens() < tokens.size()) {
        std::ignore = scheduler.schedule(requests);
        for (auto& req : requests) {
            if (req->is_scheduled()) {
                req->finish_iteration();
            }
        }
    }

    for (auto& req : requests) {
        req->get_running_sequences()[0]->append_token(42, 0.9f);
        req->update_processed_tokens_num(tokens.size());
        req->set_num_validated_tokens(N);
    }

    const size_t latest_row_b = orchestrator->get_linear_attention_latest_row(seq_id_b);

    auto out1 = scheduler.schedule(requests);
    ASSERT_TRUE(out1.has_linear_attention_paging_data(seq_id_a));
    EXPECT_EQ(out1.get_linear_attention_paging_data(seq_id_a).block_indices.size(), N + 2);
    EXPECT_TRUE(out1.get_linear_attention_paging_data(seq_id_a).is_speculative);
    EXPECT_EQ(seq_group_a->get_num_scheduled_tokens(), WINDOW);

    EXPECT_EQ(seq_group_b->get_num_scheduled_tokens(), 0u);
    EXPECT_FALSE(out1.has_linear_attention_paging_data(seq_id_b));
    EXPECT_EQ(out1.m_scheduled_sequence_groups_ids, std::vector<uint64_t>({0}));

    scheduler.release_linear_attention_checkpoints(seq_id_a);
    seq_group_a->finish_iteration();

    auto out2 = scheduler.schedule(requests);
    ASSERT_TRUE(out2.has_linear_attention_paging_data(seq_id_b));
    const auto& paging_b = out2.get_linear_attention_paging_data(seq_id_b);
    ASSERT_EQ(paging_b.block_indices.size(), N + 2);
    EXPECT_EQ(seq_group_b->get_num_scheduled_tokens(), WINDOW);
    EXPECT_EQ(static_cast<size_t>(paging_b.block_indices[0]), latest_row_b);
    std::set<int32_t> seen_b = {paging_b.block_indices[0]};
    for (size_t i = 1; i < paging_b.block_indices.size(); ++i) {
        EXPECT_TRUE(seen_b.insert(paging_b.block_indices[i]).second) << "duplicate borrowed row " << i;
    }
    EXPECT_EQ(paging_b.cache_interval, 1);
    EXPECT_TRUE(paging_b.is_speculative);

    scheduler.release_linear_attention_checkpoints(seq_id_b);
    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, hybrid_non_prefix_linear_attention_speculative_window_too_large_for_megabatch_asserts) {
    // A validation window that can never fit the megabatch must fail instead of deferring forever.
    constexpr size_t N = 5;  // window N+1 = 6 > max_num_batched_tokens
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = N;  // strictly less than N+1
    scheduler_config.num_kv_blocks = 32;
    scheduler_config.num_linear_attention_blocks = 16;
    scheduler_config.enable_prefix_caching = false;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 4;

    std::vector<uint64_t> tokens = {0, 1, 2, 3};
    SequenceGroup::Ptr seq_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto seq_id = seq_group->get_running_sequences()[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {seq_group};

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config,
                                                       TEST_BLOCK_SIZE,
                                                       /*kv_num_layers=*/1,
                                                       /*la_num_layers=*/1);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);
    scheduler.ensure_linear_attention_pool_blocks(1 + (1 + N));

    std::ignore = scheduler.schedule(requests);
    seq_group->finish_iteration();

    seq_group->get_running_sequences()[0]->append_token(42, 0.9f);
    seq_group->update_processed_tokens_num(tokens.size());
    seq_group->set_num_validated_tokens(N);

    EXPECT_THROW(std::ignore = scheduler.schedule(requests), ov::Exception);

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, hybrid_non_prefix_linear_attention_uses_full_preemption_for_fixed_size_victim_state) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.num_kv_blocks = 4;
    scheduler_config.num_linear_attention_blocks = 2;
    scheduler_config.enable_prefix_caching = false;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 8;

    std::vector<uint64_t> tokens = {0, 1, 2, 3};
    SequenceGroup::Ptr seq_group1 = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    SequenceGroup::Ptr seq_group2 = std::make_shared<SequenceGroup>(
        1,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto seq_id1 = seq_group1->get_running_sequences()[0]->get_id();
    const auto seq_id2 = seq_group2->get_running_sequences()[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {seq_group1, seq_group2};

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);
    auto prompt_out = scheduler.schedule(requests);

    EXPECT_EQ(prompt_out.m_scheduled_sequence_groups_ids.size(), 2);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(seq_id1).size(), 1);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(seq_id2).size(), 1);

    for (auto& req : requests) {
        req->finish_iteration();
    }

    for (size_t step = 0; step < TEST_BLOCK_SIZE; ++step) {
        std::ignore = scheduler.schedule(requests);
        for (auto& req : requests) {
            req->get_running_sequences()[0]->append_token(42, 0.9f);
            req->finish_iteration();
        }
    }

    auto gen_out = scheduler.schedule(requests);

    EXPECT_EQ(gen_out.m_scheduled_sequence_groups_ids, std::vector<uint64_t>({0}));
    EXPECT_FALSE(scheduler.has_block_table(seq_id2));
    EXPECT_EQ(seq_group2->get_num_processed_tokens(), 0);

    scheduler.free_sequence(seq_id1);
}

TEST(TestScheduler, hybrid_admission_when_la_pool_is_bottleneck) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.num_kv_blocks = 8;
    scheduler_config.num_linear_attention_blocks = 1;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 8;

    std::vector<uint64_t> tokens = {0, 1, 2, 3};
    SequenceGroup::Ptr seq_group1 = std::make_shared<SequenceGroup>(0,
                                                                     ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                     utils::get_greedy_config());
    SequenceGroup::Ptr seq_group2 = std::make_shared<SequenceGroup>(1,
                                                                     ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                     utils::get_greedy_config());
    auto seq_id1 = seq_group1->get_running_sequences()[0]->get_id();
    auto seq_id2 = seq_group2->get_running_sequences()[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {seq_group1, seq_group2};

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);
    auto out = scheduler.schedule(requests);

    EXPECT_EQ(out.m_scheduled_sequence_groups_ids.size(), 1);
    EXPECT_TRUE(out.has_linear_attention_paging_data(seq_id1) || out.has_linear_attention_paging_data(seq_id2));

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, hybrid_initialize_cache_grows_fixed_size_by_total_concurrent_sequences) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.num_kv_blocks = 0;
    scheduler_config.cache_size = 0;
    scheduler_config.num_linear_attention_blocks = 0;
    scheduler_config.dynamic_split_fuse = true;
    scheduler_config.max_num_seqs = 8;

    std::vector<uint64_t> tokens = {0, 1, 2, 3};
    SequenceGroup::Ptr seq_group1 = std::make_shared<SequenceGroup>(0,
                                                                     ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                     utils::get_greedy_config());
    SequenceGroup::Ptr seq_group2 = std::make_shared<SequenceGroup>(1,
                                                                     ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                     utils::get_greedy_config());
    std::vector<SequenceGroup::Ptr> requests = {seq_group1, seq_group2};

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);

    EXPECT_EQ(orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE).get_total_block_count(), 0);
    std::ignore = scheduler.schedule(requests);
    EXPECT_EQ(orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE).get_total_block_count(), 2);

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, initialize_cache_uses_sequence_aware_block_rounding) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.num_kv_blocks = 0;
    scheduler_config.cache_size = 0;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 8;

    std::vector<SequenceGroup::Ptr> requests;
    for (size_t request_id = 0; request_id < 4; ++request_id) {
        std::vector<uint64_t> tokens = {request_id};
        requests.push_back(std::make_shared<SequenceGroup>(
            request_id,
            ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
            utils::get_greedy_config()));
    }

    auto orchestrator = init_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);

    std::ignore = scheduler.schedule(requests);

    EXPECT_EQ(orchestrator->get_block_manager(CacheType::KV_CACHE).get_total_block_count(), requests.size());

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, dynamic_alloc_reserves_full_capacity_for_later_larger_prompt) {
    // In dynamic allocation mode, a prompt that arrives after the cache was sized for a smaller
    // one must have its capacity reserved in a single scheduling round (grow-to-fit), rather than
    // growing m_cache_growth_num_tokens at a time across the prefill (which reallocates the whole
    // cache each step). See openvinotoolkit/openvino.genai#3968.
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 32;  // small batch => prompt is chunked across steps
    scheduler_config.num_kv_blocks = 0;            // dynamic allocation
    scheduler_config.cache_size = 0;
    scheduler_config.dynamic_split_fuse = true;
    scheduler_config.max_num_seqs = 8;

    auto orchestrator = init_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);

    // Round 1: a small prompt sizes the cache for itself.
    std::vector<int64_t> small_tokens = {0, 1, 2, 3};
    SequenceGroup::Ptr small = std::make_shared<SequenceGroup>(
        0, ov::Tensor(ov::element::i64, {small_tokens.size()}, small_tokens.data()),
        utils::get_greedy_config());
    std::vector<SequenceGroup::Ptr> round1 = {small};
    std::ignore = scheduler.schedule(round1);
    for (auto& seq : small->get_sequences()) {
        scheduler.free_sequence(seq->get_id());
    }

    // Round 2: a much larger prompt (well beyond the 256-token growth chunk) arrives.
    const size_t large_prompt_len = 600;
    std::vector<int64_t> large_tokens(large_prompt_len);
    std::iota(large_tokens.begin(), large_tokens.end(), 0);
    SequenceGroup::Ptr large = std::make_shared<SequenceGroup>(
        1, ov::Tensor(ov::element::i64, {large_tokens.size()}, large_tokens.data()),
        utils::get_greedy_config());
    std::vector<SequenceGroup::Ptr> round2 = {large};
    std::ignore = scheduler.schedule(round2);

    // After a single schedule() round, the KV cache must already hold the whole large prompt.
    const size_t blocks = orchestrator->get_block_manager(CacheType::KV_CACHE).get_total_block_count();
    const size_t blocks_needed_for_prompt = (large_prompt_len + TEST_BLOCK_SIZE - 1) / TEST_BLOCK_SIZE;
    EXPECT_GE(blocks, blocks_needed_for_prompt);

    for (auto& seq : large->get_sequences()) {
        scheduler.free_sequence(seq->get_id());
    }
}

TEST(TestScheduler, dynamic_alloc_reserves_capacity_for_new_prompt_on_top_of_running_sequence) {
    // When a large prompt arrives while another sequence is still generating, the reservation must
    // account for the running sequence's footprint too, so the new prompt's capacity is added on
    // top in a single reallocation (not under-reserved). See openvinotoolkit/openvino.genai#3968.
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.num_kv_blocks = 0;  // dynamic allocation
    scheduler_config.cache_size = 0;
    scheduler_config.dynamic_split_fuse = true;
    scheduler_config.max_num_seqs = 8;

    auto orchestrator = init_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);

    // Round 1: a small sequence is prefilled and advanced into the generate phase (running).
    std::vector<int64_t> small_tokens = {0, 1, 2, 3};
    SequenceGroup::Ptr small = std::make_shared<SequenceGroup>(
        0, ov::Tensor(ov::element::i64, {small_tokens.size()}, small_tokens.data()),
        utils::get_greedy_config());
    std::vector<SequenceGroup::Ptr> running = {small};
    std::ignore = scheduler.schedule(running);
    small->get_running_sequences()[0]->append_token(42, 0.9f);
    small->finish_iteration();
    ASSERT_TRUE(small->can_generate_tokens());  // now running in generate phase

    // Round 2: a much larger prompt arrives while the small one keeps running.
    const size_t large_prompt_len = 600;
    std::vector<int64_t> large_tokens(large_prompt_len);
    std::iota(large_tokens.begin(), large_tokens.end(), 0);
    SequenceGroup::Ptr large = std::make_shared<SequenceGroup>(
        1, ov::Tensor(ov::element::i64, {large_tokens.size()}, large_tokens.data()),
        utils::get_greedy_config());
    std::vector<SequenceGroup::Ptr> both = {small, large};
    std::ignore = scheduler.schedule(both);

    // Capacity must cover BOTH the running sequence's reservation and the new prompt's, reserved in
    // one round. Targets mirror the scheduler heuristic: min(prompt_len*2, prompt_len + max_new).
    const size_t max_new = utils::get_greedy_config().max_new_tokens;
    auto target_blocks = [&](size_t prompt_len) {
        const size_t tokens = std::min(prompt_len * 2, prompt_len + max_new);
        return (tokens + TEST_BLOCK_SIZE - 1) / TEST_BLOCK_SIZE;
    };
    const size_t blocks = orchestrator->get_block_manager(CacheType::KV_CACHE).get_total_block_count();
    EXPECT_GE(blocks, target_blocks(small_tokens.size()) + target_blocks(large_prompt_len));

    for (auto& req : both) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, linear_attention_only_initializes_fixed_size_capacity) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.num_kv_blocks = 0;
    scheduler_config.cache_size = 0;
    scheduler_config.num_linear_attention_blocks = 0;
    scheduler_config.dynamic_split_fuse = true;
    scheduler_config.max_num_seqs = 8;

    std::vector<uint64_t> tokens = {0, 1, 2, 3};
    SequenceGroup::Ptr seq_group = std::make_shared<SequenceGroup>(0,
                                                                    ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                    utils::get_greedy_config());
    const auto seq_id = seq_group->get_running_sequences()[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {seq_group};

    auto orchestrator = init_linear_attention_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);

    EXPECT_FALSE(orchestrator->has_token_capacity());
    auto out = scheduler.schedule(requests);

    EXPECT_EQ(out.m_scheduled_sequence_groups_ids.size(), 1);
    EXPECT_TRUE(out.has_linear_attention_paging_data(seq_id));
    EXPECT_EQ(orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE).get_total_block_count(), 1);

    scheduler.free_sequence(seq_id);
}

TEST(TestScheduler, hybrid_runtime_arrival_beyond_initial_fixed_capacity_schedules_after_growth) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.num_kv_blocks = 0;
    scheduler_config.cache_size = 0;
    scheduler_config.num_linear_attention_blocks = 0;
    scheduler_config.dynamic_split_fuse = true;
    scheduler_config.max_num_seqs = 8;

    std::vector<uint64_t> tokens = {0, 1, 2, 3};
    SequenceGroup::Ptr seq_group1 = std::make_shared<SequenceGroup>(0,
                                                                     ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                     utils::get_greedy_config());
    auto seq_id1 = seq_group1->get_running_sequences()[0]->get_id();

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);

    std::vector<SequenceGroup::Ptr> requests = {seq_group1};
    std::ignore = scheduler.schedule(requests);
    EXPECT_EQ(orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE).get_total_block_count(), 1);

    auto running = seq_group1->get_running_sequences();
    running[0]->append_token(42, 0.9f);
    seq_group1->finish_iteration();

    SequenceGroup::Ptr seq_group2 = std::make_shared<SequenceGroup>(1,
                                                                     ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                     utils::get_greedy_config());
    auto seq_id2 = seq_group2->get_running_sequences()[0]->get_id();
    requests.push_back(seq_group2);

    auto out = scheduler.schedule(requests);
    EXPECT_TRUE(out.has_linear_attention_paging_data(seq_id1));
    EXPECT_TRUE(out.has_linear_attention_paging_data(seq_id2));

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            if (scheduler.has_block_table(seq->get_id())) {
                scheduler.free_sequence(seq->get_id());
            }
        }
    }
}

TEST(TestScheduler, hybrid_prefix_caching_prefill_requires_read_and_interval_write_blocks) {
    // Target contract (cache_interval=32):
    // prefill requires 1 read block + ceil((processed % interval + scheduled) / interval) write blocks,
    // with the zero-state read reusing the first write block.
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 512;
    scheduler_config.num_kv_blocks = 128;
    scheduler_config.num_linear_attention_blocks = 32;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 8;

    // Prompt length 260 => write blocks = ceil((0 + 260) / 32) = 9, plus one read block => 10 total.
    std::vector<uint64_t> tokens(260);
    std::iota(tokens.begin(), tokens.end(), 0);
    SequenceGroup::Ptr seq_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto seq_id = seq_group->get_running_sequences()[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {seq_group};

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);
    auto out = scheduler.schedule(requests);

    ASSERT_TRUE(out.has_linear_attention_paging_data(seq_id));
    const auto& paging_data = out.get_linear_attention_paging_data(seq_id);
    ASSERT_EQ(paging_data.block_indices.size(), 10);
    EXPECT_EQ(paging_data.past_length, 0);
    EXPECT_EQ(paging_data.cache_interval, TEST_DEFAULT_CACHE_INTERVAL);
    EXPECT_EQ(paging_data.block_indices[0], paging_data.block_indices[1]);
    EXPECT_EQ(std::set<int32_t>(paging_data.block_indices.begin(), paging_data.block_indices.end()).size(), 9);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(seq_id).size(), 9);

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, hybrid_prefix_caching_prefill_uses_scheduler_config_cache_interval_multiplier) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 128;
    scheduler_config.num_kv_blocks = 64;
    scheduler_config.num_linear_attention_blocks = 16;
    scheduler_config.cache_interval_multiplier = TEST_CUSTOM_CACHE_INTERVAL_MULTIPLIER;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 4;

    std::vector<uint64_t> tokens(96);
    std::iota(tokens.begin(), tokens.end(), 0);
    SequenceGroup::Ptr seq_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto seq_id = seq_group->get_running_sequences()[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {seq_group};

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);
    auto out = scheduler.schedule(requests);

    ASSERT_TRUE(out.has_linear_attention_paging_data(seq_id));
    const auto& paging_data = out.get_linear_attention_paging_data(seq_id);
    ASSERT_EQ(paging_data.block_indices.size(), 3);
    EXPECT_EQ(paging_data.cache_interval, TEST_CUSTOM_CACHE_INTERVAL);
    EXPECT_EQ(paging_data.block_indices[0], paging_data.block_indices[1]);
    EXPECT_NE(paging_data.block_indices[1], paging_data.block_indices[2]);
    EXPECT_EQ(orchestrator->get_block_size(CacheType::LINEAR_ATTENTION_CACHE), TEST_CUSTOM_CACHE_INTERVAL);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(seq_id).size(), 2);

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, hybrid_prefix_caching_reuses_active_complete_linear_attention_checkpoint) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 16;
    scheduler_config.num_kv_blocks = 16;
    scheduler_config.num_linear_attention_blocks = 16;
    scheduler_config.cache_interval_multiplier = 1;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 4;

    std::vector<uint64_t> producer_tokens = {0, 1, 2, 3};
    SequenceGroup::Ptr producer_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {producer_tokens.size()}, producer_tokens.data()),
        utils::get_greedy_config());
    const auto producer_seq_id = producer_group->get_running_sequences()[0]->get_id();

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);
    std::vector<SequenceGroup::Ptr> producer_requests = {producer_group};
    std::ignore = scheduler.schedule(producer_requests);
    producer_group->finish_iteration();

    ASSERT_EQ(orchestrator->get_linear_attention_block_table(producer_seq_id).size(), 1);
    const auto shared_checkpoint_idx = orchestrator->get_linear_attention_block_table(producer_seq_id).at(0)->get_index();

    std::vector<uint64_t> consumer_tokens = {0, 1, 2, 3, 4};
    SequenceGroup::Ptr consumer_group = std::make_shared<SequenceGroup>(
        1,
        ov::Tensor(ov::element::i64, {consumer_tokens.size()}, consumer_tokens.data()),
        utils::get_greedy_config());
    const auto consumer_seq_id = consumer_group->get_running_sequences()[0]->get_id();

    scheduler.restore_cached_blocks(consumer_group);
    ASSERT_EQ(orchestrator->get_linear_attention_block_table(consumer_seq_id).size(), 1);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(consumer_seq_id).at(0)->get_index(), shared_checkpoint_idx);
    EXPECT_EQ(orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE)
                  .get_linear_attention_live_state(consumer_seq_id).endpoint,
              producer_tokens.size());
    EXPECT_EQ(consumer_group->get_num_processed_tokens(), producer_tokens.size());

    std::vector<SequenceGroup::Ptr> consumer_requests = {consumer_group};
    auto out = scheduler.schedule(consumer_requests);

    EXPECT_EQ(out.m_total_num_scheduled_tokens, 1);
    ASSERT_TRUE(out.has_linear_attention_paging_data(consumer_seq_id));
    const auto& paging_data = out.get_linear_attention_paging_data(consumer_seq_id);
    ASSERT_EQ(paging_data.block_indices.size(), 2);
    EXPECT_EQ(paging_data.past_length, producer_tokens.size());
    EXPECT_EQ(paging_data.cache_interval, TEST_BLOCK_SIZE);
    EXPECT_EQ(paging_data.block_indices[0], shared_checkpoint_idx);
    EXPECT_NE(paging_data.block_indices[1], shared_checkpoint_idx);
    ASSERT_EQ(orchestrator->get_linear_attention_block_table(consumer_seq_id).size(), 2);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(consumer_seq_id).at(0)->get_index(), shared_checkpoint_idx);
    EXPECT_NE(orchestrator->get_linear_attention_block_table(consumer_seq_id).at(1)->get_index(), shared_checkpoint_idx);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(producer_seq_id).at(0)->get_index(), shared_checkpoint_idx);

    scheduler.free_sequence(producer_seq_id);
    scheduler.free_sequence(consumer_seq_id);
}

TEST(TestScheduler, hybrid_prefix_caching_restored_exact_checkpoint_writes_private_successor) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 16;
    scheduler_config.num_kv_blocks = 32;
    scheduler_config.num_linear_attention_blocks = 8;
    scheduler_config.cache_interval_multiplier = 1;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 4;

    std::vector<uint64_t> producer_tokens(12);
    std::iota(producer_tokens.begin(), producer_tokens.end(), 0);
    SequenceGroup::Ptr producer_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {producer_tokens.size()}, producer_tokens.data()),
        utils::get_greedy_config());

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);
    std::vector<SequenceGroup::Ptr> producer_requests = {producer_group};
    std::ignore = scheduler.schedule(producer_requests);
    producer_group->finish_iteration();
    const uint64_t producer_seq_id = producer_group->get_running_sequences()[0]->get_id();
    const int canonical_checkpoint =
        orchestrator->get_linear_attention_block_table(producer_seq_id).back()->get_index();

    std::vector<uint64_t> consumer_tokens(14);
    std::iota(consumer_tokens.begin(), consumer_tokens.end(), 0);
    SequenceGroup::Ptr consumer_group = std::make_shared<SequenceGroup>(
        1,
        ov::Tensor(ov::element::i64, {consumer_tokens.size()}, consumer_tokens.data()),
        utils::get_greedy_config());
    scheduler.restore_cached_blocks(consumer_group);
    const uint64_t consumer_seq_id = consumer_group->get_running_sequences()[0]->get_id();
    EXPECT_EQ(consumer_group->get_num_processed_tokens(), 12);

    std::vector<SequenceGroup::Ptr> consumer_requests = {consumer_group};
    const auto out = scheduler.schedule(consumer_requests);
    EXPECT_EQ(out.m_total_num_scheduled_tokens, 2);
    ASSERT_TRUE(out.has_linear_attention_paging_data(consumer_seq_id));
    const auto& paging_data = out.get_linear_attention_paging_data(consumer_seq_id);
    ASSERT_EQ(paging_data.block_indices.size(), 2);
    EXPECT_EQ(paging_data.block_indices[0], canonical_checkpoint);
    EXPECT_NE(paging_data.block_indices[0], paging_data.block_indices[1]);

    SequenceGroup::Ptr restore_group = std::make_shared<SequenceGroup>(
        2,
        ov::Tensor(ov::element::i64, {producer_tokens.size()}, producer_tokens.data()),
        utils::get_greedy_config());
    scheduler.restore_cached_blocks(restore_group);
    EXPECT_EQ(restore_group->get_num_processed_tokens(), 8);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(
                  restore_group->get_running_sequences()[0]->get_id()).back()->get_index(),
              orchestrator->get_linear_attention_block_table(producer_seq_id).at(1)->get_index());
    EXPECT_EQ(orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE)
                  .get_linear_attention_live_state(restore_group->get_running_sequences()[0]->get_id()).endpoint, 8u);

    scheduler.free_sequence(producer_seq_id);
    scheduler.free_sequence(consumer_seq_id);
    scheduler.free_sequence(restore_group->get_running_sequences()[0]->get_id());
}

TEST(TestScheduler, hybrid_prefix_caching_reuses_active_incomplete_linear_attention_checkpoint_with_cow) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 16;
    scheduler_config.num_kv_blocks = 16;
    scheduler_config.num_linear_attention_blocks = 16;
    scheduler_config.cache_interval_multiplier = 1;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 4;

    std::vector<uint64_t> tokens = {0, 1, 2, 3, 4, 5};
    SequenceGroup::Ptr producer_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto producer_seq_id = producer_group->get_running_sequences()[0]->get_id();

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);
    std::vector<SequenceGroup::Ptr> producer_requests = {producer_group};
    const ContinuousBatchingScheduler::Output producer_output = scheduler.schedule(producer_requests);
    producer_group->finish_iteration();
    const Sequence::Ptr producer_sequence = producer_group->get_running_sequences()[0];
    scheduler.publish_completed_blocks(
        producer_sequence,
        producer_output.get_linear_attention_paging_data(producer_seq_id).num_processed_tokens_before,
        producer_group->get_num_processed_tokens());

    ASSERT_EQ(orchestrator->get_linear_attention_block_table(producer_seq_id).size(), 2);
    const auto complete_checkpoint_idx = orchestrator->get_linear_attention_block_table(producer_seq_id).at(0)->get_index();
    const auto incomplete_checkpoint_idx = orchestrator->get_linear_attention_block_table(producer_seq_id).at(1)->get_index();
    EXPECT_EQ(orchestrator->get_linear_attention_latest_row(producer_seq_id), incomplete_checkpoint_idx);
    EXPECT_NE(orchestrator->get_linear_attention_latest_row(producer_seq_id), complete_checkpoint_idx);
    EXPECT_FALSE(orchestrator->is_linear_attention_latest_row_shared(producer_seq_id));

    tokens.push_back(6);
    SequenceGroup::Ptr consumer_group = std::make_shared<SequenceGroup>(
        1,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto consumer_seq_id = consumer_group->get_running_sequences()[0]->get_id();

    scheduler.restore_cached_blocks(consumer_group);
    ASSERT_EQ(orchestrator->get_linear_attention_block_table(consumer_seq_id).size(), 1);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(consumer_seq_id).at(0)->get_index(), incomplete_checkpoint_idx);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table_logical_start(consumer_seq_id), 1);
    EXPECT_EQ(orchestrator->get_linear_attention_latest_row(consumer_seq_id), incomplete_checkpoint_idx);
    EXPECT_TRUE(orchestrator->is_linear_attention_latest_row_shared(producer_seq_id));
    EXPECT_TRUE(orchestrator->is_linear_attention_latest_row_shared(consumer_seq_id));
    EXPECT_EQ(consumer_group->get_num_processed_tokens(), tokens.size() - 1);
    const size_t free_rows_before =
        orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE).num_free_blocks();

    std::vector<SequenceGroup::Ptr> consumer_requests = {consumer_group};
    auto out = scheduler.schedule(consumer_requests);

    EXPECT_EQ(out.m_total_num_scheduled_tokens, 1);
    ASSERT_TRUE(out.has_linear_attention_paging_data(consumer_seq_id));
    const auto& paging_data = out.get_linear_attention_paging_data(consumer_seq_id);
    ASSERT_EQ(paging_data.block_indices.size(), 2);
    EXPECT_EQ(paging_data.past_length, tokens.size() - 1);
    EXPECT_EQ(paging_data.cache_interval, TEST_BLOCK_SIZE);
    EXPECT_NE(paging_data.block_indices[0], incomplete_checkpoint_idx);
    EXPECT_EQ(paging_data.block_indices[0], paging_data.block_indices[1]);
    ASSERT_EQ(orchestrator->get_linear_attention_block_table(consumer_seq_id).size(), 1);
    const auto consumer_write_row_idx =
        orchestrator->get_linear_attention_block_table(consumer_seq_id).at(0)->get_index();
    EXPECT_NE(consumer_write_row_idx, incomplete_checkpoint_idx);
    EXPECT_EQ(orchestrator->get_linear_attention_latest_row(consumer_seq_id), consumer_write_row_idx);
    EXPECT_FALSE(orchestrator->is_linear_attention_latest_row_shared(consumer_seq_id));
    EXPECT_EQ(orchestrator->get_linear_attention_block_table_logical_start(consumer_seq_id), 1);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(producer_seq_id).at(0)->get_index(), complete_checkpoint_idx);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(producer_seq_id).at(1)->get_index(), incomplete_checkpoint_idx);
    EXPECT_EQ(orchestrator->get_linear_attention_latest_row(producer_seq_id), incomplete_checkpoint_idx);
    EXPECT_EQ(orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE).num_free_blocks(),
              free_rows_before - 1);

    scheduler.free_sequence(producer_seq_id);
    scheduler.free_sequence(consumer_seq_id);
}

TEST(TestScheduler, hybrid_prefix_caching_republishes_cow_only_after_accepted_boundary) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 16;
    scheduler_config.num_kv_blocks = 16;
    scheduler_config.num_linear_attention_blocks = 16;
    scheduler_config.cache_interval_multiplier = 1;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 4;

    std::vector<uint64_t> source_tokens = {0, 1, 2, 3, 4, 5};
    SequenceGroup::Ptr producer_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {source_tokens.size()}, source_tokens.data()),
        utils::get_greedy_config());
    const uint64_t producer_seq_id = producer_group->get_running_sequences()[0]->get_id();

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler(orchestrator, scheduler_config);
    std::vector<SequenceGroup::Ptr> producer_requests = {producer_group};
    std::ignore = scheduler.schedule(producer_requests);
    producer_group->finish_iteration();

    std::vector<uint64_t> completed_tokens = {0, 1, 2, 3, 4, 5, 6, 7};
    SequenceGroup::Ptr consumer_group = std::make_shared<SequenceGroup>(
        1,
        ov::Tensor(ov::element::i64, {completed_tokens.size()}, completed_tokens.data()),
        utils::get_greedy_config());
    const Sequence::Ptr consumer_sequence = consumer_group->get_running_sequences()[0];
    const uint64_t consumer_seq_id = consumer_sequence->get_id();
    scheduler.restore_cached_blocks(consumer_group);
    ASSERT_EQ(consumer_group->get_num_processed_tokens(), source_tokens.size());

    std::vector<SequenceGroup::Ptr> consumer_requests = {consumer_group};
    const ContinuousBatchingScheduler::Output output = scheduler.schedule(consumer_requests);
    ASSERT_EQ(output.m_total_num_scheduled_tokens, 2);
    ASSERT_TRUE(output.has_linear_attention_paging_data(consumer_seq_id));
    const auto& paging_data = output.get_linear_attention_paging_data(consumer_seq_id);
    ASSERT_FALSE(paging_data.is_speculative);
    EXPECT_EQ(paging_data.num_processed_tokens_before, source_tokens.size());

    const CacheBlock::Ptr cow_row =
        orchestrator->get_linear_attention_block_table(consumer_seq_id).back();
    ASSERT_FALSE(cow_row->has_published_hash());
    orchestrator->publish_completed_blocks(consumer_sequence,
                                           paging_data.num_processed_tokens_before,
                                           consumer_group->get_num_processed_tokens());
    EXPECT_FALSE(cow_row->has_published_hash());

    consumer_group->finish_iteration();
    ASSERT_EQ(consumer_group->get_num_processed_tokens(), completed_tokens.size());
    orchestrator->publish_completed_blocks(consumer_sequence,
                                           paging_data.num_processed_tokens_before,
                                           consumer_group->get_num_processed_tokens());
    EXPECT_TRUE(cow_row->has_published_hash());

    scheduler.free_sequence(producer_seq_id);
    scheduler.free_sequence(consumer_seq_id);

    SequenceGroup::Ptr restored_group = std::make_shared<SequenceGroup>(
        2,
        ov::Tensor(ov::element::i64, {completed_tokens.size()}, completed_tokens.data()),
        utils::get_greedy_config());
    const uint64_t restored_seq_id = restored_group->get_running_sequences()[0]->get_id();
    ASSERT_TRUE(orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE)
                    .restore_cached_blocks(restored_group));
    ASSERT_EQ(restored_group->get_num_processed_tokens(), completed_tokens.size() - 1);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(restored_seq_id).back()->get_index(),
              cow_row->get_index());
    scheduler.free_sequence(restored_seq_id);
}

TEST(TestScheduler, hybrid_prefix_caching_republishes_cow_when_prefill_crosses_boundary) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 16;
    scheduler_config.num_kv_blocks = 16;
    scheduler_config.num_linear_attention_blocks = 16;
    scheduler_config.cache_interval_multiplier = 2;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 4;

    std::vector<uint64_t> source_tokens = {0, 1, 2, 3, 4, 5};
    SequenceGroup::Ptr producer_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {source_tokens.size()}, source_tokens.data()),
        utils::get_greedy_config());
    const uint64_t producer_seq_id = producer_group->get_running_sequences()[0]->get_id();

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler(orchestrator, scheduler_config);
    std::vector<SequenceGroup::Ptr> producer_requests = {producer_group};
    std::ignore = scheduler.schedule(producer_requests);
    producer_group->finish_iteration();

    std::vector<uint64_t> consumer_tokens = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    SequenceGroup::Ptr consumer_group = std::make_shared<SequenceGroup>(
        1,
        ov::Tensor(ov::element::i64, {consumer_tokens.size()}, consumer_tokens.data()),
        utils::get_greedy_config());
    const Sequence::Ptr consumer_sequence = consumer_group->get_running_sequences()[0];
    const uint64_t consumer_seq_id = consumer_sequence->get_id();
    scheduler.restore_cached_blocks(consumer_group);
    ASSERT_EQ(consumer_group->get_num_processed_tokens(), source_tokens.size());

    std::vector<SequenceGroup::Ptr> consumer_requests = {consumer_group};
    const ContinuousBatchingScheduler::Output output = scheduler.schedule(consumer_requests);
    ASSERT_EQ(output.m_total_num_scheduled_tokens, consumer_tokens.size() - source_tokens.size());
    const auto& paging_data = output.get_linear_attention_paging_data(consumer_seq_id);
    ASSERT_FALSE(paging_data.is_speculative);
    EXPECT_EQ(paging_data.num_processed_tokens_before, source_tokens.size());
    ASSERT_EQ(orchestrator->get_linear_attention_block_table(consumer_seq_id).size(), 2);
    const CacheBlock::Ptr completed_cow_row =
        orchestrator->get_linear_attention_block_table(consumer_seq_id).front();
    const CacheBlock::Ptr completed_kv_cow_row =
        orchestrator->get_block_manager(CacheType::KV_CACHE).get_block_tables(consumer_seq_id)[0][1];
    ASSERT_FALSE(completed_cow_row->has_published_hash());
    ASSERT_FALSE(completed_kv_cow_row->has_published_hash());

    consumer_group->finish_iteration();
    scheduler.publish_completed_blocks(consumer_sequence,
                                       paging_data.num_processed_tokens_before,
                                       consumer_group->get_num_processed_tokens());
    EXPECT_TRUE(completed_cow_row->has_published_hash());
    EXPECT_TRUE(completed_kv_cow_row->has_published_hash());

    scheduler.free_sequence(producer_seq_id);
    scheduler.free_sequence(consumer_seq_id);

    std::vector<uint64_t> boundary_tokens(8);
    std::iota(boundary_tokens.begin(), boundary_tokens.end(), 0);
    SequenceGroup::Ptr restored_group = std::make_shared<SequenceGroup>(
        2,
        ov::Tensor(ov::element::i64, {boundary_tokens.size()}, boundary_tokens.data()),
        utils::get_greedy_config());
    const uint64_t restored_seq_id = restored_group->get_running_sequences()[0]->get_id();
    ASSERT_TRUE(orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE)
                    .restore_cached_blocks(restored_group));
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(restored_seq_id).back()->get_index(),
              completed_cow_row->get_index());
    scheduler.free_sequence(restored_seq_id);
}

TEST(TestScheduler, hybrid_prefix_caching_default_prefill_cows_active_incomplete_linear_attention_checkpoint) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 16;
    scheduler_config.num_kv_blocks = 16;
    scheduler_config.num_linear_attention_blocks = 16;
    scheduler_config.cache_interval_multiplier = 1;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.max_num_seqs = 4;
    ASSERT_TRUE(scheduler_config.dynamic_split_fuse);

    std::vector<uint64_t> tokens = {0, 1, 2, 3, 4, 5};
    SequenceGroup::Ptr producer_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto producer_seq_id = producer_group->get_running_sequences()[0]->get_id();

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);
    std::vector<SequenceGroup::Ptr> producer_requests = {producer_group};
    std::ignore = scheduler.schedule(producer_requests);
    producer_group->finish_iteration();

    ASSERT_EQ(orchestrator->get_linear_attention_block_table(producer_seq_id).size(), 2);
    const auto incomplete_checkpoint_idx =
        orchestrator->get_linear_attention_block_table(producer_seq_id).at(1)->get_index();

    tokens.push_back(6);
    SequenceGroup::Ptr consumer_group = std::make_shared<SequenceGroup>(
        1,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto consumer_seq_id = consumer_group->get_running_sequences()[0]->get_id();

    scheduler.restore_cached_blocks(consumer_group);
    ASSERT_EQ(orchestrator->get_linear_attention_block_table(consumer_seq_id).size(), 1);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(consumer_seq_id).at(0)->get_index(),
              incomplete_checkpoint_idx);
    EXPECT_TRUE(orchestrator->is_linear_attention_latest_row_shared(consumer_seq_id));
    const size_t free_rows_before =
        orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE).num_free_blocks();

    std::vector<SequenceGroup::Ptr> consumer_requests = {consumer_group};
    auto out = scheduler.schedule(consumer_requests);

    EXPECT_EQ(out.m_total_num_scheduled_tokens, 1);
    ASSERT_TRUE(out.has_linear_attention_paging_data(consumer_seq_id));
    const auto& paging_data = out.get_linear_attention_paging_data(consumer_seq_id);
    ASSERT_EQ(paging_data.block_indices.size(), 2);
    EXPECT_EQ(paging_data.past_length, tokens.size() - 1);
    EXPECT_NE(paging_data.block_indices[0], incomplete_checkpoint_idx);
    EXPECT_EQ(paging_data.block_indices[0], paging_data.block_indices[1]);
    ASSERT_EQ(orchestrator->get_linear_attention_block_table(consumer_seq_id).size(), 1);
    EXPECT_NE(orchestrator->get_linear_attention_block_table(consumer_seq_id).at(0)->get_index(),
              incomplete_checkpoint_idx);
    EXPECT_FALSE(orchestrator->is_linear_attention_latest_row_shared(consumer_seq_id));
    EXPECT_FALSE(orchestrator->get_linear_attention_block_table(consumer_seq_id).at(0)->has_published_hash());
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(producer_seq_id).at(1)->get_index(),
              incomplete_checkpoint_idx);
    EXPECT_TRUE(orchestrator->get_linear_attention_block_table(producer_seq_id).at(1)->has_published_hash());
    EXPECT_EQ(orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE).num_free_blocks(),
              free_rows_before - 1);

    const size_t unpublished_consumer_row =
        orchestrator->get_linear_attention_block_table(consumer_seq_id).at(0)->get_index();
    scheduler.free_sequence(consumer_seq_id);

    SequenceGroup::Ptr second_consumer_group = std::make_shared<SequenceGroup>(
        2,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto second_consumer_seq_id = second_consumer_group->get_running_sequences()[0]->get_id();
    scheduler.restore_cached_blocks(second_consumer_group);
    ASSERT_EQ(orchestrator->get_linear_attention_block_table(second_consumer_seq_id).size(), 1);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(second_consumer_seq_id).at(0)->get_index(),
              incomplete_checkpoint_idx);
    EXPECT_NE(orchestrator->get_linear_attention_block_table(second_consumer_seq_id).at(0)->get_index(),
              unpublished_consumer_row);

    scheduler.free_sequence(producer_seq_id);
    scheduler.free_sequence(second_consumer_seq_id);
}

TEST(TestScheduler, hybrid_prefix_caching_restore_uses_minimum_common_prefix_across_cache_types) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 8;
    scheduler_config.num_kv_blocks = 4;
    scheduler_config.num_linear_attention_blocks = 2;
    scheduler_config.cache_interval_multiplier = 1;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 4;

    std::vector<uint64_t> first_tokens = {0, 1, 2, 3, 4, 5, 6, 7};
    SequenceGroup::Ptr first_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {first_tokens.size()}, first_tokens.data()),
        utils::get_greedy_config());
    const auto first_seq_id = first_group->get_running_sequences()[0]->get_id();

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);
    std::vector<SequenceGroup::Ptr> first_requests = {first_group};
    std::ignore = scheduler.schedule(first_requests);
    first_group->finish_iteration();
    scheduler.free_sequence(first_seq_id);

    std::vector<uint64_t> pressure_tokens = {10, 11, 12, 13, 14, 15, 16, 17};
    SequenceGroup::Ptr pressure_group = std::make_shared<SequenceGroup>(
        1,
        ov::Tensor(ov::element::i64, {pressure_tokens.size()}, pressure_tokens.data()),
        utils::get_greedy_config());
    const auto pressure_seq_id = pressure_group->get_running_sequences()[0]->get_id();
    std::vector<SequenceGroup::Ptr> pressure_requests = {pressure_group};
    std::ignore = scheduler.schedule(pressure_requests);
    pressure_group->finish_iteration();

    SequenceGroup::Ptr restored_group = std::make_shared<SequenceGroup>(
        2,
        ov::Tensor(ov::element::i64, {first_tokens.size()}, first_tokens.data()),
        utils::get_greedy_config());
    const auto restored_seq_id = restored_group->get_running_sequences()[0]->get_id();

    scheduler.restore_cached_blocks(restored_group);

    EXPECT_EQ(restored_group->get_num_processed_tokens(), 0);
    EXPECT_FALSE(scheduler.has_block_table(restored_seq_id));

    scheduler.free_sequence(pressure_seq_id);
}

TEST(TestScheduler, hybrid_prefix_caching_prefill_exactly_interval_uses_single_write_block) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 64;
    scheduler_config.num_kv_blocks = 64;
    scheduler_config.num_linear_attention_blocks = 16;
    scheduler_config.cache_interval_multiplier = TEST_CUSTOM_CACHE_INTERVAL_MULTIPLIER;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 4;

    std::vector<uint64_t> tokens(64);
    std::iota(tokens.begin(), tokens.end(), 0);
    SequenceGroup::Ptr seq_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto seq_id = seq_group->get_running_sequences()[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {seq_group};

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);
    auto out = scheduler.schedule(requests);

    ASSERT_TRUE(out.has_linear_attention_paging_data(seq_id));
    const auto& paging_data = out.get_linear_attention_paging_data(seq_id);
    ASSERT_EQ(paging_data.block_indices.size(), 2);
    EXPECT_EQ(paging_data.past_length, 0);
    EXPECT_EQ(paging_data.cache_interval, TEST_CUSTOM_CACHE_INTERVAL);
    EXPECT_EQ(paging_data.block_indices[0], paging_data.block_indices[1]);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(seq_id).size(), 1);

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, hybrid_prefix_caching_prefill_interval_plus_one_uses_next_write_block) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 128;
    scheduler_config.num_kv_blocks = 64;
    scheduler_config.num_linear_attention_blocks = 16;
    scheduler_config.cache_interval_multiplier = TEST_CUSTOM_CACHE_INTERVAL_MULTIPLIER;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 4;

    std::vector<uint64_t> tokens(65);
    std::iota(tokens.begin(), tokens.end(), 0);
    SequenceGroup::Ptr seq_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto seq_id = seq_group->get_running_sequences()[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {seq_group};

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);
    auto out = scheduler.schedule(requests);

    ASSERT_TRUE(out.has_linear_attention_paging_data(seq_id));
    const auto& paging_data = out.get_linear_attention_paging_data(seq_id);
    ASSERT_EQ(paging_data.block_indices.size(), 3);
    EXPECT_EQ(paging_data.past_length, 0);
    EXPECT_EQ(paging_data.cache_interval, TEST_CUSTOM_CACHE_INTERVAL);
    EXPECT_EQ(paging_data.block_indices[0], paging_data.block_indices[1]);
    EXPECT_NE(paging_data.block_indices[1], paging_data.block_indices[2]);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(seq_id).size(), 2);

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, hybrid_prefix_caching_chunked_prefill_crossing_interval_adds_write_block) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 48;
    scheduler_config.num_kv_blocks = 64;
    scheduler_config.num_linear_attention_blocks = 16;
    scheduler_config.cache_interval_multiplier = TEST_CUSTOM_CACHE_INTERVAL_MULTIPLIER;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.dynamic_split_fuse = true;
    scheduler_config.max_num_seqs = 4;

    std::vector<uint64_t> tokens(96);
    std::iota(tokens.begin(), tokens.end(), 0);
    SequenceGroup::Ptr seq_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto seq_id = seq_group->get_running_sequences()[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {seq_group};

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);
    auto first_out = scheduler.schedule(requests);

    ASSERT_TRUE(first_out.has_linear_attention_paging_data(seq_id));
    ASSERT_EQ(first_out.get_linear_attention_paging_data(seq_id).block_indices.size(), 2);
    EXPECT_EQ(first_out.get_linear_attention_paging_data(seq_id).past_length, 0);
    EXPECT_EQ(first_out.get_linear_attention_paging_data(seq_id).block_indices[0],
              first_out.get_linear_attention_paging_data(seq_id).block_indices[1]);

    seq_group->finish_iteration();
    auto second_out = scheduler.schedule(requests);

    ASSERT_TRUE(second_out.has_linear_attention_paging_data(seq_id));
    const auto& second_paging_data = second_out.get_linear_attention_paging_data(seq_id);
    ASSERT_EQ(second_paging_data.block_indices.size(), 3);
    EXPECT_EQ(second_paging_data.past_length, 48);
    EXPECT_EQ(second_paging_data.cache_interval, TEST_CUSTOM_CACHE_INTERVAL);
    EXPECT_EQ(second_paging_data.block_indices[0], second_paging_data.block_indices[1]);
    EXPECT_NE(second_paging_data.block_indices[1], second_paging_data.block_indices[2]);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(seq_id).size(), 2);

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, direct_scheduler_rejects_parallel_sampling_in_prefix_verification) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 8;
    scheduler_config.num_kv_blocks = 64;
    scheduler_config.num_linear_attention_blocks = 16;
    scheduler_config.cache_interval_multiplier = TEST_CUSTOM_CACHE_INTERVAL_MULTIPLIER;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.dynamic_split_fuse = true;
    scheduler_config.max_num_seqs = 4;

    auto generation_config = utils::get_greedy_config();
    generation_config.do_sample = true;
    generation_config.num_return_sequences = 2;
    std::vector<uint64_t> tokens = {0, 1, 2, 3};
    SequenceGroup::Ptr seq_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        generation_config);
    std::vector<SequenceGroup::Ptr> requests = {seq_group};

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);

    std::ignore = scheduler.schedule(requests);
    seq_group->finish_iteration();

    auto running_sequence = seq_group->get_running_sequences()[0];
    for (size_t token = tokens.size(); token < tokens.size() + 3; ++token) {
        running_sequence->append_token(token, 0.9f);
    }
    seq_group->set_num_validated_tokens(2);

    EXPECT_THROW(std::ignore = scheduler.schedule(requests), ov::Exception);

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, hybrid_prefix_caching_cache_interval_multiplier_one_allocates_block_per_kv_block) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 8;
    scheduler_config.num_kv_blocks = 64;
    scheduler_config.num_linear_attention_blocks = 16;
    scheduler_config.cache_interval_multiplier = 1;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 4;

    std::vector<uint64_t> tokens = {0, 1, 2};
    SequenceGroup::Ptr seq_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto seq_id = seq_group->get_running_sequences()[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {seq_group};

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);
    auto out = scheduler.schedule(requests);

    ASSERT_TRUE(out.has_linear_attention_paging_data(seq_id));
    const auto& paging_data = out.get_linear_attention_paging_data(seq_id);
    ASSERT_EQ(paging_data.block_indices.size(), 2);
    EXPECT_EQ(paging_data.cache_interval, TEST_BLOCK_SIZE);
    EXPECT_EQ(paging_data.block_indices[0], paging_data.block_indices[1]);
    EXPECT_EQ(std::set<int32_t>(paging_data.block_indices.begin(), paging_data.block_indices.end()).size(), 1);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(seq_id).size(), 1);

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, hybrid_prefix_caching_dynamic_allocation_honors_custom_cache_interval_multiplier) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 128;
    scheduler_config.num_kv_blocks = 0;
    scheduler_config.cache_size = 0;
    scheduler_config.num_linear_attention_blocks = 0;
    scheduler_config.cache_interval_multiplier = TEST_CUSTOM_CACHE_INTERVAL_MULTIPLIER;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.dynamic_split_fuse = true;
    scheduler_config.max_num_seqs = 4;

    std::vector<uint64_t> tokens(96);
    std::iota(tokens.begin(), tokens.end(), 0);
    SequenceGroup::Ptr seq_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto seq_id = seq_group->get_running_sequences()[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {seq_group};

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);
    auto out = scheduler.schedule(requests);

    ASSERT_TRUE(out.has_linear_attention_paging_data(seq_id));
    const auto& paging_data = out.get_linear_attention_paging_data(seq_id);
    ASSERT_EQ(paging_data.block_indices.size(), 3);
    EXPECT_EQ(paging_data.cache_interval, TEST_CUSTOM_CACHE_INTERVAL);
    EXPECT_EQ(paging_data.block_indices[0], paging_data.block_indices[1]);
    EXPECT_NE(paging_data.block_indices[1], paging_data.block_indices[2]);
    EXPECT_EQ(orchestrator->get_block_size(CacheType::LINEAR_ATTENTION_CACHE), TEST_CUSTOM_CACHE_INTERVAL);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(seq_id).size(), 2);

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, scheduler_config_zero_cache_interval_multiplier_requires_disabled_prefix_caching) {
    SchedulerConfig scheduler_config;
    scheduler_config.enable_prefix_caching = true;

    EXPECT_FALSE(scheduler_config.cache_interval_multiplier.has_value());
    EXPECT_NO_THROW(scheduler_config.validate());
    EXPECT_EQ(get_test_cache_interval(scheduler_config), TEST_DEFAULT_CACHE_INTERVAL);

    scheduler_config.cache_interval_multiplier = 0;

    EXPECT_ANY_THROW(scheduler_config.validate());

    scheduler_config.enable_prefix_caching = false;
    EXPECT_NO_THROW(scheduler_config.validate());
    ASSERT_TRUE(scheduler_config.cache_interval_multiplier.has_value());
    EXPECT_EQ(scheduler_config.cache_interval_multiplier.value(), 0);
}

TEST(TestScheduler, scheduler_config_custom_cache_interval_multiplier_is_ignored_for_kv_only_model) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(get_dummy_model(core, TEST_NUM_DECODER_LAYERS)).create_infer_request();
    auto get_available_memory = [](const std::string&, size_t) {
        return std::numeric_limits<size_t>::max();
    };

    SchedulerConfig default_config;
    default_config.num_kv_blocks = 64;
    EXPECT_FALSE(default_config.cache_interval_multiplier.has_value());
    EXPECT_NO_THROW(CacheOrchestrator::create(request, default_config, get_available_memory));

    SchedulerConfig explicit_default_config;
    explicit_default_config.num_kv_blocks = 64;
    explicit_default_config.cache_interval_multiplier = DEFAULT_LINEAR_ATTENTION_CACHE_INTERVAL_MULTIPLIER;
    EXPECT_NO_THROW(CacheOrchestrator::create(request, explicit_default_config, get_available_memory));

    SchedulerConfig custom_interval_config;
    custom_interval_config.num_kv_blocks = 64;
    custom_interval_config.cache_interval_multiplier = TEST_CUSTOM_CACHE_INTERVAL_MULTIPLIER;
    EXPECT_NO_THROW(CacheOrchestrator::create(request, custom_interval_config, get_available_memory));
}

TEST(TestScheduler, hybrid_create_explicit_kv_blocks_derives_single_fixed_linear_attention_block_for_client_scenario) {
    HybridCreateContext context = create_hybrid_create_context();
    auto get_available_memory = [](const std::string&, size_t) {
        return std::numeric_limits<size_t>::max();
    };

    SchedulerConfig scheduler_config;
    scheduler_config.num_kv_blocks = 64;
    scheduler_config.max_num_seqs = 7;
    scheduler_config.max_num_batched_tokens = std::numeric_limits<size_t>::max();
    scheduler_config.enable_prefix_caching = false;
    scheduler_config.cache_interval_multiplier = 0;

    auto orchestrator = CacheOrchestrator::create(context.request, scheduler_config, get_available_memory);

    ASSERT_EQ(scheduler_config.num_kv_blocks, 64);
    EXPECT_EQ(scheduler_config.num_linear_attention_blocks, 1);
    EXPECT_EQ(orchestrator->get_block_manager(CacheType::KV_CACHE).get_total_block_count(), 64);
    EXPECT_EQ(orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE).get_total_block_count(), 1);
}

TEST(TestScheduler, hybrid_create_explicit_kv_blocks_derives_fixed_linear_attention_capacity_from_max_num_seqs_for_bounded_batching) {
    HybridCreateContext context = create_hybrid_create_context();
    auto get_available_memory = [](const std::string&, size_t) {
        return std::numeric_limits<size_t>::max();
    };

    SchedulerConfig scheduler_config;
    scheduler_config.num_kv_blocks = 64;
    scheduler_config.max_num_seqs = 7;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.enable_prefix_caching = false;
    scheduler_config.cache_interval_multiplier = 0;

    auto orchestrator = CacheOrchestrator::create(context.request, scheduler_config, get_available_memory);

    ASSERT_EQ(scheduler_config.num_kv_blocks, 64);
    EXPECT_EQ(scheduler_config.num_linear_attention_blocks, scheduler_config.max_num_seqs);
    EXPECT_EQ(orchestrator->get_block_manager(CacheType::KV_CACHE).get_total_block_count(), 64);
    EXPECT_EQ(orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE).get_total_block_count(),
              scheduler_config.max_num_seqs);
}

TEST(TestScheduler, hybrid_create_explicit_kv_blocks_derives_paged_linear_attention_capacity_from_token_target) {
    HybridCreateContext context = create_hybrid_create_context();
    auto get_available_memory = [](const std::string&, size_t) {
        return std::numeric_limits<size_t>::max();
    };

    SchedulerConfig scheduler_config;
    scheduler_config.num_kv_blocks = 10;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.cache_interval_multiplier = 1;

    auto orchestrator = CacheOrchestrator::create(context.request, scheduler_config, get_available_memory);

    const size_t expected_token_capacity = scheduler_config.num_kv_blocks * context.kv_block_size;
    const size_t cache_interval = scheduler_config.get_cache_interval(context.kv_block_size);
    const size_t expected_la_blocks = (expected_token_capacity + cache_interval - 1) / cache_interval;

    ASSERT_EQ(scheduler_config.num_kv_blocks, 10);
    EXPECT_EQ(scheduler_config.num_linear_attention_blocks, expected_la_blocks);
    EXPECT_EQ(orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE).get_total_block_count(),
              expected_la_blocks);
}

TEST(TestScheduler, hybrid_create_prefix_linear_attention_explicit_ceiling_bounds_every_growth_path) {
    HybridCreateContext context = create_hybrid_create_context();
    const auto get_available_memory = [](const std::string&, size_t) {
        return std::numeric_limits<size_t>::max();
    };
    constexpr size_t budget = 4;
    SchedulerConfig config;
    config.num_kv_blocks = 64;
    config.num_linear_attention_blocks = budget;
    config.enable_prefix_caching = true;
    config.cache_interval_multiplier = 1;
    auto orchestrator = CacheOrchestrator::create(context.request, config, get_available_memory);
    auto& manager = orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE);

    ASSERT_EQ(config.num_linear_attention_blocks, budget);
    ASSERT_EQ(manager.get_max_total_block_count(), budget);
    EXPECT_FALSE(manager.can_increase_block_count_to(budget + 1));
    EXPECT_FALSE(manager.increase_block_count_up_to(budget + 1));
    EXPECT_FALSE(manager.grow_capacity_by_tokens(context.kv_block_size * 16));
    manager.ensure_sequence_token_capacity({{context.kv_block_size * 16, 0}});
    EXPECT_THROW(manager.increase_block_count(budget + 1), ov::Exception);
    EXPECT_EQ(manager.get_total_block_count(), budget);
    EXPECT_EQ(manager.num_free_blocks(), budget);
    EXPECT_EQ(orchestrator->get_block_manager(CacheType::KV_CACHE).get_total_block_count(), 64u);
}

TEST(TestScheduler, hybrid_prefix_linear_attention_ceiling_defers_without_unrelated_kv_growth) {
    for (const bool dynamic_split_fuse : {false, true}) {
        SCOPED_TRACE(dynamic_split_fuse);
        HybridCreateContext context = create_hybrid_create_context();
        const auto get_available_memory = [](const std::string&, size_t) {
            return std::numeric_limits<size_t>::max();
        };
        SchedulerConfig config;
        config.num_linear_attention_blocks = 1;
        config.enable_prefix_caching = true;
        config.dynamic_split_fuse = dynamic_split_fuse;
        config.cache_interval_multiplier = 1;
        config.max_num_batched_tokens = context.kv_block_size;
        config.max_num_seqs = 2;
        auto orchestrator = CacheOrchestrator::create(context.request, config, get_available_memory);
        ContinuousBatchingScheduler scheduler(orchestrator, config);
        auto& la_manager = orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE);
        auto& kv_manager = orchestrator->get_block_manager(CacheType::KV_CACHE);
        TokenIds producer_tokens(context.kv_block_size, 1);
        auto producer = std::make_shared<SequenceGroup>(0, producer_tokens, utils::get_greedy_config());
        const auto producer_sequence = producer->get_sequences().front();
        const uint64_t producer_id = producer_sequence->get_id();
        std::vector<SequenceGroup::Ptr> requests{producer};
        const auto producer_output = scheduler.schedule(requests);
        ASSERT_EQ(producer_output.m_total_num_scheduled_tokens, producer_tokens.size());
        producer->finish_iteration();
        scheduler.publish_completed_blocks(producer_sequence, 0, producer_tokens.size());
        const auto published = la_manager.get_block_table(producer_id, 0).front();
        const auto published_hash = published->get_hash();
        const size_t references_before = published->get_references_count();
        const size_t kv_blocks_before = kv_manager.get_total_block_count();
        auto consumer = std::make_shared<SequenceGroup>(
            1, TokenIds(context.kv_block_size, 2), utils::get_greedy_config());
        const uint64_t consumer_id = consumer->get_sequences().front()->get_id();
        requests = {consumer};

        const auto deferred = scheduler.schedule(requests);
        EXPECT_EQ(deferred.m_total_num_scheduled_tokens, 0u);
        EXPECT_EQ(consumer->get_num_processed_tokens(), 0u);
        EXPECT_EQ(consumer->get_num_scheduled_tokens(), 0u);
        EXPECT_FALSE(la_manager.has_block_table(consumer_id));
        EXPECT_EQ(la_manager.get_total_block_count(), 1u);
        EXPECT_EQ(la_manager.num_free_blocks(), 0u);
        EXPECT_EQ(kv_manager.get_total_block_count(), kv_blocks_before);
        EXPECT_EQ(published->get_references_count(), references_before);
        EXPECT_EQ(published->get_hash(), published_hash);
        EXPECT_EQ(la_manager.get_block_table(producer_id, 0).front(), published);

        scheduler.free_sequence(producer_id);
        const auto resumed = scheduler.schedule(requests);
        EXPECT_EQ(resumed.m_total_num_scheduled_tokens, consumer->get_prompt_len());
        EXPECT_EQ(la_manager.get_total_block_count(), 1u);
        EXPECT_EQ(kv_manager.get_total_block_count(), kv_blocks_before);
        scheduler.free_sequence(consumer_id);
    }
}

TEST(TestScheduler, hybrid_prefix_linear_attention_ceiling_allows_partial_prefill) {
    HybridCreateContext context = create_hybrid_create_context();
    const auto get_available_memory = [](const std::string&, size_t) {
        return std::numeric_limits<size_t>::max();
    };
    SchedulerConfig config;
    config.num_linear_attention_blocks = 1;
    config.enable_prefix_caching = true;
    config.dynamic_split_fuse = true;
    config.cache_interval_multiplier = 1;
    config.max_num_batched_tokens = 2 * context.kv_block_size;
    config.max_num_seqs = 1;
    auto orchestrator = CacheOrchestrator::create(context.request, config, get_available_memory);
    ContinuousBatchingScheduler scheduler(orchestrator, config);
    auto group = std::make_shared<SequenceGroup>(
        0, TokenIds(2 * context.kv_block_size, 1), utils::get_greedy_config());
    std::vector<SequenceGroup::Ptr> requests{group};
    const auto output = scheduler.schedule(requests);
    EXPECT_EQ(output.m_total_num_scheduled_tokens, context.kv_block_size);
    EXPECT_EQ(group->get_num_processed_tokens(), 0u);
    EXPECT_EQ(group->get_num_scheduled_tokens(), context.kv_block_size);
    EXPECT_EQ(orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE).get_total_block_count(), 1u);
    scheduler.free_sequence(group->get_sequences().front()->get_id());
}

TEST(TestScheduler, hybrid_create_cache_size_budget_reserves_fixed_linear_attention_bytes_before_kv_blocks) {
    HybridCreateContext context = create_hybrid_create_context();
    auto get_available_memory = [](const std::string&, size_t) {
        return std::numeric_limits<size_t>::max();
    };

    SchedulerConfig scheduler_config;
    scheduler_config.cache_size = 1;
    scheduler_config.max_num_seqs = 5;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.enable_prefix_caching = false;
    scheduler_config.cache_interval_multiplier = 0;

    const size_t total_budget_in_bytes = scheduler_config.cache_size * 1024ULL * 1024ULL * 1024ULL;
    const size_t reserved_la_bytes = scheduler_config.max_num_seqs * context.la_block_size_in_bytes;
    ASSERT_LT(reserved_la_bytes, total_budget_in_bytes);
    const size_t expected_kv_blocks = (total_budget_in_bytes - reserved_la_bytes) / context.kv_block_size_in_bytes;

    auto orchestrator = CacheOrchestrator::create(context.request, scheduler_config, get_available_memory);

    EXPECT_EQ(scheduler_config.num_linear_attention_blocks, scheduler_config.max_num_seqs);
    EXPECT_EQ(scheduler_config.num_kv_blocks, expected_kv_blocks);
    EXPECT_EQ(orchestrator->get_total_cache_size_in_bytes(),
              expected_kv_blocks * context.kv_block_size_in_bytes +
                  scheduler_config.num_linear_attention_blocks * context.la_block_size_in_bytes);
    EXPECT_LE(orchestrator->get_total_cache_size_in_bytes(), total_budget_in_bytes);
}

TEST(TestScheduler, hybrid_create_cache_size_budget_derives_paged_linear_attention_capacity_from_shared_token_target) {
    HybridCreateContext context = create_hybrid_create_context();
    auto get_available_memory = [](const std::string&, size_t) {
        return std::numeric_limits<size_t>::max();
    };

    SchedulerConfig scheduler_config;
    scheduler_config.cache_size = 1;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.cache_interval_multiplier = 1;

    const size_t total_budget_in_bytes = scheduler_config.cache_size * 1024ULL * 1024ULL * 1024ULL;
    const auto bytes_for_token_target = [&](size_t token_target) {
        const size_t kv_blocks = (token_target + context.kv_block_size - 1) / context.kv_block_size;
        const size_t cache_interval = scheduler_config.get_cache_interval(context.kv_block_size);
        const size_t la_blocks = (token_target + cache_interval - 1) / cache_interval;
        return kv_blocks * context.kv_block_size_in_bytes + la_blocks * context.la_block_size_in_bytes;
    };

    size_t low = 0;
    size_t high = (total_budget_in_bytes / context.kv_block_size_in_bytes) * context.kv_block_size;
    while (low < high) {
        const size_t mid = low + (high - low + 1) / 2;
        if (bytes_for_token_target(mid) <= total_budget_in_bytes) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }

    const size_t expected_token_target = low;
    const size_t expected_kv_blocks = (expected_token_target + context.kv_block_size - 1) / context.kv_block_size;
    const size_t cache_interval = scheduler_config.get_cache_interval(context.kv_block_size);
    const size_t expected_la_blocks = (expected_token_target + cache_interval - 1) / cache_interval;

    auto orchestrator = CacheOrchestrator::create(context.request, scheduler_config, get_available_memory);

    EXPECT_EQ(scheduler_config.num_kv_blocks, expected_kv_blocks);
    EXPECT_EQ(scheduler_config.num_linear_attention_blocks, expected_la_blocks);
    EXPECT_EQ(orchestrator->get_total_cache_size_in_bytes(), bytes_for_token_target(expected_token_target));
    EXPECT_LE(orchestrator->get_total_cache_size_in_bytes(), total_budget_in_bytes);
    EXPECT_GT(bytes_for_token_target(expected_token_target + 1), total_budget_in_bytes);
}

TEST(TestScheduler, hybrid_create_zero_budget_keeps_all_cache_pools_dynamic) {
    HybridCreateContext context = create_hybrid_create_context();
    auto get_available_memory = [](const std::string&, size_t) {
        return std::numeric_limits<size_t>::max();
    };

    SchedulerConfig scheduler_config;
    scheduler_config.enable_prefix_caching = false;
    scheduler_config.cache_interval_multiplier = 0;

    auto orchestrator = CacheOrchestrator::create(context.request, scheduler_config, get_available_memory);

    EXPECT_EQ(scheduler_config.num_kv_blocks, 0);
    EXPECT_EQ(scheduler_config.num_linear_attention_blocks, 0);
    EXPECT_EQ(orchestrator->get_block_manager(CacheType::KV_CACHE).get_total_block_count(), 0);
    EXPECT_EQ(orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE).get_total_block_count(), 0);
}

TEST(TestScheduler, scheduler_config_explicit_linear_attention_blocks_require_linear_attention_model) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(get_dummy_model(core, TEST_NUM_DECODER_LAYERS)).create_infer_request();
    auto get_available_memory = [](const std::string&, size_t) {
        return std::numeric_limits<size_t>::max();
    };

    SchedulerConfig scheduler_config;
    scheduler_config.num_kv_blocks = 64;
    scheduler_config.num_linear_attention_blocks = 4;
    scheduler_config.cache_interval_multiplier = 0;

    EXPECT_ANY_THROW(CacheOrchestrator::create(request, scheduler_config, get_available_memory));
}

TEST(TestScheduler, hybrid_prefix_caching_generation_finishing_interval_reuses_same_write_block) {
    // Target contract: finishing an interval writes the checkpoint in-place.
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.num_kv_blocks = 64;
    scheduler_config.num_linear_attention_blocks = 16;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.dynamic_split_fuse = true;
    scheduler_config.max_num_seqs = 4;

    std::vector<uint64_t> tokens = {0, 1, 2, 3};
    SequenceGroup::Ptr seq_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto seq_id = seq_group->get_running_sequences()[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {seq_group};

    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(init_hybrid_cache_orchestrator(scheduler_config), scheduler_config);

    // Prime cache/tables with prompt scheduling.
    std::ignore = scheduler.schedule(requests);
    for (auto& req : requests) {
        req->finish_iteration();
    }

    auto running_sequence = seq_group->get_running_sequences()[0];
    for (size_t token = tokens.size(); token < TEST_DEFAULT_CACHE_INTERVAL - 1; ++token) {
        running_sequence->append_token(token, 0.9f);
    }

    // processed=31, scheduled=1 stores the 32-token checkpoint in the current block.
    running_sequence->append_token(TEST_DEFAULT_CACHE_INTERVAL - 1, 0.9f);
    seq_group->update_processed_tokens_num(TEST_DEFAULT_CACHE_INTERVAL - 1);
    auto out = scheduler.schedule(requests);

    ASSERT_TRUE(out.has_linear_attention_paging_data(seq_id));
    ASSERT_EQ(out.get_linear_attention_paging_data(seq_id).block_indices.size(), 2);
    const auto read_idx = out.get_linear_attention_paging_data(seq_id).block_indices[0];
    const auto write_idx = out.get_linear_attention_paging_data(seq_id).block_indices[1];
    EXPECT_EQ(read_idx, write_idx);
    EXPECT_EQ(out.get_linear_attention_paging_data(seq_id).cache_interval, TEST_DEFAULT_CACHE_INTERVAL);

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, hybrid_prefix_caching_generation_after_completed_interval_switches_write_block) {
    // Target contract: after a completed interval, the next generation step reads the checkpoint
    // from the previous interval and writes to the next block.
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.num_kv_blocks = 64;
    scheduler_config.num_linear_attention_blocks = 16;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.dynamic_split_fuse = true;
    scheduler_config.max_num_seqs = 4;

    std::vector<uint64_t> tokens = {0, 1, 2, 3};
    SequenceGroup::Ptr seq_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto seq_id = seq_group->get_running_sequences()[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {seq_group};

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(orchestrator, scheduler_config);

    std::ignore = scheduler.schedule(requests);
    for (auto& req : requests) {
        req->finish_iteration();
    }

    auto running_sequence = seq_group->get_running_sequences()[0];
    for (size_t token = tokens.size(); token < TEST_DEFAULT_CACHE_INTERVAL; ++token) {
        running_sequence->append_token(token, 0.9f);
    }

    seq_group->update_processed_tokens_num(TEST_DEFAULT_CACHE_INTERVAL);
    auto out = scheduler.schedule(requests);

    ASSERT_TRUE(out.has_linear_attention_paging_data(seq_id));
    ASSERT_EQ(out.get_linear_attention_paging_data(seq_id).block_indices.size(), 2);
    const auto read_idx = out.get_linear_attention_paging_data(seq_id).block_indices[0];
    const auto write_idx = out.get_linear_attention_paging_data(seq_id).block_indices[1];
    EXPECT_NE(read_idx, write_idx);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(seq_id).size(), 2);

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, hybrid_prefix_caching_generation_inside_interval_reuses_same_write_block) {
    // Target contract: when generation does not cross interval boundary, [read, write] must use same block.
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.num_kv_blocks = 64;
    scheduler_config.num_linear_attention_blocks = 16;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.dynamic_split_fuse = true;
    scheduler_config.max_num_seqs = 4;

    std::vector<uint64_t> tokens = {0, 1, 2, 3};
    SequenceGroup::Ptr seq_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto seq_id = seq_group->get_running_sequences()[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {seq_group};

    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(init_hybrid_cache_orchestrator(scheduler_config), scheduler_config);

    // Prime cache/tables with prompt scheduling.
    std::ignore = scheduler.schedule(requests);
    for (auto& req : requests) {
        req->finish_iteration();
    }

    auto running_sequence = seq_group->get_running_sequences()[0];
    for (size_t token = tokens.size(); token < TEST_DEFAULT_CACHE_INTERVAL - 1; ++token) {
        running_sequence->append_token(token, 0.9f);
    }

    // processed=30, scheduled=1 does not cross cache_interval=32 boundary.
    seq_group->update_processed_tokens_num(TEST_DEFAULT_CACHE_INTERVAL - 2);
    auto out = scheduler.schedule(requests);

    ASSERT_TRUE(out.has_linear_attention_paging_data(seq_id));
    ASSERT_EQ(out.get_linear_attention_paging_data(seq_id).block_indices.size(), 2);
    const auto read_idx = out.get_linear_attention_paging_data(seq_id).block_indices[0];
    const auto write_idx = out.get_linear_attention_paging_data(seq_id).block_indices[1];
    EXPECT_EQ(read_idx, write_idx);
    EXPECT_EQ(out.get_linear_attention_paging_data(seq_id).cache_interval, TEST_DEFAULT_CACHE_INTERVAL);

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

struct HybridPreemptionStep {
    std::shared_ptr<CacheOrchestrator> orchestrator;
    std::vector<SequenceGroup::Ptr> requests;
    std::vector<uint64_t> scheduled_ids;
};

// Request 0 (4-token prompt) needs one more KV block on its first generate step while the KV pool is full,
// so request 1 is the only preemption victim. KV block = 4 tokens, LA cache interval = 8 tokens.
HybridPreemptionStep run_hybrid_prefix_caching_generate_step_under_kv_pressure(size_t victim_prompt_len,
                                                                               size_t num_kv_blocks,
                                                                               size_t num_linear_attention_blocks,
                                                                               const GenerationConfig& victim_config,
                                                                               bool advance_live_state = false) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.num_kv_blocks = num_kv_blocks;
    scheduler_config.num_linear_attention_blocks = num_linear_attention_blocks;
    scheduler_config.cache_interval_multiplier = 2;
    scheduler_config.enable_prefix_caching = true;
    scheduler_config.dynamic_split_fuse = true;
    scheduler_config.max_num_seqs = 4;

    std::vector<uint64_t> target_tokens = {0, 1, 2, 3};
    // Distinct token ids keep the two prompts from sharing prefix-cached blocks.
    std::vector<uint64_t> victim_tokens(victim_prompt_len);
    std::iota(victim_tokens.begin(), victim_tokens.end(), 100);
    auto target = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {target_tokens.size()}, target_tokens.data()),
        utils::get_greedy_config());
    auto victim = std::make_shared<SequenceGroup>(
        1,
        ov::Tensor(ov::element::i64, {victim_tokens.size()}, victim_tokens.data()),
        victim_config);

    HybridPreemptionStep step{init_hybrid_cache_orchestrator(scheduler_config, TEST_BLOCK_SIZE, 1, 1, true), {target, victim}, {}};
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(step.orchestrator, scheduler_config);

    auto prompt_out = scheduler.schedule(step.requests);
    EXPECT_EQ(prompt_out.m_scheduled_sequence_groups_ids.size(), 2);
    for (auto& req : step.requests) {
        req->finish_iteration();
        if (advance_live_state) {
            const auto seq_id = req->get_running_sequences().front()->get_id();
            step.orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE)
                .advance_linear_attention_live_state(seq_id, req->get_num_processed_tokens());
        }
        req->get_running_sequences()[0]->append_token(42, 0.9f);
    }

    step.scheduled_ids = scheduler.schedule(step.requests).m_scheduled_sequence_groups_ids;
    return step;
}

void free_all_sequences(CacheOrchestrator& orchestrator, const std::vector<SequenceGroup::Ptr>& requests) {
    for (const auto& req : requests) {
        for (const auto& seq : req->get_sequences()) {
            orchestrator.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, hybrid_prefix_caching_partial_preemption_rewinds_victim_to_linear_attention_checkpoint) {
    // 20-token victim holds 5 KV blocks and 3 LA blocks (checkpoints at 8 and 16, live state at 20).
    auto step = run_hybrid_prefix_caching_generate_step_under_kv_pressure(20, 6, 4, utils::get_greedy_config(), true);
    const auto& victim = step.requests[1];
    const auto victim_seq_id = victim->get_sequences()[0]->get_id();

    EXPECT_EQ(step.scheduled_ids, std::vector<uint64_t>({0}));
    // Releasing one KV block lands on token 16, which is the checkpoint held by LA block 1.
    EXPECT_EQ(victim->get_num_processed_tokens(), 16);
    EXPECT_EQ(step.orchestrator->get_kv_block_tables(victim_seq_id)[0].size(), 4);
    EXPECT_EQ(step.orchestrator->get_linear_attention_block_table(victim_seq_id).size(), 2);
    const auto& la_mgr = step.orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE);
    const auto& live_state = la_mgr.get_linear_attention_live_state(victim_seq_id);
    EXPECT_EQ(live_state.endpoint, 16);
    EXPECT_EQ(live_state.rows.front(), step.orchestrator->get_linear_attention_block_table(victim_seq_id).back());
    EXPECT_EQ(la_mgr.num_free_blocks(), 1);

    free_all_sequences(*step.orchestrator, step.requests);
}

TEST(TestScheduler, hybrid_prefix_caching_partial_preemption_counts_shared_physical_blocks) {
    SchedulerConfig config;
    config.max_num_batched_tokens = 32;
    config.num_kv_blocks = 6;
    config.num_linear_attention_blocks = 4;
    config.cache_interval_multiplier = 2;
    config.enable_prefix_caching = true;
    config.dynamic_split_fuse = true;
    config.max_num_seqs = 4;

    std::vector<uint64_t> target_tokens = {0, 1, 2, 3};
    std::vector<uint64_t> victim_tokens(20);
    std::iota(victim_tokens.begin(), victim_tokens.end(), 100);
    auto victim_config = utils::get_greedy_config();
    victim_config.do_sample = true;
    victim_config.num_return_sequences = 2;
    auto target = std::make_shared<SequenceGroup>(
        0, ov::Tensor(ov::element::i64, {target_tokens.size()}, target_tokens.data()), utils::get_greedy_config());
    auto victim = std::make_shared<SequenceGroup>(
        1, ov::Tensor(ov::element::i64, {victim_tokens.size()}, victim_tokens.data()), victim_config);
    std::vector<SequenceGroup::Ptr> requests = {target, victim};
    auto orchestrator = init_hybrid_cache_orchestrator(config);
    ContinuousBatchingScheduler scheduler(orchestrator, config);

    EXPECT_EQ(scheduler.schedule(requests).m_scheduled_sequence_groups_ids.size(), 2);
    for (const auto& request : requests) {
        request->finish_iteration();
    }

    const auto parent = victim->get_running_sequences().front();
    const auto child = victim->fork_sequence(parent);
    scheduler.fork_sequence(parent->get_id(), child->get_id());
    target->schedule_tokens(8);

    ASSERT_TRUE(orchestrator->can_partially_preempt(victim, target));
    EXPECT_EQ(orchestrator->free_group_partially_for_target(victim, target), 12);
    EXPECT_EQ(orchestrator->get_kv_block_tables(parent->get_id())[0].size(), 2);
    EXPECT_EQ(orchestrator->get_kv_block_tables(child->get_id())[0].size(), 2);
    EXPECT_EQ(orchestrator->get_linear_attention_block_table(parent->get_id()).size(), 1);
    EXPECT_EQ(orchestrator->num_free_blocks(), 2);

    target->clear_scheduled_tokens();
    free_all_sequences(*orchestrator, requests);
}

TEST(TestScheduler, hybrid_prefix_caching_preemption_rejects_inexact_restored_checkpoint) {
    SchedulerConfig config;
    config.num_kv_blocks = 5;
    config.num_linear_attention_blocks = 16;
    config.cache_interval_multiplier = 1;
    config.enable_prefix_caching = true;
    config.dynamic_split_fuse = true;
    config.max_num_batched_tokens = 32;
    config.max_num_seqs = 4;

    auto orchestrator = init_hybrid_cache_orchestrator(config);
    auto& kv_mgr = orchestrator->get_block_manager(CacheType::KV_CACHE);
    auto& la_mgr = orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE);

    std::vector<uint64_t> target_tokens = {0, 1, 2, 3};
    std::vector<uint64_t> victim_tokens(16);
    std::iota(victim_tokens.begin(), victim_tokens.end(), 100);
    auto target = std::make_shared<SequenceGroup>(
        0, ov::Tensor(ov::element::i64, {target_tokens.size()}, target_tokens.data()), utils::get_greedy_config());
    auto victim = std::make_shared<SequenceGroup>(
        1, ov::Tensor(ov::element::i64, {victim_tokens.size()}, victim_tokens.data()), utils::get_greedy_config());

    target->schedule_tokens(target_tokens.size());
    kv_mgr.append_slots(target);
    la_mgr.append_slots(target);
    target->finish_iteration();
    victim->schedule_tokens(victim_tokens.size());
    kv_mgr.append_slots(victim);
    victim->finish_iteration();

    std::vector<uint64_t> partial_tokens(victim_tokens.begin(), victim_tokens.begin() + 7);
    auto partial_producer = std::make_shared<SequenceGroup>(
        2, ov::Tensor(ov::element::i64, {partial_tokens.size()}, partial_tokens.data()), utils::get_greedy_config());
    partial_producer->schedule_tokens(partial_tokens.size());
    la_mgr.append_slots(partial_producer);
    partial_producer->finish_iteration();
    la_mgr.free_sequence(partial_producer->get_running_sequences().front()->get_id());

    auto full_producer = std::make_shared<SequenceGroup>(
        3, ov::Tensor(ov::element::i64, {victim_tokens.size()}, victim_tokens.data()), utils::get_greedy_config());
    full_producer->schedule_tokens(victim_tokens.size());
    la_mgr.append_slots(full_producer);
    full_producer->finish_iteration();
    la_mgr.free_sequence(full_producer->get_running_sequences().front()->get_id());

    BlockManager::PrefixRestorePlan plan;
    plan.block_content_lengths = {7, 12, 16};
    plan.cache_token_position = 16;
    plan.processed_tokens = 16;
    plan.logical_block_start = 1;
    ASSERT_TRUE(la_mgr.restore_cached_blocks(victim, plan));
    target->schedule_tokens(8);

    const auto victim_seq_id = victim->get_running_sequences().front()->get_id();
    EXPECT_EQ(la_mgr.get_earliest_complete_checkpoint(victim_seq_id), 12);
    EXPECT_FALSE(orchestrator->can_partially_preempt(victim, target));

    target->clear_scheduled_tokens();
    free_all_sequences(*orchestrator, {target, victim});
}

TEST(TestScheduler, hybrid_prefix_caching_partial_preemption_requires_sufficient_checkpoint) {
    SchedulerConfig config;
    config.max_num_batched_tokens = 32;
    config.num_kv_blocks = 4;
    config.num_linear_attention_blocks = 3;
    config.cache_interval_multiplier = 2;
    config.enable_prefix_caching = true;
    config.dynamic_split_fuse = true;
    config.max_num_seqs = 4;

    std::vector<uint64_t> target_tokens = {0, 1, 2, 3};
    std::vector<uint64_t> victim_tokens(12);
    std::iota(victim_tokens.begin(), victim_tokens.end(), 100);
    auto victim_config = utils::get_greedy_config();
    victim_config.do_sample = true;
    victim_config.num_return_sequences = 2;
    auto target = std::make_shared<SequenceGroup>(
        0, ov::Tensor(ov::element::i64, {target_tokens.size()}, target_tokens.data()), utils::get_greedy_config());
    auto victim = std::make_shared<SequenceGroup>(
        1, ov::Tensor(ov::element::i64, {victim_tokens.size()}, victim_tokens.data()), victim_config);
    std::vector<SequenceGroup::Ptr> requests = {target, victim};
    auto orchestrator = init_hybrid_cache_orchestrator(config);
    ContinuousBatchingScheduler scheduler(orchestrator, config);

    EXPECT_EQ(scheduler.schedule(requests).m_scheduled_sequence_groups_ids.size(), 2);
    for (const auto& request : requests) {
        request->finish_iteration();
    }
    const auto parent = victim->get_running_sequences().front();
    const auto child = victim->fork_sequence(parent);
    scheduler.fork_sequence(parent->get_id(), child->get_id());
    target->schedule_tokens(8);

    EXPECT_FALSE(orchestrator->can_partially_preempt(victim, target));
    EXPECT_EQ(victim->get_num_processed_tokens(), 12);
    EXPECT_EQ(orchestrator->get_kv_block_tables(parent->get_id())[0].size(), 3);

    target->clear_scheduled_tokens();
    free_all_sequences(*orchestrator, requests);
}

TEST(TestScheduler, hybrid_prefix_caching_partial_preemption_skips_blocks_held_by_other_request) {
    SchedulerConfig config;
    config.max_num_batched_tokens = 32;
    config.num_kv_blocks = 6;
    config.num_linear_attention_blocks = 4;
    config.cache_interval_multiplier = 2;
    config.enable_prefix_caching = true;
    config.dynamic_split_fuse = true;
    config.max_num_seqs = 4;

    std::vector<uint64_t> target_tokens = {0, 1, 2, 3};
    std::vector<uint64_t> victim_tokens(20);
    std::iota(victim_tokens.begin(), victim_tokens.end(), 100);
    auto victim_config = utils::get_greedy_config();
    victim_config.do_sample = true;
    victim_config.num_return_sequences = 2;
    auto target = std::make_shared<SequenceGroup>(
        0, ov::Tensor(ov::element::i64, {target_tokens.size()}, target_tokens.data()), utils::get_greedy_config());
    auto victim = std::make_shared<SequenceGroup>(
        1, ov::Tensor(ov::element::i64, {victim_tokens.size()}, victim_tokens.data()), victim_config);
    auto other = std::make_shared<SequenceGroup>(
        2, ov::Tensor(ov::element::i64, {target_tokens.size()}, target_tokens.data()), utils::get_greedy_config());
    std::vector<SequenceGroup::Ptr> requests = {target, victim};
    auto orchestrator = init_hybrid_cache_orchestrator(config);
    ContinuousBatchingScheduler scheduler(orchestrator, config);

    EXPECT_EQ(scheduler.schedule(requests).m_scheduled_sequence_groups_ids.size(), 2);
    for (const auto& request : requests) {
        request->finish_iteration();
    }
    const auto parent = victim->get_running_sequences().front();
    const auto child = victim->fork_sequence(parent);
    scheduler.fork_sequence(parent->get_id(), child->get_id());
    scheduler.fork_sequence(parent->get_id(), other->get_running_sequences().front()->get_id());
    target->schedule_tokens(8);

    EXPECT_FALSE(orchestrator->can_partially_preempt(victim, target));
    target->clear_scheduled_tokens();
    free_all_sequences(*orchestrator, requests);
    free_all_sequences(*orchestrator, {other});
}

TEST(TestScheduler, hybrid_prefix_caching_victim_before_first_checkpoint_is_fully_preempted) {
    // Mirrors model_server#4428: a 6-token victim has no completed LA checkpoint, so it cannot resume mid-sequence.
    auto step = run_hybrid_prefix_caching_generate_step_under_kv_pressure(6, 3, 2, utils::get_greedy_config());
    const auto& victim = step.requests[1];

    EXPECT_EQ(step.scheduled_ids, std::vector<uint64_t>({0}));
    EXPECT_EQ(victim->get_num_processed_tokens(), 0);
    EXPECT_FALSE(step.orchestrator->has_block_table(victim->get_sequences()[0]->get_id()));

    free_all_sequences(*step.orchestrator, step.requests);
}

TEST(TestScheduler, hybrid_prefix_caching_beam_search_victim_is_fully_preempted) {
    auto step = run_hybrid_prefix_caching_generate_step_under_kv_pressure(20, 6, 4, utils::get_beam_search_config());
    const auto& victim = step.requests[1];

    EXPECT_EQ(step.scheduled_ids, std::vector<uint64_t>({0}));
    EXPECT_EQ(victim->get_num_processed_tokens(), 0);
    for (const auto& seq : victim->get_sequences()) {
        EXPECT_FALSE(step.orchestrator->has_block_table(seq->get_id()));
    }

    free_all_sequences(*step.orchestrator, step.requests);
}

SchedulerConfig get_scheduler_config(size_t max_num_batched_tokens,
                                     size_t num_kv_blocks,
                                     bool dynamic_split_fuse,
                                     size_t max_num_seqs,
                                     std::optional<ov::genai::CacheEvictionConfig> cache_eviction_config = std::nullopt) {
    auto retval = SchedulerConfig();
    retval.max_num_batched_tokens = max_num_batched_tokens;
    retval.num_kv_blocks = num_kv_blocks;
    retval.dynamic_split_fuse = dynamic_split_fuse;
    retval.max_num_seqs = max_num_seqs;
    retval.use_cache_eviction = false;
    if (cache_eviction_config.has_value()) {
        retval.cache_eviction_config = cache_eviction_config.value();
    }
    return retval;
}

const ov::genai::CacheEvictionConfig LONG_EVICTION_CONFIG = ov::genai::CacheEvictionConfig(32, 32, 128, ov::genai::AggregationMode::NORM_SUM);


using AppendSlotsSchedulerTest = ::testing::TestWithParam<SchedulerConfig>;
const std::vector<SchedulerConfig> APPEND_SLOTS_TEST_CASES = {
        get_scheduler_config(32, 5, false, 5),
        get_scheduler_config(32, 5, true, 5),
};

TEST_P(AppendSlotsSchedulerTest, test_append_slots_considers_all_sequences) {
    auto scheduler_config = GetParam();
    std::vector<uint64_t> tokens = {0,1,2,3,4,5,6,7};
    SequenceGroup::Ptr sequence_group1 = std::make_shared<SequenceGroup>(0, ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                            utils::get_greedy_config());
    auto idx0 = (*sequence_group1)[0]->get_id();
    SequenceGroup::Ptr sequence_group2 = std::make_shared<SequenceGroup>(1, ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                            utils::get_greedy_config());
    auto idx1 = (*sequence_group2)[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {sequence_group1, sequence_group2};

    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(init_cache_orchestrator(scheduler_config), scheduler_config);
    auto out1 = scheduler.schedule(requests);

    std::vector<uint64_t> ref_ids = {0, 1};
    EXPECT_EQ(out1.m_scheduled_sequence_groups_ids, ref_ids);
    EXPECT_EQ(out1.get_kv_block_tables(idx0)[0].size(), 2);
    EXPECT_EQ(out1.get_kv_block_tables(idx1)[0].size(), 2);
    EXPECT_FALSE(out1.get_kv_block_tables(idx0)[0][0]->is_free());
    EXPECT_EQ(out1.get_kv_block_tables(idx0)[0][0]->get_index(), 0);
    EXPECT_FALSE(out1.get_kv_block_tables(idx0)[0][1]->is_free());
    EXPECT_EQ(out1.get_kv_block_tables(idx0)[0][1]->get_index(), 1);
    EXPECT_FALSE(out1.get_kv_block_tables(idx1)[0][0]->is_free());
    EXPECT_EQ(out1.get_kv_block_tables(idx1)[0][0]->get_index(), 2);
    EXPECT_FALSE(out1.get_kv_block_tables(idx1)[0][1]->is_free());
    EXPECT_EQ(out1.get_kv_block_tables(idx1)[0][1]->get_index(), 3);
    EXPECT_EQ(out1.m_total_num_scheduled_tokens, tokens.size() * 2);
    EXPECT_EQ(out1.is_prompt, !scheduler_config.dynamic_split_fuse);
    for (auto seq: requests) {
        std::vector<Sequence::Ptr> running_sequences = seq->get_running_sequences();
        // prompt phase
        seq->finish_iteration();
    }

    // at this point we used 4/5 KV blocks. Both sequences require new KV block, but we have space for only one.
    auto out2 = scheduler.schedule(requests);

    // 1-st sequence now should use 3 kv-blocks
    EXPECT_EQ(out2.get_kv_block_tables(idx0)[0].size(), 3);
    EXPECT_FALSE(out2.get_kv_block_tables(idx0)[0][0]->is_free());
    EXPECT_EQ(out2.get_kv_block_tables(idx0)[0][0]->get_index(), 0);
    EXPECT_FALSE(out2.get_kv_block_tables(idx0)[0][1]->is_free());
    EXPECT_EQ(out2.get_kv_block_tables(idx0)[0][1]->get_index(), 1);
    EXPECT_FALSE(out2.get_kv_block_tables(idx0)[0][2]->is_free());
    EXPECT_EQ(out2.get_kv_block_tables(idx0)[0][2]->get_index(), 4);

    // 1 token was scheduled for generate phase
    EXPECT_EQ(out2.m_total_num_scheduled_tokens, 1);

    EXPECT_FALSE(out2.is_prompt);

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

INSTANTIATE_TEST_SUITE_P(VariousSchedulerConfigs, AppendSlotsSchedulerTest,
                         ::testing::ValuesIn(APPEND_SLOTS_TEST_CASES));

using PartialPreemptionSchedulerTest = ::testing::TestWithParam<SchedulerConfig>;
const std::vector<SchedulerConfig> PARTIAL_PREEMPTION_TEST_CASES = {
        get_scheduler_config(32, 6, false, 5),
        get_scheduler_config(32, 6, true, 5),

        // Cache eviction should not impact preemption for cache eviction's max_cache_size larger than the sequence lengths at preemption time
        get_scheduler_config(32, 6, false, 5, LONG_EVICTION_CONFIG),
        get_scheduler_config(32, 6, true, 5, LONG_EVICTION_CONFIG)
};

TEST_P(PartialPreemptionSchedulerTest, test_partial_preemption) {
    auto scheduler_config = GetParam();
    std::vector<uint64_t> tokens1 = {0,1,2,3,4,5,6,7,8,9,10};
    SequenceGroup::Ptr sequence_group1 = std::make_shared<SequenceGroup>(0, ov::Tensor(ov::element::i64, {tokens1.size()}, tokens1.data()),
                                                                            utils::get_greedy_config());
    std::vector<uint64_t> tokens2 = {0,1,2,3,4,5,6,7};
    auto idx0 = (*sequence_group1)[0]->get_id();
    SequenceGroup::Ptr sequence_group2 = std::make_shared<SequenceGroup>(1, ov::Tensor(ov::element::i64, {tokens2.size()}, tokens2.data()),
                                                                            utils::get_greedy_config());
    auto idx1 = (*sequence_group2)[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {sequence_group1, sequence_group2};


    // schedule 2 sequence groups that use 5 kv blocks
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(init_cache_orchestrator(scheduler_config), scheduler_config);
    auto out0 = scheduler.schedule(requests);

    for (auto seq: requests) {
        std::vector<Sequence::Ptr> running_sequences = seq->get_running_sequences();
        // prompt phase
        seq->finish_iteration();
    }


    // schedule generate, all 6 kv blocks are used.
    auto out1 = scheduler.schedule(requests);

    for (auto seq: requests) {
        std::vector<Sequence::Ptr> running_sequences = seq->get_running_sequences();
        // generate phase
        running_sequences[0]->append_token(16, 0.9);
        seq->finish_iteration();
    }

    // sequence_group2 should be partially preempted
    auto out2 = scheduler.schedule(requests);

    std::vector<uint64_t> ref_ids = {0};
    EXPECT_EQ(out2.m_scheduled_sequence_groups_ids, ref_ids);
    auto block_table1 = scheduler.get_kv_block_tables(*(*sequence_group1)[0])[0];
    auto block_table2 = scheduler.get_kv_block_tables(*(*sequence_group2)[0])[0];
    EXPECT_EQ(block_table1.size(), 4);
    EXPECT_EQ(block_table1[0]->get_index(), 0);
    EXPECT_EQ(block_table1[1]->get_index(), 1);
    EXPECT_EQ(block_table1[2]->get_index(), 2);
    EXPECT_EQ(block_table1[3]->get_index(), 5);
    EXPECT_EQ(block_table2.size(), 2);
    EXPECT_EQ(block_table2[0]->get_index(), 3);
    EXPECT_EQ(block_table2[1]->get_index(), 4);

    EXPECT_EQ(out2.m_total_num_scheduled_tokens, 1);
    EXPECT_EQ(out2.get_kv_block_tables(idx0)[0][0]->get_index(), 0);
    EXPECT_EQ(out2.get_kv_block_tables(idx0)[0][1]->get_index(), 1);
    EXPECT_EQ(out2.get_kv_block_tables(idx0)[0][2]->get_index(), 2);
    EXPECT_EQ(out2.get_kv_block_tables(idx0)[0][3]->get_index(), 5);

    // finish first sequence
    requests[0]->get_running_sequences()[0]->set_status(SequenceStatus::FINISHED);
    scheduler.free_sequence(idx0);
    clear_finished_sequences(requests);
    // KV blocks 0,1,2,5 are free now

    // sequence_group2 should be scheduled
    auto out3 = scheduler.schedule(requests);

    // last token should be recomputed
    EXPECT_EQ(out3.m_total_num_scheduled_tokens, 1);
    EXPECT_EQ(out3.get_kv_block_tables(idx1)[0][0]->get_index(), 3);
    EXPECT_EQ(out3.get_kv_block_tables(idx1)[0][1]->get_index(), 4);
    EXPECT_EQ(out3.get_kv_block_tables(idx1)[0][2]->get_index(), 0);

    block_table2 = scheduler.get_kv_block_tables(*(*sequence_group2)[0])[0];
    EXPECT_EQ(block_table2.size(), 3);
    EXPECT_EQ(block_table2[0]->get_index(), 3);
    EXPECT_EQ(block_table2[1]->get_index(), 4);
    EXPECT_EQ(block_table2[2]->get_index(), 0);

    EXPECT_FALSE(scheduler.has_block_table(idx0));

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, ActiveScratchLeaseDefersCachePressureWithoutPreemptingVictim) {
    SchedulerConfig scheduler_config = get_scheduler_config(32, 6, false, 5);
    scheduler_config.num_linear_attention_blocks = 4;
    scheduler_config.cache_interval_multiplier = 1;

    std::vector<uint64_t> victim_tokens = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<uint64_t> target_tokens = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    auto target = std::make_shared<SequenceGroup>(0,
        ov::Tensor(ov::element::i64, {target_tokens.size()}, target_tokens.data()),
        utils::get_greedy_config());
    auto victim = std::make_shared<SequenceGroup>(1,
        ov::Tensor(ov::element::i64, {victim_tokens.size()}, victim_tokens.data()),
        utils::get_greedy_config());
    std::vector<SequenceGroup::Ptr> requests = {target, victim};

    auto orchestrator = init_hybrid_cache_orchestrator(scheduler_config);
    ContinuousBatchingScheduler scheduler(orchestrator, scheduler_config);
    ContinuousBatchingScheduler::Output prompt_output = scheduler.schedule(requests);
    for (const auto& sequence_group : requests) {
        sequence_group->finish_iteration();
    }
    ContinuousBatchingScheduler::Output generation_output = scheduler.schedule(requests);
    for (const auto& sequence_group : requests) {
        sequence_group->get_running_sequences().front()->append_token(16, 0.9f);
        sequence_group->finish_iteration();
    }

    const uint64_t victim_id = victim->get_running_sequences().front()->get_id();
    const auto victim_table_before = scheduler.get_kv_block_tables(*victim->get_running_sequences().front());
    const size_t victim_processed_before = victim->get_num_processed_tokens();
    const size_t free_before = orchestrator->get_block_manager(CacheType::KV_CACHE).num_free_blocks();
    ContinuousBatchingScheduler::Output lease_owner;
    lease_owner.m_linear_attention_scratch_leases.emplace(
        victim_id,
        std::make_unique<CacheOrchestrator::LinearAttentionScratchLease>(
            orchestrator->prepare_linear_attention_scratch(victim_id, 1)));
    victim->set_num_validated_tokens(1);

    ContinuousBatchingScheduler::Output pressured_output;
    ASSERT_NO_THROW(pressured_output = scheduler.schedule(requests));
    EXPECT_EQ(pressured_output.m_total_num_scheduled_tokens, 0u);
    EXPECT_TRUE(pressured_output.m_scheduled_sequence_groups_ids.empty());
    EXPECT_EQ(target->get_num_scheduled_tokens(), 0u);
    EXPECT_EQ(victim->get_num_scheduled_tokens(), 0u);
    EXPECT_EQ(victim->get_num_processed_tokens(), victim_processed_before);
    EXPECT_EQ(scheduler.get_kv_block_tables(*victim->get_running_sequences().front()), victim_table_before);
    EXPECT_EQ(orchestrator->get_block_manager(CacheType::KV_CACHE).num_free_blocks(), free_before);
    EXPECT_TRUE(orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE).has_temporary_blocks(victim_id));

    lease_owner.m_linear_attention_scratch_leases.clear();
    for (const auto& sequence_group : requests) {
        scheduler.free_sequence(sequence_group->get_running_sequences().front()->get_id());
    }
}

INSTANTIATE_TEST_SUITE_P(VariousSchedulerConfigs, PartialPreemptionSchedulerTest ,
                         ::testing::ValuesIn(PARTIAL_PREEMPTION_TEST_CASES));

TEST(TestScheduler, test_partial_preemption_beam_search) {
    std::array<SchedulerConfig, 2> configs = {SchedulerConfig(), SchedulerConfig()};
    configs.at(0).num_kv_blocks = 10;
    configs.at(0).dynamic_split_fuse = false;
    configs.at(1).num_kv_blocks = 10;
    configs.at(1).dynamic_split_fuse = true;
    for (auto scheduler_config: configs) {
        std::vector<uint64_t> tokens = {0,1,2,3};
        int64_t token = 4;

        // create beam search group
        SequenceGroup::Ptr sequence_group = std::make_shared<SequenceGroup>(0, ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                                utils::get_beam_search_config());
        std::vector<SequenceGroup::Ptr> requests = {sequence_group};
        EXPECT_NO_THROW(requests[0]->get_running_sequences()[0]->get_sequence_group_ptr());

        ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(init_cache_orchestrator(scheduler_config), scheduler_config);
        auto out = scheduler.schedule(requests);
        for (auto sequence: sequence_group->get_not_finished_sequences()) {
            sequence->append_token(token, 0.7);
        }
        sequence_group->finish_iteration();

        // make 2 forked sequence
        auto sequence_to_fork = sequence_group->get_running_sequences()[0];
        for (size_t i = 0; i < 2; ++i) {
            const auto forked_sequence = sequence_group->fork_sequence(sequence_to_fork);
            scheduler.fork_sequence(sequence_to_fork->get_id(), forked_sequence->get_id());
        }
        size_t num_scheduled_tokens = 4;

        // generate 4 tokens
        for (size_t i = 0; i < num_scheduled_tokens; i++) {
            scheduler.schedule(requests);
            for (auto sequence: sequence_group->get_not_finished_sequences()) {
                token += 3;
                sequence->append_token(token, 0.5);
            }
            sequence_group->finish_iteration();
        }
        // currently sequence occupies 4 blocks (1 shared, 3 not shared)

        // make another 2 forked sequence
        for (size_t i = 0; i < 2; ++i) {
            const auto forked_sequence = sequence_group->fork_sequence(sequence_to_fork);
            scheduler.fork_sequence(sequence_to_fork->get_id(), forked_sequence->get_id());
        }

        // generate 4 tokens
        for (size_t i = 0; i < num_scheduled_tokens; i++) {
            scheduler.schedule(requests);
            for (auto sequence: sequence_group->get_not_finished_sequences()) {
                token += 3;
                sequence->append_token(token, 0.5);
            }
            sequence_group->finish_iteration();
        }
        // currently sequence occupies 9 blocks (4 blocks previously created + 5 blocks for each sequence)

        // create group, which requires 1 block
        SequenceGroup::Ptr sequence_group_greedy = std::make_shared<SequenceGroup>(0, ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                                utils::get_greedy_config());

        // set greedy group at the beginning of list to make it higher priority
        std::vector<SequenceGroup::Ptr> new_requests = {sequence_group_greedy, sequence_group};

        // process prompt of greedy group, at this point all blocks are used
        scheduler.schedule(new_requests);
        sequence_group_greedy->get_sequences()[0]->append_token(token, 0.8);
        sequence_group_greedy->finish_iteration();

        EXPECT_EQ(sequence_group->get_num_processed_tokens(), 12);
        EXPECT_EQ(sequence_group->get_context_len(), 12);

        // beam search group should be partially preempted and 5 blocks should be released
        out = scheduler.schedule(new_requests);
        sequence_group_greedy->get_sequences()[0]->append_token(token, 0.5);
        sequence_group_greedy->finish_iteration();

        EXPECT_EQ(sequence_group->get_num_processed_tokens(), 8);
        auto seqs = sequence_group->get_sequences();
        EXPECT_EQ(scheduler.get_kv_block_tables(*seqs[0])[0].size(), 2);
        EXPECT_EQ(scheduler.get_kv_block_tables(*seqs[1])[0].size(), 2);
        EXPECT_EQ(scheduler.get_kv_block_tables(*seqs[2])[0].size(), 2);
        EXPECT_EQ(scheduler.get_kv_block_tables(*seqs[3])[0].size(), 2);
        EXPECT_EQ(scheduler.get_kv_block_tables(*seqs[4])[0].size(), 2);

        // append another 20 tokens to greedy group, this should result in usage of all free blocks and
        // another partial preemption of beam search group
        for (size_t i = 0; i < 20; i++) {
            out = scheduler.schedule(new_requests);
            sequence_group_greedy->get_sequences()[0]->append_token(token, 0.5);
            sequence_group_greedy->finish_iteration();
        }

        EXPECT_EQ(sequence_group->get_num_processed_tokens(), 4);
        seqs = sequence_group->get_sequences();
        EXPECT_EQ(scheduler.get_kv_block_tables(*seqs[0])[0].size(), 1);
        EXPECT_EQ(scheduler.get_kv_block_tables(*seqs[1])[0].size(), 1);
        EXPECT_EQ(scheduler.get_kv_block_tables(*seqs[2])[0].size(), 1);
        EXPECT_EQ(scheduler.get_kv_block_tables(*seqs[3])[0].size(), 1);
        EXPECT_EQ(scheduler.get_kv_block_tables(*seqs[4])[0].size(), 1);

        for (auto& req : new_requests) {
            for (auto& seq : req->get_sequences()) {
                scheduler.free_sequence(seq->get_id());
            }
        }
    }
}

TEST(TestScheduler, test_partially_preempted_prompt) {
    std::array<SchedulerConfig, 2> configs = {SchedulerConfig(), SchedulerConfig()};
    configs.at(0).max_num_batched_tokens = 32;
    configs.at(0).num_kv_blocks = 6;
    configs.at(0).dynamic_split_fuse = false;
    configs.at(0).max_num_seqs = 5;
    configs.at(1).max_num_batched_tokens = 32;
    configs.at(1).num_kv_blocks = 6;
    configs.at(1).dynamic_split_fuse = true;
    configs.at(1).max_num_seqs = 5;
    for (auto scheduler_config: configs) {
        std::vector<uint64_t> tokens = {0,1,2,3,4,5,6,7,8,9,10,11};
        SequenceGroup::Ptr sequence_group1 = std::make_shared<SequenceGroup>(0, ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                                utils::get_greedy_config());
        auto idx0 = (*sequence_group1)[0]->get_id();
        SequenceGroup::Ptr sequence_group2 = std::make_shared<SequenceGroup>(1, ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                                utils::get_greedy_config());
        auto idx1 = (*sequence_group2)[0]->get_id();
        std::vector<SequenceGroup::Ptr> requests = {sequence_group1, sequence_group2};

        // schedule 2 sequence groups that use all available 2*3 kv blocks, we used all available kv-blocks.
        ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(init_cache_orchestrator(scheduler_config), scheduler_config);
        auto out1 = scheduler.schedule(requests);

        for (auto seq: requests) {
            std::vector<Sequence::Ptr> running_sequences = seq->get_running_sequences();
            // prompt phase
            seq->finish_iteration();
        }

        // sequence_group2 should be fully preempted
        auto out2 = scheduler.schedule(requests);

        // check that sequence_group1 has one more allocated block
        auto block_tables_for_all_layers = scheduler.get_kv_block_tables(*(*sequence_group1)[0]);
        auto block_table1 = block_tables_for_all_layers[0];
        EXPECT_EQ(block_table1.size(), 4);
        EXPECT_EQ(block_table1[0]->get_index(), 0);
        EXPECT_EQ(block_table1[1]->get_index(), 1);
        EXPECT_EQ(block_table1[2]->get_index(), 2);
        EXPECT_EQ(block_table1[3]->get_index(), 5);
        EXPECT_EQ(out2.get_kv_block_tables(idx0)[0].size(), 4);
        EXPECT_EQ(out2.get_kv_block_tables(idx0)[0][0]->get_index(), 0);
        EXPECT_EQ(out2.get_kv_block_tables(idx0)[0][1]->get_index(), 1);
        EXPECT_EQ(out2.get_kv_block_tables(idx0)[0][2]->get_index(), 2);
        EXPECT_EQ(out2.get_kv_block_tables(idx0)[0][3]->get_index(), 5);

        std::vector<uint64_t> ref_ids = {0};
        EXPECT_EQ(out2.m_scheduled_sequence_groups_ids, ref_ids);
        EXPECT_EQ(out2.m_total_num_scheduled_tokens, 1);

        if (scheduler_config.dynamic_split_fuse) {
            // for dynamic_split_fuse sequence_group2 is preempted partially, part of prompt is left
            EXPECT_TRUE(scheduler.has_block_table(idx1));
            auto block_table2 = scheduler.get_kv_block_tables(*(*sequence_group2)[0])[0];
            EXPECT_EQ(block_table2.size(), 2); // full prompt requires 3 blocks, 2 are left in scheduler

        } else {
            // for vllm case sequence_group2 is fully preempted
            EXPECT_FALSE(scheduler.has_block_table(idx1));
        }

        for (auto seq: requests) {
            std::vector<Sequence::Ptr> running_sequences = seq->get_running_sequences();
            seq->finish_iteration();
        }

        // finish first sequence
        requests[0]->get_running_sequences()[0]->set_status(SequenceStatus::FINISHED);
        scheduler.free_sequence(idx0);
        clear_finished_sequences(requests);
        // KV blocks 0,1,2,5 are free now

        // sequence_group2 should be scheduled
        auto out3 = scheduler.schedule(requests);

        if (scheduler_config.dynamic_split_fuse) {
            // remaining part of prompt should be scheduled
            EXPECT_EQ(out3.m_total_num_scheduled_tokens, 4);
        }
        else {
            // prompt should be fully scheduled
            EXPECT_EQ(out3.m_total_num_scheduled_tokens, 12);
        }

        EXPECT_EQ(out3.get_kv_block_tables(idx1)[0][0]->get_index(), 3);
        EXPECT_EQ(out3.get_kv_block_tables(idx1)[0][1]->get_index(), 4);
        EXPECT_EQ(out3.get_kv_block_tables(idx1)[0][2]->get_index(), 0);

        auto block_table2 = scheduler.get_kv_block_tables(*(*sequence_group2)[0])[0];
        EXPECT_EQ(block_table2.size(), 3);
        EXPECT_EQ(block_table2[0]->get_index(), 3);
        EXPECT_EQ(block_table2[1]->get_index(), 4);
        EXPECT_EQ(block_table2[2]->get_index(), 0);

        EXPECT_FALSE(scheduler.has_block_table(idx0));

        for (auto& req : requests) {
            for (auto& seq : req->get_sequences()) {
                scheduler.free_sequence(seq->get_id());
            }
        }
    }
}

TEST(TestScheduler, prefix_caching_test) {
    std::array<SchedulerConfig, 2> configs = {SchedulerConfig(), SchedulerConfig()};
    configs.at(0).max_num_batched_tokens = 32;
    configs.at(0).num_kv_blocks = 100;
    configs.at(0).dynamic_split_fuse = false;
    configs.at(0).max_num_seqs = 5;
    configs.at(0).enable_prefix_caching = true;
    configs.at(1).max_num_batched_tokens = 32;
    configs.at(1).num_kv_blocks = 100;
    configs.at(1).dynamic_split_fuse = true;
    configs.at(1).max_num_seqs = 5;
    configs.at(1).enable_prefix_caching = true;
    for (auto scheduler_config: configs) {
        std::vector<uint64_t> prompt_tokens = {0,1,2,3,4,5,6,7};
        std::vector<uint64_t> history_tokens = {};
        // schedule prompt
        ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(init_cache_orchestrator(scheduler_config), scheduler_config);

        size_t chat_iterations = 10;

        for (size_t chat_iteration = 0; chat_iteration < chat_iterations; chat_iteration++) {
            std::vector<uint64_t> tokens = history_tokens;
            tokens.insert(tokens.end(), prompt_tokens.begin(), prompt_tokens.end());
            SequenceGroup::Ptr sequence_group = std::make_shared<SequenceGroup>(0, ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                                    utils::get_greedy_config());
            scheduler.restore_cached_blocks(sequence_group);
            std::vector<SequenceGroup::Ptr> requests = {sequence_group};

            auto out1 = scheduler.schedule(requests);
            if (chat_iteration == 0)
                EXPECT_EQ(out1.m_total_num_scheduled_tokens, prompt_tokens.size());
            else
                EXPECT_EQ(out1.m_total_num_scheduled_tokens, prompt_tokens.size() + 1);
            for (auto seq: requests) {
                std::vector<Sequence::Ptr> running_sequences = seq->get_running_sequences();
                running_sequences[0]->append_token(23, 0.7);
                seq->finish_iteration();
            }

            // schedule generate
            size_t num_generate_tokens = 10;
            for (size_t i = 0; i < num_generate_tokens; i++) {
                auto out2 = scheduler.schedule(requests);
                EXPECT_EQ(out2.m_total_num_scheduled_tokens, 1);
                for (auto seq: requests) {
                    std::vector<Sequence::Ptr> running_sequences = seq->get_running_sequences();
                    running_sequences[0]->append_token(16, 0.9);
                    seq->finish_iteration();
                }
            }

            // finish sequence
            auto sequence = requests[0]->get_running_sequences()[0];
            sequence->set_status(SequenceStatus::FINISHED);
            auto idx0 = sequence->get_id();
            scheduler.free_sequence(idx0);
            auto generated_ids = sequence->get_generated_ids();

            history_tokens.insert(history_tokens.end(), prompt_tokens.begin(), prompt_tokens.end());
            history_tokens.insert(history_tokens.end(), generated_ids.begin(), generated_ids.end());

            for (auto& seq : sequence_group->get_sequences()) {
                if (seq->get_id() == idx0) {
                    continue;
                }
                scheduler.free_sequence(seq->get_id());
            }
        }
    }

}

TEST(TestScheduler, prefix_caching_test_two_identical_sequences) {
    std::array<SchedulerConfig, 2> configs = {SchedulerConfig(), SchedulerConfig()};
    configs.at(0).num_kv_blocks = 100;
    configs.at(0).dynamic_split_fuse = false;
    configs.at(0).enable_prefix_caching = true;
    configs.at(1).num_kv_blocks = 100;
    configs.at(1).dynamic_split_fuse = true;
    configs.at(1).enable_prefix_caching = true;
    for (auto scheduler_config: configs) {
        std::vector<uint64_t> prompt_tokens = {0,1,2,3,4,5,6,7};
        std::vector<uint64_t> history_tokens = {};
        // schedule prompt
        ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(init_cache_orchestrator(scheduler_config), scheduler_config);

        size_t chat_iterations = 10;

        for (size_t chat_iteration = 0; chat_iteration < chat_iterations; chat_iteration++) {
            std::vector<uint64_t> tokens = history_tokens;
            tokens.insert(tokens.end(), prompt_tokens.begin(), prompt_tokens.end());
            SequenceGroup::Ptr sequence_group1 = std::make_shared<SequenceGroup>(0, ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                                    utils::get_greedy_config());

            SequenceGroup::Ptr sequence_group2 = std::make_shared<SequenceGroup>(0, ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                                    utils::get_greedy_config());
            std::vector<SequenceGroup::Ptr> requests = {sequence_group1, sequence_group2};
            // restore cached blocks
            for (auto request: requests) {
                scheduler.restore_cached_blocks(request);
            }

            // schedule prompt
            auto out1 = scheduler.schedule(requests);
            if (chat_iteration == 0)
                EXPECT_EQ(out1.m_total_num_scheduled_tokens, prompt_tokens.size() * 2);
            else
                EXPECT_EQ(out1.m_total_num_scheduled_tokens, (prompt_tokens.size() + 1) * 2);
            for (auto seq: requests) {
                std::vector<Sequence::Ptr> running_sequences = seq->get_running_sequences();
                running_sequences[0]->append_token(23, 0.7);
                seq->finish_iteration();
            }

            // schedule generate
            size_t num_generate_tokens = 10;
            for (size_t i = 0; i < num_generate_tokens; i++) {
                auto out2 = scheduler.schedule(requests);
                EXPECT_EQ(out2.m_total_num_scheduled_tokens, 2);
                for (auto request: requests) {
                    std::vector<Sequence::Ptr> running_sequences = request->get_running_sequences();
                    running_sequences[0]->append_token(16, 0.9);
                    request->finish_iteration();
                }
            }

            for (auto request: requests) {
                // finish sequences
                auto sequence = request->get_running_sequences()[0];
                sequence->set_status(SequenceStatus::FINISHED);
                auto idx0 = sequence->get_id();
                scheduler.free_sequence(idx0);
            }
            auto generated_ids = requests[0]->get_sequences()[0]->get_generated_ids();

            history_tokens.insert(history_tokens.end(), prompt_tokens.begin(), prompt_tokens.end());
            history_tokens.insert(history_tokens.end(), generated_ids.begin(), generated_ids.end());
        }
    }

}


TEST(TestScheduler, prefix_caching_with_max_new_tokens_equal_1) {
    std::array<SchedulerConfig, 2> configs = {SchedulerConfig(), SchedulerConfig()};
    configs.at(0).num_kv_blocks = 10;
    configs.at(0).dynamic_split_fuse = false;
    configs.at(0).enable_prefix_caching = true;
    configs.at(1).num_kv_blocks = 10;
    configs.at(1).dynamic_split_fuse = true;
    configs.at(1).enable_prefix_caching = true;
    for (auto scheduler_config: configs) {
        std::vector<uint64_t> prompt_tokens = {0,1,2,3,4,5,6,7};
        // schedule prompt
        ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(init_cache_orchestrator(scheduler_config, 32), scheduler_config);

        size_t chat_iterations = 2;

        for (size_t chat_iteration = 0; chat_iteration < chat_iterations; chat_iteration++) {
            SequenceGroup::Ptr sequence_group = std::make_shared<SequenceGroup>(0, ov::Tensor(ov::element::i64, {prompt_tokens.size()}, prompt_tokens.data()),
                                                                                    utils::get_greedy_config());

            std::vector<SequenceGroup::Ptr> requests = {sequence_group};
            // restore cached blocks
            for (auto request: requests) {
                scheduler.restore_cached_blocks(request);
            }

            // schedule prompt
            auto out1 = scheduler.schedule(requests);
            if (chat_iteration == 0)
                EXPECT_EQ(out1.m_total_num_scheduled_tokens, prompt_tokens.size());
            else
                EXPECT_EQ(out1.m_total_num_scheduled_tokens, 1);
            for (auto seq: requests) {
                std::vector<Sequence::Ptr> running_sequences = seq->get_running_sequences();
                running_sequences[0]->append_token(23, 0.7);
                seq->finish_iteration();
            }

            // In case max_new_tokens == 1 no generate phase happens

            for (auto request: requests) {
                // finish sequences
                auto sequence = request->get_running_sequences()[0];
                sequence->set_status(SequenceStatus::FINISHED);
                auto idx0 = sequence->get_id();
                scheduler.free_sequence(idx0);
            }
        }
    }

}

TEST(TestScheduler, test_partially_preempted_prompt_not_allowed) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.num_kv_blocks = 6;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 5;

    std::vector<uint64_t> tokens = {0,1,2,3,4,5,6,7,8,9,10,11};
    SequenceGroup::Ptr sequence_group1 = std::make_shared<SequenceGroup>(0, ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                            utils::get_greedy_config());
    auto idx0 = (*sequence_group1)[0]->get_id();
    SequenceGroup::Ptr sequence_group2 = std::make_shared<SequenceGroup>(1, ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                            utils::get_greedy_config());
    auto idx1 = (*sequence_group2)[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {sequence_group1, sequence_group2};

    // schedule 2 sequence groups that use all available 2*3 kv blocks, we used all available kv-blocks.
    const bool can_use_partial_preemption = false;
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(init_cache_orchestrator(scheduler_config), scheduler_config, can_use_partial_preemption);
    auto out1 = scheduler.schedule(requests);

    for (auto req : requests)
        req->finish_iteration();

    // sequence_group2 should be fully preempted
    auto out2 = scheduler.schedule(requests);

    // check that sequence_group1 has one more allocated block
    auto block_table1 = scheduler.get_kv_block_tables(*(*sequence_group1)[0]);
    ASSERT_EQ(block_table1[0].size(), 4);
    ASSERT_EQ(block_table1[0][0]->get_index(), 0);
    ASSERT_EQ(block_table1[0][1]->get_index(), 1);
    ASSERT_EQ(block_table1[0][2]->get_index(), 2);
    ASSERT_EQ(block_table1[0][3]->get_index(), 3);
    ASSERT_EQ(out2.get_kv_block_tables(idx0)[0].size(), 4);
    ASSERT_EQ(out2.get_kv_block_tables(idx0)[0][0]->get_index(), 0);
    ASSERT_EQ(out2.get_kv_block_tables(idx0)[0][1]->get_index(), 1);
    ASSERT_EQ(out2.get_kv_block_tables(idx0)[0][2]->get_index(), 2);
    ASSERT_EQ(out2.get_kv_block_tables(idx0)[0][3]->get_index(), 3);

    std::vector<uint64_t> ref_ids = {0};
    ASSERT_EQ(out2.m_scheduled_sequence_groups_ids, ref_ids);
    ASSERT_EQ(out2.m_total_num_scheduled_tokens, 1);

    // for vllm case sequence_group2 is fully preempted
    EXPECT_FALSE(scheduler.has_block_table(idx1));

    for (auto req : requests)
        req->finish_iteration();

    // finish first sequence
    requests[0]->get_running_sequences()[0]->set_status(SequenceStatus::FINISHED);
    scheduler.free_sequence(idx0);
    clear_finished_sequences(requests);

    // sequence_group2 should be scheduled
    auto out3 = scheduler.schedule(requests);

    // prompt should be fully scheduled
    ASSERT_EQ(out3.m_total_num_scheduled_tokens, 12);

    ASSERT_EQ(out3.get_kv_block_tables(idx1)[0][0]->get_index(), 4);
    ASSERT_EQ(out3.get_kv_block_tables(idx1)[0][1]->get_index(), 5);
    ASSERT_EQ(out3.get_kv_block_tables(idx1)[0][2]->get_index(), 0);

    auto block_table2 = scheduler.get_kv_block_tables(*(*sequence_group2)[0]);
    ASSERT_EQ(block_table2[0].size(), 3);
    ASSERT_EQ(block_table2[0][0]->get_index(), 4);
    ASSERT_EQ(block_table2[0][1]->get_index(), 5);
    ASSERT_EQ(block_table2[0][2]->get_index(), 0);

    EXPECT_FALSE(scheduler.has_block_table(idx0));

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            if (seq->get_id() == idx0) {
                continue;
            }
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, test_partially_preempted_prompt_not_allowed2) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.num_kv_blocks = 6;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 5;

    std::vector<uint64_t> tokens = {0,1,2,3,4,5,6,7,8,9};
    SequenceGroup::Ptr sequence_group1 = std::make_shared<SequenceGroup>(0, ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                            utils::get_greedy_config());
    auto idx0 = (*sequence_group1)[0]->get_id();
    SequenceGroup::Ptr sequence_group2 = std::make_shared<SequenceGroup>(1, ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                                            utils::get_greedy_config());
    auto idx1 = (*sequence_group2)[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {sequence_group1, sequence_group2};

    // schedule 2 sequence groups that use all available 2*3 kv blocks, we used all available kv-blocks.
    const bool can_use_partial_preemption = false;
    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(init_cache_orchestrator(scheduler_config), scheduler_config, can_use_partial_preemption);
    scheduler.schedule(requests);
    for (auto req: requests)
        req->finish_iteration();

    scheduler.schedule(requests);
    for (auto req: requests)
        req->finish_iteration();

    scheduler.schedule(requests);
    for (auto req: requests)
        req->finish_iteration();

    // sequence_group2 should be fully preempted
    scheduler.schedule(requests);
    for (auto req: requests)
        req->finish_iteration();

    auto out2 = scheduler.schedule(requests);

    // check that sequence_group1 has one more allocated block
    auto block_table1 = scheduler.get_kv_block_tables(*(*sequence_group1)[0]);
    ASSERT_EQ(block_table1[0].size(), 4);
    ASSERT_EQ(block_table1[0][0]->get_index(), 0);
    ASSERT_EQ(block_table1[0][1]->get_index(), 1);
    ASSERT_EQ(block_table1[0][2]->get_index(), 2);
    ASSERT_EQ(block_table1[0][3]->get_index(), 3);
    ASSERT_EQ(out2.get_kv_block_tables(idx0)[0].size(), 4);
    ASSERT_EQ(out2.get_kv_block_tables(idx0)[0][0]->get_index(), 0);
    ASSERT_EQ(out2.get_kv_block_tables(idx0)[0][1]->get_index(), 1);
    ASSERT_EQ(out2.get_kv_block_tables(idx0)[0][2]->get_index(), 2);
    ASSERT_EQ(out2.get_kv_block_tables(idx0)[0][3]->get_index(), 3);

    std::vector<uint64_t> ref_ids = {0};
    ASSERT_EQ(out2.m_scheduled_sequence_groups_ids, ref_ids);
    ASSERT_EQ(out2.m_total_num_scheduled_tokens, 1);

    // for vllm case sequence_group2 is fully preempted
    EXPECT_FALSE(scheduler.has_block_table(idx1));

    for (auto req: requests)
        req->finish_iteration();

    // finish first sequence
    requests[0]->get_running_sequences()[0]->set_status(SequenceStatus::FINISHED);
    scheduler.free_sequence(idx0);
    clear_finished_sequences(requests);

    // sequence_group2 should be scheduled
    auto out3 = scheduler.schedule(requests);

    // prompt should be fully scheduled + generated tokens concatenated to prompt (10 + 2)
    ASSERT_EQ(out3.m_total_num_scheduled_tokens, 12);

    ASSERT_EQ(out3.get_kv_block_tables(idx1)[0][0]->get_index(), 4);
    ASSERT_EQ(out3.get_kv_block_tables(idx1)[0][1]->get_index(), 5);
    ASSERT_EQ(out3.get_kv_block_tables(idx1)[0][2]->get_index(), 0);

    auto block_table2 = scheduler.get_kv_block_tables(*(*sequence_group2)[0]);
    ASSERT_EQ(block_table2[0].size(), 3);
    ASSERT_EQ(block_table2[0][0]->get_index(), 4);
    ASSERT_EQ(block_table2[0][1]->get_index(), 5);
    ASSERT_EQ(block_table2[0][2]->get_index(), 0);

    EXPECT_FALSE(scheduler.has_block_table(idx0));

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            if (seq->get_id() == idx0) {
                continue;
            }
            scheduler.free_sequence(seq->get_id());
        }
    }
}


std::vector<size_t> _get_indices(const std::vector<CacheBlock::Ptr>& block_table_for_layer) {
    std::vector<size_t> retval(block_table_for_layer.size());
    for (size_t i = 0; i < block_table_for_layer.size(); i++) {
        retval[i] = block_table_for_layer[i]->get_index();
    }
    return retval;
}

ContinuousBatchingScheduler::Output _schedule_one_mock_generation_token_for_each_sequence_group(ContinuousBatchingScheduler& scheduler, std::vector<SequenceGroup::Ptr>& requests) {
    auto out = scheduler.schedule(requests);
    for (auto& req : requests) {
        std::vector<Sequence::Ptr> running_sequences = req->get_running_sequences();
        running_sequences[0]->append_token(16, 0.9);
        req->finish_iteration();
    }
    return out;
}

TEST(TestScheduler, FullyPreemptsCacheEvictedSequences) {
    // NB: only eviction at prompt phase is tested here. Eviction during generation would happen only for beam search/parallel sampling cases
    // (since greedy sampling doesn't exceed the max cache size at generation phase), but should currently execute the same code path as
    // the preemption at prompt stage anyway
    SchedulerConfig scheduler_config;

    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.num_kv_blocks = 6;
    scheduler_config.dynamic_split_fuse = false;
    scheduler_config.max_num_seqs = 5;
    scheduler_config.use_cache_eviction = true;
    scheduler_config.cache_eviction_config = ov::genai::CacheEvictionConfig(2, 2, 6, ov::genai::AggregationMode::NORM_SUM);

    std::vector<uint64_t> tokens1 = {0, 1};  // 1 full block
    SequenceGroup::Ptr sequence_group1 = std::make_shared<SequenceGroup>(0,
                                                                         ov::Tensor(ov::element::i64, {tokens1.size()},
                                                                                    tokens1.data()),
                                                                         utils::get_greedy_config());
    std::vector<uint64_t> tokens2 = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}; // 5 full blocks, larger than eviction arena size (3 blocks) - will start evicting already at prompt stage
    auto idx1 = (*sequence_group1)[0]->get_id();
    SequenceGroup::Ptr sequence_group2 = std::make_shared<SequenceGroup>(1, ov::Tensor(ov::element::i64, {tokens2.size()}, tokens2.data()),
                                                                         utils::get_greedy_config());
    auto idx2 = (*sequence_group2)[0]->get_id();
    std::vector<SequenceGroup::Ptr> requests = {sequence_group1, sequence_group2};

    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(init_cache_orchestrator(scheduler_config, 2), scheduler_config);
    // prompt phase - schedules 1 block for seq 1, 5 blocks for seq 2
    auto out = scheduler.schedule(requests);

    for (auto seq: requests) {
        std::vector<Sequence::Ptr> running_sequences = seq->get_running_sequences();
        seq->finish_iteration();
    }

    // evict 2 blocks from seq 2 immediately to formally satisfy eviction arena size
    std::vector<std::set<size_t>> blocks_to_evict(1, {0, 1});
    scheduler.free_blocks_from_sequence(idx2, blocks_to_evict, CacheType::KV_CACHE);
    sequence_group2->register_token_eviction(2 * 2);

    // 4 blocks are taken up at this stage

    // mock-generate 4 more tokens in the 1-st sequence group so that the remaining 2 blocks are filled up
    std::vector<SequenceGroup::Ptr> first_seq_group_only = { requests[0] };
    for (size_t i = 0; i < 4; i++) {
        // Since eviction arena size is less than the cache_size - BLOCK_SIZE, no preemption is expected to occur yet
        // - tokens are added 1 by 1 and once a new block fills, an older one is evicted automatically
        _schedule_one_mock_generation_token_for_each_sequence_group(scheduler, first_seq_group_only);
    }

    // ensure we are in expected cache state just before preemption
    auto block_table1 = _get_indices(scheduler.get_kv_block_tables(*(*sequence_group1)[0])[0]);
    auto block_table2 = _get_indices(scheduler.get_kv_block_tables(*(*sequence_group2)[0])[0]);

    const std::vector<size_t> ref_block_table1{0, 1, 2};
    EXPECT_EQ(block_table1, ref_block_table1);

    const std::vector<size_t> ref_block_table2{3, 4, 5};
    EXPECT_EQ(block_table2, ref_block_table2);

    // Next generation in 1-st sequence group should lead to preemption of 2-nd, but tokens from it were evicted already
    // Should ensure that the 2-nd sequence can only be preempted completely
    out = _schedule_one_mock_generation_token_for_each_sequence_group(scheduler, requests);

    block_table1 = _get_indices(scheduler.get_kv_block_tables(*(*sequence_group1)[0])[0]);

    const std::vector<size_t> ref_block_table1_after_preemption{0, 1, 2, 3};  // 3 was the first to be freed after preemption
    EXPECT_EQ(block_table1, ref_block_table1_after_preemption);
    EXPECT_FALSE(scheduler.has_block_table(idx2));

    // finish first sequence
    requests[0]->get_running_sequences()[0]->set_status(SequenceStatus::FINISHED);
    scheduler.free_sequence(idx1);
    clear_finished_sequences(requests);

    // sequence_group2 should be scheduled
    out = scheduler.schedule(requests);

    // last token should be recomputed
    EXPECT_FALSE(scheduler.has_block_table(idx1));
    EXPECT_TRUE(scheduler.has_block_table(idx2));
    block_table2 = _get_indices(scheduler.get_kv_block_tables(*(*sequence_group2)[0])[0]);
    const std::vector<size_t> ref_block_table2_after_recompute{4, 5, 0, 1, 2};  // should restore the old state before first eviction in terms of block count
    EXPECT_EQ(block_table2, ref_block_table2_after_recompute);

    for (auto& req : requests) {
        for (auto& seq : req->get_sequences()) {
            if (seq->get_id() == idx1) {
                continue;
            }
            scheduler.free_sequence(seq->get_id());
        }
    }
}

TEST(TestScheduler, prefix_caching_embeddings_test) {
    std::array<SchedulerConfig, 2> configs = {SchedulerConfig(), SchedulerConfig()};
    configs.at(0).max_num_batched_tokens = 32;
    configs.at(0).num_kv_blocks = 100;
    configs.at(0).dynamic_split_fuse = false;
    configs.at(0).max_num_seqs = 5;
    configs.at(0).enable_prefix_caching = true;
    configs.at(1).max_num_batched_tokens = 32;
    configs.at(1).num_kv_blocks = 100;
    configs.at(1).dynamic_split_fuse = true;
    configs.at(1).max_num_seqs = 5;
    configs.at(1).enable_prefix_caching = true;
    for (auto scheduler_config: configs) {
        size_t hidden_size = 300;
        std::vector<std::vector<float>> prompt_embeddings;
        for (size_t i = 0; i < 8; i++) {
            prompt_embeddings.emplace_back(std::vector<float>());
            for (size_t j = 0; j < hidden_size; j++) {
                prompt_embeddings[i].push_back(i * hidden_size + j + (float)j * 0.05);
            }
        }
        std::vector<std::vector<float>> history_embeddings = {};
        // schedule prompt
        ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(init_cache_orchestrator(scheduler_config), scheduler_config);

        size_t chat_iterations = 10;

        for (size_t chat_iteration = 0; chat_iteration < chat_iterations; chat_iteration++) {
            std::vector<std::vector<float>> embeddings = history_embeddings;
            embeddings.insert(embeddings.end(), prompt_embeddings.begin(), prompt_embeddings.end());
            SequenceGroup::Ptr sequence_group = std::make_shared<SequenceGroup>(0, embeds_matrix_to_tensor(embeddings), utils::get_greedy_config());
            scheduler.restore_cached_blocks(sequence_group);
            std::vector<SequenceGroup::Ptr> requests = {sequence_group};

            auto out1 = scheduler.schedule(requests);
            if (chat_iteration == 0)
                EXPECT_EQ(out1.m_total_num_scheduled_tokens, prompt_embeddings.size());
            else
            {
                EXPECT_EQ(out1.m_total_num_scheduled_tokens, prompt_embeddings.size() + 1);
            }
            for (auto seq: requests) {
                std::vector<Sequence::Ptr> running_sequences = seq->get_running_sequences();
                running_sequences[0]->append_token(chat_iteration, 0.7);

                std::vector<float> embed(hidden_size);
                for (size_t i = 0; i < hidden_size; i++) {
                    embed[i] = chat_iteration + i * hidden_size + (float)i * 0.05; 
                }
                running_sequences[0]->append_generated_ids_embeds(embeds_matrix_to_tensor({embed}));
                seq->finish_iteration();
            }

            // schedule generate
            size_t num_generate_tokens = 10;
            for (size_t i = 0; i < num_generate_tokens; i++) {
                auto out2 = scheduler.schedule(requests);
                EXPECT_EQ(out2.m_total_num_scheduled_tokens, 1);
                for (auto seq: requests) {
                    std::vector<Sequence::Ptr> running_sequences = seq->get_running_sequences();
                    running_sequences[0]->append_token(16 + chat_iteration, 0.9);
                    std::vector<float> embed(hidden_size);
                    for (size_t i = 0; i < hidden_size; i++) {
                        embed[i] = chat_iteration + i * hidden_size + (float)i * 0.05; 
                    }
                    running_sequences[0]->append_generated_ids_embeds(embeds_matrix_to_tensor({embed}));
                    seq->finish_iteration();
                }
            }

            // finish sequence
            auto sequence = requests[0]->get_running_sequences()[0];
            sequence->set_status(SequenceStatus::FINISHED);
            auto idx0 = sequence->get_id();
            scheduler.free_sequence(idx0);
            auto generated_embeddings = sequence->get_generated_ids_embeds();

            history_embeddings.insert(history_embeddings.end(), prompt_embeddings.begin(), prompt_embeddings.end());
            history_embeddings.insert(history_embeddings.end(), generated_embeddings.begin(), generated_embeddings.end());

            for (auto& seq : sequence_group->get_sequences()) {
                if (seq->get_id() == idx0) {
                    continue;
                }
                scheduler.free_sequence(seq->get_id());
            }
         }
    }
}

TEST(TestScheduler, expected_num_scheduled_tokens_overrides_default_schedule) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 8;
    scheduler_config.num_kv_blocks = 10;
    scheduler_config.dynamic_split_fuse = true;
    scheduler_config.max_num_seqs = 5;

    std::vector<int64_t> tokens = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    const uint64_t request_id = 42;
    SequenceGroup::Ptr sequence_group = std::make_shared<SequenceGroup>(
        request_id,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    std::vector<SequenceGroup::Ptr> requests = {sequence_group};

    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(init_cache_orchestrator(scheduler_config), scheduler_config);

    scheduler.set_expected_num_scheduled_tokens(request_id, 5);
    EXPECT_EQ(scheduler.get_expected_num_scheduled_tokens(request_id), 5);

    auto out = scheduler.schedule(requests);
    EXPECT_EQ(out.m_total_num_scheduled_tokens, 5);
    EXPECT_FALSE(out.m_scheduled_sequence_groups_ids.empty());

    // Release scheduled sequences and acknowledge the iteration so that
    // ContinuousBatchingScheduler / BlockManager state is consistent at destruction time.
    for (auto& seq : sequence_group->get_sequences()) {
        scheduler.free_sequence(seq->get_id());
    }
    sequence_group->finish_iteration();
}
TEST(TestScheduler, expected_num_scheduled_tokens_does_not_override_if_greater_than_available) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 8;
    scheduler_config.num_kv_blocks = 10;
    scheduler_config.dynamic_split_fuse = true;
    scheduler_config.max_num_seqs = 5;

    std::vector<int64_t> tokens = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    const uint64_t request_id = 43;
    SequenceGroup::Ptr sequence_group = std::make_shared<SequenceGroup>(
        request_id,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    std::vector<SequenceGroup::Ptr> requests = {sequence_group};

    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(init_cache_orchestrator(scheduler_config), scheduler_config);

    // Available tokens for the request are 12; expected value above it must be ignored.
    scheduler.set_expected_num_scheduled_tokens(request_id, 13);

    auto out = scheduler.schedule(requests);
    // Default scheduling is min(max_num_batched_tokens, available_tokens) = min(8, 12) = 8.
    EXPECT_EQ(out.m_total_num_scheduled_tokens, 8);
    EXPECT_FALSE(out.m_scheduled_sequence_groups_ids.empty());

    for (auto& seq : sequence_group->get_sequences()) {
        scheduler.free_sequence(seq->get_id());
    }
    sequence_group->finish_iteration();
}

TEST(TestScheduler, clear_expected_num_scheduled_tokens_restores_default_schedule) {
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 8;
    scheduler_config.num_kv_blocks = 10;
    scheduler_config.dynamic_split_fuse = true;
    scheduler_config.max_num_seqs = 5;

    std::vector<int64_t> tokens = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    const uint64_t request_id = 44;
    SequenceGroup::Ptr sequence_group = std::make_shared<SequenceGroup>(
        request_id,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    std::vector<SequenceGroup::Ptr> requests = {sequence_group};

    ContinuousBatchingScheduler scheduler = ContinuousBatchingScheduler(init_cache_orchestrator(scheduler_config), scheduler_config);

    scheduler.set_expected_num_scheduled_tokens(request_id, 5);
    auto out1 = scheduler.schedule(requests);
    EXPECT_EQ(out1.m_total_num_scheduled_tokens, 5);

    requests[0]->finish_iteration();

    scheduler.clear_expected_num_scheduled_tokens(request_id);
    EXPECT_EQ(scheduler.get_expected_num_scheduled_tokens(request_id), 0);

    auto out2 = scheduler.schedule(requests);
    // 7 prompt tokens remain after the first scheduling; default scheduling should now apply.
    EXPECT_EQ(out2.m_total_num_scheduled_tokens, 7);
    EXPECT_FALSE(out2.m_scheduled_sequence_groups_ids.empty());

    for (auto& seq : sequence_group->get_sequences()) {
        scheduler.free_sequence(seq->get_id());
    }
    sequence_group->finish_iteration();
}

// A DFlash draft asks for the rows of its window [committed rows, window end) past what the request offers by
// itself as extra rows, and caps a prefill chunk; the scheduler then offers exactly that window, both for the prompt
// rows and for a block window after them.
TEST(TestScheduler, dflash_draft_windows_are_scheduled_whole) {
    SchedulerConfig scheduler_config;
    scheduler_config.num_kv_blocks = 32;
    scheduler_config.dynamic_split_fuse = true;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.max_num_seqs = 4;

    auto make_draft_group = [](uint64_t request_id, size_t prompt_len, size_t generated_len) {
        std::vector<int64_t> prompt(prompt_len);
        std::iota(prompt.begin(), prompt.end(), 0);
        auto group = std::make_shared<SequenceGroup>(request_id,
                                                     ov::Tensor(ov::element::i64, {prompt_len}, prompt.data()),
                                                     utils::get_greedy_config());
        for (size_t i = 0; i < generated_len; ++i) {
            group->get_running_sequences().front()->append_token(100 + static_cast<int64_t>(i), 0.0f);
        }
        return group;
    };
    auto set_window = [](const SequenceGroup::Ptr& group, size_t committed_rows, size_t window_rows) {
        group->update_processed_tokens_num(committed_rows);
        const size_t base_rows = group->get_num_available_tokens_for_batching();
        if (window_rows > base_rows) {
            group->set_num_validated_tokens(window_rows - base_rows);
        }
    };

    // the 8 prompt rows of a request whose target sampled the seed
    auto block_window = make_draft_group(0, 8, 1);
    set_window(block_window, 0, 8);
    // the first 4 rows of a 16-token prompt, limited to the rows the target exported
    auto prefill_window = make_draft_group(1, 16, 0);
    set_window(prefill_window, 0, 4);
    auto paused = make_draft_group(2, 8, 1);
    set_window(paused, 8, 0);
    paused->pause_generation(true);
    std::vector<SequenceGroup::Ptr> requests = {block_window, prefill_window, paused};

    ContinuousBatchingScheduler scheduler(init_cache_orchestrator(scheduler_config), scheduler_config);
    scheduler.set_expected_num_scheduled_tokens(1, 4);
    auto out = scheduler.schedule(requests);

    EXPECT_EQ(block_window->get_num_scheduled_tokens(), 8);
    EXPECT_EQ(prefill_window->get_num_scheduled_tokens(), 4);
    EXPECT_EQ(paused->get_num_scheduled_tokens(), 0);
    EXPECT_EQ(out.m_total_num_scheduled_tokens, 12);
    for (const auto& group : requests) {
        group->finish_iteration();
    }
    scheduler.clear_expected_num_scheduled_tokens(1);

    // the target generated the next seed: the row of the first seed, then the seed + 3 mask block
    for (int64_t token : {200, 201, 202, 203}) {
        block_window->get_running_sequences().front()->append_token(token, 0.0f);
    }
    set_window(block_window, 8, 5);
    prefill_window->pause_generation(true);
    auto block = scheduler.schedule(requests);

    EXPECT_TRUE(block_window->can_generate_tokens());
    EXPECT_EQ(block_window->get_num_processed_tokens(), 8);
    EXPECT_EQ(block_window->get_num_scheduled_tokens(), 5);
    EXPECT_EQ(block.m_total_num_scheduled_tokens, 5);

    for (const auto& group : requests) {
        group->finish_iteration();
        for (const auto& sequence : group->get_sequences()) {
            if (scheduler.has_block_table(sequence->get_id())) {
                scheduler.free_sequence(sequence->get_id());
            }
        }
    }
}

// With dynamic split fuse, the DFlash draft window of the last prompt rows also carries the first block as extra
// rows: the prompt phase offers them with the rest of the prompt, so the window runs whole and is sampled.
TEST(TestScheduler, dflash_draft_window_of_the_prompt_end_runs_its_block_with_dynamic_split_fuse) {
    SchedulerConfig scheduler_config;
    scheduler_config.num_kv_blocks = 32;
    scheduler_config.dynamic_split_fuse = true;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.max_num_seqs = 4;

    std::vector<int64_t> prompt(16);
    std::iota(prompt.begin(), prompt.end(), 0);
    auto group = std::make_shared<SequenceGroup>(0,
                                                 ov::Tensor(ov::element::i64, {prompt.size()}, prompt.data()),
                                                 utils::get_greedy_config());
    // the seed the target sampled, then 3 mask placeholders
    for (int64_t token : {100, 99, 99, 99}) {
        group->get_running_sequences().front()->append_token(token, 0.0f);
    }
    group->set_num_validated_tokens(4);
    std::vector<SequenceGroup::Ptr> requests = {group};

    ContinuousBatchingScheduler scheduler(init_cache_orchestrator(scheduler_config), scheduler_config, true, 1, false);
    auto out = scheduler.schedule(requests);

    EXPECT_FALSE(group->can_generate_tokens());
    EXPECT_EQ(group->get_num_scheduled_tokens(), 16 + 4);
    EXPECT_EQ(out.m_total_num_scheduled_tokens, 16 + 4);
    EXPECT_TRUE(group->requires_sampling());

    group->finish_iteration();
    for (const auto& sequence : group->get_sequences()) {
        scheduler.free_sequence(sequence->get_id());
    }
}

namespace {
SequenceGroup::Ptr make_validating_request(uint64_t request_id,
                                           const GenerationConfig& config = utils::get_greedy_config()) {
    std::vector<int64_t> prompt(TEST_BLOCK_SIZE);
    std::iota(prompt.begin(), prompt.end(), 0);
    return std::make_shared<SequenceGroup>(request_id, prompt, config);
}

// Runs the prompts, forks each request to num_sequences running sequences, then gives each sequence the token the
// target sampled after its prompt and num_candidates draft candidates to validate.
void start_validation_windows(ContinuousBatchingScheduler& scheduler,
                              const std::vector<SequenceGroup::Ptr>& requests,
                              size_t num_candidates,
                              size_t num_sequences = 1) {
    for (;;) {
        std::vector<SequenceGroup::Ptr> prompts;
        std::copy_if(requests.begin(), requests.end(), std::back_inserter(prompts), [](const SequenceGroup::Ptr& request) {
            return request->get_num_processed_tokens() < request->get_prompt_len();
        });
        if (prompts.empty()) {
            break;
        }
        std::ignore = scheduler.schedule(prompts);
        for (const auto& request : prompts) {
            request->finish_iteration();
        }
    }
    for (const auto& request : requests) {
        const Sequence::Ptr parent = request->get_running_sequences().front();
        while (request->num_running_seqs() < num_sequences) {
            scheduler.fork_sequence(parent->get_id(), request->fork_sequence(parent)->get_id());
        }
        for (const auto& sequence : request->get_running_sequences()) {
            for (size_t token = 0; token <= num_candidates; ++token) {
                sequence->append_token(100 + static_cast<int64_t>(token), 0.0f);
            }
        }
        request->update_processed_tokens_num(request->get_prompt_len());
        request->set_num_validated_tokens(num_candidates);
    }
}

void free_requests(ContinuousBatchingScheduler& scheduler, const std::vector<SequenceGroup::Ptr>& requests) {
    for (const auto& request : requests) {
        for (const auto& sequence : request->get_sequences()) {
            if (scheduler.has_block_table(sequence->get_id())) {
                scheduler.free_sequence(sequence->get_id());
            }
        }
    }
}
}  // namespace

// The validation window tests run with dynamic split fuse and without it: the vLLM prompt phase runs a prompt whole,
// and both schedule the generation phase the same way.
using ValidationWindowSchedulerTest = ::testing::TestWithParam<bool>;

// The token budget has room for one validation window: the window of the second request waits for the next step
// instead of running in part.
TEST_P(ValidationWindowSchedulerTest, validation_window_runs_whole_or_waits_for_a_later_step) {
    constexpr size_t num_candidates = 3;
    constexpr size_t window = num_candidates + 1;
    SchedulerConfig scheduler_config;
    scheduler_config.num_kv_blocks = 32;
    scheduler_config.dynamic_split_fuse = GetParam();
    scheduler_config.max_num_batched_tokens = window + window / 2;
    scheduler_config.max_num_seqs = 4;

    ContinuousBatchingScheduler scheduler(init_cache_orchestrator(scheduler_config), scheduler_config);
    std::vector<SequenceGroup::Ptr> requests = {make_validating_request(0), make_validating_request(1)};
    start_validation_windows(scheduler, requests, num_candidates);

    auto out = scheduler.schedule(requests);
    EXPECT_EQ(requests[0]->get_num_scheduled_tokens(), window);
    EXPECT_EQ(requests[1]->get_num_scheduled_tokens(), 0u);
    EXPECT_EQ(requests[1]->get_num_tokens_to_validate(), num_candidates);
    EXPECT_EQ(out.m_scheduled_sequence_groups_ids, std::vector<uint64_t>({0}));
    requests[0]->finish_iteration();

    std::vector<SequenceGroup::Ptr> waiting = {requests[1]};
    out = scheduler.schedule(waiting);
    EXPECT_EQ(requests[1]->get_num_scheduled_tokens(), window);
    EXPECT_TRUE(requests[1]->requires_sampling());
    requests[1]->finish_iteration();

    free_requests(scheduler, requests);
}

namespace {
GenerationConfig get_validation_sampling_config(size_t num_sequences) {
    GenerationConfig config = utils::get_greedy_config();
    if (num_sequences > 1) {
        config.do_sample = true;
        config.num_return_sequences = num_sequences;
    }
    return config;
}
}  // namespace

// The running sequences of a group, one or two, validate their windows in the same forward, with dynamic split fuse
// and without it. The windows are longer than the prompt, so the vLLM prompt phase runs it in a budget one row short of
// them.
using ValidationWindowBudgetSchedulerTest = ::testing::TestWithParam<std::tuple<size_t, bool>>;

TEST_P(ValidationWindowBudgetSchedulerTest, validation_windows_of_all_sequences_run_together) {
    const auto [num_sequences, dynamic_split_fuse] = GetParam();
    constexpr size_t num_candidates = TEST_BLOCK_SIZE;
    constexpr size_t window = num_candidates + 1;
    SchedulerConfig scheduler_config;
    scheduler_config.num_kv_blocks = 32;
    scheduler_config.dynamic_split_fuse = dynamic_split_fuse;
    scheduler_config.max_num_batched_tokens = num_sequences * window;
    scheduler_config.max_num_seqs = 4;

    ContinuousBatchingScheduler scheduler(init_cache_orchestrator(scheduler_config), scheduler_config);
    std::vector<SequenceGroup::Ptr> requests = {make_validating_request(0, get_validation_sampling_config(num_sequences))};
    start_validation_windows(scheduler, requests, num_candidates, num_sequences);

    const auto out = scheduler.schedule(requests);
    EXPECT_EQ(requests[0]->get_num_scheduled_tokens(), window);
    EXPECT_EQ(out.m_total_num_scheduled_tokens, num_sequences * window);
    requests[0]->finish_iteration();

    free_requests(scheduler, requests);
}

// A budget one row short of the windows of all sequences never runs the group.
TEST_P(ValidationWindowBudgetSchedulerTest, validation_windows_larger_than_the_token_budget_throw) {
    const auto [num_sequences, dynamic_split_fuse] = GetParam();
    constexpr size_t num_candidates = TEST_BLOCK_SIZE;
    constexpr size_t window = num_candidates + 1;
    SchedulerConfig scheduler_config;
    scheduler_config.num_kv_blocks = 32;
    scheduler_config.dynamic_split_fuse = dynamic_split_fuse;
    scheduler_config.max_num_batched_tokens = num_sequences * window - 1;
    scheduler_config.max_num_seqs = 4;

    ContinuousBatchingScheduler scheduler(init_cache_orchestrator(scheduler_config), scheduler_config);
    std::vector<SequenceGroup::Ptr> requests = {make_validating_request(0, get_validation_sampling_config(num_sequences))};
    start_validation_windows(scheduler, requests, num_candidates, num_sequences);

    EXPECT_THROW(std::ignore = scheduler.schedule(requests), ov::Exception);

    free_requests(scheduler, requests);
}

INSTANTIATE_TEST_SUITE_P(OneAndTwoSequences,
                         ValidationWindowBudgetSchedulerTest,
                         ::testing::Combine(::testing::Values(size_t{1}, size_t{2}), ::testing::Bool()));

// With no KV block for the window and no request to preempt, the request runs nothing in this step and still has its
// candidates to validate.
TEST_P(ValidationWindowSchedulerTest, validation_window_without_kv_blocks_keeps_its_candidates) {
    constexpr size_t num_candidates = 3;
    SchedulerConfig scheduler_config;
    // the block of the prompt
    scheduler_config.num_kv_blocks = 1;
    scheduler_config.dynamic_split_fuse = GetParam();
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.max_num_seqs = 4;

    ContinuousBatchingScheduler scheduler(init_cache_orchestrator(scheduler_config), scheduler_config);
    std::vector<SequenceGroup::Ptr> requests = {make_validating_request(0)};
    start_validation_windows(scheduler, requests, num_candidates);

    auto out = scheduler.schedule(requests);
    EXPECT_TRUE(out.m_scheduled_sequence_groups_ids.empty());
    EXPECT_EQ(requests[0]->get_num_scheduled_tokens(), 0u);
    EXPECT_EQ(requests[0]->get_num_tokens_to_validate(), num_candidates);

    free_requests(scheduler, requests);
}

// The window of the first request takes the KV block of the second one. The second request then recomputes its tokens
// up to the end of its sequence: in the main model the row of the token the target sampled validates the first
// candidate, and a draft request samples its next candidate after the last token it took over from the main model.
using RecomputeOfPendingTokensSchedulerTest = ::testing::TestWithParam<std::tuple<bool, bool>>;

TEST_P(RecomputeOfPendingTokensSchedulerTest, recompute_runs_to_the_end_of_the_sequence) {
    const auto [is_validation_mode_enabled, dynamic_split_fuse] = GetParam();
    constexpr size_t num_pending_tokens = 3;
    SchedulerConfig scheduler_config;
    // the blocks of the two prompts
    scheduler_config.num_kv_blocks = 2;
    scheduler_config.dynamic_split_fuse = dynamic_split_fuse;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.max_num_seqs = 4;

    ContinuousBatchingScheduler scheduler(init_cache_orchestrator(scheduler_config),
                                          scheduler_config,
                                          true,
                                          1,
                                          is_validation_mode_enabled);
    std::vector<SequenceGroup::Ptr> requests = {make_validating_request(0), make_validating_request(1)};
    start_validation_windows(scheduler, requests, num_pending_tokens);

    std::ignore = scheduler.schedule(requests);
    ASSERT_EQ(requests[0]->get_num_scheduled_tokens(), num_pending_tokens + 1);
    ASSERT_EQ(requests[1]->get_num_processed_tokens(), 0u);
    EXPECT_EQ(requests[1]->get_num_tokens_to_validate(), num_pending_tokens);
    requests[0]->finish_iteration();
    free_requests(scheduler, {requests[0]});

    std::vector<SequenceGroup::Ptr> preempted = {requests[1]};
    std::ignore = scheduler.schedule(preempted);
    // the prompt, the token the target sampled and the pending tokens
    EXPECT_EQ(requests[1]->get_num_scheduled_tokens(), TEST_BLOCK_SIZE + 1 + num_pending_tokens);
    EXPECT_TRUE(requests[1]->requires_sampling());
    requests[1]->finish_iteration();

    free_requests(scheduler, requests);
}

INSTANTIATE_TEST_SUITE_P(MainAndDraftRequests,
                         RecomputeOfPendingTokensSchedulerTest,
                         ::testing::Combine(::testing::Bool(), ::testing::Bool()));

// The token budget ends inside the validation window of a recompute: the replay runs the rows before the window, and
// the window runs whole in the next step.
TEST_P(ValidationWindowSchedulerTest, recompute_runs_its_validation_window_after_the_rows_before_it) {
    constexpr size_t num_candidates = 3;
    SchedulerConfig scheduler_config;
    // the blocks of the two prompts
    scheduler_config.num_kv_blocks = 2;
    scheduler_config.dynamic_split_fuse = GetParam();
    // the prompt and part of the window
    scheduler_config.max_num_batched_tokens = TEST_BLOCK_SIZE + 2;
    scheduler_config.max_num_seqs = 4;

    ContinuousBatchingScheduler scheduler(init_cache_orchestrator(scheduler_config), scheduler_config);
    std::vector<SequenceGroup::Ptr> requests = {make_validating_request(0), make_validating_request(1)};
    start_validation_windows(scheduler, requests, num_candidates);

    std::ignore = scheduler.schedule(requests);
    ASSERT_EQ(requests[0]->get_num_scheduled_tokens(), num_candidates + 1);
    ASSERT_EQ(requests[1]->get_num_processed_tokens(), 0u);
    requests[0]->finish_iteration();
    free_requests(scheduler, {requests[0]});

    std::vector<SequenceGroup::Ptr> preempted = {requests[1]};
    std::ignore = scheduler.schedule(preempted);
    // the prompt
    EXPECT_EQ(requests[1]->get_num_scheduled_tokens(), TEST_BLOCK_SIZE);
    EXPECT_FALSE(requests[1]->requires_sampling());
    requests[1]->finish_iteration_before_validation_window();

    std::ignore = scheduler.schedule(preempted);
    // the token the target sampled and the candidates
    EXPECT_EQ(requests[1]->get_num_scheduled_tokens(), 1 + num_candidates);
    EXPECT_TRUE(requests[1]->requires_sampling());
    requests[1]->finish_iteration();

    free_requests(scheduler, requests);
}

INSTANTIATE_TEST_SUITE_P(WithAndWithoutDynamicSplitFuse, ValidationWindowSchedulerTest, ::testing::Bool());

namespace {

std::shared_ptr<ModelRunner> create_dummy_capacity_model_runner(size_t block_size) {
    ov::ParameterVector parameters;
    const auto add_input = [&parameters](const std::string& name,
                                         const ov::element::Type& type,
                                         const ov::PartialShape& shape) {
        auto parameter = std::make_shared<ov::op::v0::Parameter>(type, shape);
        parameter->output(0).get_tensor().set_names({name});
        parameters.push_back(parameter);
    };
    add_input("input_ids", ov::element::i64, ov::PartialShape::dynamic(1));
    add_input("position_ids", ov::element::i64, ov::PartialShape::dynamic(1));
    add_input("past_lens", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("subsequence_begins", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("block_indices", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("block_indices_begins", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("max_context_len", ov::element::i32, ov::PartialShape{});
    add_input("sampled_tokens_indices", ov::element::i64, ov::PartialShape::dynamic(1));
    const auto indices_f32 = std::make_shared<ov::op::v0::Convert>(parameters.back(), ov::element::f32);
    const auto reshape_pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{-1, 1, 1});
    const auto reshaped_indices = std::make_shared<ov::op::v1::Reshape>(indices_f32, reshape_pattern, false);
    const auto eps_scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 1}, std::vector<float>{1e-20f});
    const auto scaled_rows = std::make_shared<ov::op::v1::Multiply>(reshaped_indices, eps_scale);
    const auto logits_bias = ov::op::v0::Constant::create(ov::element::f32,
                                                          ov::Shape{1, 1, 8},
                                                          std::vector<float>{0, 0, 0, 0, 0, 0, 0, 1});
    const auto logits = std::make_shared<ov::op::v1::Add>(scaled_rows, logits_bias);
    logits->output(0).get_tensor().set_names({"logits"});
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{logits}, parameters);
    ov::InferRequest request = ov::Core().compile_model(model, "CPU").create_infer_request();
    return std::make_shared<ModelRunner>(request, block_size, 1);
}

}  // namespace

class ContinuousBatchingPipelineTestHelper : public ContinuousBatchingPipeline {
public:
    class ImplTestHelper : public ContinuousBatchingPipeline::ContinuousBatchingImpl {
    public:
        explicit ImplTestHelper(std::shared_ptr<ContinuousBatchingScheduler> scheduler,
                                std::shared_ptr<ModelRunner> model_runner = nullptr) {
            m_generation_config.set_eos_token_id(2);
            m_scheduler = std::move(scheduler);
            if (model_runner) {
                m_sampler = std::make_shared<Sampler>();
                m_model_runner = std::move(model_runner);
            }
        }
    };

    class SpeculativeChildHelper : public ContinuousBatchingPipeline::ContinuousBatchingForSpeculativeDecodingImpl {
    public:
        explicit SpeculativeChildHelper(std::shared_ptr<ContinuousBatchingScheduler> scheduler) {
            m_generation_config.set_eos_token_id(2);
            m_scheduler = std::move(scheduler);
            m_sampler = std::make_shared<Sampler>();
        }
    };

    class SpeculativeImplHelper : public ContinuousBatchingPipeline::SpeculativeDecodingImpl {
    public:
        SpeculativeImplHelper(std::shared_ptr<SpeculativeChildHelper> main_pipeline,
                              std::shared_ptr<SpeculativeChildHelper> draft_pipeline) {
            m_main_pipeline = std::move(main_pipeline);
            m_draft_pipeline = std::move(draft_pipeline);
        }
    };

    class Eagle3ImplHelper : public ContinuousBatchingPipeline::Eagle3DecodingImpl {
    public:
        Eagle3ImplHelper(std::shared_ptr<SpeculativeChildHelper> main_pipeline,
                         std::shared_ptr<SpeculativeChildHelper> draft_pipeline) {
            m_main_pipeline = std::move(main_pipeline);
            m_draft_pipeline = std::move(draft_pipeline);
        }
    };

    explicit ContinuousBatchingPipelineTestHelper(std::shared_ptr<ContinuousBatchingScheduler> scheduler,
                                                  std::shared_ptr<ModelRunner> model_runner = nullptr) {
        m_impl = std::make_shared<ImplTestHelper>(std::move(scheduler), std::move(model_runner));
    }
};

using ContinuousBatchingImplTestHelper = ContinuousBatchingPipelineTestHelper;

TEST(TestScheduler, SchedulerExposesMaxRequestTokens) {
    SchedulerConfig scheduler_config;
    scheduler_config.num_kv_blocks = 8;
    scheduler_config.enable_prefix_caching = false;

    auto orchestrator = init_cache_orchestrator(scheduler_config, TEST_BLOCK_SIZE);
    ContinuousBatchingScheduler scheduler(orchestrator, scheduler_config);

    const auto max_tokens = scheduler.get_max_request_tokens();
    ASSERT_TRUE(max_tokens.has_value());
    EXPECT_EQ(*max_tokens, 8 * TEST_BLOCK_SIZE);
}

TEST(TestScheduler, DynamicSchedulerReturnsNulloptMaxRequestTokens) {
    SchedulerConfig scheduler_config;
    scheduler_config.num_kv_blocks = 0;
    scheduler_config.cache_size = 0;

    auto orchestrator = init_cache_orchestrator(scheduler_config, TEST_BLOCK_SIZE);
    ContinuousBatchingScheduler scheduler(orchestrator, scheduler_config);

    EXPECT_FALSE(scheduler.get_max_request_tokens().has_value());
}

TEST(TestScheduler, PromptLengthAtCapacityBoundary) {
    SchedulerConfig scheduler_config;
    constexpr size_t num_kv_blocks = 8;
    scheduler_config.num_kv_blocks = num_kv_blocks;
    scheduler_config.enable_prefix_caching = false;

    auto orchestrator = init_cache_orchestrator(scheduler_config, TEST_BLOCK_SIZE);
    auto scheduler = std::make_shared<ContinuousBatchingScheduler>(orchestrator, scheduler_config);

    ContinuousBatchingPipelineTestHelper pipeline(scheduler);

    const auto max_tokens = pipeline.get_max_request_tokens();
    ASSERT_TRUE(max_tokens.has_value());
    const size_t capacity = *max_tokens;
    EXPECT_EQ(capacity, num_kv_blocks * TEST_BLOCK_SIZE);

    GenerationConfig config = utils::get_greedy_config();
    GenerationConfig config_one_token = utils::get_greedy_config();
    config_one_token.max_new_tokens = 1;
    GenerationConfig config_max_length_one_token = utils::get_greedy_config();
    config_max_length_one_token.max_new_tokens = std::numeric_limits<size_t>::max();
    config_max_length_one_token.max_length = capacity + 1;
    GenerationConfig config_two_tokens = utils::get_greedy_config();
    config_two_tokens.max_new_tokens = 2;
    GenerationConfig config_echo_only = utils::get_greedy_config();
    config_echo_only.max_new_tokens = 0;
    config_echo_only.echo = true;

    // Case A: Prompt length equal to capacity - 1 fits for both max_new_tokens=1 and > 1
    std::vector<int64_t> tokens_fitting(capacity - 1, 1);
    ov::Tensor input_fitting(ov::element::i64, {1, capacity - 1}, tokens_fitting.data());
    EXPECT_NO_THROW(pipeline.add_request(1, input_fitting, config));
    EXPECT_NO_THROW(pipeline.add_request(2, input_fitting, config_one_token));

    // Case B1: Prompt length equal to exact capacity fits when max_new_tokens <= 1
    // (the single generated token is sampled directly from the final prefill logits)
    std::vector<int64_t> tokens_at_capacity(capacity, 1);
    ov::Tensor input_at_capacity(ov::element::i64, {1, capacity}, tokens_at_capacity.data());
    EXPECT_NO_THROW(pipeline.add_request(3, input_at_capacity, config_one_token));
    EXPECT_NO_THROW(pipeline.add_request(4, input_at_capacity, config_max_length_one_token));
    EXPECT_NO_THROW(pipeline.add_request(5, input_at_capacity, config_echo_only));

    // Case B2: Prompt length equal to exact capacity with max_new_tokens > 1 (or unbounded) is rejected
    // before prefill because the first decode step requires an additional cache slot
    for (const auto& multi_token_config : {config, config_two_tokens}) {
        try {
            pipeline.add_request(6, input_at_capacity, multi_token_config);
            FAIL() << "Expected ov::Exception for prompt length equal to capacity with max_new_tokens > 1";
        } catch (const ov::Exception& e) {
            const std::string message(e.what());
            EXPECT_NE(message.find("exceeds the maximum token capacity"), std::string::npos) << message;
            EXPECT_NE(message.find(std::to_string(capacity)), std::string::npos) << message;
        }
    }

    // Case B3: Prompt length exceeding capacity by 1 token is rejected regardless of max_new_tokens
    std::vector<int64_t> tokens_over_capacity(capacity + 1, 1);
    ov::Tensor input_over_capacity(ov::element::i64, {1, capacity + 1}, tokens_over_capacity.data());
    for (const auto& test_config : {config_one_token, config_two_tokens}) {
        try {
            pipeline.add_request(7, input_over_capacity, test_config);
            FAIL() << "Expected ov::Exception for prompt length exceeding capacity";
        } catch (const ov::Exception& e) {
            const std::string message(e.what());
            EXPECT_NE(message.find("exceeds the maximum token capacity"), std::string::npos) << message;
            EXPECT_NE(message.find(std::to_string(capacity + 1)), std::string::npos) << message;
            EXPECT_NE(message.find(std::to_string(capacity)), std::string::npos) << message;
        }
    }

    // Case C: Dynamic allocation has no fixed limit and accepts requests without capacity rejection
    SchedulerConfig dynamic_config;
    dynamic_config.num_kv_blocks = 0;
    dynamic_config.cache_size = 0;

    auto dynamic_orchestrator = init_cache_orchestrator(dynamic_config, TEST_BLOCK_SIZE);
    auto dynamic_scheduler = std::make_shared<ContinuousBatchingScheduler>(dynamic_orchestrator, dynamic_config);

    ContinuousBatchingPipelineTestHelper dynamic_pipeline(dynamic_scheduler);
    EXPECT_FALSE(dynamic_pipeline.get_max_request_tokens().has_value());

    std::vector<int64_t> long_tokens(capacity + 10, 1);
    ov::Tensor dynamic_input(ov::element::i64, {1, long_tokens.size()}, long_tokens.data());
    EXPECT_NO_THROW(dynamic_pipeline.add_request(8, dynamic_input, config));
}

TEST(TestScheduler, ExactCapacityPromptWithMaxNewTokensOneCompletesGeneration) {
    SchedulerConfig scheduler_config;
    constexpr size_t num_kv_blocks = 2;
    scheduler_config.num_kv_blocks = num_kv_blocks;
    scheduler_config.max_num_batched_tokens = 16;
    scheduler_config.max_num_seqs = 1;
    scheduler_config.enable_prefix_caching = false;
    scheduler_config.dynamic_split_fuse = false;

    auto orchestrator = init_cache_orchestrator(scheduler_config, TEST_BLOCK_SIZE);
    auto scheduler = std::make_shared<ContinuousBatchingScheduler>(orchestrator, scheduler_config);
    ContinuousBatchingPipelineTestHelper pipeline(scheduler, create_dummy_capacity_model_runner(TEST_BLOCK_SIZE));

    const auto max_tokens = pipeline.get_max_request_tokens();
    ASSERT_TRUE(max_tokens.has_value());
    const size_t capacity = *max_tokens;
    EXPECT_EQ(capacity, num_kv_blocks * TEST_BLOCK_SIZE);

    std::vector<int64_t> tokens_at_capacity(capacity, 1);
    ov::Tensor input_at_capacity(ov::element::i64, {1, capacity}, tokens_at_capacity.data());

    GenerationConfig one_token_config = utils::get_greedy_config();
    one_token_config.max_new_tokens = 1;
    auto results = pipeline.generate({input_at_capacity}, {one_token_config}, std::monostate{});
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].m_status, GenerationStatus::FINISHED);
    EXPECT_EQ(results[0].m_finish_reasons, std::vector<GenerationFinishReason>{GenerationFinishReason::LENGTH});
    EXPECT_EQ(results[0].m_generation_ids, (std::vector<std::vector<int64_t>>{{7}}));
    EXPECT_FALSE(pipeline.has_non_finished_requests());
    EXPECT_EQ(orchestrator->num_free_blocks(), num_kv_blocks);

    // Same completion when max_new_tokens=1 is expressed via max_length = capacity + 1.
    GenerationConfig max_length_config = utils::get_greedy_config();
    max_length_config.max_new_tokens = std::numeric_limits<size_t>::max();
    max_length_config.max_length = capacity + 1;
    auto max_length_results = pipeline.generate({input_at_capacity}, {max_length_config}, std::monostate{});
    ASSERT_EQ(max_length_results.size(), 1u);
    EXPECT_EQ(max_length_results[0].m_status, GenerationStatus::FINISHED);
    EXPECT_EQ(max_length_results[0].m_generation_ids, (std::vector<std::vector<int64_t>>{{7}}));
    EXPECT_EQ(orchestrator->num_free_blocks(), num_kv_blocks);

    // Same completion when max_new_tokens=0 (echo-only, no decode step).
    GenerationConfig echo_only_config = utils::get_greedy_config();
    echo_only_config.max_new_tokens = 0;
    echo_only_config.echo = true;
    auto echo_results = pipeline.generate({input_at_capacity}, {echo_only_config}, std::monostate{});
    ASSERT_EQ(echo_results.size(), 1u);
    EXPECT_EQ(echo_results[0].m_status, GenerationStatus::FINISHED);
    EXPECT_EQ(echo_results[0].m_finish_reasons, std::vector<GenerationFinishReason>{GenerationFinishReason::NONE});
    EXPECT_EQ(echo_results[0].m_generation_ids, (std::vector<std::vector<int64_t>>{tokens_at_capacity}));
    EXPECT_EQ(orchestrator->num_free_blocks(), num_kv_blocks);

    // Prompt of capacity - 1 with max_new_tokens = 2 uses the last slot in a subsequent decode step.
    std::vector<int64_t> tokens_fitting(capacity - 1, 1);
    ov::Tensor input_fitting(ov::element::i64, {1, capacity - 1}, tokens_fitting.data());
    GenerationConfig two_token_config = utils::get_greedy_config();
    two_token_config.max_new_tokens = 2;
    auto two_token_results = pipeline.generate({input_fitting}, {two_token_config}, std::monostate{});
    ASSERT_EQ(two_token_results.size(), 1u);
    EXPECT_EQ(two_token_results[0].m_status, GenerationStatus::FINISHED);
    EXPECT_EQ(two_token_results[0].m_generation_ids, (std::vector<std::vector<int64_t>>{{7, 7}}));
    EXPECT_EQ(orchestrator->num_free_blocks(), num_kv_blocks);
}

TEST(TestScheduler, BatchedGenerateExceedingCapacityLeavesPipelineClean) {
    SchedulerConfig scheduler_config;
    constexpr size_t num_kv_blocks = 8;
    scheduler_config.num_kv_blocks = num_kv_blocks;
    scheduler_config.enable_prefix_caching = false;

    auto orchestrator = init_cache_orchestrator(scheduler_config, TEST_BLOCK_SIZE);
    auto scheduler = std::make_shared<ContinuousBatchingScheduler>(orchestrator, scheduler_config);

    ContinuousBatchingPipelineTestHelper pipeline(scheduler);
    const auto max_tokens = pipeline.get_max_request_tokens();
    ASSERT_TRUE(max_tokens.has_value());
    const size_t capacity = *max_tokens;

    GenerationConfig config = utils::get_greedy_config();
    GenerationConfig one_token_config = utils::get_greedy_config();
    one_token_config.max_new_tokens = 1;

    // Prepare a batch where prompt 0 fits (at capacity with max_new_tokens=1),
    // but prompt 1 equals capacity with max_new_tokens > 1 (cannot fit decode).
    std::vector<int64_t> tokens_at_capacity(capacity, 1);
    ov::Tensor input_at_capacity(ov::element::i64, {1, capacity}, tokens_at_capacity.data());

    std::vector<ov::Tensor> batch_inputs = {input_at_capacity, input_at_capacity};
    std::vector<GenerationConfig> batch_configs = {one_token_config, config};

    // Calling generate should throw an exception due to prompt 1
    EXPECT_THROW(pipeline.generate(batch_inputs, batch_configs, std::monostate{}), ov::Exception);

    // Verify that the pipeline has no pending / awaiting requests leaked from prompt 0
    EXPECT_FALSE(pipeline.has_non_finished_requests());

    // Subsequent valid call succeeds without hitting "already in running state"
    std::vector<int64_t> tokens_fitting(capacity - 1, 1);
    ov::Tensor input_fitting(ov::element::i64, {1, capacity - 1}, tokens_fitting.data());
    EXPECT_NO_THROW(pipeline.add_request(10, input_fitting, config));
}

TEST(TestScheduler, Eagle3ZeroAssistantTokensUsesMainCacheCapacity) {
    SchedulerConfig main_config;
    constexpr size_t main_blocks = 8;  // 32 tokens
    main_config.num_kv_blocks = main_blocks;
    main_config.enable_prefix_caching = false;

    SchedulerConfig draft_config;
    constexpr size_t draft_blocks = 4;  // 16 tokens (smaller than main cache)
    draft_config.num_kv_blocks = draft_blocks;
    draft_config.enable_prefix_caching = false;

    auto main_orchestrator = init_cache_orchestrator(main_config, TEST_BLOCK_SIZE);
    auto draft_orchestrator = init_cache_orchestrator(draft_config, TEST_BLOCK_SIZE);
    auto main_scheduler = std::make_shared<ContinuousBatchingScheduler>(main_orchestrator, main_config);
    auto draft_scheduler = std::make_shared<ContinuousBatchingScheduler>(draft_orchestrator, draft_config);

    auto main_child = std::make_shared<ContinuousBatchingPipelineTestHelper::SpeculativeChildHelper>(main_scheduler);
    auto draft_child = std::make_shared<ContinuousBatchingPipelineTestHelper::SpeculativeChildHelper>(draft_scheduler);
    ContinuousBatchingPipelineTestHelper::Eagle3ImplHelper eagle3(main_child, draft_child);

    const size_t main_cap = main_blocks * TEST_BLOCK_SIZE;
    const size_t draft_cap = draft_blocks * TEST_BLOCK_SIZE;
    ASSERT_EQ(eagle3.get_max_request_tokens(), std::optional<size_t>(draft_cap));

    GenerationConfig zero_assist_cfg = utils::get_greedy_config();
    zero_assist_cfg.num_assistant_tokens = 0;
    zero_assist_cfg.max_new_tokens = 4;

    GenerationConfig zero_assist_one_tok_cfg = utils::get_greedy_config();
    zero_assist_one_tok_cfg.num_assistant_tokens = 0;
    zero_assist_one_tok_cfg.max_new_tokens = 1;

    GenerationConfig draft_enabled_cfg = utils::get_greedy_config();
    draft_enabled_cfg.num_assistant_tokens = 3;
    draft_enabled_cfg.max_new_tokens = 4;

    GenerationConfig draft_enabled_one_tok_cfg = utils::get_greedy_config();
    draft_enabled_one_tok_cfg.num_assistant_tokens = 3;
    draft_enabled_one_tok_cfg.max_new_tokens = 1;

    EXPECT_EQ(eagle3.get_max_request_tokens_for_config(zero_assist_cfg), std::optional<size_t>(main_cap));
    EXPECT_EQ(eagle3.get_max_request_tokens_for_config(draft_enabled_cfg), std::optional<size_t>(draft_cap));

    // Request larger than draft cache (24 > 16) but within main cache (24 < 32):
    // Rejected when assistant tokens are enabled, without enqueueing into draft or main.
    std::vector<int64_t> tokens_24(24, 1);
    ov::Tensor input_24(ov::element::i64, {1, 24}, tokens_24.data());
    EXPECT_THROW(eagle3.add_request(1, input_24, draft_enabled_cfg), ov::Exception);
    EXPECT_FALSE(draft_child->has_non_finished_requests());
    EXPECT_FALSE(main_child->has_non_finished_requests());

    // Batch generation with draft-exceeding request also rejects upfront and leaves both queues clean,
    // including a mixed batch where request 0 has num_assistant_tokens=0 and request 1 uses the draft cache.
    EXPECT_THROW(eagle3.generate({input_24}, {draft_enabled_cfg}, std::monostate{}), ov::Exception);
    EXPECT_FALSE(draft_child->has_non_finished_requests());
    EXPECT_FALSE(main_child->has_non_finished_requests());

    EXPECT_THROW(eagle3.generate({input_24, input_24}, {zero_assist_cfg, draft_enabled_cfg}, std::monostate{}), ov::Exception);
    EXPECT_FALSE(draft_child->has_non_finished_requests());
    EXPECT_FALSE(main_child->has_non_finished_requests());

    // Same request with num_assistant_tokens=0 runs main-only and is admitted without touching draft.
    EXPECT_NO_THROW(eagle3.add_request(2, input_24, zero_assist_cfg));
    EXPECT_TRUE(main_child->has_non_finished_requests());
    EXPECT_FALSE(draft_child->has_non_finished_requests());

    // Main-only capacity boundaries with num_assistant_tokens=0:
    // main_cap is accepted iff max_new_tokens == 1; rejected when max_new_tokens > 1 or prompt > main_cap.
    std::vector<int64_t> tokens_main_cap(main_cap, 1);
    ov::Tensor input_main_cap(ov::element::i64, {1, main_cap}, tokens_main_cap.data());
    EXPECT_NO_THROW(eagle3.add_request(3, input_main_cap, zero_assist_one_tok_cfg));
    EXPECT_THROW(eagle3.add_request(4, input_main_cap, zero_assist_cfg), ov::Exception);

    std::vector<int64_t> tokens_over_main(main_cap + 1, 1);
    ov::Tensor input_over_main(ov::element::i64, {1, main_cap + 1}, tokens_over_main.data());
    EXPECT_THROW(eagle3.add_request(5, input_over_main, zero_assist_one_tok_cfg), ov::Exception);
    EXPECT_FALSE(draft_child->has_non_finished_requests());

    // Assistant-enabled boundary at draft_cap:
    // draft_cap is rejected when max_new_tokens > 1, accepted when max_new_tokens == 1.
    std::vector<int64_t> tokens_draft_cap(draft_cap, 1);
    ov::Tensor input_draft_cap(ov::element::i64, {1, draft_cap}, tokens_draft_cap.data());
    EXPECT_THROW(eagle3.add_request(6, input_draft_cap, draft_enabled_cfg), ov::Exception);
    EXPECT_FALSE(draft_child->has_non_finished_requests());
    EXPECT_NO_THROW(eagle3.add_request(7, input_draft_cap, draft_enabled_one_tok_cfg));
    EXPECT_TRUE(draft_child->has_non_finished_requests());
}

TEST(TestScheduler, SpeculativeDecodingExactBoundaryRespectsMaxNewTokensOne) {
    SchedulerConfig main_config;
    main_config.num_kv_blocks = 8;  // 32 tokens
    main_config.enable_prefix_caching = false;

    SchedulerConfig draft_config;
    draft_config.num_kv_blocks = 4;  // 16 tokens
    draft_config.enable_prefix_caching = false;

    auto main_orchestrator = init_cache_orchestrator(main_config, TEST_BLOCK_SIZE);
    auto draft_orchestrator = init_cache_orchestrator(draft_config, TEST_BLOCK_SIZE);
    auto main_scheduler = std::make_shared<ContinuousBatchingScheduler>(main_orchestrator, main_config);
    auto draft_scheduler = std::make_shared<ContinuousBatchingScheduler>(draft_orchestrator, draft_config);

    auto main_child = std::make_shared<ContinuousBatchingPipelineTestHelper::SpeculativeChildHelper>(main_scheduler);
    auto draft_child = std::make_shared<ContinuousBatchingPipelineTestHelper::SpeculativeChildHelper>(draft_scheduler);
    ContinuousBatchingPipelineTestHelper::SpeculativeImplHelper spec(main_child, draft_child);

    const size_t effective_cap = 4 * TEST_BLOCK_SIZE;
    ASSERT_EQ(spec.get_max_request_tokens(), std::optional<size_t>(effective_cap));

    GenerationConfig one_tok_cfg = utils::get_greedy_config();
    one_tok_cfg.num_assistant_tokens = 2;
    one_tok_cfg.max_new_tokens = 1;

    GenerationConfig multi_tok_cfg = utils::get_greedy_config();
    multi_tok_cfg.num_assistant_tokens = 2;
    multi_tok_cfg.max_new_tokens = 4;

    std::vector<int64_t> tokens_at_cap(effective_cap, 1);
    ov::Tensor input_at_cap(ov::element::i64, {1, effective_cap}, tokens_at_cap.data());
    EXPECT_THROW(spec.add_request(1, input_at_cap, multi_tok_cfg), ov::Exception);
    EXPECT_FALSE(draft_child->has_non_finished_requests());
    EXPECT_FALSE(main_child->has_non_finished_requests());

    EXPECT_NO_THROW(spec.add_request(2, input_at_cap, one_tok_cfg));
    EXPECT_TRUE(draft_child->has_non_finished_requests());
    EXPECT_TRUE(main_child->has_non_finished_requests());

    std::vector<int64_t> tokens_fitting(effective_cap - 1, 1);
    ov::Tensor input_fitting(ov::element::i64, {1, effective_cap - 1}, tokens_fitting.data());
    EXPECT_NO_THROW(spec.add_request(3, input_fitting, multi_tok_cfg));
}
