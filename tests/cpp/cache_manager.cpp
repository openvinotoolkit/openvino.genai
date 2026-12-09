// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>
#include <filesystem>
#include <limits>
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "continuous_batching/scheduler.hpp"
#include "continuous_batching/cache/cache_orchestrator.hpp"
#include "continuous_batching/cache/kv_cache_manager.hpp"
#include "continuous_batching/cache/kv_cache_disk_layout.hpp"
#include "continuous_batching/preempted_request_restorer.hpp"
#include "helper.hpp"
#include "utils.hpp"

using namespace ov::genai;

size_t get_total_allocated_bytes(std::shared_ptr<KVCacheManager> cache_manager) {
    size_t allocated_bytes = 0;
    for (size_t i = 0; i < cache_manager->get_num_layers(); i++) {
        auto key_cache = cache_manager->get_key_cache(i);
        auto value_cache = cache_manager->get_value_cache(i);
        allocated_bytes += key_cache.get_byte_size() + value_cache.get_byte_size();
    }
    return allocated_bytes;
}

size_t get_num_kv_blocks(size_t cache_size, size_t block_size_bytes) {
    size_t cache_size_in_bytes = cache_size * 1024 * 1024 * 1024; // convert GBs to bytes
    return cache_size_in_bytes / block_size_bytes;
}

TEST(TestCacheManager, test_cache_size_param) {
    ov::Core core;
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.num_kv_blocks = 0;
    scheduler_config.cache_size = 2;
    scheduler_config.max_num_seqs = 2;

    const std::string device = "CPU";
    const size_t num_decoder_layers = 12;
    ov::InferRequest request = core.compile_model(get_dummy_model(core, num_decoder_layers)).create_infer_request();

    auto cache_manager = std::make_shared<KVCacheManager>(request);
    ASSERT_EQ(num_decoder_layers, cache_manager->get_num_layers());
    const size_t num_kv_blocks = get_num_kv_blocks(scheduler_config.cache_size, cache_manager->get_block_size_in_bytes());

    auto block_manager = BlockManager(num_kv_blocks, false, cache_manager->get_block_size(), cache_manager->get_num_layers());
    cache_manager->allocate_cache_if_needed(block_manager.get_total_block_count());

    const size_t kv_cache_total_size = scheduler_config.cache_size * 1024 * 1024 * 1024;
    const size_t cpu_block_size_total = cache_manager->get_block_size_in_bytes();
    size_t expected_size = kv_cache_total_size / cpu_block_size_total * cpu_block_size_total;
    ASSERT_EQ(get_total_allocated_bytes(cache_manager), expected_size);
}


TEST(TestCacheManager, cache_offload_is_rejected_for_models_with_qsa_index_caches) {
    ov::Core core;
    auto model = get_dummy_model(core, 2);
    auto index_cache = std::make_shared<ov::op::v0::Parameter>(
        ov::element::f32,
        ov::PartialShape{ov::Dimension::dynamic(), 2, 32, 8});
    index_cache->get_output_tensor(0).set_names({"block_index_keys_cache.0"});
    model->add_parameters({index_cache});
    ov::InferRequest request = core.compile_model(model).create_infer_request();
    auto get_available_memory = [](const std::string&, size_t) {
        return std::numeric_limits<size_t>::max();
    };

    SchedulerConfig config;
    config.num_kv_blocks = 16;
    config.enable_prefix_caching = true;
    EXPECT_NO_THROW(CacheOrchestrator::create(request, config, get_available_memory));

    SchedulerConfig offload_config = config;
    offload_config.cache_offload = CacheOffloadConfig{};
    offload_config.cache_offload->ssd_cache_capacity_gb = 1.0 / 1024;
    offload_config.cache_offload->kv_cache_dir = std::filesystem::temp_directory_path().string();
    EXPECT_THROW(CacheOrchestrator::create(request, offload_config, get_available_memory), ov::Exception);
}

TEST(TestCacheManager, device_only_restore_does_not_read_the_offload_store) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(get_dummy_model(core, 2), "CPU").create_infer_request();
    const std::filesystem::path kv_cache_dir =
        std::filesystem::temp_directory_path() /
        ("genai_device_only_restore_" + std::to_string(::testing::UnitTest::GetInstance()->random_seed()));
    std::filesystem::create_directories(kv_cache_dir);

    SchedulerConfig config;
    config.num_kv_blocks = 3;
    config.enable_prefix_caching = true;
    config.cache_offload = CacheOffloadConfig{};
    config.cache_offload->ssd_cache_capacity_gb = 1.0 / 1024;
    config.cache_offload->kv_cache_dir = kv_cache_dir.string();
    {
        auto orchestrator = CacheOrchestrator::create(request, config, [](const std::string&, size_t) {
            return std::numeric_limits<size_t>::max();
        });
        // schedule() allocates the device cache in a pipeline; the store reads overwritten blocks from it.
        orchestrator->allocate_cache_if_needed();
        const size_t prompt_len = orchestrator->get_block_size(CacheType::KV_CACHE) * 3;
        const auto make_group = [&](uint64_t id, int64_t token) {
            std::vector<int64_t> tokens(prompt_len, token);
            return std::make_shared<SequenceGroup>(id,
                                                   ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                   utils::get_greedy_config());
        };
        const auto compute_and_release = [&](const SequenceGroup::Ptr& group) {
            const auto sequence = group->get_running_sequences().front();
            group->schedule_tokens(prompt_len);
            orchestrator->allocate_tokens(sequence, group, prompt_len, prompt_len);
            orchestrator->mark_computed_tokens(sequence, 0, prompt_len);
            orchestrator->publish_completed_blocks(sequence, 0, prompt_len);
            orchestrator->free_sequence(sequence->get_id());
        };

        compute_and_release(make_group(0, 10));
        // Takes every device block, so the first prompt's blocks are overwritten and go to the store.
        compute_and_release(make_group(1, 20));

        const auto reader = make_group(2, 10);
        orchestrator->restore_cached_blocks(reader, std::numeric_limits<size_t>::max(), PrefixRestoreSource::DEVICE_ONLY);
        EXPECT_EQ(reader->get_num_processed_tokens(), 0);

        orchestrator->restore_cached_blocks(reader);
        EXPECT_GT(reader->get_num_processed_tokens(), 0);
        orchestrator->free_sequence(reader->get_running_sequences().front()->get_id());
    }
    std::filesystem::remove_all(kv_cache_dir);
}

TEST(TestCacheManager, released_request_reads_its_overwritten_prefix_from_the_offload_store_before_it_resumes) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(get_dummy_model(core, 2), "CPU").create_infer_request();
    const std::filesystem::path kv_cache_dir =
        std::filesystem::temp_directory_path() /
        ("genai_resume_store_read_" + std::to_string(::testing::UnitTest::GetInstance()->random_seed()));
    std::filesystem::create_directories(kv_cache_dir);

    SchedulerConfig config;
    config.num_kv_blocks = 3;
    config.enable_prefix_caching = true;
    config.cache_offload = CacheOffloadConfig{};
    config.cache_offload->ssd_cache_capacity_gb = 1.0 / 1024;
    config.cache_offload->kv_cache_dir = kv_cache_dir.string();
    {
        auto orchestrator = CacheOrchestrator::create(request, config, [](const std::string&, size_t) {
            return std::numeric_limits<size_t>::max();
        });
        orchestrator->allocate_cache_if_needed();
        const size_t prompt_len = orchestrator->get_block_size(CacheType::KV_CACHE) * 3;
        const auto make_group = [&](uint64_t id, int64_t token) {
            std::vector<int64_t> tokens(prompt_len, token);
            return std::make_shared<SequenceGroup>(id,
                                                   ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
                                                   utils::get_greedy_config());
        };
        const auto compute_and_release = [&](const SequenceGroup::Ptr& group) {
            const auto sequence = group->get_running_sequences().front();
            group->schedule_tokens(prompt_len);
            orchestrator->allocate_tokens(sequence, group, prompt_len, prompt_len);
            orchestrator->mark_computed_tokens(sequence, 0, prompt_len);
            orchestrator->publish_completed_blocks(sequence, 0, prompt_len);
            orchestrator->free_sequence(sequence->get_id());
            group->clear_scheduled_tokens();
        };

        // Released by priority scheduling after it computed its prompt.
        const auto released = make_group(0, 10);
        compute_and_release(released);
        PreemptedRequestRestorer restorer;
        restorer.on_full_preemption(released, prompt_len);
        // Takes every device block, so the released request's blocks are overwritten and go to the store.
        compute_and_release(make_group(1, 20));

        // The step hands the request out instead of restoring it, once, and it waits.
        restorer.restore(released, *orchestrator, /*read_store=*/true);
        restorer.restore(released, *orchestrator, /*read_store=*/true);
        EXPECT_EQ(released->get_num_processed_tokens(), 0);
        EXPECT_TRUE(restorer.is_reading_store(released));
        const auto reads = restorer.take_store_reads();
        ASSERT_EQ(reads.size(), 1);
        EXPECT_EQ(reads.front().first, released);
        EXPECT_EQ(reads.front().second, prompt_len);
        EXPECT_TRUE(restorer.take_store_reads().empty());

        orchestrator->warm_prefix(released, reads.front().second);
        restorer.complete_store_read(released, *orchestrator);
        EXPECT_FALSE(restorer.is_reading_store(released));
        EXPECT_GT(released->get_num_processed_tokens(), 0);
        orchestrator->free_sequence(released->get_running_sequences().front()->get_id());
    }
    std::filesystem::remove_all(kv_cache_dir);
}

TEST(TestCacheManager, test_kv_blocks_param) {
    ov::Core core;
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.num_kv_blocks = 150;
    scheduler_config.cache_size = 0;
    scheduler_config.max_num_seqs = 2;

    const size_t cpu_block_size = 32;
    const size_t num_decoder_layers = 12;

    auto block_manager = BlockManager(scheduler_config.num_kv_blocks, false, cpu_block_size, num_decoder_layers);
    ASSERT_EQ(block_manager.get_total_block_count(), scheduler_config.num_kv_blocks);
}


TEST(TestCacheManager, test_dynamic_cache_increase) {
    ov::Core core;
    SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens = 32;
    scheduler_config.num_kv_blocks = 0;
    scheduler_config.cache_size = 0;
    scheduler_config.max_num_seqs = 2;

    const std::string device = "CPU";
    const size_t num_decoder_layers = 12;

    ov::InferRequest request = core.compile_model(get_dummy_model(core, num_decoder_layers)).create_infer_request();
    auto cache_manager = std::make_shared<KVCacheManager>(request);
    size_t block_size_in_bytes = cache_manager->get_block_size_in_bytes();
    const size_t num_kv_blocks = get_num_kv_blocks(scheduler_config.cache_size, block_size_in_bytes);

    auto block_manager = BlockManager(num_kv_blocks, false, cache_manager->get_block_size(), cache_manager->get_num_layers());
    ASSERT_EQ(num_decoder_layers, cache_manager->get_num_layers());

    // check initial cache allocation
    block_manager.increase_block_count(100);
    ASSERT_EQ(block_manager.get_total_block_count(), 100);

    cache_manager->allocate_cache_if_needed(block_manager.get_total_block_count());
    ASSERT_EQ(get_total_allocated_bytes(cache_manager), 100 * block_size_in_bytes);


    // check cache increase
    block_manager.increase_block_count(200);
    ASSERT_EQ(block_manager.get_total_block_count(), 200);

    cache_manager->allocate_cache_if_needed(block_manager.get_total_block_count());
    ASSERT_EQ(get_total_allocated_bytes(cache_manager), 200 * block_size_in_bytes);


    // check that cache does not increase if new blocks were not allocated
    cache_manager->allocate_cache_if_needed(block_manager.get_total_block_count());
    ASSERT_EQ(get_total_allocated_bytes(cache_manager), 200 * block_size_in_bytes);
}

TEST(TestCacheManager, test_cpu_block_round_trip) {
    ov::Core core;
    constexpr size_t num_layers = 2;
    constexpr size_t num_blocks = 3;
    ov::InferRequest request = core.compile_model(get_dummy_model(core, num_layers)).create_infer_request();
    auto cache_manager = std::make_shared<KVCacheManager>(request);
    cache_manager->allocate_cache_if_needed(num_blocks);

    const auto layout = cache_manager->get_block_layout();
    ASSERT_EQ(layout.get_num_layers(), num_layers);

    std::vector<uint8_t> expected(layout.get_slot_size());
    for (size_t i = 0; i < expected.size(); ++i) {
        expected[i] = static_cast<uint8_t>(i);
    }

    cache_manager->write_block(1, expected);
    EXPECT_EQ(cache_manager->read_block(1), expected);
    EXPECT_NE(cache_manager->read_block(0), expected);
}

TEST(TestCacheManager, test_block_layout_matches_allocated_tensors) {
    ov::Core core;
    constexpr size_t num_layers = 2;
    constexpr size_t num_blocks = 4;
    ov::InferRequest request = core.compile_model(get_dummy_model(core, num_layers)).create_infer_request();
    auto cache_manager = std::make_shared<KVCacheManager>(request);
    cache_manager->allocate_cache_if_needed(num_blocks);

    const auto layout = cache_manager->get_block_layout();
    size_t expected_slot_size = 0;
    for (size_t layer = 0; layer < num_layers; ++layer) {
        const auto key_block_bytes = cache_manager->get_key_cache(layer).get_byte_size() / num_blocks;
        const auto value_block_bytes = cache_manager->get_value_cache(layer).get_byte_size() / num_blocks;
        EXPECT_EQ(layout.get_key_segment(layer).size, key_block_bytes);
        EXPECT_EQ(layout.get_value_segment(layer).size, value_block_bytes);
        expected_slot_size += key_block_bytes + value_block_bytes;
    }
    EXPECT_EQ(layout.get_slot_size(), expected_slot_size);
}

TEST(TestCacheManager, test_disk_layout_is_layer_key_value_ordered) {
    KVCacheDiskLayout layout({10, 20}, {3, 4});

    EXPECT_EQ(layout.get_num_layers(), 2);
    EXPECT_EQ(layout.get_slot_size(), 37);
    EXPECT_EQ(layout.get_key_segment(0).offset, 0);
    EXPECT_EQ(layout.get_key_segment(0).size, 10);
    EXPECT_EQ(layout.get_value_segment(0).offset, 10);
    EXPECT_EQ(layout.get_value_segment(0).size, 3);
    EXPECT_EQ(layout.get_key_segment(1).offset, 13);
    EXPECT_EQ(layout.get_value_segment(1).offset, 33);
    EXPECT_EQ(layout.get_slot_offset(2), 74);
}

namespace {

SchedulerConfig make_prefix_caching_config(size_t cache_size, size_t num_kv_blocks) {
    SchedulerConfig config;
    config.cache_size = cache_size;
    config.num_kv_blocks = num_kv_blocks;
    config.enable_prefix_caching = true;
    return config;
}

}  // namespace

TEST(TestCacheManager, hidden_states_take_their_share_of_cache_size) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(get_dummy_model(core, 12)).create_infer_request();
    const auto unlimited_memory = [](const std::string&, size_t) {
        return std::numeric_limits<size_t>::max();
    };
    const KVCacheManager kv_cache_manager(request);
    const size_t block_size = kv_cache_manager.get_block_size();
    const size_t kv_block_bytes = kv_cache_manager.get_block_size_in_bytes();
    ASSERT_EQ(kv_block_bytes % block_size, 0);
    // Hidden states as large per token as KV, so each block costs twice its KV size.
    const size_t hidden_state_bytes_per_token = kv_block_bytes / block_size;
    const size_t budget_bytes = 1024ULL * 1024ULL * 1024ULL;

    SchedulerConfig kv_only = make_prefix_caching_config(1, 0);
    CacheOrchestrator::create(request, kv_only, unlimited_memory);
    SchedulerConfig with_hidden_states = make_prefix_caching_config(1, 0);
    CacheOrchestrator::create(request, with_hidden_states, unlimited_memory, hidden_state_bytes_per_token);

    EXPECT_EQ(kv_only.num_kv_blocks, budget_bytes / kv_block_bytes);
    EXPECT_EQ(with_hidden_states.num_kv_blocks, budget_bytes / (2 * kv_block_bytes));
}

TEST(TestCacheManager, hidden_states_count_against_available_memory_for_explicit_kv_blocks) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(get_dummy_model(core, 12)).create_infer_request();
    constexpr size_t num_kv_blocks = 16;
    const size_t kv_bytes = num_kv_blocks * KVCacheManager(request).get_block_size_in_bytes();
    const auto exactly_kv_memory = [kv_bytes](const std::string&, size_t) {
        return kv_bytes;
    };

    SchedulerConfig kv_only = make_prefix_caching_config(0, num_kv_blocks);
    EXPECT_NO_THROW(CacheOrchestrator::create(request, kv_only, exactly_kv_memory));
    SchedulerConfig with_hidden_states = make_prefix_caching_config(0, num_kv_blocks);
    EXPECT_THROW(CacheOrchestrator::create(request, with_hidden_states, exactly_kv_memory, 1), ov::Exception);
}
