// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <limits>

#include "openvino/runtime/core.hpp"
#include "openvino/op/concat.hpp"
#include "continuous_batching/cache/cache_orchestrator.hpp"
#include "continuous_batching/cache/kv_cache_manager.hpp"
#include "continuous_batching/cache/linear_attention_cache_manager.hpp"
#include "continuous_batching/cache/block_manager.hpp"
#include "continuous_batching/scheduler.hpp"
#include "sequence_group.hpp"
#include "utils.hpp"
#include "helper.hpp"

namespace {

using namespace ov::genai;

constexpr size_t TEST_BLOCK_SIZE = 4;
constexpr size_t TEST_NUM_DECODER_LAYERS = 12;

std::shared_ptr<ov::Model> create_hybrid_model(ov::Core core, size_t num_layers) {
    ov::NodeVector keys, values, conv_states;
    ov::ParameterVector params;
    ov::element::Type kv_cache_type = core.get_property("CPU", ov::hint::kv_cache_precision);

    // KV cache inputs: key_cache.i, value_cache.i
    auto kv_shape = ov::PartialShape::dynamic(4);
    kv_shape[1] = 12;
    kv_shape[2] = 64;
    kv_shape[3] = 64;

    for (size_t i = 0; i < num_layers; i++) {
        auto key = std::make_shared<ov::op::v0::Parameter>(kv_cache_type, kv_shape);
        auto value = std::make_shared<ov::op::v0::Parameter>(kv_cache_type, kv_shape);
        key->get_output_tensor(0).set_names({"key_cache." + std::to_string(i)});
        value->get_output_tensor(0).set_names({"value_cache." + std::to_string(i)});
        keys.push_back(key);
        values.push_back(value);
        params.push_back(key);
        params.push_back(value);
    }

    // Linear attention cache inputs: conv_state_table.i
    auto la_shape = ov::PartialShape::dynamic(3);
    la_shape[1] = 256;
    la_shape[2] = 128;

    for (size_t i = 0; i < num_layers; i++) {
        auto conv_state = std::make_shared<ov::op::v0::Parameter>(kv_cache_type, la_shape);
        conv_state->get_output_tensor(0).set_names({"conv_state_table." + std::to_string(i)});
        conv_states.push_back(conv_state);
        params.push_back(conv_state);
    }

    const auto& concat1 = std::make_shared<ov::op::v0::Concat>(keys, 1);
    const auto& concat2 = std::make_shared<ov::op::v0::Concat>(values, 1);
    const auto& concat3 = std::make_shared<ov::op::v0::Concat>(conv_states, 1);

    return std::make_shared<ov::Model>(
        ov::OutputVector{concat1, concat2, concat3},
        params);
}

std::shared_ptr<ov::Model> create_state_table_model(ov::Core core, const std::vector<std::string>& state_table_names) {
    ov::OutputVector outputs;
    ov::ParameterVector params;
    ov::element::Type kv_cache_type = core.get_property("CPU", ov::hint::kv_cache_precision);

    auto state_shape = ov::PartialShape::dynamic(3);
    state_shape[1] = 256;
    state_shape[2] = 128;

    for (const std::string& state_table_name : state_table_names) {
        auto state = std::make_shared<ov::op::v0::Parameter>(kv_cache_type, state_shape);
        state->get_output_tensor(0).set_names({state_table_name});
        params.push_back(state);
        outputs.push_back(state->output(0));
    }

    return std::make_shared<ov::Model>(outputs, params);
}

/// Creates a SequenceGroup with optional forks.
SequenceGroup::Ptr create_sequence_group(uint64_t request_id, size_t num_sequences = 1) {
    std::vector<int64_t> tokens = {0, 1, 2, 3};
    auto group = std::make_shared<SequenceGroup>(
        request_id,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_beam_search_config());

    // Fork additional sequences if needed.
    auto parent = group->get_running_sequences().at(0);
    for (size_t i = 1; i < num_sequences; ++i) {
        group->fork_sequence(parent);
    }

    return group;
}

std::shared_ptr<CacheOrchestrator> create_hybrid_orchestrator(
        size_t num_kv_blocks,
        size_t num_la_blocks,
        size_t kv_block_size = TEST_BLOCK_SIZE,
        size_t num_layers = 1,
        size_t la_fixed_blocks_per_seq = 1) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(
        create_hybrid_model(core, TEST_NUM_DECODER_LAYERS)).create_infer_request();

    auto kv_manager = std::make_unique<KVCacheManager>(request);
    auto kv_block_manager = std::make_unique<BlockManager>(
        num_kv_blocks, false, kv_block_size, num_layers);

    auto orchestrator = std::make_shared<CacheOrchestrator>();
    orchestrator->register_cache_type(
        CacheType::KV_CACHE, std::move(kv_manager), std::move(kv_block_manager));

    auto la_manager = std::make_unique<LinearAttentionCacheManager>(request);
    auto la_block_manager = std::make_unique<BlockManager>(
        num_la_blocks,
        false,  // no prefix caching
        1,      // block_size = 1 token (one sequence per block)
        1,      // one logical block table for all LA layers
        la_fixed_blocks_per_seq);  // fixed blocks per sequence

    orchestrator->register_cache_type(
        CacheType::LINEAR_ATTENTION_CACHE, std::move(la_manager), std::move(la_block_manager));

    return orchestrator;
}

}  // namespace

TEST(TestLinearAttentionCacheManager, HasCacheInputsIgnoresMalformedStateTableSuffixes) {
    ov::Core core;
    ov::CompiledModel compiled_model = core.compile_model(create_state_table_model(core,
        {"conv_state_table.",
         "conv_state_table.12x",
         "conv_state_table.18446744073709551616"}));

    EXPECT_FALSE(LinearAttentionCacheManager::has_cache_inputs(compiled_model));
}

TEST(TestLinearAttentionCacheManager, HasCacheInputsAcceptsLargeStateTableSuffixes) {
    ov::Core core;
    ov::CompiledModel compiled_model = core.compile_model(create_state_table_model(core,
        {"conv_state_table.878332661264156340"}));

    EXPECT_TRUE(LinearAttentionCacheManager::has_cache_inputs(compiled_model));
}

TEST(TestLinearAttentionCacheManager, ConstructorAcceptsLargeStateTableSuffixes) {
    ov::Core core;
    ov::CompiledModel compiled_model = core.compile_model(create_state_table_model(core,
        {"conv_state_table.878332661264156340",
         "conv_state_table.18446744073709551616", // invalid
         "conv_state_table.0"}));  // valid
    ov::InferRequest request = compiled_model.create_infer_request();

    ASSERT_TRUE(LinearAttentionCacheManager::has_cache_inputs(compiled_model));
    LinearAttentionCacheManager manager(request);
    manager.allocate_cache_if_needed(3);

    EXPECT_EQ(manager.get_num_layers(), 2);
    EXPECT_EQ(manager.get_num_cache_tensors(), 2);
    EXPECT_EQ(request.get_tensor("conv_state_table.878332661264156340").get_shape(), (ov::Shape{3, 256, 128}));
    EXPECT_EQ(request.get_tensor("conv_state_table.0").get_shape(), (ov::Shape{3, 256, 128}));
}

TEST(TestLinearAttentionCacheManager, ZeroBlocksClearsOnlyRequestedPhysicalBlocks) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(create_state_table_model(core, {"conv_state_table.0"}))
                                      .create_infer_request();

    LinearAttentionCacheManager manager(request);
    manager.allocate_cache_if_needed(2);

    ov::Tensor tensor = request.get_tensor("conv_state_table.0");
    std::memset(tensor.data(), 0x7f, tensor.get_byte_size());

    manager.zero_blocks({1});

    const size_t block_size_in_bytes = tensor.get_byte_size() / tensor.get_shape()[0];
    const uint8_t* data = static_cast<const uint8_t*>(tensor.data());
    EXPECT_TRUE(std::all_of(data, data + block_size_in_bytes, [](uint8_t value) { return value == 0x7f; }));
    EXPECT_TRUE(std::all_of(data + block_size_in_bytes,
                            data + 2 * block_size_in_bytes,
                            [](uint8_t value) { return value == 0; }));
}

TEST(TestCacheOrchestratorHybrid, AppendSlotsZerosReusedLinearAttentionBlockForNewSequence) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(create_hybrid_model(core, TEST_NUM_DECODER_LAYERS))
                                      .create_infer_request();

    auto kv_manager = std::make_unique<KVCacheManager>(request);
    auto kv_block_manager = std::make_unique<BlockManager>(4, false, TEST_BLOCK_SIZE, 1);
    auto la_manager = std::make_unique<LinearAttentionCacheManager>(request);
    auto la_block_manager = std::make_unique<BlockManager>(1, false, 1, 1, 1);

    auto orchestrator = std::make_shared<CacheOrchestrator>();
    orchestrator->register_cache_type(CacheType::KV_CACHE, std::move(kv_manager), std::move(kv_block_manager));
    orchestrator->register_cache_type(CacheType::LINEAR_ATTENTION_CACHE,
                                      std::move(la_manager),
                                      std::move(la_block_manager));

    SchedulerConfig config;
    config.max_num_batched_tokens = 16;
    config.dynamic_split_fuse = false;
    config.max_num_seqs = 1;
    ContinuousBatchingScheduler scheduler(orchestrator, config);

    std::vector<int64_t> first_tokens = {1, 2, 3, 4};
    auto first_group = std::make_shared<SequenceGroup>(
        0,
        ov::Tensor(ov::element::i64, {first_tokens.size()}, first_tokens.data()),
        utils::get_greedy_config());
    const auto first_seq_id = first_group->get_running_sequences()[0]->get_id();
    std::vector<SequenceGroup::Ptr> first_requests = {first_group};
    std::ignore = scheduler.schedule(first_requests);

    ov::Tensor tensor = request.get_tensor("conv_state_table.0");
    std::memset(tensor.data(), 0x7f, tensor.get_byte_size());
    scheduler.free_sequence(first_seq_id);

    std::vector<int64_t> second_tokens = {5, 6, 7, 8};
    auto second_group = std::make_shared<SequenceGroup>(
        1,
        ov::Tensor(ov::element::i64, {second_tokens.size()}, second_tokens.data()),
        utils::get_greedy_config());
    std::vector<SequenceGroup::Ptr> second_requests = {second_group};
    std::ignore = scheduler.schedule(second_requests);

    const uint8_t* data = static_cast<const uint8_t*>(tensor.data());
    EXPECT_TRUE(std::all_of(data, data + tensor.get_byte_size(), [](uint8_t value) { return value == 0; }));

    const auto second_seq_id = second_group->get_running_sequences()[0]->get_id();
    scheduler.free_sequence(second_seq_id);
}

TEST(TestCacheOrchestratorHybrid, SharedLinearAttentionRegistersSingleBlockTableLayer) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(get_dummy_hybrid_model(core,
                                                                         /*kv_num_layers=*/3,
                                                                         /*la_num_layers=*/3))
                                      .create_infer_request();

    SchedulerConfig config;
    config.num_kv_blocks = 4;
    config.num_linear_attention_blocks = 2;
    config.max_num_seqs = 2;

    auto orchestrator = CacheOrchestrator::create(request,
                                                  config,
                                                  [](const std::string&, size_t) {
                                                      return std::numeric_limits<size_t>::max();
                                                  });

    auto sequence_group = create_sequence_group(99);
    Sequence::Ptr sequence = sequence_group->get_running_sequences().front();
    orchestrator->allocate_tokens(sequence, sequence_group, 1, sequence_group->get_prompt_len());

    const auto& kv_block_tables = orchestrator->get_kv_block_tables(sequence->get_id());
    ASSERT_EQ(kv_block_tables.size(), 1);
    ASSERT_EQ(kv_block_tables[0].size(), 1);

    const auto& la_block_table = orchestrator->get_linear_attention_block_table(sequence->get_id());
    ASSERT_EQ(la_block_table.size(), 1);

    orchestrator->free_sequence(sequence->get_id());
}

TEST(TestCacheOrchestratorHybrid, SchedulerEmitsSpeculativeLinearAttentionCheckpointPaging) {
    constexpr size_t num_candidates = 3;
    auto orchestrator = create_hybrid_orchestrator(
        /*num_kv_blocks=*/4,
        /*num_la_blocks=*/5,
        TEST_BLOCK_SIZE,
        /*num_layers=*/1,
        /*la_fixed_blocks_per_seq=*/1);

    SchedulerConfig config;
    config.max_num_batched_tokens = 4;
    config.dynamic_split_fuse = false;
    config.max_num_seqs = 1;
    ContinuousBatchingScheduler scheduler(orchestrator, config);

    std::vector<int64_t> tokens = {1, 2, 3, 4};
    auto group = std::make_shared<SequenceGroup>(
        400,
        ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()),
        utils::get_greedy_config());
    const auto seq_id = group->get_running_sequences().at(0)->get_id();

    std::vector<SequenceGroup::Ptr> requests = {group};
    std::ignore = scheduler.schedule(requests);
    group->finish_iteration();
    group->get_running_sequences().front()->append_token(42, 0.9f);
    group->update_processed_tokens_num(tokens.size());
    group->set_num_validated_tokens(num_candidates);
    const auto output = scheduler.schedule(requests);

    const auto paging_it = output.m_linear_attention_paging_data.find(seq_id);
    ASSERT_NE(paging_it, output.m_linear_attention_paging_data.end());
    const auto& paging = paging_it->second;
    ASSERT_EQ(paging.block_indices.size(), num_candidates + 2);
    EXPECT_EQ(paging.past_length, tokens.size());
    EXPECT_EQ(paging.cache_interval, 1);
    EXPECT_TRUE(paging.is_speculative);
    EXPECT_EQ(paging.num_processed_tokens_before, tokens.size());

    const auto committed_block = orchestrator->get_linear_attention_block_table(seq_id).front()->get_index();
    EXPECT_EQ(paging.block_indices.front(), committed_block);
    for (size_t idx = 1; idx < paging.block_indices.size(); ++idx) {
        EXPECT_NE(paging.block_indices[idx], committed_block);
    }

    scheduler.release_linear_attention_checkpoints(seq_id);
    scheduler.free_sequence(seq_id);
}

TEST(TestCacheOrchestratorHybrid, CreateAcceptsCacheIntervalMultiplierForHybridModel) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(get_dummy_hybrid_model(core,
                                                                         /*kv_num_layers=*/3,
                                                                         /*la_num_layers=*/3))
                                      .create_infer_request();

    SchedulerConfig config;
    config.num_kv_blocks = 4;
    config.num_linear_attention_blocks = 2;
    config.enable_prefix_caching = true;
    config.cache_interval_multiplier = 4;

    EXPECT_NO_THROW(CacheOrchestrator::create(request,
                                              config,
                                              [](const std::string&, size_t) {
                                                  return std::numeric_limits<size_t>::max();
                                              }));
}

// Checkpoints at message boundaries live outside the LA block manager, so the offload tier gets them from
// LinearAttentionCheckpointCache: a new orchestrator on the same store restores the prefix from it.
TEST(TestCacheOrchestratorHybrid, MessageCheckpointsComeBackFromTheOffloadStoreAfterARestart) {
    const auto store_dir = std::filesystem::temp_directory_path() / "ov_genai_message_checkpoint_offload_test";
    std::filesystem::remove_all(store_dir);
    std::filesystem::create_directories(store_dir);
    ov::Core core;
    auto request = core.compile_model(get_dummy_hybrid_model(core, 1, 1), "CPU").create_infer_request();
    SchedulerConfig config;
    config.num_kv_blocks = 8;
    config.cache_interval_multiplier = 4;
    config.enable_prefix_caching = true;
    config.linear_attention_checkpoint_mode = LinearAttentionCheckpointMode::MESSAGE_BOUNDARY;
    config.cache_offload = CacheOffloadConfig{};
    config.cache_offload->ssd_cache_capacity_gb = 1.0 / 1024;
    config.cache_offload->kv_cache_dir = store_dir.string();
    config.cache_offload->write_policy = CacheOffloadWritePolicy::WRITE_THROUGH;
    const auto unlimited_memory = [](const std::string&, size_t) {
        return std::numeric_limits<size_t>::max();
    };
    const auto make_group = [](uint64_t id, size_t length) {
        std::vector<int64_t> tokens(length, 10);
        return std::make_shared<SequenceGroup>(
            id, ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()), utils::get_greedy_config());
    };

    size_t block_size = 0;
    {
        SchedulerConfig writer_config = config;
        auto orchestrator = CacheOrchestrator::create(request, writer_config, unlimited_memory, 0, "test-model");
        block_size = orchestrator->get_block_size(CacheType::KV_CACHE);
        const auto writer = make_group(1, block_size * 2);
        const auto sequence = writer->get_running_sequences().front();
        writer->schedule_tokens(block_size);
        orchestrator->allocate_tokens(sequence, writer, block_size, writer->get_prompt_len());
        // A pipeline step allocates the device cache the offload tiers copy from.
        orchestrator->allocate_cache_if_needed();
        orchestrator->make_linear_attention_step_paging(writer,
                                                        sequence->get_id(),
                                                        orchestrator->get_linear_attention_block_table(sequence->get_id()),
                                                        0);
        orchestrator->mark_computed_tokens(sequence, 0, block_size);
        orchestrator->publish_completed_blocks(sequence, 0, block_size);
        orchestrator->free_sequence(sequence->get_id());
        // Destroying the orchestrator writes out what its offload tiers queued.
    }

    SchedulerConfig reader_config = config;
    auto orchestrator = CacheOrchestrator::create(request, reader_config, unlimited_memory, 0, "test-model");
    const auto reader = make_group(2, block_size * 2);
    orchestrator->restore_cached_blocks(reader);
    EXPECT_EQ(reader->get_num_processed_tokens(), block_size);
    const auto statistics = orchestrator->get_offload_coordinator().get_statistics();
    EXPECT_EQ(statistics.la.num_loaded, 1u);
    orchestrator->free_sequence(reader->get_running_sequences().front()->get_id());
    orchestrator.reset();
    std::filesystem::remove_all(store_dir);
}

TEST(TestCacheOrchestratorHybrid, MessageCheckpointRestoreDoesNotCommitKVWithoutLACapacity) {
    ov::Core core;
    auto request = core.compile_model(get_dummy_hybrid_model(core, 1, 1)).create_infer_request();
    SchedulerConfig config;
    config.num_kv_blocks = 8;
    config.cache_interval_multiplier = 4;
    config.enable_prefix_caching = true;
    config.linear_attention_checkpoint_mode = LinearAttentionCheckpointMode::MESSAGE_BOUNDARY;
    auto orchestrator = CacheOrchestrator::create(
        request, config, [](const std::string&, size_t) { return std::numeric_limits<size_t>::max(); });
    const size_t block_size = orchestrator->get_block_size(CacheType::KV_CACHE);
    const auto make_group = [&](uint64_t id, int64_t token) {
        std::vector<int64_t> tokens(block_size * 2, token);
        return std::make_shared<SequenceGroup>(
            id, ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()), utils::get_greedy_config());
    };

    const auto writer = make_group(1, 10);
    const auto writer_sequence = writer->get_running_sequences().front();
    const uint64_t writer_id = writer_sequence->get_id();
    writer->schedule_tokens(block_size);
    orchestrator->allocate_tokens(writer_sequence, writer, block_size, writer->get_prompt_len());
    const auto paging = orchestrator->make_linear_attention_step_paging(
        writer, writer_id, orchestrator->get_linear_attention_block_table(writer_id), 0);
    ASSERT_EQ(paging.block_indices.size(), 2);
    ASSERT_NE(paging.block_indices.front(), paging.block_indices.back());
    orchestrator->mark_computed_tokens(writer_sequence, 0, block_size);
    orchestrator->publish_completed_blocks(writer_sequence, 0, block_size);
    orchestrator->free_sequence(writer_id);

    const auto holder = make_group(2, 20);
    const auto holder_sequence = holder->get_running_sequences().front();
    orchestrator->allocate_tokens(holder_sequence, holder, 1, holder->get_prompt_len());
    const auto reader = make_group(3, 10);
    const uint64_t reader_id = reader->get_running_sequences().front()->get_id();
    // The saved state and the holder's live slot fill the two-block LA pool.
    orchestrator->restore_cached_blocks(reader);
    EXPECT_EQ(reader->get_num_processed_tokens(), 0);
    EXPECT_FALSE(orchestrator->has_block_table(reader_id));

    orchestrator->free_sequence(holder_sequence->get_id());
    orchestrator->restore_cached_blocks(reader);
    EXPECT_EQ(reader->get_num_processed_tokens(), block_size);
    EXPECT_TRUE(orchestrator->has_block_table(reader_id));
    orchestrator->free_sequence(reader_id);
}

TEST(TestCacheOrchestratorHybrid, AdaptiveCacheIntervalMultiplierScalesWithStateSize) {
    using ov::genai::CacheOrchestrator;
    // Small LA state relative to a KV block keeps the default multiplier (fine-grained reuse).
    EXPECT_EQ(CacheOrchestrator::adaptive_cache_interval_multiplier(/*la=*/1024, /*kv=*/4096),
              DEFAULT_LINEAR_ATTENTION_CACHE_INTERVAL_MULTIPLIER);
    EXPECT_EQ(CacheOrchestrator::adaptive_cache_interval_multiplier(/*la=*/4096, /*kv=*/4096),
              DEFAULT_LINEAR_ATTENTION_CACHE_INTERVAL_MULTIPLIER);

    // Large recurrent state (e.g. hybrid SSM): multiplier grows ~ la/kv so one LA
    // checkpoint costs about one KV block, instead of exhausting the cache budget.
    // 51 MiB LA state vs 512 KiB KV block -> ratio ~102.
    EXPECT_EQ(CacheOrchestrator::adaptive_cache_interval_multiplier(/*la=*/size_t(51) * 1024 * 1024,
                                                                    /*kv=*/size_t(512) * 1024),
              102u);

    // Clamped to the upper bound for very large states.
    EXPECT_EQ(CacheOrchestrator::adaptive_cache_interval_multiplier(/*la=*/size_t(4096) * 1024 * 1024,
                                                                    /*kv=*/size_t(64) * 1024),
              CacheOrchestrator::MAX_ADAPTIVE_CACHE_INTERVAL_MULTIPLIER);

    // Degenerate kv block size falls back to the default multiplier (no divide-by-zero).
    EXPECT_EQ(CacheOrchestrator::adaptive_cache_interval_multiplier(/*la=*/1024, /*kv=*/0),
              DEFAULT_LINEAR_ATTENTION_CACHE_INTERVAL_MULTIPLIER);

    // A near-max LA block size must not overflow the ceil-division and still clamps to MAX.
    EXPECT_EQ(CacheOrchestrator::adaptive_cache_interval_multiplier(
                  /*la=*/std::numeric_limits<size_t>::max(), /*kv=*/4096),
              CacheOrchestrator::MAX_ADAPTIVE_CACHE_INTERVAL_MULTIPLIER);
}

// The OOM-drop (GenerationStatus::IGNORED) surfaces an actionable error at the call sites that
// would otherwise discard the status (CB adapter overloads and the VLM result conversion).
TEST(TestCacheOrchestratorHybrid, AssertRequestWasScheduledThrowsOnIgnored) {
    constexpr uint64_t request_id = 7;
    // IGNORED == request dropped by the scheduler (out of cache budget) -> must throw.
    EXPECT_THROW(ov::genai::utils::assert_request_was_scheduled(GenerationStatus::IGNORED, request_id),
                 ov::Exception);

    // All terminal/active states that represent real results must pass through untouched.
    EXPECT_NO_THROW(ov::genai::utils::assert_request_was_scheduled(GenerationStatus::FINISHED, request_id));
    EXPECT_NO_THROW(ov::genai::utils::assert_request_was_scheduled(GenerationStatus::STOP, request_id));
    EXPECT_NO_THROW(ov::genai::utils::assert_request_was_scheduled(GenerationStatus::CANCEL, request_id));
    EXPECT_NO_THROW(ov::genai::utils::assert_request_was_scheduled(GenerationStatus::RUNNING, request_id));
}

TEST(TestCacheOrchestratorHybrid, CreateIgnoresCacheIntervalMultiplierWithoutLinearAttentionCache) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(get_dummy_model(core, /*num_layers=*/3))
                                      .create_infer_request();

    SchedulerConfig config;
    config.num_kv_blocks = 4;
    config.cache_interval_multiplier = 4;

    EXPECT_NO_THROW(CacheOrchestrator::create(request,
                                              config,
                                              [](const std::string&, size_t) {
                                                  return std::numeric_limits<size_t>::max();
                                              }));
}

/// @test RequiredTokens_UsesMax
/// Verify that required_tokens_count() returns the maximum deficit across all cache types.
///
/// Setup: hybrid orchestrator with variable-size KV cache and fixed-size linear-attention cache.
///
/// Scenario: build a sequence group with two running sequences and compare the orchestrator
/// result against direct per-type calculations.
///
/// Expected: required_tokens_count() equals max(kv_required_tokens_count, la_required_tokens_count).
TEST(TestCacheOrchestratorHybrid, RequiredTokens_UsesMax) {
    auto orchestrator = create_hybrid_orchestrator(
        /*num_kv_blocks=*/4,
        /*num_la_blocks=*/2,
        TEST_BLOCK_SIZE,
        /*num_layers=*/1,
        /*la_fixed_blocks_per_seq=*/1);

    auto seq_group = create_sequence_group(100, /*num_sequences=*/2);
    auto running = seq_group->get_running_sequences();
    auto seq1 = running[0];
    auto seq2 = running[1];

    // Establish non-empty block tables.
    orchestrator->allocate_tokens(seq1, seq_group, 1, seq_group->get_prompt_len());
    orchestrator->allocate_tokens(seq2, seq_group, 1, seq_group->get_prompt_len());

    // Compare orchestrator aggregation with direct per-type computations.
    seq_group->schedule_tokens(5);

    const size_t kv_required_tokens = orchestrator->get_block_manager(CacheType::KV_CACHE).required_tokens_count(seq_group);
    const size_t la_required_tokens = orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE).required_tokens_count(seq_group);
    const size_t expected = std::max(kv_required_tokens, la_required_tokens);

    const size_t actual = orchestrator->required_tokens_count(seq_group);
    EXPECT_EQ(actual, expected);

    orchestrator->free_sequence(seq1->get_id());
    orchestrator->free_sequence(seq2->get_id());
}

/// @test NumFreeBlocks_UsesMin
/// Verify that num_free_blocks() returns the minimum free blocks across all cache types.
///
/// Scenario:
///   1. Initially: KV has 8 free blocks, LA has 4 free blocks, so min is 4.
///   2. Allocate 2 sequences: fixed-size LA has 2 free blocks, so min is 2.
///   3. Free 1 sequence: fixed-size LA has 3 free blocks, so min is 3.
TEST(TestCacheOrchestratorHybrid, NumFreeBlocks_UsesMin) {
    auto orchestrator = create_hybrid_orchestrator(
        /*num_kv_blocks=*/8,
        /*num_la_blocks=*/4,
        TEST_BLOCK_SIZE,
        /*num_layers=*/1,
        /*la_fixed_blocks_per_seq=*/1);

    EXPECT_EQ(orchestrator->num_free_blocks(), 4);

    auto seq_group_1 = create_sequence_group(101, /*num_sequences=*/2);
    auto running_1 = seq_group_1->get_running_sequences();
    orchestrator->allocate_tokens(running_1[0], seq_group_1, 1, seq_group_1->get_prompt_len());
    orchestrator->allocate_tokens(running_1[1], seq_group_1, 1, seq_group_1->get_prompt_len());

    EXPECT_EQ(orchestrator->num_free_blocks(), 2);

    orchestrator->free_sequence(running_1[0]->get_id());

    EXPECT_EQ(orchestrator->num_free_blocks(), 3);

    orchestrator->free_sequence(running_1[1]->get_id());
}

/// @test GrowFixedSize_OnlyAffectsFixed
/// Verify that grow_fixed_size_capacity() only affects fixed-size-per-sequence cache types,
/// not variable-size types like KV.
///
/// Expected: LA capacity grows by the requested number of sequence slots, while KV is unchanged.
TEST(TestCacheOrchestratorHybrid, GrowFixedSize_OnlyAffectsFixed) {
    auto orchestrator = create_hybrid_orchestrator(
        /*num_kv_blocks=*/4,
        /*num_la_blocks=*/2,
        TEST_BLOCK_SIZE,
        /*num_layers=*/1,
        /*la_fixed_blocks_per_seq=*/1);

    const auto& kv_bm = orchestrator->get_block_manager(CacheType::KV_CACHE);
    const auto& la_bm = orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE);

    size_t initial_kv_blocks = kv_bm.get_total_block_count();
    size_t initial_la_blocks = la_bm.get_total_block_count();

    orchestrator->grow_fixed_size_capacity(3);

    size_t final_kv_blocks = kv_bm.get_total_block_count();
    size_t final_la_blocks = la_bm.get_total_block_count();

    EXPECT_EQ(final_kv_blocks, initial_kv_blocks);
    EXPECT_EQ(final_la_blocks, initial_la_blocks + 3);
}

/// @test EnsureSequenceTokenCapacity_SkipsFixed
/// Verify that ensure_sequence_token_capacity() only affects variable-size cache types,
/// not fixed-size types like linear-attention cache.
///
/// Expected: KV cache grows to fit the requested token capacity, while LA capacity is unchanged.
TEST(TestCacheOrchestratorHybrid, EnsureSequenceTokenCapacity_SkipsFixed) {
    auto orchestrator = create_hybrid_orchestrator(
        /*num_kv_blocks=*/4,
        /*num_la_blocks=*/2,
        TEST_BLOCK_SIZE,
        /*num_layers=*/1,
        /*la_fixed_blocks_per_seq=*/1);

    const auto& kv_bm = orchestrator->get_block_manager(CacheType::KV_CACHE);
    const auto& la_bm = orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE);

    size_t initial_kv_blocks = kv_bm.get_total_block_count();
    size_t initial_la_blocks = la_bm.get_total_block_count();

    orchestrator->ensure_sequence_token_capacity({{100, 1}});

    size_t final_kv_blocks = kv_bm.get_total_block_count();
    size_t final_la_blocks = la_bm.get_total_block_count();

    EXPECT_GE(final_kv_blocks, (100 + TEST_BLOCK_SIZE - 1) / TEST_BLOCK_SIZE);
    EXPECT_EQ(final_la_blocks, initial_la_blocks);
}

/// @test TotalCacheBytes_IncludesAll
/// Verify that get_total_cache_size_in_bytes() aggregates memory from all registered cache types.
///
/// Expected: total bytes equals KV cache bytes plus linear-attention cache bytes.
TEST(TestCacheOrchestratorHybrid, TotalCacheBytes_IncludesAll) {
    const size_t num_kv_blocks = 8;
    const size_t num_la_blocks = 4;

    auto orchestrator = create_hybrid_orchestrator(
        num_kv_blocks,
        num_la_blocks,
        TEST_BLOCK_SIZE,
        /*num_layers=*/1,
        /*la_fixed_blocks_per_seq=*/1);

    const auto& kv_bm = orchestrator->get_block_manager(CacheType::KV_CACHE);
    const auto& kv_cm = orchestrator->get_cache_manager(CacheType::KV_CACHE);
    const auto& la_bm = orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE);
    const auto& la_cm = orchestrator->get_cache_manager(CacheType::LINEAR_ATTENTION_CACHE);

    size_t expected_kv_bytes = kv_bm.get_total_block_count() * kv_cm.get_block_size_in_bytes();
    size_t expected_la_bytes = la_bm.get_total_block_count() * la_cm.get_block_size_in_bytes();
    size_t expected_total = expected_kv_bytes + expected_la_bytes;

    size_t actual_total = orchestrator->get_total_cache_size_in_bytes();

    EXPECT_EQ(actual_total, expected_total);
}

/// Provision a sequence group's KV + LA workspace through the orchestrator and return
/// the live sequence id. The owned LA set is established by allocate_tokens.
namespace {
uint64_t provision_single_sequence(const std::shared_ptr<CacheOrchestrator>& orchestrator,
                                   uint64_t request_id) {
    auto seq_group = create_sequence_group(request_id, /*num_sequences=*/1);
    auto seq = seq_group->get_running_sequences()[0];
    orchestrator->allocate_tokens(seq, seq_group, 1, seq_group->get_prompt_len());
    return seq->get_id();
}
}  // namespace

/// @test LinearAttentionWorkspace_ReservesOnePlusN
/// Admission reserves exactly 1 + num_assistant_tokens LA rows per sequence in non-prefix mode.
/// With N = 0, the footprint is a single row as in plain continuous batching.
TEST(TestCacheOrchestratorHybrid, LinearAttentionWorkspace_ReservesOnePlusN) {
    for (size_t n : {size_t{0}, size_t{1}, size_t{3}}) {
        const size_t fixed_blocks = 1 + n;
        auto orchestrator = create_hybrid_orchestrator(
            /*num_kv_blocks=*/16,
            /*num_la_blocks=*/fixed_blocks,
            TEST_BLOCK_SIZE,
            /*num_layers=*/1,
            /*la_fixed_blocks_per_seq=*/fixed_blocks);

        const auto& la_bm = orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE);
        EXPECT_EQ(la_bm.get_fixed_blocks_per_sequence(), fixed_blocks);

        const uint64_t seq_id = provision_single_sequence(orchestrator, 400 + n);

        const auto& owned = orchestrator->get_linear_attention_block_table(seq_id);
        EXPECT_EQ(owned.size(), fixed_blocks);

        orchestrator->free_sequence(seq_id);
    }
}

/// The latest row is block_table[0] across promotion, fork, and copy-on-write.
TEST(TestCacheOrchestratorHybrid, LinearAttentionLatestRowTracksPromotionForkAndCopyOnWrite) {
    auto orchestrator = create_hybrid_orchestrator(
        /*num_kv_blocks=*/16,
        /*num_la_blocks=*/4,
        TEST_BLOCK_SIZE,
        /*num_layers=*/1,
        /*la_fixed_blocks_per_seq=*/1);

    auto seq_group = create_sequence_group(420, /*num_sequences=*/1);
    auto parent = seq_group->get_running_sequences()[0];
    const uint64_t parent_id = parent->get_id();
    orchestrator->allocate_tokens(parent, seq_group, 1, seq_group->get_prompt_len());

    auto lease = orchestrator->prepare_linear_attention_scratch(parent_id, 1);
    ASSERT_EQ(lease.block_indices().size(), 1u);
    const size_t promoted = lease.commit(1);
    ASSERT_EQ(promoted, static_cast<size_t>(lease.block_indices().front()));
    ASSERT_EQ(orchestrator->get_linear_attention_block_table(parent_id).front()->get_index(), promoted);
    EXPECT_EQ(orchestrator->get_linear_attention_latest_row(parent_id), promoted);
    EXPECT_FALSE(orchestrator->is_linear_attention_latest_row_shared(parent_id));

    auto child = seq_group->fork_sequence(parent);
    const uint64_t child_id = child->get_id();
    ASSERT_NO_THROW(orchestrator->fork_sequence(parent_id, child_id));
    ASSERT_EQ(orchestrator->get_linear_attention_block_table(child_id).front()->get_index(), promoted);
    EXPECT_EQ(orchestrator->get_linear_attention_latest_row(child_id), promoted);
    EXPECT_TRUE(orchestrator->is_linear_attention_latest_row_shared(parent_id));
    EXPECT_TRUE(orchestrator->is_linear_attention_latest_row_shared(child_id));

    seq_group->schedule_tokens(1);
    const auto copy_maps = orchestrator->append_slots(seq_group);

    const auto& parent_owned = orchestrator->get_linear_attention_block_table(parent_id);
    const auto& child_owned = orchestrator->get_linear_attention_block_table(child_id);
    ASSERT_EQ(parent_owned.size(), 1u);
    ASSERT_EQ(child_owned.size(), 1u);
    EXPECT_NE(parent_owned.front()->get_index(), promoted);
    EXPECT_EQ(child_owned.front()->get_index(), promoted);
    const auto& linear_attention_copy_map = copy_maps.at(CacheType::LINEAR_ATTENTION_CACHE);
    ASSERT_EQ(linear_attention_copy_map.size(), 1u);
    ASSERT_EQ(linear_attention_copy_map.at(promoted).size(), 1u);
    EXPECT_EQ(linear_attention_copy_map.at(promoted).front(), parent_owned.front()->get_index());
    EXPECT_EQ(orchestrator->get_linear_attention_latest_row(parent_id), parent_owned.front()->get_index());
    EXPECT_EQ(orchestrator->get_linear_attention_latest_row(child_id), child_owned.front()->get_index());
    EXPECT_FALSE(orchestrator->is_linear_attention_latest_row_shared(parent_id));
    EXPECT_FALSE(orchestrator->is_linear_attention_latest_row_shared(child_id));

    orchestrator->free_sequence(child_id);
    orchestrator->free_sequence(parent_id);
}

TEST(TestCacheOrchestratorHybrid, LinearAttentionScratchLeaseMovesAbortsAndRejectsStaleBase) {
    auto orchestrator = create_hybrid_orchestrator(
        /*num_kv_blocks=*/16,
        /*num_la_blocks=*/4,
        TEST_BLOCK_SIZE,
        /*num_layers=*/1,
        /*la_fixed_blocks_per_seq=*/1);
    const uint64_t seq_id = provision_single_sequence(orchestrator, 421);
    auto& block_manager = orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE);
    const size_t free_before = block_manager.num_free_blocks();
    auto& kv_block_manager = orchestrator->get_block_manager(CacheType::KV_CACHE);
    const size_t kv_free_before = kv_block_manager.num_free_blocks();
    const size_t base_row = orchestrator->get_linear_attention_latest_row(seq_id);
    const size_t base_endpoint = block_manager.get_linear_attention_live_state(seq_id).endpoint;
    const auto* const kv_row = kv_block_manager.get_block_tables(seq_id).front().front().get();
    const int kv_refs_before = kv_row->get_references_count();
    const auto* const la_row = block_manager.get_block_tables(seq_id).front().front().get();
    const int la_refs_before = la_row->get_references_count();

    {
        auto lease = orchestrator->prepare_linear_attention_scratch(seq_id, 2);
        EXPECT_EQ(lease.state(), CacheOrchestrator::LinearAttentionScratchLease::State::ACTIVE);
        ASSERT_EQ(lease.block_indices().size(), 2u);
        auto moved_lease = std::move(lease);
        EXPECT_EQ(lease.state(), CacheOrchestrator::LinearAttentionScratchLease::State::ABORTED);
        EXPECT_EQ(moved_lease.state(), CacheOrchestrator::LinearAttentionScratchLease::State::ACTIVE);
        EXPECT_THROW(orchestrator->fork_sequence(seq_id, 422), ov::Exception);
        EXPECT_THROW(orchestrator->free_sequence(seq_id), ov::Exception);
        EXPECT_TRUE(kv_block_manager.has_block_table(seq_id));
        EXPECT_TRUE(block_manager.has_block_table(seq_id));
        EXPECT_EQ(kv_block_manager.num_free_blocks(), kv_free_before);
        EXPECT_EQ(block_manager.num_free_blocks(), free_before - 2);
        EXPECT_EQ(kv_row->get_references_count(), kv_refs_before);
        EXPECT_EQ(la_row->get_references_count(), la_refs_before);
    }
    EXPECT_EQ(block_manager.num_free_blocks(), free_before);
    EXPECT_FALSE(block_manager.has_temporary_blocks(seq_id));
    EXPECT_EQ(orchestrator->get_linear_attention_latest_row(seq_id), base_row);
    EXPECT_EQ(block_manager.get_linear_attention_live_state(seq_id).endpoint, base_endpoint);

    auto committed_lease = orchestrator->prepare_linear_attention_scratch(seq_id, 2);
    const size_t committed_row = committed_lease.commit(2);
    EXPECT_EQ(committed_lease.state(), CacheOrchestrator::LinearAttentionScratchLease::State::COMMITTED);
    EXPECT_NE(committed_row, base_row);
    EXPECT_EQ(block_manager.num_free_blocks(), free_before);
    EXPECT_FALSE(block_manager.has_temporary_blocks(seq_id));
    EXPECT_EQ(block_manager.get_linear_attention_live_state(seq_id).endpoint, base_endpoint + 2);

    auto stale_lease = orchestrator->prepare_linear_attention_scratch(seq_id, 2);
    const auto current_state = block_manager.get_linear_attention_live_state(seq_id);
    block_manager.set_linear_attention_live_state(seq_id, current_state.endpoint, current_state.rows);
    EXPECT_THROW(stale_lease.commit(1), ov::Exception);
    stale_lease.abort();
    EXPECT_EQ(block_manager.num_free_blocks(), free_before);
    EXPECT_FALSE(block_manager.has_temporary_blocks(seq_id));

    auto invalid_lease = orchestrator->prepare_linear_attention_scratch(seq_id, 2);
    const auto state_before_invalid_commit = block_manager.get_linear_attention_live_state(seq_id);
    const size_t free_before_invalid_commit = block_manager.num_free_blocks();
    EXPECT_THROW(invalid_lease.commit(3), ov::Exception);
    EXPECT_TRUE(block_manager.has_temporary_blocks(seq_id));
    EXPECT_EQ(block_manager.num_free_blocks(), free_before_invalid_commit);
    EXPECT_EQ(block_manager.get_linear_attention_live_state(seq_id).endpoint,
              state_before_invalid_commit.endpoint);
    EXPECT_EQ(block_manager.get_linear_attention_live_state(seq_id).generation,
              state_before_invalid_commit.generation);
    invalid_lease.abort();
    EXPECT_EQ(block_manager.num_free_blocks(), free_before);

    orchestrator->free_sequence(seq_id);
}

TEST(TestCacheOrchestratorHybrid, LinearAttentionScratchPrepareRejectsInvalidBaseWithoutMutation) {
    auto orchestrator = create_hybrid_orchestrator(
        /*num_kv_blocks=*/16,
        /*num_la_blocks=*/4,
        TEST_BLOCK_SIZE,
        /*num_layers=*/1,
        /*la_fixed_blocks_per_seq=*/1);
    const uint64_t seq_id = provision_single_sequence(orchestrator, 425);
    auto& block_manager = orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE);
    const auto state = block_manager.get_linear_attention_live_state(seq_id);
    const size_t free_before = block_manager.num_free_blocks();
    const int refs_before = state.rows.front()->get_references_count();

    block_manager.set_linear_attention_live_state(seq_id,
                                                  std::numeric_limits<size_t>::max(),
                                                  state.rows);
    EXPECT_THROW(std::ignore = orchestrator->prepare_linear_attention_scratch(seq_id, 1), ov::Exception);
    EXPECT_FALSE(block_manager.has_temporary_blocks(seq_id));
    EXPECT_EQ(block_manager.num_free_blocks(), free_before);
    EXPECT_EQ(block_manager.get_linear_attention_live_state(seq_id).endpoint,
              std::numeric_limits<size_t>::max());
    EXPECT_EQ(state.rows.front()->get_references_count(), refs_before);

    orchestrator->free_sequence(seq_id);
}

TEST(TestCacheOrchestratorHybrid, PartialPreemptionDefersActiveLinearAttentionLeaseWithoutMutation) {
    auto orchestrator = create_hybrid_orchestrator(
        /*num_kv_blocks=*/16,
        /*num_la_blocks=*/4,
        TEST_BLOCK_SIZE,
        /*num_layers=*/1,
        /*la_fixed_blocks_per_seq=*/1);
    auto victim = create_sequence_group(423);
    auto target = create_sequence_group(424);
    auto victim_sequence = victim->get_running_sequences().front();
    auto target_sequence = target->get_running_sequences().front();
    orchestrator->allocate_tokens(victim_sequence, victim, TEST_BLOCK_SIZE * 2 + 1, victim->get_prompt_len());
    orchestrator->allocate_tokens(target_sequence, target, 1, target->get_prompt_len());
    target->schedule_tokens(TEST_BLOCK_SIZE + 1);

    auto& kv_block_manager = orchestrator->get_block_manager(CacheType::KV_CACHE);
    auto& la_block_manager = orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE);
    auto lease = orchestrator->prepare_linear_attention_scratch(victim_sequence->get_id(), 2);
    const size_t kv_free_before = kv_block_manager.num_free_blocks();
    const size_t la_free_before = la_block_manager.num_free_blocks();
    const auto kv_table_before = kv_block_manager.get_block_tables(victim_sequence->get_id());
    const auto la_table_before = la_block_manager.get_block_tables(victim_sequence->get_id());
    const int kv_refs_before = kv_table_before.front().front()->get_references_count();
    const int la_refs_before = la_table_before.front().front()->get_references_count();

    EXPECT_THROW(orchestrator->free_group_partially_for_target(victim, target), ov::Exception);
    EXPECT_EQ(kv_block_manager.get_block_tables(victim_sequence->get_id()), kv_table_before);
    EXPECT_EQ(la_block_manager.get_block_tables(victim_sequence->get_id()), la_table_before);
    EXPECT_EQ(kv_block_manager.num_free_blocks(), kv_free_before);
    EXPECT_EQ(la_block_manager.num_free_blocks(), la_free_before);
    EXPECT_EQ(kv_table_before.front().front()->get_references_count(), kv_refs_before);
    EXPECT_EQ(la_table_before.front().front()->get_references_count(), la_refs_before);

    lease.abort();
    orchestrator->free_sequence(victim_sequence->get_id());
    orchestrator->free_sequence(target_sequence->get_id());
}

/// @test PartialPreemptionIsDisallowedWhenFixedSizeTargetNeedsBlocks
/// Partial preemption is rejected when the target would need fixed-size LA blocks.
/// Fixed-size LA state is sequence-level state, so token-level partial preemption cannot satisfy it.
TEST(TestCacheOrchestratorHybrid, PartialPreemptionIsDisallowedWhenFixedSizeTargetNeedsBlocks) {
    auto orchestrator = create_hybrid_orchestrator(
        /*num_kv_blocks=*/8,
        /*num_la_blocks=*/1,
        TEST_BLOCK_SIZE,
        /*num_layers=*/1,
        /*la_fixed_blocks_per_seq=*/1);

    auto victim = create_sequence_group(200, /*num_sequences=*/1);
    auto target = create_sequence_group(201, /*num_sequences=*/1);
    auto victim_seq = victim->get_running_sequences()[0];

    orchestrator->allocate_tokens(victim_seq, victim, TEST_BLOCK_SIZE + 1, victim->get_prompt_len());

    EXPECT_FALSE(orchestrator->can_partially_preempt(victim, target));

    orchestrator->free_sequence(victim_seq->get_id());
}

/// @test PartialPreemptionIsDisallowedWhenFixedSizeVictimHasState
/// Partial preemption is rejected even when the target already owns LA state, because the victim's
/// fixed-size LA state cannot be represented by token-level rollback.
TEST(TestCacheOrchestratorHybrid, PartialPreemptionIsDisallowedWhenFixedSizeVictimHasState) {
    auto orchestrator = create_hybrid_orchestrator(
        /*num_kv_blocks=*/16,
        /*num_la_blocks=*/2,
        TEST_BLOCK_SIZE,
        /*num_layers=*/1,
        /*la_fixed_blocks_per_seq=*/1);

    auto victim = create_sequence_group(300, /*num_sequences=*/1);
    auto target = create_sequence_group(301, /*num_sequences=*/1);
    auto victim_seq = victim->get_running_sequences()[0];
    auto target_seq = target->get_running_sequences()[0];

    // Target already owns LA state; only KV has token demand below.
    orchestrator->allocate_tokens(victim_seq, victim, TEST_BLOCK_SIZE * 2 + 1, victim->get_prompt_len());
    orchestrator->allocate_tokens(target_seq, target, 1, target->get_prompt_len());

    target->schedule_tokens(TEST_BLOCK_SIZE + 1);

    EXPECT_FALSE(orchestrator->can_partially_preempt(victim, target));

    orchestrator->free_sequence(victim_seq->get_id());
    orchestrator->free_sequence(target_seq->get_id());
}
