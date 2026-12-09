// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <atomic>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <future>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "continuous_batching/cache/block_manager.hpp"
#include "continuous_batching/cache/cache_orchestrator.hpp"
#include "continuous_batching/cache/kv_cache_manager.hpp"
#include "continuous_batching/cache/kv_cache_offload_cache.hpp"
#include "continuous_batching/cache/store_registry.hpp"
#include "continuous_batching/cache/tiered_kv_cache_store.hpp"
#include "store_test_utils.hpp"
#include "continuous_batching/scheduler.hpp"
#include "helper.hpp"
#include "logger.hpp"
#include "openvino/genai/generation_config.hpp"
#include "openvino/runtime/core.hpp"
#include "sequence_group.hpp"
#include "utils.hpp"

using namespace ov::genai;

namespace {

constexpr size_t NUM_DECODER_LAYERS = 2;
constexpr size_t NUM_PHYSICAL_BLOCKS = 4;

/// Owns the OpenVINO objects a KVCacheManager needs so that tests can allocate a real CPU KV cache.
struct CacheFixture {
    ov::Core core;
    ov::InferRequest request;
    std::shared_ptr<KVCacheManager> cache_manager;

    explicit CacheFixture(size_t num_blocks = NUM_PHYSICAL_BLOCKS) {
        request = core.compile_model(get_dummy_model(core, NUM_DECODER_LAYERS)).create_infer_request();
        cache_manager = std::make_shared<KVCacheManager>(request);
        cache_manager->allocate_cache_if_needed(num_blocks);
    }

    /// Fills a physical block with a byte pattern derived from `seed` and returns the expected bytes.
    std::vector<uint8_t> fill_block(size_t block_id, uint8_t seed) {
        std::vector<uint8_t> data(cache_manager->get_block_layout().get_slot_size());
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = static_cast<uint8_t>(seed + i);
        }
        cache_manager->write_block(block_id, data);
        return data;
    }
};

OffloadSettings make_offload_config(const CacheFixture& fixture, size_t num_slots) {
    OffloadSettings config;
    config.kv_cache_dir = std::filesystem::temp_directory_path().string();
    config.capacity_bytes = fixture.cache_manager->get_block_layout().get_slot_size() * num_slots;
    return config;
}

std::unique_ptr<KVCacheOffloadCache> make_offload_cache(CacheFixture& fixture, size_t num_slots) {
    auto store = open_kv_cache_store(fixture.cache_manager->get_block_layout(), make_offload_config(fixture, num_slots), "CPU", "kv");
    return std::make_unique<KVCacheOffloadCache>(*fixture.cache_manager, std::move(store), /*max_queued_stores=*/8);
}

BlocksPerLayer make_block_set(int physical_block_id) {
    return BlocksPerLayer{std::make_shared<CacheBlock>(physical_block_id)};
}

SequenceGroup::Ptr make_group(const std::vector<int64_t>& tokens, uint64_t request_id) {
    return std::make_shared<SequenceGroup>(request_id,
                                           ov::Tensor(ov::element::i64, {tokens.size()}, const_cast<int64_t*>(tokens.data())),
                                           utils::get_greedy_config());
}

/// Stores the contents of a physical block under `hash`, the way the block manager does when the block is overwritten.
template <typename OffloadCacheT>
void store_block(OffloadCacheT& cache, size_t hash, size_t block_index) {
    cache.on_blocks_overwritten(hash, make_block_set(static_cast<int>(block_index)));
    cache.flush();
}

}  // namespace

TEST(TestKVCacheOffloadCache, StoresBlockContentsOnOverwrite) {
    CacheFixture fixture;
    auto offload_cache = make_offload_cache(fixture, 2);
    const auto expected = fixture.fill_block(1, /*seed=*/7);

    offload_cache->on_blocks_overwritten(/*hash=*/42, make_block_set(1));
    offload_cache->flush();

    EXPECT_TRUE(offload_cache->contains(42));
    EXPECT_EQ(offload_cache->get_statistics().num_stored, 1);
    EXPECT_EQ(offload_cache->get_statistics().num_stored, 1);

    std::vector<uint8_t> restored;
    ASSERT_TRUE(offload_cache->read(42, restored));
    EXPECT_EQ(restored, expected);
}

TEST(TestKVCacheOffloadCache, KeepsFirstCopyOfKnownHash) {
    CacheFixture fixture;
    auto offload_cache = make_offload_cache(fixture, 2);
    const auto expected = fixture.fill_block(0, /*seed=*/3);
    offload_cache->on_blocks_overwritten(/*hash=*/5, make_block_set(0));

    fixture.fill_block(1, /*seed=*/200);
    offload_cache->on_blocks_overwritten(/*hash=*/5, make_block_set(1));
    offload_cache->flush();

    EXPECT_EQ(offload_cache->get_statistics().num_stored, 1);
    EXPECT_EQ(offload_cache->get_statistics().num_stored, 1);
    EXPECT_EQ(offload_cache->get_statistics().num_already_present, 1);

    std::vector<uint8_t> restored;
    ASSERT_TRUE(offload_cache->read(5, restored));
    EXPECT_EQ(restored, expected);
}

TEST(TestKVCacheOffloadCache, KeepsDistinctHashesInSeparateSlots) {
    CacheFixture fixture;
    auto offload_cache = make_offload_cache(fixture, 2);
    const auto first = fixture.fill_block(0, /*seed=*/11);
    const auto second = fixture.fill_block(1, /*seed=*/77);

    offload_cache->on_blocks_overwritten(/*hash=*/1, make_block_set(0));
    offload_cache->on_blocks_overwritten(/*hash=*/2, make_block_set(1));
    offload_cache->flush();

    ASSERT_EQ(offload_cache->get_statistics().num_stored, 2);
    std::vector<uint8_t> restored;
    ASSERT_TRUE(offload_cache->read(1, restored));
    EXPECT_EQ(restored, first);
    ASSERT_TRUE(offload_cache->read(2, restored));
    EXPECT_EQ(restored, second);
}

TEST(TestKVCacheOffloadCache, ReplacesTheOldestBlockWhenTheStoreIsFull) {
    CacheFixture fixture;
    auto offload_cache = make_offload_cache(fixture, 1);
    fixture.fill_block(0, /*seed=*/1);
    offload_cache->on_blocks_overwritten(/*hash=*/100, make_block_set(0));
    offload_cache->flush();

    const auto newer = fixture.fill_block(1, /*seed=*/60);
    offload_cache->on_blocks_overwritten(/*hash=*/200, make_block_set(1));
    offload_cache->flush();

    // The store dropped the older block by itself, and the cache learns that by asking it.
    EXPECT_EQ(offload_cache->probe({100, 200}), (std::vector<bool>{false, true}));
    EXPECT_FALSE(offload_cache->contains(100));
    EXPECT_EQ(offload_cache->get_statistics().num_stored, 2u);

    std::vector<uint8_t> restored;
    ASSERT_TRUE(offload_cache->read(200, restored));
    EXPECT_EQ(restored, newer);
}

TEST(TestKVCacheOffloadCache, ABlockTheDeviceOffersAgainIsNotWrittenAgain) {
    CacheFixture fixture;
    auto offload_cache = make_offload_cache(fixture, 2);
    fixture.fill_block(0, /*seed=*/1);
    fixture.fill_block(1, /*seed=*/2);
    store_block(*offload_cache, /*hash=*/1, /*block_index=*/0);
    store_block(*offload_cache, /*hash=*/2, /*block_index=*/1);

    store_block(*offload_cache, /*hash=*/1, /*block_index=*/0);
    EXPECT_EQ(offload_cache->get_statistics().num_already_present, 1);
    EXPECT_EQ(offload_cache->get_statistics().num_stored, 2);

    // The store ranks its blocks by what was written or read, so offering block 1 again did not keep it.
    fixture.fill_block(2, /*seed=*/3);
    store_block(*offload_cache, /*hash=*/3, /*block_index=*/2);
    EXPECT_EQ(offload_cache->probe({1, 2, 3}), (std::vector<bool>{false, true, true}));
}

TEST(TestKVCacheOffloadCache, ReplacesTheLeastRecentlyReadBlockWhenTheStoreIsFull) {
    CacheFixture fixture;
    auto offload_cache = make_offload_cache(fixture, 2);
    fixture.fill_block(0, /*seed=*/1);
    fixture.fill_block(1, /*seed=*/2);
    store_block(*offload_cache, /*hash=*/1, /*block_index=*/0);
    store_block(*offload_cache, /*hash=*/2, /*block_index=*/1);

    ASSERT_EQ(offload_cache->probe({1}), std::vector<bool>({true}));
    offload_cache->prefetch({1});
    ASSERT_TRUE(offload_cache->load_into(/*hash=*/1, /*block_index=*/3));
    offload_cache->release_prefetched();

    fixture.fill_block(2, /*seed=*/3);
    store_block(*offload_cache, /*hash=*/3, /*block_index=*/2);

    EXPECT_EQ(offload_cache->probe({1, 2, 3}), (std::vector<bool>{true, false, true}));
}

TEST(TestKVCacheOffloadCache, ReadReportsMissForUnknownHash) {
    CacheFixture fixture;
    auto offload_cache = make_offload_cache(fixture, 1);

    std::vector<uint8_t> restored;
    EXPECT_FALSE(offload_cache->read(/*hash=*/999, restored));
    EXPECT_TRUE(restored.empty());
}

TEST(TestKVCacheOffloadCache, RejectsPerLayerBlockTables) {
    CacheFixture fixture;
    auto offload_cache = make_offload_cache(fixture, 1);
    BlocksPerLayer per_layer_blocks{std::make_shared<CacheBlock>(0), std::make_shared<CacheBlock>(1)};

    EXPECT_THROW(offload_cache->on_blocks_overwritten(/*hash=*/1, per_layer_blocks), ov::Exception);
}

TEST(TestKVCacheOffloadCache, RemovesOffloadFileOnDestruction) {
    CacheFixture fixture;
    auto offload_cache = make_offload_cache(fixture, 1);
    fixture.fill_block(0, /*seed=*/5);
    offload_cache->on_blocks_overwritten(/*hash=*/1, make_block_set(0));

    offload_cache.reset();
    // The backend owns a run-specific file that must not outlive the cache.
    EXPECT_EQ(fixture.cache_manager->get_num_allocated_blocks(), NUM_PHYSICAL_BLOCKS);
}

TEST(TestKVCacheOffloadCache, BlockManagerStoresEvictedPrefixBlock) {
    constexpr size_t block_size = 4;
    CacheFixture fixture(/*num_blocks=*/2);
    auto offload_cache = make_offload_cache(fixture, 2);

    BlockManager block_manager(/*num_blocks=*/2, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);
    block_manager.set_overwritten_block_observer(offload_cache.get());

    const std::vector<int64_t> tokens = {0, 1, 2, 3, 4, 5, 6, 7};
    auto producer = make_group(tokens, /*request_id=*/1);
    producer->schedule_tokens(tokens.size());
    block_manager.append_slots(producer);
    producer->finish_iteration();

    const auto producer_seq_id = producer->get_running_sequences().at(0)->get_id();
    ASSERT_EQ(block_manager.get_block_table(producer_seq_id, 0).size(), 2);
    block_manager.free_sequence(producer_seq_id);
    ASSERT_EQ(offload_cache->get_statistics().num_stored, 0);

    // Allocating for an unrelated prefix exhausts the free pool and overwrites a cached block.
    const std::vector<int64_t> pressure_tokens = {10, 11, 12, 13, 14, 15, 16, 17};
    auto pressure = make_group(pressure_tokens, /*request_id=*/2);
    pressure->schedule_tokens(pressure_tokens.size());
    block_manager.append_slots(pressure);
    offload_cache->flush();

    EXPECT_GT(offload_cache->get_statistics().num_stored, 0);
    EXPECT_EQ(offload_cache->get_statistics().num_stored, offload_cache->get_statistics().num_stored);

    block_manager.set_overwritten_block_observer(nullptr);
    block_manager.free_sequence(pressure->get_running_sequences().at(0)->get_id());
}

TEST(TestKVCacheOffloadCache, PublishedBlockIsOnlyStoredWhenStoringCompletedBlocksIsEnabled) {
    CacheFixture fixture;
    auto offload_cache = make_offload_cache(fixture, 2);
    fixture.fill_block(0, /*seed=*/6);

    offload_cache->on_blocks_published(/*hash=*/1, make_block_set(0));
    offload_cache->flush();
    EXPECT_FALSE(offload_cache->contains(1));

    offload_cache->set_store_completed_blocks(true);
    offload_cache->on_blocks_published(/*hash=*/1, make_block_set(0));
    offload_cache->flush();
    EXPECT_TRUE(offload_cache->contains(1));
    EXPECT_EQ(offload_cache->get_statistics().num_stored, 1);

    // A block stored when it was completed is not stored a second time when it is overwritten.
    offload_cache->on_blocks_overwritten(/*hash=*/1, make_block_set(0));
    offload_cache->flush();
    EXPECT_EQ(offload_cache->get_statistics().num_stored, 1);
    EXPECT_EQ(offload_cache->get_statistics().num_already_present, 1);
}

TEST(TestKVCacheOffloadCache, BlockManagerStoresCompletedBlocksWithoutAnyEviction) {
    constexpr size_t block_size = 4;
    CacheFixture fixture(/*num_blocks=*/4);
    auto offload_cache = make_offload_cache(fixture, 4);
    offload_cache->set_store_completed_blocks(true);

    BlockManager block_manager(/*num_blocks=*/4, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);
    block_manager.set_overwritten_block_observer(offload_cache.get());

    const std::vector<int64_t> tokens = {0, 1, 2, 3, 4, 5, 6, 7};
    auto group = make_group(tokens, /*request_id=*/1);
    const auto sequence = group->get_running_sequences().at(0);
    group->schedule_tokens(tokens.size());
    block_manager.append_slots(group);
    group->finish_iteration();
    block_manager.publish_completed_blocks(sequence, 0, tokens.size());
    offload_cache->flush();

    EXPECT_EQ(offload_cache->get_statistics().num_stored, 2u) << "both full blocks are stored although nothing was overwritten";

    // Publishing a range that is already published stores nothing more.
    block_manager.publish_completed_blocks(sequence, 0, tokens.size());
    offload_cache->flush();
    EXPECT_EQ(offload_cache->get_statistics().num_stored, 2u);

    block_manager.set_overwritten_block_observer(nullptr);
    block_manager.free_sequence(sequence->get_id());
}

TEST(TestKVCacheOffloadCache, DetachedObserverStopsStoring) {
    constexpr size_t block_size = 4;
    CacheFixture fixture(/*num_blocks=*/2);
    auto offload_cache = make_offload_cache(fixture, 2);

    BlockManager block_manager(/*num_blocks=*/2, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);
    block_manager.set_overwritten_block_observer(offload_cache.get());
    block_manager.set_overwritten_block_observer(nullptr);

    const std::vector<int64_t> tokens = {0, 1, 2, 3, 4, 5, 6, 7};
    auto producer = make_group(tokens, /*request_id=*/3);
    producer->schedule_tokens(tokens.size());
    block_manager.append_slots(producer);
    producer->finish_iteration();
    block_manager.free_sequence(producer->get_running_sequences().at(0)->get_id());

    const std::vector<int64_t> pressure_tokens = {20, 21, 22, 23, 24, 25, 26, 27};
    auto pressure = make_group(pressure_tokens, /*request_id=*/4);
    pressure->schedule_tokens(pressure_tokens.size());
    block_manager.append_slots(pressure);
    offload_cache->flush();

    EXPECT_EQ(offload_cache->get_statistics().num_stored, 0);

    block_manager.free_sequence(pressure->get_running_sequences().at(0)->get_id());
}

TEST(TestKVCacheOffloadCache, LoadsStoredContentsIntoAnotherBlock) {
    CacheFixture fixture;
    auto offload_cache = make_offload_cache(fixture, 2);
    const auto expected = fixture.fill_block(0, /*seed=*/23);
    offload_cache->on_blocks_overwritten(/*hash=*/77, make_block_set(0));
    offload_cache->flush();
    fixture.fill_block(2, /*seed=*/0);

    offload_cache->prefetch({77});
    ASSERT_TRUE(offload_cache->load_into(/*hash=*/77, /*block_index=*/2));

    EXPECT_EQ(fixture.cache_manager->read_block(2), expected);
    EXPECT_EQ(offload_cache->get_statistics().num_loaded, 1);
}

TEST(TestKVCacheOffloadCache, LoadServesOnlyBlocksThatArePrefetchedOrStillQueued) {
    CacheFixture fixture;
    auto offload_cache = make_offload_cache(fixture, 2);
    const auto expected = fixture.fill_block(0, /*seed=*/23);
    offload_cache->on_blocks_overwritten(/*hash=*/77, make_block_set(0));
    offload_cache->flush();
    const auto untouched = fixture.fill_block(2, /*seed=*/0);

    // The block is in the store but was not read ahead; the store is not read under the caller's locks.
    EXPECT_FALSE(offload_cache->load_into(/*hash=*/77, /*block_index=*/2));
    EXPECT_EQ(fixture.cache_manager->read_block(2), untouched);

    offload_cache->prefetch({77});
    ASSERT_TRUE(offload_cache->load_into(/*hash=*/77, /*block_index=*/2));
    EXPECT_EQ(fixture.cache_manager->read_block(2), expected);
}

TEST(TestKVCacheOffloadCache, LoadReportsMissForUnknownHash) {
    CacheFixture fixture;
    auto offload_cache = make_offload_cache(fixture, 1);
    const auto untouched = fixture.fill_block(1, /*seed=*/9);

    EXPECT_FALSE(offload_cache->load_into(/*hash=*/12345, /*block_index=*/1));
    EXPECT_EQ(fixture.cache_manager->read_block(1), untouched);
}

TEST(TestKVCacheOffloadCache, WarmPrefixCacheRestoresBlocksFromDisk) {
    constexpr size_t block_size = 4;
    CacheFixture fixture(/*num_blocks=*/2);
    auto offload_cache = make_offload_cache(fixture, 2);

    BlockManager block_manager(/*num_blocks=*/2, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);
    block_manager.set_overwritten_block_observer(offload_cache.get());

    const std::vector<int64_t> tokens = {0, 1, 2, 3, 4, 5, 6, 7};
    auto producer = make_group(tokens, /*request_id=*/5);
    producer->schedule_tokens(tokens.size());
    block_manager.append_slots(producer);
    producer->finish_iteration();
    block_manager.free_sequence(producer->get_running_sequences().at(0)->get_id());

    // Evict the cached prefix from memory, which pushes its contents to disk.
    const std::vector<int64_t> pressure_tokens = {30, 31, 32, 33, 34, 35, 36, 37};
    auto pressure = make_group(pressure_tokens, /*request_id=*/6);
    pressure->schedule_tokens(pressure_tokens.size());
    block_manager.append_slots(pressure);
    const auto pressure_seq_id = pressure->get_running_sequences().at(0)->get_id();
    offload_cache->flush();
    ASSERT_GT(offload_cache->get_statistics().num_stored, 0);
    block_manager.free_sequence(pressure_seq_id);

    auto consumer = make_group(tokens, /*request_id=*/7);
    size_t num_warmed = 0;
    {
        KVCacheOffloadCache::ScopedReclamationPause keep_entries(*offload_cache);
        num_warmed = block_manager.warm_prefix_cache(consumer, *offload_cache);
    }

    EXPECT_GT(num_warmed, 0);
    EXPECT_EQ(offload_cache->get_statistics().num_loaded, num_warmed);
    // The warmed blocks are unowned, so the regular restore path can now claim them.
    EXPECT_TRUE(block_manager.restore_cached_blocks(consumer));
    EXPECT_GT(consumer->get_num_processed_tokens(), 0);

    block_manager.set_overwritten_block_observer(nullptr);
    block_manager.free_sequence(consumer->get_running_sequences().at(0)->get_id());
}

TEST(TestKVCacheOffloadCache, WarmPrefixCacheIsNoOpWithoutEntries) {
    constexpr size_t block_size = 4;
    CacheFixture fixture(/*num_blocks=*/2);
    auto offload_cache = make_offload_cache(fixture, 2);

    BlockManager block_manager(/*num_blocks=*/2, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);
    const std::vector<int64_t> tokens = {0, 1, 2, 3, 4, 5, 6, 7};
    auto consumer = make_group(tokens, /*request_id=*/8);

    EXPECT_EQ(block_manager.warm_prefix_cache(consumer, *offload_cache), 0);
    EXPECT_EQ(block_manager.num_free_blocks(), 2);
}

TEST(TestKVCacheOffloadCache, WarmPrefixCacheKeepsChainWhenNoBlockIsUnused) {
    constexpr size_t block_size = 4;
    CacheFixture fixture(/*num_blocks=*/2);
    auto offload_cache = make_offload_cache(fixture, 4);

    BlockManager block_manager(/*num_blocks=*/2, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);
    block_manager.set_overwritten_block_observer(offload_cache.get());

    const std::vector<int64_t> wanted_tokens = {0, 1, 2, 3, 4, 5, 6, 7};
    auto producer = make_group(wanted_tokens, /*request_id=*/9);
    producer->schedule_tokens(wanted_tokens.size());
    block_manager.append_slots(producer);
    producer->finish_iteration();
    block_manager.free_sequence(producer->get_running_sequences().at(0)->get_id());

    // Push both blocks of the wanted prefix to disk and leave the cache full of unrelated blocks.
    const std::vector<int64_t> other_tokens = {40, 41, 42, 43, 44, 45, 46, 47};
    auto other = make_group(other_tokens, /*request_id=*/10);
    other->schedule_tokens(other_tokens.size());
    block_manager.append_slots(other);
    other->finish_iteration();
    block_manager.free_sequence(other->get_running_sequences().at(0)->get_id());
    offload_cache->flush();
    ASSERT_EQ(offload_cache->get_statistics().num_stored, 2);

    auto consumer = make_group(wanted_tokens, /*request_id=*/11);
    // Both chain blocks have to survive warming even though every block has to be taken from the cache.
    {
        KVCacheOffloadCache::ScopedReclamationPause keep_entries(*offload_cache);
        EXPECT_EQ(block_manager.warm_prefix_cache(consumer, *offload_cache), 2);
    }
    ASSERT_TRUE(block_manager.restore_cached_blocks(consumer));

    const auto consumer_seq_id = consumer->get_running_sequences().at(0)->get_id();
    EXPECT_EQ(block_manager.get_block_table(consumer_seq_id, 0).size(), 2);

    block_manager.set_overwritten_block_observer(nullptr);
    block_manager.free_sequence(consumer_seq_id);
}

TEST(TestKVCacheOffloadCache, StoresBlocksFreedByPartialRelease) {
    constexpr size_t block_size = 4;
    CacheFixture fixture(/*num_blocks=*/4);
    auto offload_cache = make_offload_cache(fixture, 4);

    BlockManager block_manager(/*num_blocks=*/4, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);
    block_manager.set_overwritten_block_observer(offload_cache.get());

    const std::vector<int64_t> tokens = {0, 1, 2, 3, 4, 5, 6, 7};
    auto preempted = make_group(tokens, /*request_id=*/12);
    preempted->schedule_tokens(tokens.size());
    block_manager.append_slots(preempted);
    preempted->finish_iteration();

    const auto seq_id = preempted->get_running_sequences().at(0)->get_id();
    ASSERT_EQ(block_manager.get_block_table(seq_id, 0).size(), 2);

    // Preemption releases blocks from the tail of the sequence.
    block_manager.free_sequence_partially(seq_id, 1);
    EXPECT_EQ(block_manager.get_block_table(seq_id, 0).size(), 1);

    // Fill the cache so the released block is overwritten and therefore offloaded.
    const std::vector<int64_t> other_tokens = {50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61};
    auto other = make_group(other_tokens, /*request_id=*/13);
    other->schedule_tokens(other_tokens.size());
    block_manager.append_slots(other);
    offload_cache->flush();

    EXPECT_GT(offload_cache->get_statistics().num_stored, 0);

    block_manager.set_overwritten_block_observer(nullptr);
    block_manager.free_sequence(seq_id);
    block_manager.free_sequence(other->get_running_sequences().at(0)->get_id());
}

TEST(TestKVCacheOffloadCache, ServesStoredBlockWhileTheWriteIsStillQueued) {
    CacheFixture fixture;
    auto offload_cache = make_offload_cache(fixture, 2);
    const auto expected = fixture.fill_block(0, /*seed=*/31);

    // The store hands off to a background writer, yet the contents must be readable right away.
    offload_cache->on_blocks_overwritten(/*hash=*/64, make_block_set(0));
    EXPECT_TRUE(offload_cache->contains(64));

    fixture.fill_block(3, /*seed=*/0);
    // Served from the staging copy while the write is queued; a writer that is already done has left only the store.
    if (!offload_cache->load_into(/*hash=*/64, /*block_index=*/3)) {
        offload_cache->prefetch({64});
        ASSERT_TRUE(offload_cache->load_into(/*hash=*/64, /*block_index=*/3));
    }
    EXPECT_EQ(fixture.cache_manager->read_block(3), expected);

    offload_cache->flush();
    EXPECT_EQ(offload_cache->get_statistics().num_stored, 1);
    std::vector<uint8_t> restored;
    ASSERT_TRUE(offload_cache->read(64, restored));
    EXPECT_EQ(restored, expected);
}

TEST(TestKVCacheOffloadCache, HandlesCopyOnWriteOfSharedBlock) {
    constexpr size_t block_size = 4;
    CacheFixture fixture(/*num_blocks=*/8);
    auto offload_cache = make_offload_cache(fixture, 8);

    BlockManager block_manager(/*num_blocks=*/8, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);
    block_manager.set_overwritten_block_observer(offload_cache.get());

    // The trailing block stays incomplete, so consumers sharing it have to split it on the next token.
    const std::vector<int64_t> tokens = {0, 1, 2, 3, 4, 5};
    auto producer = make_group(tokens, /*request_id=*/14);
    producer->schedule_tokens(tokens.size());
    block_manager.append_slots(producer);
    producer->finish_iteration();
    const auto producer_seq_id = producer->get_running_sequences().at(0)->get_id();
    const auto shared_block_idx = block_manager.get_block_table(producer_seq_id, 0).at(1)->get_index();
    block_manager.free_sequence(producer_seq_id);

    auto first = make_group(tokens, /*request_id=*/15);
    auto second = make_group(tokens, /*request_id=*/16);
    ASSERT_TRUE(block_manager.restore_cached_blocks(first));
    ASSERT_TRUE(block_manager.restore_cached_blocks(second));

    first->schedule_tokens(1);
    second->schedule_tokens(1);
    const auto first_copy_map = block_manager.append_slots(first);
    const auto second_copy_map = block_manager.append_slots(second);

    EXPECT_TRUE(first_copy_map.count(shared_block_idx));
    EXPECT_TRUE(second_copy_map.empty());
    // Copy-on-write must not publish anything to disk, since no cached contents were overwritten.
    offload_cache->flush();
    EXPECT_EQ(offload_cache->get_statistics().num_stored, 0);

    block_manager.set_overwritten_block_observer(nullptr);
    block_manager.free_sequence(first->get_running_sequences().at(0)->get_id());
    block_manager.free_sequence(second->get_running_sequences().at(0)->get_id());
}

TEST(TestKVCacheOffloadCache, ConcurrentOverwritesNeverExceedTheStoreCapacity) {
    CacheFixture fixture;
    auto offload_cache = make_offload_cache(fixture, 2);
    fixture.fill_block(0, /*seed=*/1);
    fixture.fill_block(1, /*seed=*/2);

    std::thread overwriter([&] {
        for (size_t i = 0; i < 200; ++i) {
            offload_cache->on_blocks_overwritten(/*hash=*/i, make_block_set(1));
        }
    });
    for (size_t i = 0; i < 200; ++i) {
        offload_cache->on_blocks_overwritten(/*hash=*/1000 + i, make_block_set(0));
    }
    overwriter.join();
    offload_cache->flush();

    std::vector<size_t> hashes;
    for (size_t i = 0; i < 200; ++i) {
        hashes.push_back(i);
        hashes.push_back(1000 + i);
    }
    const std::vector<bool> present = offload_cache->probe(hashes);
    EXPECT_LE(std::count(present.begin(), present.end(), true), 2);
}

namespace {

/// Lets several offload caches see one store, the way pipelines do through a persistent plugin.
class SharedStore : public test::HashKeyedStore {
public:
    explicit SharedStore(std::shared_ptr<test::HashKeyedStore> inner) : m_inner(std::move(inner)) {}

    bool has_block(size_t hash) const override {
        return m_inner->has_block(hash);
    }
    bool write_block(size_t hash, const std::vector<uint8_t>& data) override {
        return m_inner->write_block(hash, data);
    }
    bool read_block(size_t hash, std::vector<uint8_t>& data) const override {
        return m_inner->read_block(hash, data);
    }
    void drop_block(size_t hash) override {
        m_inner->drop_block(hash);
    }
    size_t get_block_size() const override {
        return m_inner->get_block_size();
    }
    size_t get_capacity_blocks() const override {
        return m_inner->get_capacity_blocks();
    }
    size_t get_num_free_blocks() const override {
        return m_inner->get_num_free_blocks();
    }
    void flush() noexcept override {
        m_inner->flush();
    }

private:
    std::shared_ptr<test::HashKeyedStore> m_inner;
};

std::shared_ptr<test::HashKeyedStore> make_shared_file_store(CacheFixture& fixture, size_t num_slots) {
    return std::make_shared<test::HashAdapter>(
        open_kv_cache_store(fixture.cache_manager->get_block_layout(), make_offload_config(fixture, num_slots), "CPU", "kv"));
}

std::unique_ptr<KVCacheOffloadCache> make_offload_cache_on(CacheFixture& fixture, std::shared_ptr<test::HashKeyedStore> store) {
    return std::make_unique<KVCacheOffloadCache>(*fixture.cache_manager,
                                                 std::make_unique<SharedStore>(std::move(store)),
                                                 /*max_queued_stores=*/8);
}

}  // namespace

TEST(TestKVCacheOffloadCache, AnotherInstanceServesEntriesItNeverWrote) {
    CacheFixture fixture;
    auto store = make_shared_file_store(fixture, 1);
    const auto expected = fixture.fill_block(0, /*seed=*/17);
    {
        auto first = make_offload_cache_on(fixture, store);
        first->on_blocks_overwritten(/*hash=*/42, make_block_set(0));
        first->flush();
    }

    auto second = make_offload_cache_on(fixture, store);
    EXPECT_EQ(second->get_statistics().num_stored, 0);
    // The store is only asked through probe(); contains() answers from what the probes found.
    EXPECT_EQ(second->probe({42, 43}), (std::vector<bool>{true, false}));
    EXPECT_TRUE(second->contains(42));
    EXPECT_FALSE(second->contains(43));

    std::vector<uint8_t> restored;
    ASSERT_TRUE(second->read(42, restored));
    EXPECT_EQ(restored, expected);
    fixture.fill_block(1, /*seed=*/0);
    second->prefetch({42});
    ASSERT_TRUE(second->load_into(/*hash=*/42, /*block_index=*/1));
    EXPECT_EQ(fixture.cache_manager->read_block(1), expected);
}

namespace {

/// Records every question and write the host puts to the store, in order.
class RecordingStore : public test::HashKeyedStore {
public:
    RecordingStore(std::shared_ptr<test::HashKeyedStore> inner,
                   bool plugin_backed,
                   std::vector<std::string>& events,
                   bool takes_restore_stats = false,
                   bool wants_prefix_tokens = false)
        : m_inner(std::move(inner)),
          m_plugin_backed(plugin_backed),
          m_takes_restore_stats(takes_restore_stats),
          m_wants_prefix_tokens(wants_prefix_tokens),
          m_events(events) {}

    bool has_block(size_t hash) const override {
        m_events.push_back("has_block");
        return m_inner->has_block(hash);
    }
    std::vector<bool> has_blocks(const std::vector<size_t>& chain) const override {
        std::string event = "has_blocks";
        for (const size_t hash : chain) {
            event += " " + std::to_string(hash);
        }
        m_events.push_back(event);
        return m_inner->has_blocks(chain);
    }
    bool write_block(size_t hash, const std::vector<uint8_t>& data) override {
        m_events.push_back("write_block " + std::to_string(hash));
        return m_inner->write_block(hash, data);
    }
    bool read_block(size_t hash, std::vector<uint8_t>& data) const override {
        m_events.push_back("read_block " + std::to_string(hash));
        return m_inner->read_block(hash, data);
    }
    std::vector<bool> read_blocks(const std::vector<size_t>& hashes, std::vector<std::vector<uint8_t>>& data) const override {
        m_events.push_back("read_blocks " + std::to_string(hashes.size()));
        return m_inner->read_blocks(hashes, data);
    }
    void drop_block(size_t hash) override {
        m_inner->drop_block(hash);
    }
    size_t get_block_size() const override {
        return m_inner->get_block_size();
    }
    size_t get_capacity_blocks() const override {
        return m_inner->get_capacity_blocks();
    }
    size_t get_num_free_blocks() const override {
        return m_inner->get_num_free_blocks();
    }
    void flush() noexcept override {
        m_events.push_back("flush");
        m_inner->flush();
    }
    bool is_plugin_backed() const override {
        return m_plugin_backed;
    }
    bool report_restore_stats(const RestoreStats& stats) noexcept override {
        m_events.push_back("restore_stats " + std::to_string(stats.prompt_tokens) + " " +
                           std::to_string(stats.device_hit_tokens) + " " + std::to_string(stats.store_hit_tokens) + " " +
                           std::to_string(stats.reused_tokens));
        return m_takes_restore_stats;
    }
    bool wants_prefix_tokens() const override {
        return m_wants_prefix_tokens;
    }
    void announce_prefix_tokens(const std::vector<PrefixTokens>& prefixes) noexcept override {
        std::string event = "announce";
        for (const PrefixTokens& prefix : prefixes) {
            event += " " + std::to_string(prefix.key.hash) + ":" + std::to_string(prefix.token_ids->size());
        }
        m_events.push_back(event);
    }

private:
    std::shared_ptr<test::HashKeyedStore> m_inner;
    bool m_plugin_backed;
    bool m_takes_restore_stats;
    bool m_wants_prefix_tokens;
    std::vector<std::string>& m_events;
};

std::unique_ptr<KVCacheOffloadCache> make_recording_cache(CacheFixture& fixture,
                                                          bool plugin_backed,
                                                          std::vector<std::string>& events,
                                                          size_t num_slots = 4,
                                                          bool takes_restore_stats = false,
                                                          bool wants_prefix_tokens = false) {
    return std::make_unique<KVCacheOffloadCache>(
        *fixture.cache_manager,
        std::make_unique<RecordingStore>(make_shared_file_store(fixture, num_slots),
                                         plugin_backed,
                                         events,
                                         takes_restore_stats,
                                         wants_prefix_tokens),
        /*max_queued_stores=*/8);
}

}  // namespace

TEST(TestKVCacheOffloadCache, PluginStoreWriteIsPrecededByAProbeOfItsChainFromBlockZero) {
    CacheFixture fixture;
    std::vector<std::string> events;
    auto offload_cache = make_recording_cache(fixture, /*plugin_backed=*/true, events);
    fixture.fill_block(0, /*seed=*/3);

    offload_cache->on_prefix_link(/*hash=*/11, /*parent_hash=*/0, /*has_parent=*/false);
    offload_cache->on_prefix_link(/*hash=*/22, /*parent_hash=*/11, /*has_parent=*/true);
    offload_cache->on_prefix_link(/*hash=*/33, /*parent_hash=*/22, /*has_parent=*/true);
    offload_cache->on_blocks_overwritten(/*hash=*/33, make_block_set(0));
    offload_cache->flush();

    const std::vector<std::string> expected{"has_blocks 11 22 33", "write_block 33", "flush"};
    EXPECT_EQ(events, expected);
}

// The ring of chain links is bounded; the links every prompt starts with are used all the time and must outlive it.
TEST(TestKVCacheOffloadCache, AChainLinkThatIsUsedAgainOutlivesTheRingOfLinks) {
    CacheFixture fixture;
    std::vector<std::string> events;
    auto offload_cache = make_recording_cache(fixture, /*plugin_backed=*/true, events);
    fixture.fill_block(0, /*seed=*/3);

    offload_cache->on_prefix_link(/*hash=*/1, /*parent_hash=*/0, /*has_parent=*/false);
    offload_cache->on_prefix_link(/*hash=*/2, /*parent_hash=*/1, /*has_parent=*/true);
    for (size_t k = 0; k < 70000; ++k) {
        offload_cache->on_prefix_link(/*hash=*/1000000 + k, /*parent_hash=*/0, /*has_parent=*/false);
        if (k % 1000 == 0) {
            offload_cache->on_prefix_link(/*hash=*/1, /*parent_hash=*/0, /*has_parent=*/false);
        }
    }
    // The links are recorded again as a later prompt walks over them, which makes the link of hash 2 newest too.
    offload_cache->on_prefix_link(/*hash=*/2, /*parent_hash=*/1, /*has_parent=*/true);
    offload_cache->on_blocks_overwritten(/*hash=*/2, make_block_set(0));
    offload_cache->flush();

    const std::vector<std::string> expected{"has_blocks 1 2", "write_block 2", "flush"};
    EXPECT_EQ(events, expected);
}

// The chains of the blocks that wait for the writer overlap, so each is probed once, from its first block.
TEST(TestKVCacheOffloadCache, TheChainsOfOneBatchAreProbedOnce) {
    CacheFixture fixture;
    std::vector<std::string> events;
    auto offload_cache = make_recording_cache(fixture, /*plugin_backed=*/true, events);
    fixture.fill_block(0, /*seed=*/3);

    offload_cache->on_prefix_link(/*hash=*/11, /*parent_hash=*/0, /*has_parent=*/false);
    offload_cache->on_prefix_link(/*hash=*/22, /*parent_hash=*/11, /*has_parent=*/true);
    offload_cache->on_prefix_link(/*hash=*/33, /*parent_hash=*/22, /*has_parent=*/true);
    offload_cache->on_prefix_link(/*hash=*/44, /*parent_hash=*/33, /*has_parent=*/true);
    {
        KVCacheOffloadCache::ScopedReclamationPause pause(*offload_cache);
        for (const size_t hash : {22, 33, 44}) {
            offload_cache->on_blocks_overwritten(hash, make_block_set(0));
        }
    }
    offload_cache->flush();

    const std::vector<std::string> expected{"has_blocks 11 22 33 44", "write_block 22", "write_block 33", "write_block 44", "flush"};
    EXPECT_EQ(events, expected);
}

// The blocks that wait for the writer are copies in host memory, so their bytes are bounded, not only their number.
TEST(TestKVCacheOffloadCache, TheStagingQueueIsBoundedInBytesNotOnlyInBlocks) {
    CacheFixture fixture;
    auto offload_cache = make_offload_cache(fixture, /*num_slots=*/8);
    const size_t block_bytes = fixture.cache_manager->get_block_layout().get_slot_size();
    offload_cache->set_max_staging_bytes(2 * block_bytes);
    fixture.fill_block(0, /*seed=*/3);

    {
        KVCacheOffloadCache::ScopedReclamationPause pause(*offload_cache);
        for (const size_t hash : {11, 22, 33, 44}) {
            offload_cache->on_blocks_overwritten(hash, make_block_set(0));
        }
        EXPECT_EQ(offload_cache->get_statistics().num_dropped_no_buffer, 2u);
    }
    offload_cache->flush();
    EXPECT_EQ(offload_cache->get_statistics().num_stored, 2u);
}

// One dropped block ends the prefix a later request can restore, so a prefill step must fit: Gemma 4 26B has blocks of
// 1.1 MiB and a step of 4096 tokens completes 256 of them.
TEST(TestKVCacheOffloadCache, TheDefaultStagingBudgetHoldsAPrefillStepOfLargeBlocks) {
    constexpr size_t gemma_block_bytes = 1139840;
    constexpr size_t blocks_per_step = 4096 / 16;
    EXPECT_GE(KVCacheOffloadCache::kDefaultMaxStagingBytes / gemma_block_bytes, blocks_per_step);
}

TEST(TestKVCacheOffloadCache, ABudgetBelowOneBlockStillStagesOneBlock) {
    CacheFixture fixture;
    auto offload_cache = make_offload_cache(fixture, /*num_slots=*/8);
    offload_cache->set_max_staging_bytes(1);
    fixture.fill_block(0, /*seed=*/3);

    {
        KVCacheOffloadCache::ScopedReclamationPause pause(*offload_cache);
        offload_cache->on_blocks_overwritten(/*hash=*/11, make_block_set(0));
        offload_cache->on_blocks_overwritten(/*hash=*/22, make_block_set(0));
        EXPECT_EQ(offload_cache->get_statistics().num_dropped_no_buffer, 1u);
    }
    offload_cache->flush();
    EXPECT_EQ(offload_cache->get_statistics().num_stored, 1u);
    EXPECT_THROW(offload_cache->set_max_staging_bytes(0), ov::Exception);
}

// The digest of a persistent write is taken from the block, so it does not depend on the process-wide registry still
// remembering the hash when the block is finally evicted.
TEST(TestKVCacheOffloadCache, AnEvictedBlockIsPersistedEvenWhenTheDigestRegistryHasForgottenItsHash) {
    CacheFixture fixture;
    OffloadSettings config = make_offload_config(fixture, /*num_slots=*/4);
    config.persistent = true;
    auto store = open_kv_cache_store(fixture.cache_manager->get_block_layout(), config, "CPU", "kv:aged_digest");
    KVCacheOffloadCache offload_cache(*fixture.cache_manager, std::move(store), /*max_queued_stores=*/8);  // takes the digest lease
    fixture.fill_block(0, /*seed=*/3);

    constexpr size_t hash = 0x5eed0001;
    PrefixDigestRegistry::instance().record(hash, ContentHash{hash, hash * 3});
    auto blocks = make_block_set(0);
    blocks.front()->set_hash(hash);
    for (size_t i = 0; i < (size_t{1} << 18) + 16; ++i) {
        PrefixDigestRegistry::instance().record(0x7000000 + i, ContentHash{i, i});
    }
    ASSERT_FALSE(PrefixDigestRegistry::instance().find(hash).has_value());

    offload_cache.on_blocks_overwritten(hash, blocks);
    offload_cache.flush();

    EXPECT_EQ(offload_cache.get_statistics().num_stored, 1u);
    EXPECT_EQ(offload_cache.get_statistics().num_failed, 0u);
}

TEST(TestKVCacheOffloadCache, ABlockDoesNotKeepTheDigestOfAnotherHash) {
    PrefixDigestRegistry::Lease lease;
    CacheBlock block(0);
    PrefixDigestRegistry::instance().record(0x5eed0002, ContentHash{7, 8});
    block.set_hash(0x5eed0002);
    ASSERT_TRUE(block.get_digest().has_value());

    block.set_hash(0x5eed0003);  // a hash the registry never saw
    EXPECT_FALSE(block.get_digest().has_value());
    block.clear_published_hash();
    EXPECT_FALSE(block.get_digest().has_value());
}

TEST(TestKVCacheOffloadCache, AStoreThatWantsPrefixTokensGetsThoseKnownForItsChainBeforeEachProbeAndWrite) {
    CacheFixture fixture;
    std::vector<std::string> events;
    auto offload_cache = make_recording_cache(fixture, /*plugin_backed=*/true, events, /*num_slots=*/4,
                                              /*takes_restore_stats=*/false, /*wants_prefix_tokens=*/true);
    // The tier asks Sequence to record tokens for blocks of this size; here the registry is filled by hand instead.
    offload_cache->enable_prefix_tokens(/*block_size=*/4);
    auto& registry = PrefixTokenRegistry::instance();
    registry.record(/*hash=*/9011, std::make_shared<const std::vector<int64_t>>(std::vector<int64_t>{1, 2, 3, 4}));
    registry.record(/*hash=*/9033, std::make_shared<const std::vector<int64_t>>(std::vector<int64_t>(12, 7)));
    fixture.fill_block(0, /*seed=*/3);

    offload_cache->on_prefix_link(/*hash=*/9011, /*parent_hash=*/0, /*has_parent=*/false);
    offload_cache->on_prefix_link(/*hash=*/9022, /*parent_hash=*/9011, /*has_parent=*/true);
    offload_cache->on_prefix_link(/*hash=*/9033, /*parent_hash=*/9022, /*has_parent=*/true);
    offload_cache->on_blocks_overwritten(/*hash=*/9033, make_block_set(0));
    offload_cache->flush();

    // 9022 has no tokens recorded and is left out; the write is announced with its own key only.
    const std::vector<std::string> expected{"announce 9011:4 9033:12", "has_blocks 9011 9022 9033", "announce 9033:12",
                                            "write_block 9033", "flush"};
    EXPECT_EQ(events, expected);
}

TEST(TestKVCacheOffloadCache, AStoreThatDoesNotWantPrefixTokensIsNeverToldAny) {
    CacheFixture fixture;
    std::vector<std::string> events;
    auto offload_cache = make_recording_cache(fixture, /*plugin_backed=*/true, events);
    offload_cache->enable_prefix_tokens(/*block_size=*/4);
    PrefixTokenRegistry::instance().record(/*hash=*/9111,
                                           std::make_shared<const std::vector<int64_t>>(std::vector<int64_t>{1, 2, 3, 4}));
    fixture.fill_block(0, /*seed=*/3);

    offload_cache->on_prefix_link(/*hash=*/9111, /*parent_hash=*/0, /*has_parent=*/false);
    offload_cache->on_blocks_overwritten(/*hash=*/9111, make_block_set(0));
    offload_cache->flush();

    const std::vector<std::string> expected{"has_blocks 9111", "write_block 9111", "flush"};
    EXPECT_EQ(events, expected);
}

TEST(TestKVCacheOffloadCache, SequenceRecordsThePrefixTokensOfAWantedBlockSizeOnlyWhileALeaseIsHeld) {
    std::vector<int64_t> tokens(12);
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = 100 + static_cast<int64_t>(i);
    }
    auto group = make_group(tokens, /*request_id=*/9211);
    auto sequence = group->get_running_sequences().at(0);
    auto& registry = PrefixTokenRegistry::instance();

    const size_t unleased_hash = sequence->get_hash(/*content_length=*/4, /*block_size=*/4);
    EXPECT_EQ(registry.find(unleased_hash), nullptr);

    {
        PrefixTokenRegistry::Lease lease(/*block_size=*/4);
        const size_t hash = sequence->get_hash(/*content_length=*/8, /*block_size=*/4);
        const auto recorded = registry.find(hash);
        ASSERT_NE(recorded, nullptr);
        EXPECT_EQ(*recorded, (std::vector<int64_t>{100, 101, 102, 103, 104, 105, 106, 107}));

        // A hash over another block size is not what the lease asked for.
        const size_t other_hash = sequence->get_hash(/*content_length=*/6, /*block_size=*/3);
        EXPECT_EQ(registry.find(other_hash), nullptr);
    }

    const size_t after_hash = sequence->get_hash(/*content_length=*/12, /*block_size=*/4);
    EXPECT_EQ(registry.find(after_hash), nullptr);
}

namespace {

/// A plugin-like store that is addressed by key and records the keys it is asked about.
class KeyRecordingStore : public test::HashKeyedStore {
public:
    KeyRecordingStore(std::shared_ptr<test::HashKeyedStore> inner, std::vector<std::string>& events)
        : m_inner(std::move(inner)),
          m_events(events) {}

    static std::string describe(const PrefixKey& key) {
        return std::to_string(key.hash) + ":" + (key.digest ? std::to_string(key.digest->hi) : "none");
    }
    static std::string describe(const std::string& verb, const std::vector<PrefixKey>& keys) {
        std::string event = verb;
        for (const PrefixKey& key : keys) {
            event += " " + describe(key);
        }
        return event;
    }

    bool has_block(size_t hash) const override {
        return m_inner->has_block(hash);
    }
    bool write_block(size_t hash, const std::vector<uint8_t>& data) override {
        return m_inner->write_block(hash, data);
    }
    bool read_block(size_t hash, std::vector<uint8_t>& data) const override {
        return m_inner->read_block(hash, data);
    }
    void drop_block(size_t hash) override {
        m_inner->drop_block(hash);
    }
    std::vector<bool> has_blocks(const std::vector<PrefixKey>& chain) const noexcept override {
        m_events.push_back(describe("has", chain));
        return m_inner->has_blocks(hashes_of(chain));
    }
    std::vector<bool> write_blocks(const std::vector<PrefixKey>& keys,
                                          const std::vector<const std::vector<uint8_t>*>& data) noexcept override {
        m_events.push_back(describe("write", keys));
        return m_inner->write_blocks(hashes_of(keys), data);
    }
    std::vector<bool> read_blocks(const std::vector<PrefixKey>& keys,
                                         std::vector<std::vector<uint8_t>>& data) const noexcept override {
        m_events.push_back(describe("read", keys));
        return m_inner->read_blocks(hashes_of(keys), data);
    }
    void invalidate(const PrefixKey& key) noexcept override {
        m_events.push_back("drop " + describe(key));
        m_inner->drop_block(key.hash);
    }
    size_t get_block_size() const override {
        return m_inner->get_block_size();
    }
    size_t get_capacity_blocks() const override {
        return m_inner->get_capacity_blocks();
    }
    size_t get_num_free_blocks() const override {
        return m_inner->get_num_free_blocks();
    }
    bool is_plugin_backed() const override {
        return true;
    }

private:
    std::shared_ptr<test::HashKeyedStore> m_inner;
    std::vector<std::string>& m_events;
};

}  // namespace

TEST(TestKVCacheOffloadCache, PluginStoreIsAddressedByTheDigestOfEveryBlockItIsAskedAbout) {
    CacheFixture fixture;
    std::vector<std::string> events;
    KVCacheOffloadCache offload_cache(*fixture.cache_manager,
                                      std::make_unique<KeyRecordingStore>(make_shared_file_store(fixture, 1), events),
                                      /*max_queued_stores=*/8);
    // Hashes that no other test uses, so that the process-wide registry holds nothing else for them.
    constexpr size_t first = 910011;
    constexpr size_t second = 910022;
    constexpr size_t unrecorded = 910033;
    auto& registry = PrefixDigestRegistry::instance();
    registry.record(first, ContentHash{1, 5001});
    registry.record(second, ContentHash{1, 5002});
    fixture.fill_block(0, /*seed=*/3);

    offload_cache.on_prefix_link(first, /*parent_hash=*/0, /*has_parent=*/false);
    offload_cache.on_prefix_link(second, first, /*has_parent=*/true);
    offload_cache.on_blocks_overwritten(second, make_block_set(0));
    offload_cache.flush();
    EXPECT_EQ(events, (std::vector<std::string>{"has 910011:5001 910022:5002", "write 910022:5002"}));

    events.clear();
    EXPECT_EQ(offload_cache.probe({first, second}), (std::vector<bool>{false, true}));
    EXPECT_EQ(events, (std::vector<std::string>{"has 910011:5001 910022:5002"}));

    events.clear();
    offload_cache.prefetch({second});
    std::vector<uint8_t> restored;
    ASSERT_TRUE(offload_cache.read(second, restored));
    EXPECT_EQ(events, (std::vector<std::string>{"read 910022:5002", "read 910022:5002"}));

    // A block the registry does not know is addressed by its hash alone.
    events.clear();
    EXPECT_EQ(offload_cache.probe({unrecorded}), (std::vector<bool>{false}));
    EXPECT_EQ(events, (std::vector<std::string>{"has 910033:none"}));
}

TEST(TestKVCacheOffloadCache, WarmPrefixCacheWalksAChainLongerThanOnePrefetchInRounds) {
    constexpr size_t block_size = 4;
    CacheFixture fixture(/*num_blocks=*/2);
    std::vector<std::string> events;
    auto offload_cache = make_recording_cache(fixture, /*plugin_backed=*/false, events, /*num_slots=*/4);
    // One block per prefetch, so the two-block chain below takes two rounds.
    offload_cache->set_max_prefetch_bytes(fixture.cache_manager->get_block_layout().get_slot_size());

    BlockManager block_manager(/*num_blocks=*/2, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);
    block_manager.set_overwritten_block_observer(offload_cache.get());

    const std::vector<int64_t> wanted_tokens = {0, 1, 2, 3, 4, 5, 6, 7};
    auto producer = make_group(wanted_tokens, /*request_id=*/70);
    producer->schedule_tokens(wanted_tokens.size());
    block_manager.append_slots(producer);
    producer->finish_iteration();
    block_manager.free_sequence(producer->get_running_sequences().at(0)->get_id());

    const std::vector<int64_t> other_tokens = {40, 41, 42, 43, 44, 45, 46, 47};
    auto other = make_group(other_tokens, /*request_id=*/71);
    other->schedule_tokens(other_tokens.size());
    block_manager.append_slots(other);
    other->finish_iteration();
    block_manager.free_sequence(other->get_running_sequences().at(0)->get_id());
    offload_cache->flush();
    ASSERT_EQ(offload_cache->get_statistics().num_stored, 2);

    auto consumer = make_group(wanted_tokens, /*request_id=*/72);
    events.clear();
    {
        KVCacheOffloadCache::ScopedReclamationPause keep_entries(*offload_cache);
        EXPECT_EQ(block_manager.warm_prefix_cache(consumer, *offload_cache), 2);
    }
    EXPECT_EQ(std::count(events.begin(), events.end(), "read_blocks 1"), 2) << "each round reads one block";
    ASSERT_TRUE(block_manager.restore_cached_blocks(consumer));

    const auto consumer_seq_id = consumer->get_running_sequences().at(0)->get_id();
    EXPECT_EQ(block_manager.get_block_table(consumer_seq_id, 0).size(), 2);

    block_manager.set_overwritten_block_observer(nullptr);
    block_manager.free_sequence(consumer_seq_id);
}

TEST(TestKVCacheOffloadCache, WarmPrefixCacheCountsTheTokensFoundOnTheDeviceAndReadFromTheStore) {
    constexpr size_t block_size = 4;
    CacheFixture fixture(/*num_blocks=*/2);
    auto offload_cache = make_offload_cache(fixture, 2);

    BlockManager block_manager(/*num_blocks=*/2, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);
    block_manager.set_overwritten_block_observer(offload_cache.get());

    const std::vector<int64_t> tokens = {0, 1, 2, 3, 4, 5, 6, 7};
    auto producer = make_group(tokens, /*request_id=*/80);
    producer->schedule_tokens(tokens.size());
    block_manager.append_slots(producer);
    producer->finish_iteration();
    block_manager.free_sequence(producer->get_running_sequences().at(0)->get_id());

    // Evict the cached prefix from memory, which pushes its contents to the store.
    const std::vector<int64_t> pressure_tokens = {30, 31, 32, 33, 34, 35, 36, 37};
    auto pressure = make_group(pressure_tokens, /*request_id=*/81);
    pressure->schedule_tokens(pressure_tokens.size());
    block_manager.append_slots(pressure);
    const auto pressure_seq_id = pressure->get_running_sequences().at(0)->get_id();
    offload_cache->flush();
    ASSERT_EQ(offload_cache->get_statistics().num_stored, 2);
    block_manager.free_sequence(pressure_seq_id);

    // The first warm-up reads both blocks from the store.
    WarmupStats from_store;
    auto first = make_group(tokens, /*request_id=*/82);
    size_t num_warmed = 0;
    {
        KVCacheOffloadCache::ScopedReclamationPause keep_entries(*offload_cache);
        num_warmed = block_manager.warm_prefix_cache(first, *offload_cache, std::numeric_limits<size_t>::max(), {}, &from_store);
    }
    ASSERT_EQ(num_warmed, 2u);
    EXPECT_EQ(from_store.device_hit_tokens, 0u);
    EXPECT_EQ(from_store.store_hit_tokens, tokens.size());

    // They are now in the device cache, so the next request finds them there and reads nothing.
    WarmupStats from_device;
    auto second = make_group(tokens, /*request_id=*/83);
    {
        KVCacheOffloadCache::ScopedReclamationPause keep_entries(*offload_cache);
        EXPECT_EQ(block_manager.warm_prefix_cache(second, *offload_cache, std::numeric_limits<size_t>::max(), {}, &from_device), 0u);
    }
    EXPECT_EQ(from_device.device_hit_tokens, tokens.size());
    EXPECT_EQ(from_device.store_hit_tokens, 0u);

    block_manager.set_overwritten_block_observer(nullptr);
}

TEST(TestKVCacheOffloadCache, WarmPrefixCacheCountsTheStoreTokensOfAllRoundsTogether) {
    constexpr size_t block_size = 4;
    CacheFixture fixture(/*num_blocks=*/2);
    std::vector<std::string> events;
    auto offload_cache = make_recording_cache(fixture, /*plugin_backed=*/false, events, /*num_slots=*/4);
    // One block per prefetch, so the two-block chain below takes two rounds.
    offload_cache->set_max_prefetch_bytes(fixture.cache_manager->get_block_layout().get_slot_size());

    BlockManager block_manager(/*num_blocks=*/2, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);
    block_manager.set_overwritten_block_observer(offload_cache.get());

    const std::vector<int64_t> wanted_tokens = {0, 1, 2, 3, 4, 5, 6, 7};
    auto producer = make_group(wanted_tokens, /*request_id=*/84);
    producer->schedule_tokens(wanted_tokens.size());
    block_manager.append_slots(producer);
    producer->finish_iteration();
    block_manager.free_sequence(producer->get_running_sequences().at(0)->get_id());

    const std::vector<int64_t> other_tokens = {40, 41, 42, 43, 44, 45, 46, 47};
    auto other = make_group(other_tokens, /*request_id=*/85);
    other->schedule_tokens(other_tokens.size());
    block_manager.append_slots(other);
    other->finish_iteration();
    block_manager.free_sequence(other->get_running_sequences().at(0)->get_id());
    offload_cache->flush();
    ASSERT_EQ(offload_cache->get_statistics().num_stored, 2);

    auto consumer = make_group(wanted_tokens, /*request_id=*/86);
    events.clear();
    WarmupStats stats;
    {
        KVCacheOffloadCache::ScopedReclamationPause keep_entries(*offload_cache);
        EXPECT_EQ(block_manager.warm_prefix_cache(consumer, *offload_cache, std::numeric_limits<size_t>::max(), {}, &stats), 2u);
    }
    EXPECT_EQ(std::count(events.begin(), events.end(), "read_blocks 1"), 2) << "the two rounds each read one block";
    EXPECT_EQ(stats.store_hit_tokens, wanted_tokens.size()) << "the rounds add up to the whole prefix";
    EXPECT_EQ(stats.device_hit_tokens, 0u);

    block_manager.set_overwritten_block_observer(nullptr);
}

TEST(TestKVCacheOffloadCache, ReportsRestoreStatsToItsStoreAndSaysWhetherTheStoreTookThem) {
    CacheFixture fixture;
    std::vector<std::string> taken_events;
    auto taking = make_recording_cache(fixture, /*plugin_backed=*/true, taken_events, /*num_slots=*/4,
                                       /*takes_restore_stats=*/true);
    EXPECT_TRUE(taking->report_restore_stats(RestoreStats{16384, 1024, 4096, 5000}));
    EXPECT_EQ(taken_events, (std::vector<std::string>{"restore_stats 16384 1024 4096 5000"}));

    std::vector<std::string> ignored_events;
    auto ignoring = make_recording_cache(fixture, /*plugin_backed=*/true, ignored_events);
    EXPECT_FALSE(ignoring->report_restore_stats(RestoreStats{1, 0, 0, 0})) << "the host reports for such a store";
    EXPECT_EQ(ignored_events, (std::vector<std::string>{"restore_stats 1 0 0 0"}));

    // A store that has no hook at all, like the file store, does not take the report either.
    auto file_store_cache = make_offload_cache(fixture, 1);
    EXPECT_FALSE(file_store_cache->report_restore_stats(RestoreStats{1, 0, 0, 0}));
}

TEST(TestKVCacheOffloadCache, FileStoreIsNotProbedBeforeWrites) {
    CacheFixture fixture;
    std::vector<std::string> events;
    auto offload_cache = make_recording_cache(fixture, /*plugin_backed=*/false, events);
    fixture.fill_block(0, /*seed=*/3);

    offload_cache->on_prefix_link(/*hash=*/11, /*parent_hash=*/0, /*has_parent=*/false);
    offload_cache->on_blocks_overwritten(/*hash=*/11, make_block_set(0));
    offload_cache->flush();

    const std::vector<std::string> expected{"write_block 11", "flush"};
    EXPECT_EQ(events, expected);
}

TEST(TestKVCacheOffloadCache, ProbeReportsEveryBlockOfTheChainInOrderWithOneStoreCall) {
    CacheFixture fixture;
    std::vector<std::string> events;
    auto offload_cache = make_recording_cache(fixture, /*plugin_backed=*/true, events);
    fixture.fill_block(0, /*seed=*/3);
    store_block(*offload_cache, /*hash=*/22, /*block_index=*/0);
    events.clear();

    EXPECT_EQ(offload_cache->probe({11, 22, 33}), (std::vector<bool>{false, true, false}));
    EXPECT_EQ(events, (std::vector<std::string>{"has_blocks 11 22 33"}));
}

namespace {

/// Remembers which thread wrote a block to the store.
class WriteThreadRecorder : public test::HashKeyedStore {
public:
    struct Calls {
        std::mutex mutex;
        std::vector<std::pair<std::string, std::thread::id>> entries;
    };

    WriteThreadRecorder(std::shared_ptr<test::HashKeyedStore> inner, Calls& calls) : m_inner(std::move(inner)), m_calls(calls) {}

    bool has_block(size_t hash) const override {
        return m_inner->has_block(hash);
    }
    bool write_block(size_t hash, const std::vector<uint8_t>& data) override {
        record("write_block");
        return m_inner->write_block(hash, data);
    }
    bool read_block(size_t hash, std::vector<uint8_t>& data) const override {
        return m_inner->read_block(hash, data);
    }
    void drop_block(size_t hash) override {
        record("drop_block");
        m_inner->drop_block(hash);
    }
    size_t get_block_size() const override {
        return m_inner->get_block_size();
    }
    size_t get_capacity_blocks() const override {
        return m_inner->get_capacity_blocks();
    }
    void flush() noexcept override {
        m_inner->flush();
    }

private:
    void record(const std::string& name) const {
        std::lock_guard<std::mutex> lock(m_calls.mutex);
        m_calls.entries.emplace_back(name, std::this_thread::get_id());
    }

    std::shared_ptr<test::HashKeyedStore> m_inner;
    WriteThreadRecorder::Calls& m_calls;
};

}  // namespace

TEST(TestKVCacheOffloadCache, ReplacesBlocksWithoutTheCallingThreadTouchingTheStore) {
    CacheFixture fixture;
    WriteThreadRecorder::Calls calls;
    auto offload_cache = std::make_unique<KVCacheOffloadCache>(
        *fixture.cache_manager,
        std::make_unique<WriteThreadRecorder>(make_shared_file_store(fixture, 1), calls),
        /*max_queued_stores=*/8);

    constexpr size_t num_blocks = 5;
    for (size_t i = 0; i < num_blocks; ++i) {
        fixture.fill_block(0, /*seed=*/static_cast<uint8_t>(i + 1));
        offload_cache->on_blocks_overwritten(/*hash=*/100 + i, make_block_set(0));
        offload_cache->flush();
    }

    std::vector<size_t> hashes;
    for (size_t i = 0; i < num_blocks; ++i) {
        hashes.push_back(100 + i);
    }
    EXPECT_EQ(offload_cache->probe(hashes), (std::vector<bool>{false, false, false, false, true}));
    EXPECT_EQ(offload_cache->get_statistics().num_stored, num_blocks);
    EXPECT_EQ(offload_cache->get_statistics().num_failed, 0);

    std::lock_guard<std::mutex> lock(calls.mutex);
    size_t num_writes = 0;
    for (const auto& [name, thread_id] : calls.entries) {
        EXPECT_NE(thread_id, std::this_thread::get_id()) << name << " was called on the thread that overwrote the block";
        num_writes += name == "write_block";
    }
    EXPECT_EQ(num_writes, num_blocks);
}

namespace {

/// Keeps at most `max_blocks` blocks and drops the oldest by itself, the way every plugin does.
/// It reports no free blocks at all, so a host that still counted capacity would refuse every write.
class SelfEvictingStore : public test::HashKeyedStore {
public:
    SelfEvictingStore(size_t block_size, size_t max_blocks) : m_block_size(block_size), m_max_blocks(max_blocks) {}

    bool has_block(size_t hash) const override {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_blocks.count(hash) != 0;
    }
    bool write_block(size_t hash, const std::vector<uint8_t>& data) override {
        std::lock_guard<std::mutex> lock(m_mutex);
        ++m_num_writes;
        if (m_blocks.erase(hash) != 0) {
            m_order.remove(hash);
        }
        while (m_blocks.size() >= m_max_blocks) {
            m_blocks.erase(m_order.front());
            m_order.pop_front();
        }
        m_blocks[hash] = data;
        m_order.push_back(hash);
        return true;
    }
    bool read_block(size_t hash, std::vector<uint8_t>& data) const override {
        std::lock_guard<std::mutex> lock(m_mutex);
        const auto it = m_blocks.find(hash);
        if (it == m_blocks.end()) {
            return false;
        }
        data = it->second;
        return true;
    }
    void drop_block(size_t) override {
        ++m_num_host_drops;
    }
    size_t get_block_size() const override {
        return m_block_size;
    }
    size_t get_capacity_blocks() const override {
        return m_max_blocks;
    }
    size_t get_num_free_blocks() const override {
        return 0;
    }
    bool is_plugin_backed() const override {
        return true;
    }

    size_t num_writes() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_num_writes;
    }
    size_t num_host_drops() const {
        return m_num_host_drops;
    }

private:
    size_t m_block_size;
    size_t m_max_blocks;
    mutable std::mutex m_mutex;
    std::map<size_t, std::vector<uint8_t>> m_blocks;
    std::list<size_t> m_order;
    size_t m_num_writes = 0;
    std::atomic<size_t> m_num_host_drops{0};
};

struct SelfEvictingCache {
    SelfEvictingCache(CacheFixture& fixture, size_t max_blocks) {
        auto owned = std::make_unique<SelfEvictingStore>(fixture.cache_manager->get_block_layout().get_slot_size(),
                                                         max_blocks);
        store = owned.get();
        cache = std::make_unique<KVCacheOffloadCache>(*fixture.cache_manager, std::move(owned), /*max_queued_stores=*/8);
    }

    SelfEvictingStore* store = nullptr;
    std::unique_ptr<KVCacheOffloadCache> cache;
};

}  // namespace

TEST(TestKVCacheOffloadCache, SelfEvictingStoreIsNeverToldToDropBlocksAndKeepsAcceptingWrites) {
    CacheFixture fixture;
    SelfEvictingCache offload(fixture, /*max_blocks=*/2);

    for (size_t hash = 1; hash <= 4; ++hash) {
        fixture.fill_block(0, static_cast<uint8_t>(hash));
        offload.cache->on_blocks_overwritten(hash, make_block_set(0));
        offload.cache->flush();
    }

    EXPECT_EQ(offload.store->num_host_drops(), 0u);
    EXPECT_EQ(offload.cache->get_statistics().num_failed, 0u);
    EXPECT_EQ(offload.cache->get_statistics().num_stored, 4u);
    // The store's own policy decided that the two oldest blocks go; contains() follows what the latest probe found.
    EXPECT_EQ(offload.cache->probe({1, 2, 3, 4}), (std::vector<bool>{false, false, true, true}));
    EXPECT_FALSE(offload.cache->contains(1));
    EXPECT_FALSE(offload.cache->contains(2));
    EXPECT_TRUE(offload.cache->contains(3));
    EXPECT_TRUE(offload.cache->contains(4));
}

TEST(TestKVCacheOffloadCache, LoadingABlockTheSelfEvictingStoreDroppedIsAMiss) {
    CacheFixture fixture;
    SelfEvictingCache offload(fixture, /*max_blocks=*/2);
    std::vector<uint8_t> newest;
    for (size_t hash = 1; hash <= 3; ++hash) {
        newest = fixture.fill_block(0, static_cast<uint8_t>(hash * 10));
        offload.cache->on_blocks_overwritten(hash, make_block_set(0));
        offload.cache->flush();
    }

    fixture.fill_block(1, /*seed=*/0);
    offload.cache->prefetch({1, 3});
    EXPECT_FALSE(offload.cache->load_into(/*hash=*/1, /*block_index=*/1));
    ASSERT_TRUE(offload.cache->load_into(/*hash=*/3, /*block_index=*/1));
    EXPECT_EQ(fixture.cache_manager->read_block(1), newest);
}

TEST(TestKVCacheOffloadCache, SelfEvictingStoreIsNotWrittenTwiceForTheSameBlock) {
    CacheFixture fixture;
    SelfEvictingCache offload(fixture, /*max_blocks=*/4);
    fixture.fill_block(0, /*seed=*/5);

    offload.cache->on_blocks_overwritten(/*hash=*/9, make_block_set(0));
    offload.cache->flush();
    offload.cache->on_blocks_overwritten(/*hash=*/9, make_block_set(0));
    offload.cache->flush();

    EXPECT_EQ(offload.store->num_writes(), 1u);
    EXPECT_EQ(offload.cache->get_statistics().num_already_present, 1u);
}

// A warm-up evicts memory blocks, and their writes must not push out a store block the warm-up still has to read.
TEST(TestKVCacheOffloadCache, SelfEvictingStoreGetsNoWritesWhileAWarmUpPausesReclamation) {
    CacheFixture fixture;
    SelfEvictingCache offload(fixture, /*max_blocks=*/4);
    const auto expected = fixture.fill_block(0, /*seed=*/5);

    {
        KVCacheOffloadCache::ScopedReclamationPause pause(*offload.cache);
        offload.cache->on_blocks_overwritten(/*hash=*/9, make_block_set(0));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));

        EXPECT_EQ(offload.store->num_writes(), 0u);
        // Until the pause ends the staged copy is what loads and reads see.
        EXPECT_TRUE(offload.cache->contains(9));
        std::vector<uint8_t> staged;
        ASSERT_TRUE(offload.cache->read(9, staged));
        EXPECT_EQ(staged, expected);
    }

    offload.cache->flush();
    EXPECT_EQ(offload.store->num_writes(), 1u);
    EXPECT_TRUE(offload.store->has_block(9));
}

TEST(TestKVCacheOffloadCache, WarmPrefixCacheDoesNotReadTheStoreForBlocksThatReachTheSourceAfterTheProbe) {
    constexpr size_t block_size = 4;
    constexpr size_t num_blocks = 3;
    CacheFixture fixture(num_blocks);
    auto offload_cache = make_offload_cache(fixture, num_blocks);
    BlockManager block_manager(num_blocks, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);

    // Reports nothing at probe time, the way blocks evicted by the walk's own allocations are missed by it.
    struct BlindProbeSource : IExternalPrefixSource {
        explicit BlindProbeSource(KVCacheOffloadCache& inner) : m_inner(inner) {}
        bool contains(size_t hash) const override { return m_inner.contains(hash); }
        std::vector<bool> probe(const std::vector<size_t>& chain) override { return std::vector<bool>(chain.size(), false); }
        bool load_into(size_t hash, size_t block_index) override { return m_inner.load_into(hash, block_index); }
        KVCacheOffloadCache& m_inner;
    } source(*offload_cache);

    std::vector<int64_t> tokens(num_blocks * block_size + 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<int64_t>(i);
    }
    auto consumer = make_group(tokens, /*request_id=*/31);
    const auto sequence = consumer->get_running_sequences().at(0);
    for (size_t block = 0; block < num_blocks; ++block) {
        fixture.fill_block(block, static_cast<uint8_t>(block + 1));
        store_block(*offload_cache, sequence->get_hash((block + 1) * block_size, block_size), block);
    }

    // The blocks are in the store but nothing read them ahead, and the walk holds the manager lock, so they are misses.
    EXPECT_EQ(block_manager.warm_prefix_cache(consumer, source), 0u);
}

TEST(TestKVCacheOffloadCache, WarmPrefixCacheDoesNotHoldTheBlockManagerLockWhileProbingOrPrefetching) {
    constexpr size_t block_size = 4;
    constexpr size_t num_blocks = 3;
    CacheFixture fixture(num_blocks);
    auto offload_cache = make_offload_cache(fixture, num_blocks);
    BlockManager block_manager(num_blocks, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);

    // Another thread must be able to take the manager lock while the source is being asked.
    struct LockCheckingSource : IExternalPrefixSource {
        LockCheckingSource(KVCacheOffloadCache& inner, BlockManager& manager) : m_inner(inner), m_manager(manager) {}
        ~LockCheckingSource() {
            for (std::thread& thread : m_threads) {
                thread.join();
            }
        }
        bool contains(size_t hash) const override { return m_inner.contains(hash); }
        std::vector<bool> probe(const std::vector<size_t>& chain) override {
            check_lock_is_free();
            return m_inner.probe(chain);
        }
        void prefetch(const std::vector<size_t>& hashes) override {
            check_lock_is_free();
            m_inner.prefetch(hashes);
        }
        void release_prefetched() override { m_inner.release_prefetched(); }
        bool load_into(size_t hash, size_t block_index) override { return m_inner.load_into(hash, block_index); }

        void check_lock_is_free() {
            auto reached = std::make_shared<std::atomic<bool>>(false);
            m_threads.emplace_back([this, reached] {
                m_manager.has_temporary_blocks(0);
                *reached = true;
            });
            for (int attempt = 0; attempt < 200 && !*reached; ++attempt) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            if (!*reached) {
                ++num_blocked_calls;
            }
        }

        KVCacheOffloadCache& m_inner;
        BlockManager& m_manager;
        std::vector<std::thread> m_threads;
        int num_blocked_calls = 0;
    } source(*offload_cache, block_manager);

    std::vector<int64_t> tokens(num_blocks * block_size + 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<int64_t>(i);
    }
    auto consumer = make_group(tokens, /*request_id=*/32);
    const auto sequence = consumer->get_running_sequences().at(0);
    for (size_t block = 0; block < num_blocks; ++block) {
        fixture.fill_block(block, static_cast<uint8_t>(block + 1));
        store_block(*offload_cache, sequence->get_hash((block + 1) * block_size, block_size), block);
    }

    EXPECT_EQ(block_manager.warm_prefix_cache(consumer, source), num_blocks);
    EXPECT_EQ(source.num_blocked_calls, 0);
}

TEST(TestKVCacheOffloadCache, WarmPrefixCacheHoldsTheDevicePhaseGuardOnlyWhileItWritesIntoTheDeviceCache) {
    constexpr size_t block_size = 4;
    constexpr size_t num_blocks = 3;
    CacheFixture fixture(num_blocks);
    auto offload_cache = make_offload_cache(fixture, num_blocks);
    BlockManager block_manager(num_blocks, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);
    std::recursive_mutex execution_mutex;

    // Records, for every call, whether another thread could take the execution mutex at that moment.
    struct ObservingSource : IExternalPrefixSource {
        ObservingSource(KVCacheOffloadCache& inner, std::recursive_mutex& mutex) : m_inner(inner), m_mutex(mutex) {}
        bool contains(size_t hash) const override { return m_inner.contains(hash); }
        std::vector<bool> probe(const std::vector<size_t>& chain) override {
            note("probe");
            return m_inner.probe(chain);
        }
        void prefetch(const std::vector<size_t>& hashes) override {
            note("prefetch");
            m_inner.prefetch(hashes);
        }
        void release_prefetched() override { m_inner.release_prefetched(); }
        bool load_into(size_t hash, size_t block_index) override {
            note("load_into");
            return m_inner.load_into(hash, block_index);
        }

        void note(const std::string& call) {
            const bool free = std::async(std::launch::async, [this] {
                                  if (!m_mutex.try_lock()) {
                                      return false;
                                  }
                                  m_mutex.unlock();
                                  return true;
                              }).get();
            events.push_back(call + (free ? ":free" : ":held"));
        }

        KVCacheOffloadCache& m_inner;
        std::recursive_mutex& m_mutex;
        std::vector<std::string> events;
    } source(*offload_cache, execution_mutex);

    std::vector<int64_t> tokens(num_blocks * block_size + 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<int64_t>(i);
    }
    auto consumer = make_group(tokens, /*request_id=*/33);
    const auto sequence = consumer->get_running_sequences().at(0);
    for (size_t block = 0; block < num_blocks; ++block) {
        fixture.fill_block(block, static_cast<uint8_t>(block + 1));
        store_block(*offload_cache, sequence->get_hash((block + 1) * block_size, block_size), block);
    }

    size_t num_guards = 0;
    const DevicePhaseGuard guard = [&] {
        ++num_guards;
        return std::unique_lock<std::recursive_mutex>(execution_mutex);
    };
    EXPECT_EQ(block_manager.warm_prefix_cache(consumer, source, std::numeric_limits<size_t>::max(), guard), num_blocks);

    EXPECT_EQ(num_guards, 1u);
    EXPECT_EQ(source.events,
              (std::vector<std::string>{"probe:free", "prefetch:free", "load_into:held", "load_into:held", "load_into:held"}));
    EXPECT_TRUE(execution_mutex.try_lock());
    execution_mutex.unlock();
}

TEST(TestKVCacheOffloadCache, PrefixWarmUpWithNothingInTheStoreNeitherWaitsForAStepNorAllocatesCache) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(get_dummy_model(core, NUM_DECODER_LAYERS)).create_infer_request();
    SchedulerConfig config;
    config.num_kv_blocks = 4;
    config.enable_prefix_caching = true;
    config.cache_offload = CacheOffloadConfig{};
    config.cache_offload->ssd_cache_capacity_gb = 1.0 / 1024;
    config.cache_offload->kv_cache_dir = std::filesystem::temp_directory_path().string();
    auto orchestrator = CacheOrchestrator::create(request, config, [](const std::string&, size_t) {
        return std::numeric_limits<size_t>::max();
    });
    std::recursive_mutex execution_mutex;
    orchestrator->set_execution_mutex(&execution_mutex);
    const auto num_allocated = [&] {
        return orchestrator->get_cache_manager(CacheType::KV_CACHE).get_num_allocated_blocks();
    };
    ASSERT_EQ(num_allocated(), 0u);

    std::vector<int64_t> tokens(40);
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<int64_t>(i);
    }
    auto group = make_group(tokens, /*request_id=*/34);

    // A step of the pipeline holds this mutex for as long as it runs. The warm-up writes the device cache only for
    // blocks it reads from the store, and takes the mutex only then; with an empty store it finishes at once.
    execution_mutex.lock();
    auto restoring = std::async(std::launch::async, [&] { orchestrator->restore_cached_blocks(group); });
    EXPECT_EQ(restoring.wait_for(std::chrono::seconds(30)), std::future_status::ready);
    restoring.get();
    EXPECT_EQ(num_allocated(), 0u);
    execution_mutex.unlock();
}

TEST(TestKVCacheOffloadCache, ARestoreThatNoStoreTakesIsReportedOnceByTheHost) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(get_dummy_model(core, NUM_DECODER_LAYERS)).create_infer_request();
    SchedulerConfig config;
    config.num_kv_blocks = 4;
    config.enable_prefix_caching = true;
    config.cache_offload = CacheOffloadConfig{};
    config.cache_offload->ssd_cache_capacity_gb = 1.0 / 1024;
    config.cache_offload->kv_cache_dir = std::filesystem::temp_directory_path().string();
    auto orchestrator = CacheOrchestrator::create(request, config, [](const std::string&, size_t) {
        return std::numeric_limits<size_t>::max();
    });

    std::vector<int64_t> tokens(40);
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<int64_t>(i);
    }
    auto group = make_group(tokens, /*request_id=*/36);

    Logger::get_instance().set_log_level(ov::log::Level::INFO);
    testing::internal::CaptureStdout();
    orchestrator->restore_cached_blocks(group);
    const std::string output = testing::internal::GetCapturedStdout();
    Logger::get_instance().set_log_level(get_cur_log_level());

    // The file store takes no report, and nothing is stored yet, so the host reports a restore that found nothing.
    const std::string expected = "KV cache prefix restore: request=36 prompt=40 device_hit=0 store_hit=0 reused=0";
    const size_t first = output.find(expected);
    ASSERT_NE(first, std::string::npos) << output;
    EXPECT_EQ(output.find(expected, first + 1), std::string::npos) << "one report per restore";
}

TEST(TestKVCacheOffloadCache, DynamicCacheSizingOfARestoreWaitsForTheExecutionMutex) {
    ov::Core core;
    ov::InferRequest request = core.compile_model(get_dummy_model(core, NUM_DECODER_LAYERS)).create_infer_request();
    SchedulerConfig config;
    config.enable_prefix_caching = true;
    config.cache_offload = CacheOffloadConfig{};
    config.cache_offload->ssd_cache_capacity_gb = 1.0 / 1024;
    config.cache_offload->kv_cache_dir = std::filesystem::temp_directory_path().string();
    auto orchestrator = CacheOrchestrator::create(request, config, [](const std::string&, size_t) {
        return std::numeric_limits<size_t>::max();
    });
    ContinuousBatchingScheduler scheduler(orchestrator, config);
    std::recursive_mutex execution_mutex;
    orchestrator->set_execution_mutex(&execution_mutex);
    ASSERT_FALSE(orchestrator->has_token_capacity());

    std::vector<int64_t> tokens(40);
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<int64_t>(i);
    }
    auto group = make_group(tokens, /*request_id=*/35);

    execution_mutex.lock();
    auto restoring = std::async(std::launch::async, [&] { scheduler.restore_cached_blocks(group); });
    EXPECT_EQ(restoring.wait_for(std::chrono::milliseconds(300)), std::future_status::timeout);
    EXPECT_FALSE(orchestrator->has_token_capacity()) << "the cache is not sized while a step holds the execution mutex";

    execution_mutex.unlock();
    ASSERT_EQ(restoring.wait_for(std::chrono::seconds(30)), std::future_status::ready);
    restoring.get();
    EXPECT_TRUE(orchestrator->has_token_capacity());
}

TEST(TestKVCacheOffloadCache, WarmPrefixCacheProbesTheWholeChainOnceBeforeReading) {
    constexpr size_t block_size = 4;
    constexpr size_t num_blocks = 3;
    CacheFixture fixture(num_blocks);
    std::vector<std::string> events;
    auto offload_cache = make_recording_cache(fixture, /*plugin_backed=*/true, events, num_blocks);
    BlockManager block_manager(num_blocks, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);

    std::vector<int64_t> tokens(num_blocks * block_size + 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<int64_t>(i);
    }
    auto consumer = make_group(tokens, /*request_id=*/30);
    const auto sequence = consumer->get_running_sequences().at(0);
    std::string expected_probe = "has_blocks";
    for (size_t block = 0; block < num_blocks; ++block) {
        const size_t hash = sequence->get_hash((block + 1) * block_size, block_size);
        fixture.fill_block(block, static_cast<uint8_t>(block + 1));
        store_block(*offload_cache, hash, block);
        expected_probe += " " + std::to_string(hash);
    }
    events.clear();

    EXPECT_EQ(block_manager.warm_prefix_cache(consumer, *offload_cache), num_blocks);

    // One probe of the whole chain, then one batched read of the blocks to load; nothing is asked block by block.
    EXPECT_EQ(events, (std::vector<std::string>{expected_probe, "read_blocks " + std::to_string(num_blocks)}));
}

TEST(TestKVCacheOffloadCache, WarmPrefixCacheTreatsBlocksAsMissesWhenTheBatchReadFails) {
    constexpr size_t block_size = 4;
    constexpr size_t num_blocks = 3;
    CacheFixture fixture(num_blocks);

    struct BatchFailsStore : SharedStore {
        using SharedStore::SharedStore;
        // A store never throws: a batch that failed to read is reported as blocks that were not found.
        std::vector<bool> read_blocks(const std::vector<size_t>& hashes, std::vector<std::vector<uint8_t>>& data) const override {
            data.assign(hashes.size(), {});
            return std::vector<bool>(hashes.size(), false);
        }
    };
    KVCacheOffloadCache offload_cache(*fixture.cache_manager,
                                      std::make_unique<BatchFailsStore>(make_shared_file_store(fixture, num_blocks)),
                                      /*max_queued_stores=*/8);
    BlockManager block_manager(num_blocks, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);

    std::vector<int64_t> tokens(num_blocks * block_size + 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<int64_t>(i);
    }
    auto consumer = make_group(tokens, /*request_id=*/32);
    const auto sequence = consumer->get_running_sequences().at(0);
    for (size_t block = 0; block < num_blocks; ++block) {
        fixture.fill_block(block, static_cast<uint8_t>(block + 1));
        store_block(offload_cache, sequence->get_hash((block + 1) * block_size, block_size), block);
    }

    // Blocks are never read one by one under the manager lock, so a failed batch leaves them unavailable.
    EXPECT_NO_THROW(EXPECT_EQ(block_manager.warm_prefix_cache(consumer, offload_cache), 0u));
}

namespace {

/// A store that answers every call with fewer entries than it was asked for, and counts its flushes.
class ShortAnswerStore final : public IKVCacheStore {
public:
    explicit ShortAnswerStore(size_t block_bytes) : m_block_bytes(block_bytes) {}

    std::vector<bool> has_blocks(const std::vector<PrefixKey>&) const noexcept override {
        return {};
    }
    std::vector<bool> read_blocks(const std::vector<PrefixKey>&, std::vector<std::vector<uint8_t>>& data) const noexcept override {
        data.clear();
        return {};
    }
    std::vector<bool> write_blocks(const std::vector<PrefixKey>&, const std::vector<const std::vector<uint8_t>*>&) noexcept override {
        return {};
    }
    void invalidate(const PrefixKey&) noexcept override {}
    size_t block_bytes() const override {
        return m_block_bytes;
    }
    size_t capacity_blocks_hint() const override {
        return 4;
    }
    bool is_persistent() const override {
        return false;
    }
    bool wants_chain_context() const override {
        return false;
    }
    void flush() noexcept override {
        ++num_flushes;
    }

    std::atomic<size_t> num_flushes{0};

private:
    size_t m_block_bytes;
};

}  // namespace

TEST(TestKVCacheOffloadCache, AStoreThatAnswersWithFewerEntriesThanAskedIsTreatedAsMissingBlocks) {
    CacheFixture fixture;
    auto owned = std::make_unique<ShortAnswerStore>(fixture.cache_manager->get_block_layout().get_slot_size());
    ShortAnswerStore* store = owned.get();
    KVCacheOffloadCache cache(*fixture.cache_manager, std::move(owned), /*max_queued_stores=*/8);

    cache.on_blocks_overwritten(/*hash=*/1, make_block_set(0));
    cache.flush();
    EXPECT_EQ(cache.get_statistics().num_failed, 1u);
    EXPECT_EQ(cache.probe({1, 2}), (std::vector<bool>{false, false}));
    std::vector<uint8_t> data;
    EXPECT_FALSE(cache.read(/*hash=*/2, data));
    EXPECT_NO_THROW(cache.prefetch({2}));
    EXPECT_FALSE(cache.load_into(/*hash=*/2, /*block_index=*/1));
    EXPECT_GE(store->num_flushes.load(), 1u) << "flush() hands the writes on to the store's own flush";
}

TEST(TestKVCacheOffloadCache, ATieredStoreIgnoresTheEntriesATierLeftOut) {
    CacheFixture fixture;
    const size_t block_bytes = fixture.cache_manager->get_block_layout().get_slot_size();
    std::vector<std::unique_ptr<IKVCacheStore>> tiers;
    tiers.push_back(std::make_unique<ShortAnswerStore>(block_bytes));
    tiers.push_back(std::make_unique<ShortAnswerStore>(block_bytes));
    TieredKVCacheStore tiered(std::move(tiers));

    const std::vector<PrefixKey> keys{PrefixKey{1, std::nullopt}, PrefixKey{2, std::nullopt}};
    const std::vector<uint8_t> block(block_bytes, 1);
    EXPECT_EQ(tiered.has_blocks(keys), (std::vector<bool>{false, false}));
    std::vector<std::vector<uint8_t>> data;
    EXPECT_EQ(tiered.read_blocks(keys, data), (std::vector<bool>{false, false}));
    EXPECT_EQ(tiered.write_blocks(keys, {&block, &block}), (std::vector<bool>{false, false}));
}

TEST(TestKVCacheOffloadCache, WarmPrefixCacheReleasesItsChainWhenALaterRoundThrows) {
    constexpr size_t block_size = 4;
    constexpr size_t num_blocks = 3;
    BlockManager block_manager(num_blocks, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);

    // One block per round, and the second round fails before it writes into the device cache.
    struct FailingSource : IExternalPrefixSource {
        bool contains(size_t) const override { return true; }
        std::vector<bool> probe(const std::vector<size_t>& chain) override { return std::vector<bool>(chain.size(), true); }
        bool load_into(size_t, size_t) override { return true; }
        void prefetch(const std::vector<size_t>&) override {
            if (++num_prefetches == 2) {
                throw std::runtime_error("the store is gone");
            }
        }
        size_t max_prefetch_blocks() const override { return 1; }
        size_t num_prefetches = 0;
    } source;

    std::vector<int64_t> tokens(num_blocks * block_size + 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<int64_t>(i);
    }
    auto consumer = make_group(tokens, /*request_id=*/37);

    EXPECT_THROW(block_manager.warm_prefix_cache(consumer, source), std::runtime_error);
    EXPECT_EQ(source.num_prefetches, 2u);
    EXPECT_EQ(block_manager.num_free_blocks(), num_blocks) << "the block of the first round must not stay pinned";
}

// Restoring the first block of a chain must not take the later blocks, which are still in the device cache, as its victims.
TEST(TestKVCacheOffloadCache, WarmPrefixCacheKeepsTheChainBlocksThatAreStillOnTheDeviceFromBeingVictims) {
    constexpr size_t block_size = 4;
    constexpr size_t num_blocks = 3;
    BlockManager block_manager(num_blocks, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);

    struct EverythingSource : IExternalPrefixSource {
        bool contains(size_t) const override { return true; }
        std::vector<bool> probe(const std::vector<size_t>& chain) override { return std::vector<bool>(chain.size(), true); }
        bool load_into(size_t, size_t) override { return true; }
    } source;

    std::vector<int64_t> chain_tokens(num_blocks * block_size);
    for (size_t i = 0; i < chain_tokens.size(); ++i) {
        chain_tokens[i] = static_cast<int64_t>(i);
    }
    auto producer = make_group(chain_tokens, /*request_id=*/80);
    producer->schedule_tokens(chain_tokens.size());
    block_manager.append_slots(producer);
    producer->finish_iteration();
    block_manager.free_sequence(producer->get_running_sequences().at(0)->get_id());

    // Another prompt takes the oldest block, the first of the chain, so the chain is left with its two later blocks.
    const std::vector<int64_t> other_tokens = {40, 41, 42, 43};
    auto other = make_group(other_tokens, /*request_id=*/81);
    other->schedule_tokens(other_tokens.size());
    block_manager.append_slots(other);
    other->finish_iteration();
    block_manager.free_sequence(other->get_running_sequences().at(0)->get_id());

    std::vector<int64_t> consumer_tokens = chain_tokens;
    consumer_tokens.push_back(99);
    auto consumer = make_group(consumer_tokens, /*request_id=*/82);
    WarmupStats stats;
    EXPECT_EQ(block_manager.warm_prefix_cache(consumer, source, std::numeric_limits<size_t>::max(), {}, &stats), 1u);
    EXPECT_EQ(stats.store_hit_tokens, block_size);
    EXPECT_EQ(stats.device_hit_tokens, (num_blocks - 1) * block_size);
}
