// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include "continuous_batching/scheduler.hpp"

using TestBlockAllocatorWithNumLayers = ::testing::TestWithParam<size_t>;

TEST_P(TestBlockAllocatorWithNumLayers, AllocatesBlocksAccordingToNumLayers) {
    size_t num_layers = GetParam();
    size_t initial_num_free_blocks = 10;
    auto allocator = ov::genai::BlockAllocator(initial_num_free_blocks, false, num_layers);
    for (size_t i = 0; i < num_layers; i++) {
        EXPECT_EQ(allocator.num_free_blocks(i), initial_num_free_blocks);
    }

    auto blocks = allocator.allocate_block();
    ASSERT_EQ(blocks.size(), num_layers);

    for (size_t i = 0; i < num_layers; i++) {
        EXPECT_EQ(allocator.num_free_blocks(i), initial_num_free_blocks - 1);
    }

    std::map<uint64_t, ov::genai::BlocksPerLayer> cached_blocks_map;
    allocator.free(blocks, cached_blocks_map);
}

INSTANTIATE_TEST_SUITE_P(VariousNumLayers, TestBlockAllocatorWithNumLayers, ::testing::Values(1, 2, 15, 23, 42));

TEST(TestBlockAllocator, DefaultAllocationOrderIsFifo) {
    auto allocator = ov::genai::BlockAllocator(6, false, 1);
    auto b0 = allocator.allocate_block(0);
    auto b1 = allocator.allocate_block(0);
    auto b2 = allocator.allocate_block(0);
    EXPECT_EQ(b0->get_index(), 0);
    EXPECT_EQ(b1->get_index(), 1);
    EXPECT_EQ(b2->get_index(), 2);
    allocator.free(b1, 0);
    allocator.free(b0, 0);

    // Freed blocks go to the back of the queue.
    auto b3 = allocator.allocate_block(0);
    EXPECT_EQ(b3->get_index(), 3);
    allocator.free(b2, 0);
    allocator.free(b3, 0);
}

TEST(TestBlockAllocator, LowestBlockFirstReusesLowestFreedIndex) {
    auto allocator = ov::genai::BlockAllocator(6, false, 1, /* lowest_block_first = */ true);
    auto b0 = allocator.allocate_block(0);
    auto b1 = allocator.allocate_block(0);
    auto b2 = allocator.allocate_block(0);
    EXPECT_EQ(b2->get_index(), 2);
    allocator.free(b1, 0);
    allocator.free(b0, 0);

    auto n0 = allocator.allocate_block(0);
    auto n1 = allocator.allocate_block(0);
    auto n2 = allocator.allocate_block(0);
    EXPECT_EQ(n0->get_index(), 0);
    EXPECT_EQ(n1->get_index(), 1);
    EXPECT_EQ(n2->get_index(), 3);
    EXPECT_EQ(allocator.num_free_blocks(0), 2);
    allocator.free(b2, 0);
    allocator.free(n0, 0);
    allocator.free(n1, 0);
    allocator.free(n2, 0);
}

TEST(TestBlockAllocator, LowestBlockFirstAppliesToGrownPool) {
    auto allocator = ov::genai::BlockAllocator(2, false, 1, /* lowest_block_first = */ true);
    auto b0 = allocator.allocate_block(0);
    auto b1 = allocator.allocate_block(0);
    allocator.increase_block_count(4);
    allocator.free(b1, 0);

    auto n0 = allocator.allocate_block(0);
    EXPECT_EQ(n0->get_index(), 1);
    auto n1 = allocator.allocate_block(0);
    EXPECT_EQ(n1->get_index(), 2);
    allocator.free(b0, 0);
    allocator.free(n0, 0);
    allocator.free(n1, 0);
}

TEST(TestBlockAllocator, AllocatesBlocksIndependentlyToLayers) {
    size_t num_layers = 3;
    size_t initial_num_free_blocks = 10;
    auto allocator = ov::genai::BlockAllocator(initial_num_free_blocks, false, num_layers);

    std::map<ov::genai::CacheBlock::Ptr, size_t> blocks_to_release;
    blocks_to_release.insert({allocator.allocate_block(0), 0});
    blocks_to_release.insert({allocator.allocate_block(0), 0});
    EXPECT_EQ(allocator.num_free_blocks(0), 8);
    EXPECT_EQ(allocator.num_free_blocks(1), 10);
    EXPECT_EQ(allocator.num_free_blocks(2), 10);

    blocks_to_release.insert({allocator.allocate_block(2), 2});

    EXPECT_EQ(allocator.num_free_blocks(0), 8);
    EXPECT_EQ(allocator.num_free_blocks(1), 10);
    EXPECT_EQ(allocator.num_free_blocks(2), 9);

    blocks_to_release.insert({allocator.allocate_block(1), 1});
    blocks_to_release.insert({allocator.allocate_block(1), 1});
    blocks_to_release.insert({allocator.allocate_block(1), 1});

    EXPECT_EQ(allocator.num_free_blocks(0), 8);
    EXPECT_EQ(allocator.num_free_blocks(1), 7);
    EXPECT_EQ(allocator.num_free_blocks(2), 9);

    for (auto& block_to_release : blocks_to_release) {
        ov::genai::CacheBlock::Ptr tmp = block_to_release.first;
        allocator.free(tmp, block_to_release.second);
    }
}

TEST(TestBlockAllocator, FreesBlocksIndependentlyFromLayers) {
    size_t num_layers = 3;
    size_t initial_num_free_blocks = 10;
    auto allocator = ov::genai::BlockAllocator(initial_num_free_blocks, false, num_layers);

    auto block_01 = allocator.allocate_block(0);
    auto block_02 = allocator.allocate_block(0);
    auto block_10 = allocator.allocate_block(1);
    auto block_11 = allocator.allocate_block(1);
    auto block_12 = allocator.allocate_block(1);
    auto block_20 = allocator.allocate_block(2);
    ASSERT_EQ(allocator.num_free_blocks(0), 8);
    ASSERT_EQ(allocator.num_free_blocks(1), 7);
    ASSERT_EQ(allocator.num_free_blocks(2), 9);

    allocator.free(block_02, 0);
    EXPECT_EQ(allocator.num_free_blocks(0), 9);
    EXPECT_EQ(allocator.num_free_blocks(1), 7);
    EXPECT_EQ(allocator.num_free_blocks(2), 9);

    allocator.free(block_20, 2);
    EXPECT_EQ(allocator.num_free_blocks(0), 9);
    EXPECT_EQ(allocator.num_free_blocks(1), 7);
    EXPECT_EQ(allocator.num_free_blocks(2), 10);

    allocator.free(block_12, 1);
    allocator.free(block_10, 1);
    EXPECT_EQ(allocator.num_free_blocks(0), 9);
    EXPECT_EQ(allocator.num_free_blocks(1), 9);
    EXPECT_EQ(allocator.num_free_blocks(2), 10);

    allocator.free(block_01, 0);
    allocator.free(block_11, 1);
}

class PrefixCachingBlockAllocatorTest : public testing::Test {
protected:
    PrefixCachingBlockAllocatorTest(): allocator(initial_num_free_blocks, true, num_layers) {}
    size_t num_layers = 3;
    size_t initial_num_free_blocks = 10;
    ov::genai::BlockAllocator allocator;
    std::map<uint64_t, ov::genai::BlocksPerLayer> cached_blocks_map;
};

TEST_F(PrefixCachingBlockAllocatorTest, OnlyAllocatesAndFreesBlocksFromAllLayers) {
    auto allocator = ov::genai::BlockAllocator(initial_num_free_blocks, true, num_layers);
    EXPECT_THROW(allocator.allocate_block(0), ov::Exception);

    // allocate one block so that there is something to free
    auto blocks_per_layer = allocator.allocate_block(0, cached_blocks_map);

    EXPECT_THROW(allocator.free(blocks_per_layer[0], 0), ov::Exception);
    EXPECT_NO_THROW(allocator.free(blocks_per_layer, cached_blocks_map));

    // with prefix caching freed blocks should go into the overwritable store first, not in the actual free pool
    EXPECT_EQ(allocator.num_overwriteable_blocks(), 1);
}

TEST_F(PrefixCachingBlockAllocatorTest, HandlesFreesCorrectlyWithMixedHashFrees) {
    // allocate one block so that there is something to free
    auto a = allocator.allocate_block(0, cached_blocks_map);
    auto b = allocator.allocate_block(1, cached_blocks_map);
    auto c = allocator.allocate_block(2, cached_blocks_map);
    ASSERT_EQ(allocator.num_free_blocks(0), 7);

    // allocator.free(cached_blocks_map);

    {
        ov::genai::BlocksPerLayer mixed_hash_blocks;
        mixed_hash_blocks.reserve(num_layers);
        auto hash_0_blocks = cached_blocks_map[0];
        auto hash_1_blocks = cached_blocks_map[1];
        std::copy(hash_0_blocks.begin(), hash_0_blocks.begin() + num_layers / 2, std::back_inserter(mixed_hash_blocks));
        std::copy(hash_1_blocks.begin() + num_layers / 2, hash_1_blocks.end(), std::back_inserter(mixed_hash_blocks));

        EXPECT_NO_THROW(allocator.free(mixed_hash_blocks, cached_blocks_map));
        EXPECT_EQ(allocator.num_free_blocks(0), 8);
        EXPECT_EQ(allocator.num_free_blocks(num_layers - 1), 8);
        EXPECT_EQ(allocator.num_overwriteable_blocks(), 0);  // mixed hash, can't store under blocks across layers under same hash
    }

    {
        ov::genai::BlocksPerLayer mixed_hash_blocks;
        mixed_hash_blocks.reserve(num_layers);
        auto hash_0_blocks = cached_blocks_map[0];
        auto hash_1_blocks = cached_blocks_map[1];
        std::copy(hash_0_blocks.begin() + num_layers / 2, hash_0_blocks.end(), std::back_inserter(mixed_hash_blocks));
        std::copy(hash_1_blocks.begin(), hash_1_blocks.begin() + num_layers / 2, std::back_inserter(mixed_hash_blocks));

        EXPECT_NO_THROW(allocator.free(mixed_hash_blocks, cached_blocks_map));
        EXPECT_EQ(allocator.num_free_blocks(0), 9);
        EXPECT_EQ(allocator.num_free_blocks(num_layers - 1), 9);
        EXPECT_EQ(allocator.num_overwriteable_blocks(), 0);  // mixed hash, can't store under blocks across layers under same hash
    }

    allocator.free(c, cached_blocks_map);
}

TEST_F(PrefixCachingBlockAllocatorTest, AllocatesFromOverwriteableBlocksWhenFreePoolIsExhausted) {
    allocator.allocate_block(0, cached_blocks_map);
    allocator.allocate_block(1, cached_blocks_map);
    allocator.allocate_block(2, cached_blocks_map);

    allocator.free(cached_blocks_map[0], cached_blocks_map);
    allocator.free(cached_blocks_map[1], cached_blocks_map);
    allocator.free(cached_blocks_map[2], cached_blocks_map);

    ASSERT_EQ(allocator.num_overwriteable_blocks(), 3);

    std::vector<ov::genai::BlocksPerLayer> block_to_release;
    for (size_t i = 0; i < initial_num_free_blocks - 3; i++) {
        block_to_release.push_back(allocator.allocate_block(1337 + i, cached_blocks_map));
        EXPECT_EQ(allocator.num_overwriteable_blocks(), 3);
    }

    EXPECT_EQ(allocator.num_overwriteable_blocks(), 3);
    block_to_release.push_back(allocator.allocate_block(31337, cached_blocks_map));
    EXPECT_EQ(allocator.num_overwriteable_blocks(), 2);

    for (auto& block : block_to_release) {
        allocator.free(block, cached_blocks_map);
    }
}

TEST_F(PrefixCachingBlockAllocatorTest, ThrowsAtAllocationWhenFull) {
    std::vector<ov::genai::BlocksPerLayer> blocks_to_release;
    for (size_t i = 0; i < initial_num_free_blocks; i++) {
        blocks_to_release.push_back(allocator.allocate_block(1337 + i, cached_blocks_map));
    }

    ASSERT_EQ(allocator.num_overwriteable_blocks(), 0);
    ASSERT_EQ(allocator.num_free_blocks(0), 0);

    EXPECT_THROW(blocks_to_release.push_back(allocator.allocate_block(31337, cached_blocks_map)), ov::Exception);

    for (auto& block : blocks_to_release) {
        allocator.free(block, cached_blocks_map);
    }
}

TEST_F(PrefixCachingBlockAllocatorTest, HandlesHashCollisionsAtFreeCorrectly) {
    // TODO (vshampor): also handle collisions during allocations (multimap instead of map?)
    auto cached_blocks_map = std::map<uint64_t, ov::genai::BlocksPerLayer>{};
    auto first_hash_0_block = allocator.allocate_block(0, cached_blocks_map);
    allocator.free(first_hash_0_block, cached_blocks_map);
    ASSERT_EQ(allocator.num_overwriteable_blocks(), 1);

    // double free
    ASSERT_THROW(allocator.free(first_hash_0_block, cached_blocks_map), ov::Exception);

    ov::genai::BlocksPerLayer blocks_to_release = allocator.allocate_block(1, cached_blocks_map);
    auto second_hash_0_block = allocator.allocate_block(0, cached_blocks_map);
    EXPECT_EQ(allocator.num_overwriteable_blocks(), 1);

    // this "free" should replace the old block with the same hash in the overwritable store
    allocator.free(second_hash_0_block, cached_blocks_map);
    EXPECT_EQ(allocator.num_overwriteable_blocks(), 1);

    std::map<uint64_t, ov::genai::BlocksPerLayer>
        empty_map{};  // to force allocator to take the block from overwritable store
    auto internal_overwriteable_block = allocator.get_cached_block(0, empty_map);
    for (size_t layer_idx = 0; layer_idx < internal_overwriteable_block.size(); layer_idx++) {
        EXPECT_EQ(internal_overwriteable_block[layer_idx], second_hash_0_block[layer_idx]);
    }
    allocator.free(internal_overwriteable_block, cached_blocks_map);

    allocator.free(blocks_to_release, cached_blocks_map);
}

TEST_F(PrefixCachingBlockAllocatorTest, HandlesPrefixHashMapAtHashCollisionCorrectly) {
    auto alloc = ov::genai::BlockAllocator(5, true, 1);
    std::map<uint64_t, ov::genai::BlocksPerLayer> cached;

    const uint64_t H = 100;

    // === Round 1: two sequences both allocate blocks with shared prefix hash H ===
    auto blkA = alloc.allocate_block(H, cached);  // blk0, cached[H]=blk0
    auto blkB = alloc.allocate_block(H, cached);  // blk1, cached[H]=blk1 (overwrites blk0)

    alloc.free(blkB, cached);  // blk1 → OW store, cached[H]=blk1
    ASSERT_EQ(alloc.num_overwriteable_blocks(), 1);

    alloc.free(blkA, cached);  // hash collision: blk1 evicted from OW to free list, cached[H] now points to blk0
    ASSERT_EQ(alloc.num_overwriteable_blocks(), 1);
    ASSERT_EQ(cached.count(H), 1);
    ASSERT_EQ(cached.at(H).at(0), blkA.at(0));

    // === Round 2: restore from cache, exhaust free list to create double-ownership ===
    auto r2_a = alloc.get_cached_block(H, cached);  // blk0 from OW store
    ASSERT_FALSE(r2_a.empty());
    ASSERT_EQ(alloc.num_overwriteable_blocks(), 0);

    auto r2_b = alloc.get_cached_block(H, cached);  // blk0 remains tracked under H in cached
    ASSERT_FALSE(r2_b.empty());
    ASSERT_EQ(r2_b.at(0), blkA.at(0));

    alloc.free(r2_a, cached);
    alloc.free(r2_b, cached);
}

TEST(TestBlockAllocator, UnpublishedEvictionPreservesDuplicateHashRegistration) {
    ov::genai::BlockAllocator allocator(2, true);
    std::map<uint64_t, ov::genai::BlocksPerLayer> cached_blocks;
    constexpr uint64_t hash = 100;

    auto orphaned_victim = allocator.allocate_block(hash, cached_blocks);
    allocator.free(orphaned_victim, cached_blocks);
    auto live_blocks = allocator.allocate_block(hash, cached_blocks);
    ASSERT_EQ(cached_blocks.at(hash), live_blocks.blocks);
    ASSERT_EQ(allocator.num_overwriteable_blocks(), 1);

    auto allocation = allocator.acquire_unpublished_block(cached_blocks);
    ASSERT_EQ(allocation.blocks, orphaned_victim.blocks);
    EXPECT_TRUE(allocation.evicted_hash.has_value());
    EXPECT_FALSE(allocation.erased_hash.has_value());
    EXPECT_EQ(cached_blocks.at(hash), live_blocks.blocks);
    EXPECT_FALSE(allocation.blocks.front()->has_published_hash());

    allocator.rollback_uncached_block(std::move(allocation), cached_blocks);
    EXPECT_EQ(cached_blocks.at(hash), live_blocks.blocks);
    EXPECT_EQ(allocator.num_overwriteable_blocks(), 1);

    std::map<uint64_t, ov::genai::BlocksPerLayer> empty_cache;
    auto restored_victim = allocator.get_cached_block(hash, empty_cache);
    EXPECT_EQ(restored_victim, orphaned_victim.blocks);
    allocator.free(restored_victim, cached_blocks);
    allocator.free(live_blocks, cached_blocks);
}

TEST(TestBlockAllocator, CalculatesUsagePercentageCorrectly) {
    size_t num_layers = 10;
    size_t initial_num_free_blocks = 10;
    auto allocator = ov::genai::BlockAllocator(initial_num_free_blocks, false, num_layers);
    EXPECT_NEAR(allocator.get_used_percentage(), 0.0, 1e-5);

    auto one_block_from_each_layer = allocator.allocate_block();
    EXPECT_NEAR(allocator.get_used_percentage(), 10.0, 1e-5);

    auto one_block_from_some_layer = allocator.allocate_block(7);
    EXPECT_NEAR(allocator.get_used_percentage(), 11.0, 1e-5);

    std::map<uint64_t, ov::genai::BlocksPerLayer> cached_blocks_map;
    allocator.free(one_block_from_each_layer, cached_blocks_map);
    EXPECT_NEAR(allocator.get_used_percentage(), 1.0, 1e-5);

    allocator.free(one_block_from_some_layer, 7);
}

TEST(TestBlockAllocator, CalculatesUsagePercentageCorrectlyWithPrefixCaching) {
    size_t num_layers = 10;
    size_t initial_num_free_blocks = 10;
    auto allocator = ov::genai::BlockAllocator(initial_num_free_blocks, true, num_layers);
    ASSERT_NEAR(allocator.get_used_percentage(), 0.0, 1e-5);

    std::map<uint64_t, ov::genai::BlocksPerLayer> prefix_hash_map;
    for (uint64_t mock_hash: {13, 42, 1337}) {
        allocator.allocate_block(mock_hash, prefix_hash_map);
    }
    ASSERT_NEAR(allocator.get_used_percentage(), 30.0, 1e-5);

    allocator.free(prefix_hash_map[13], prefix_hash_map);  // ow[13 -> blk0], prefix_hash_map[13] -> blk0
    prefix_hash_map.erase(13);
    ASSERT_NEAR(allocator.get_used_percentage(), 20.0, 1e-5);

    allocator.allocate_block(13, prefix_hash_map);  // despite ow has hash 13, new block allocated, ow[13 -> blk0], prefix_hash_map[13] -> blk3
    ASSERT_NEAR(allocator.get_used_percentage(), 30.0, 1e-5);
    for (auto& allocated_block : prefix_hash_map) {
        allocator.free(prefix_hash_map[allocated_block.first], prefix_hash_map);
    }
}
