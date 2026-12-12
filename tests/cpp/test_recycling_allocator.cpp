// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

#include "openvino/runtime/tensor.hpp"
#include "visual_language/recycling_allocator.hpp"

using ov::genai::RecyclingAllocator;

TEST(RecyclingAllocator, ServesTheNextRequestFromTheFreedBlock) {
    RecyclingAllocator allocator;
    void* first = allocator.allocate(4096);
    EXPECT_EQ(allocator.retained_bytes(), 0u);
    allocator.deallocate(first, 4096);
    EXPECT_EQ(allocator.retained_bytes(), 4096u);

    // A smaller request is served from the larger block, which keeps its capacity when it is freed again.
    void* second = allocator.allocate(1024);
    EXPECT_EQ(second, first);
    EXPECT_EQ(allocator.retained_bytes(), 0u);
    allocator.deallocate(second, 1024);
    EXPECT_EQ(allocator.retained_bytes(), 4096u);
    EXPECT_EQ(allocator.allocate(4096), first);
    allocator.deallocate(first, 4096);
}

TEST(RecyclingAllocator, LargerRequestGetsANewBlockAndReplacesTheKeptOneWhenFreed) {
    RecyclingAllocator allocator;
    void* small = allocator.allocate(1024);
    allocator.deallocate(small, 1024);

    // The 1 KiB block is still kept, so its address cannot be handed out for a larger request.
    void* large = allocator.allocate(2048);
    EXPECT_NE(large, small);
    EXPECT_EQ(allocator.retained_bytes(), 1024u);
    allocator.deallocate(large, 2048);
    EXPECT_EQ(allocator.retained_bytes(), 2048u);
}

TEST(RecyclingAllocator, KeepsTheLargestFreedBlock) {
    RecyclingAllocator allocator;
    void* small = allocator.allocate(1024);
    void* large = allocator.allocate(8192);
    allocator.deallocate(large, 8192);
    allocator.deallocate(small, 1024);
    EXPECT_EQ(allocator.retained_bytes(), 8192u);
    EXPECT_EQ(allocator.allocate(8192), large);
    allocator.deallocate(large, 8192);
}

TEST(RecyclingAllocator, BlockInUseIsNeverHandedOut) {
    RecyclingAllocator allocator;
    constexpr size_t BYTES = 1024;
    std::vector<unsigned char*> blocks;
    for (unsigned char value = 1; value <= 4; ++value) {
        blocks.push_back(static_cast<unsigned char*>(allocator.allocate(BYTES)));
        std::fill_n(blocks.back(), BYTES, value);
    }
    allocator.deallocate(blocks.back(), BYTES);
    unsigned char* reused = static_cast<unsigned char*>(allocator.allocate(BYTES));
    EXPECT_EQ(reused, blocks.back());
    blocks.pop_back();
    std::fill_n(reused, BYTES, 9);
    for (size_t i = 0; i < blocks.size(); ++i) {
        EXPECT_TRUE(std::all_of(blocks[i],
                                blocks[i] + BYTES,
                                [&](unsigned char v) {
                                    return v == i + 1;
                                }))
            << "block " << i;
        allocator.deallocate(blocks[i], BYTES);
    }
    allocator.deallocate(reused, BYTES);
}

TEST(RecyclingAllocator, BlocksAboveTheLimitAreNotKept) {
    RecyclingAllocator allocator{2048};
    void* too_large = allocator.allocate(4096);
    allocator.deallocate(too_large, 4096);
    EXPECT_EQ(allocator.retained_bytes(), 0u);

    void* fits = allocator.allocate(2048);
    allocator.deallocate(fits, 2048);
    EXPECT_EQ(allocator.retained_bytes(), 2048u);
}

TEST(RecyclingAllocator, CopiesShareTheKeptBlock) {
    RecyclingAllocator allocator;
    const RecyclingAllocator copy = allocator;
    EXPECT_TRUE(copy.is_equal(allocator));
    EXPECT_FALSE(RecyclingAllocator{}.is_equal(allocator));

    void* block = allocator.allocate(512);
    allocator.deallocate(block, 512);
    EXPECT_EQ(copy.retained_bytes(), 512u);
}

// A tensor returns its block when the last handle to it is destroyed, not before.
TEST(RecyclingAllocator, TensorBlockComesBackWithTheLastHandle) {
    const RecyclingAllocator pool;
    const ov::Allocator allocator{pool};

    auto first = std::make_unique<ov::Tensor>(ov::element::f32, ov::Shape{256}, allocator);
    float* first_data = first->data<float>();
    auto shared = std::make_unique<ov::Tensor>(*first);
    first.reset();
    EXPECT_EQ(pool.retained_bytes(), 0u);

    ov::Tensor second{ov::element::f32, ov::Shape{256}, allocator};
    EXPECT_NE(second.data<float>(), first_data);

    shared.reset();
    EXPECT_EQ(pool.retained_bytes(), 256 * sizeof(float));
    ov::Tensor third{ov::element::f32, ov::Shape{128}, allocator};
    EXPECT_EQ(third.data<float>(), first_data);
}

TEST(RecyclingAllocator, ConcurrentUseNeverSharesABlock) {
    RecyclingAllocator allocator;
    std::atomic<bool> overlapped{false};
    std::vector<std::thread> threads;
    for (unsigned char thread_id = 1; thread_id <= 8; ++thread_id) {
        threads.emplace_back([&, thread_id] {
            for (size_t i = 0; i < 2000; ++i) {
                const size_t bytes = 256 * (1 + (i + thread_id) % 8);
                auto* block = static_cast<unsigned char*>(allocator.allocate(bytes));
                std::fill_n(block, bytes, thread_id);
                std::this_thread::yield();
                if (!std::all_of(block, block + bytes, [&](unsigned char v) {
                        return v == thread_id;
                    })) {
                    overlapped = true;
                }
                allocator.deallocate(block, bytes);
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    EXPECT_FALSE(overlapped);
}
