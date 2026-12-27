// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <mutex>
#include <stdexcept>
#include <thread>

#include "gtest/gtest.h"
#include "speculative_decoding/continuous_batching/eagle3_strategy.hpp"

namespace {

using ov::genai::detail::launch_eagle3_kv_update;

struct Pipeline {
    std::recursive_mutex gate;
    int32_t request = 7;

    int32_t get_generated_requests() {
        std::lock_guard lock(gate);
        return request;
    }

    void collect_block_update_info(int32_t id, std::vector<int32_t>& indices, std::vector<int32_t>& begins) {
        std::lock_guard lock(gate);
        if (id != 0) {
            indices.push_back(id);
            begins.push_back(request);
        }
    }

    ov::Tensor get_tensor_by_name(const std::string&) {
        std::lock_guard lock(gate);
        ov::Tensor tensor(ov::element::i32, {1});
        tensor.data<int32_t>()[0] = request;
        return tensor;
    }
};

struct Wrapper {
    struct Input {
        std::string get_any_name() const {
            return "key_cache.0";
        }
    };

    const Wrapper& get_compiled_model() const {
        return *this;
    }

    std::vector<Input> inputs() const {
        return {Input{}};
    }

    std::recursive_mutex& gate;
    std::thread::id worker;
    std::vector<int32_t> output;

    explicit Wrapper(std::recursive_mutex& gate) : gate(gate) {}

    void infer(const ov::Tensor& blocks,
               const ov::Tensor& block_begins,
               const ov::Tensor& indices,
               const ov::Tensor& begins,
               const std::vector<ov::Tensor>& keys,
               const std::vector<ov::Tensor>& values) {
        std::lock_guard lock(gate);
        worker = std::this_thread::get_id();
        for (const auto& tensor : {blocks, block_begins, indices, begins, keys.at(0), values.at(0)}) {
            output.push_back(tensor.data<const int32_t>()[0]);
        }
    }
};

TEST(Eagle3KVUpdate, PreparesInputsBeforeNextStepMutatesRequests) {
    auto pipeline = std::make_shared<Pipeline>();
    auto wrapper = std::make_shared<Wrapper>(pipeline->gate);

    // Only the decoding thread can re-enter the gate. A worker reading the pipeline would
    // deterministically see the next request (42), without racing a read against a write.
    std::unique_lock lock(pipeline->gate);
    auto update = launch_eagle3_kv_update(pipeline, wrapper);
    pipeline->request = 42;
    lock.unlock();

    ASSERT_TRUE(update.valid());
    update.get();
    EXPECT_NE(wrapper->worker, std::this_thread::get_id());
    EXPECT_EQ(wrapper->output, (std::vector<int32_t>{7, 7, 7, 7, 7, 7}));
}

TEST(Eagle3KVUpdate, SkipsWorkerWhenNoBlocksNeedUpdating) {
    auto pipeline = std::make_shared<Pipeline>();
    pipeline->request = 0;
    auto wrapper = std::make_shared<Wrapper>(pipeline->gate);
    auto update = launch_eagle3_kv_update(pipeline, wrapper);
    EXPECT_FALSE(update.valid());
}

TEST(Eagle3KVUpdate, ReportsPreparationFailureThroughFuture) {
    struct FailingPipeline : Pipeline {
        int32_t get_generated_requests() {
            throw std::runtime_error("preparation failed");
        }
    };
    auto pipeline = std::make_shared<FailingPipeline>();
    auto wrapper = std::make_shared<Wrapper>(pipeline->gate);
    auto update = launch_eagle3_kv_update(pipeline, wrapper);
    ASSERT_TRUE(update.valid());
    EXPECT_THROW(update.get(), std::runtime_error);
}

}  // namespace
