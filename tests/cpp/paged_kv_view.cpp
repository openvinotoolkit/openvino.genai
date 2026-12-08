// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "continuous_batching/cache/cache_orchestrator.hpp"
#include "continuous_batching/paged_kv_view.hpp"
#include "continuous_batching/pipeline_impl.hpp"
#include "continuous_batching/scheduler.hpp"
#include "helper.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/runtime/core.hpp"
#include "scheduler_test_utils.hpp"
#include "sequence_group.hpp"
#include "utils.hpp"

using namespace ov::genai;

namespace {

constexpr size_t CPU_BLOCK_SIZE = 32;

// Layer 0 is a narrow sliding-attention layer and layer 1 a wide full-attention one, as in Gemma4.
struct LayerShape {
    size_t heads;
    size_t head_size;
};
const std::vector<LayerShape> LAYER_SHAPES = {{2, 8}, {1, 32}};

std::shared_ptr<ov::Model> make_two_width_cache_model() {
    ov::ParameterVector parameters;
    ov::OutputVector outputs;
    for (size_t layer = 0; layer < LAYER_SHAPES.size(); ++layer) {
        for (const std::string prefix : {"key_cache.", "value_cache."}) {
            const ov::PartialShape shape{ov::Dimension::dynamic(),
                                         static_cast<int64_t>(LAYER_SHAPES[layer].heads),
                                         static_cast<int64_t>(CPU_BLOCK_SIZE),
                                         static_cast<int64_t>(LAYER_SHAPES[layer].head_size)};
            auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
            parameter->output(0).get_tensor().set_names({prefix + std::to_string(layer)});
            parameters.push_back(parameter);
            outputs.push_back(std::make_shared<ov::op::v3::ShapeOf>(parameter));
        }
    }
    return std::make_shared<ov::Model>(outputs, parameters);
}

BlocksPerLayer make_block_table(const std::vector<int>& physical_blocks) {
    BlocksPerLayer table;
    for (const int block : physical_blocks) {
        table.push_back(std::make_shared<CacheBlock>(block));
    }
    return table;
}

float* block_data(ov::Tensor cache, size_t block) {
    return cache.data<float>() + block * ov::shape_size(cache.get_shape()) / cache.get_shape()[0];
}

}  // namespace

class TestPagedKvView : public testing::Test {
protected:
    void SetUp() override {
        request = ov::Core().compile_model(make_two_width_cache_model(), "CPU").create_infer_request();
        kv_cache_manager = std::make_unique<KVCacheManager>(request);
        kv_cache_manager->allocate_cache_if_needed(4);
    }

    ov::InferRequest request;
    std::unique_ptr<KVCacheManager> kv_cache_manager;
};

TEST_F(TestPagedKvView, block_indices_follow_logical_order) {
    const auto view = make_paged_kv_view(*kv_cache_manager, make_block_table({3, 0, 2}), 3 * CPU_BLOCK_SIZE, {0});

    EXPECT_EQ(view.block_indices, std::vector<int32_t>({3, 0, 2}));
    EXPECT_EQ(view.past_len, 3 * CPU_BLOCK_SIZE);
    EXPECT_EQ(view.block_size, CPU_BLOCK_SIZE);
}

struct PartialBlockCase {
    size_t past_len;
    std::vector<int32_t> expected_block_indices;
};

class TestPagedKvViewPastLen : public TestPagedKvView, public testing::WithParamInterface<PartialBlockCase> {};

// The table may hold a block reserved for the next token; the view keeps only the blocks past_len covers.
TEST_P(TestPagedKvViewPastLen, keeps_only_blocks_that_hold_past_len) {
    const auto& [past_len, expected_block_indices] = GetParam();
    const auto view = make_paged_kv_view(*kv_cache_manager, make_block_table({3, 0, 2, 1}), past_len, {0});

    EXPECT_EQ(view.block_indices, expected_block_indices);
    EXPECT_EQ(view.past_len, past_len);
}

INSTANTIATE_TEST_SUITE_P(TestPagedKvView,
                         TestPagedKvViewPastLen,
                         testing::Values(PartialBlockCase{0, {}},
                                         PartialBlockCase{1, {3}},
                                         PartialBlockCase{CPU_BLOCK_SIZE, {3}},
                                         PartialBlockCase{CPU_BLOCK_SIZE + 1, {3, 0}},
                                         PartialBlockCase{3 * CPU_BLOCK_SIZE - 1, {3, 0, 2}},
                                         PartialBlockCase{4 * CPU_BLOCK_SIZE, {3, 0, 2, 1}}));

TEST_F(TestPagedKvView, throws_when_table_is_shorter_than_past_len) {
    expect_ov_failure_mentioning(capture_failure([&] {
                                     make_paged_kv_view(*kv_cache_manager,
                                                        make_block_table({3, 0}),
                                                        2 * CPU_BLOCK_SIZE + 1,
                                                        {0});
                                 }),
                                 "fewer than past_len 65");
}

TEST_F(TestPagedKvView, two_layer_groups_keep_their_own_width) {
    const auto view = make_paged_kv_view(*kv_cache_manager, make_block_table({1}), 5, {1, 0});

    ASSERT_EQ(view.layers.size(), 2);
    EXPECT_EQ(view.layers[0].layer_id, 1);
    EXPECT_EQ(view.layers[0].key_cache.get_shape(), ov::Shape({4, 1, CPU_BLOCK_SIZE, 32}));
    EXPECT_EQ(view.layers[0].value_cache.get_shape(), ov::Shape({4, 1, CPU_BLOCK_SIZE, 32}));
    EXPECT_EQ(view.layers[1].layer_id, 0);
    EXPECT_EQ(view.layers[1].key_cache.get_shape(), ov::Shape({4, 2, CPU_BLOCK_SIZE, 8}));
    EXPECT_EQ(view.layers[1].value_cache.get_shape(), ov::Shape({4, 2, CPU_BLOCK_SIZE, 8}));
    // The view must alias the tensors the main request reads, not copies.
    for (const auto& layer : view.layers) {
        const std::string suffix = std::to_string(layer.layer_id);
        EXPECT_EQ(layer.key_cache.data(), request.get_tensor("key_cache." + suffix).data());
        EXPECT_EQ(layer.value_cache.data(), request.get_tensor("value_cache." + suffix).data());
    }
}

TEST_F(TestPagedKvView, rebuilt_view_sees_reallocated_cache) {
    const auto before = make_paged_kv_view(*kv_cache_manager, make_block_table({2}), 1, {1});
    block_data(before.layers[0].key_cache, 2)[0] = 42.0f;
    block_data(before.layers[0].value_cache, 2)[0] = 43.0f;

    kv_cache_manager->allocate_cache_if_needed(8);
    const auto after = make_paged_kv_view(*kv_cache_manager, make_block_table({2}), 1, {1});

    EXPECT_EQ(before.layers[0].key_cache.get_shape()[0], 4);
    EXPECT_EQ(after.layers[0].key_cache.get_shape()[0], 8);
    EXPECT_NE(after.layers[0].key_cache.data(), before.layers[0].key_cache.data());
    EXPECT_EQ(after.layers[0].key_cache.data(), request.get_tensor("key_cache.1").data());
    EXPECT_EQ(after.layers[0].value_cache.data(), request.get_tensor("value_cache.1").data());
    EXPECT_EQ(block_data(after.layers[0].key_cache, 2)[0], 42.0f);
    EXPECT_EQ(block_data(after.layers[0].value_cache, 2)[0], 43.0f);
}

TEST_F(TestPagedKvView, throws_on_empty_layer_ids) {
    expect_ov_failure_mentioning(capture_failure([&] {
                                     make_paged_kv_view(*kv_cache_manager, make_block_table({0}), 1, {});
                                 }),
                                 "at least one layer id");
}

TEST_F(TestPagedKvView, throws_on_layer_id_out_of_range) {
    expect_ov_failure_mentioning(capture_failure([&] {
                                     make_paged_kv_view(*kv_cache_manager, make_block_table({0}), 1, {0, 2});
                                 }),
                                 "layer id 2 is out of range, the model has 2");
}

class TestPagedKvViewPipeline : public testing::Test, public ContinuousBatchingPipeline {
protected:
    class ViewInstance : public ContinuousBatchingPipeline::ContinuousBatchingImpl {
    public:
        explicit ViewInstance(const SchedulerConfig& scheduler_config) {
            auto cache_orchestrator = init_cache_orchestrator(scheduler_config, CPU_BLOCK_SIZE, 1);
            m_cache_orchestrator = cache_orchestrator;
            m_scheduler = std::make_shared<ContinuousBatchingScheduler>(cache_orchestrator, scheduler_config);
        }

        ~ViewInstance() override {
            for (const auto& group : m_requests) {
                for (const auto& sequence : group->get_sequences()) {
                    if (m_scheduler->has_block_table(sequence->get_id())) {
                        m_scheduler->free_sequence(sequence->get_id());
                    }
                }
            }
        }

        SequenceGroup::Ptr add_running_request(uint64_t request_id, size_t prompt_len) {
            std::vector<int64_t> prompt(prompt_len, 1);
            const auto group = std::make_shared<SequenceGroup>(
                request_id, ov::Tensor(ov::element::i64, {prompt.size()}, prompt.data()), utils::get_greedy_config());
            m_requests.push_back(group);
            return group;
        }

        // One prompt step without a model: allocates blocks, then marks the scheduled tokens processed.
        void run_prompt_step() {
            m_scheduler->schedule(m_requests);
            for (const auto& group : m_requests) {
                group->finish_iteration();
            }
        }

        const KVCacheManager& kv_cache_manager() const {
            return static_cast<const KVCacheManager&>(
                m_cache_orchestrator.lock()->get_cache_manager(CacheType::KV_CACHE));
        }

        // A decode step that allocates the next token's block but runs no model.
        void schedule_decode_step() {
            for (const auto& group : m_requests) {
                group->get_running_sequences()[0]->append_token(1, 0.0f);
            }
            m_scheduler->schedule(m_requests);
        }

        const BlocksPerLayer& block_table(const SequenceGroup::Ptr& group) const {
            return m_scheduler->get_kv_block_tables(*(*group)[0])[0];
        }
    };

    static SchedulerConfig make_scheduler_config(bool use_cache_eviction = false) {
        SchedulerConfig config;
        config.use_cache_eviction = use_cache_eviction;
        config.num_kv_blocks = 8;
        config.max_num_batched_tokens = 256;
        config.max_num_seqs = 4;
        config.dynamic_split_fuse = false;
        return config;
    }

    ViewInstance pipeline{make_scheduler_config()};
};

TEST_F(TestPagedKvViewPipeline, views_running_request_after_its_prompt) {
    pipeline.add_running_request(0, 10);
    const auto group = pipeline.add_running_request(1, CPU_BLOCK_SIZE + 8);
    pipeline.run_prompt_step();

    const auto view = pipeline.get_paged_kv_view(1, {0});

    EXPECT_EQ(view.past_len, CPU_BLOCK_SIZE + 8);
    std::vector<int32_t> expected_block_indices;
    for (const auto& block : pipeline.block_table(group)) {
        expected_block_indices.push_back(block->get_index());
    }
    EXPECT_EQ(view.block_indices, expected_block_indices);
    ASSERT_EQ(view.layers.size(), 1);
    EXPECT_EQ(view.layers[0].key_cache.data(), pipeline.kv_cache_manager().get_key_cache(0).data());
    EXPECT_EQ(view.layers[0].value_cache.data(), pipeline.kv_cache_manager().get_value_cache(0).data());
}

TEST_F(TestPagedKvViewPipeline, throws_for_request_that_is_not_running) {
    pipeline.add_running_request(0, 10);
    pipeline.run_prompt_step();

    expect_ov_failure_mentioning(capture_failure([&] {
                                     pipeline.get_paged_kv_view(7, {0});
                                 }),
                                 "request 7: it is not running");
}

TEST_F(TestPagedKvViewPipeline, throws_for_request_without_blocks) {
    pipeline.add_running_request(0, 10);

    expect_ov_failure_mentioning(capture_failure([&] {
                                     pipeline.get_paged_kv_view(0, {0});
                                 }),
                                 "holds no KV blocks");
}

TEST_F(TestPagedKvViewPipeline, throws_for_request_with_two_running_sequences) {
    const auto group = pipeline.add_running_request(0, 10);
    pipeline.run_prompt_step();
    group->fork_sequence(group->get_running_sequences()[0]);

    expect_ov_failure_mentioning(capture_failure([&] {
                                     pipeline.get_paged_kv_view(0, {0});
                                 }),
                                 "needs one running sequence, request 0 has 2");
}

TEST_F(TestPagedKvViewPipeline, drops_block_reserved_for_next_token) {
    const auto group = pipeline.add_running_request(0, CPU_BLOCK_SIZE);
    pipeline.run_prompt_step();
    pipeline.schedule_decode_step();
    ASSERT_EQ(pipeline.block_table(group).size(), 2);

    const auto view = pipeline.get_paged_kv_view(0, {0});

    EXPECT_EQ(view.past_len, CPU_BLOCK_SIZE);
    EXPECT_EQ(view.block_indices, std::vector<int32_t>({pipeline.block_table(group)[0]->get_index()}));
}

TEST_F(TestPagedKvViewPipeline, throws_with_cache_eviction) {
    ViewInstance evicting_pipeline{make_scheduler_config(/* use_cache_eviction = */ true)};
    evicting_pipeline.add_running_request(0, 10);

    expect_ov_failure_mentioning(capture_failure([&] {
                                     evicting_pipeline.get_paged_kv_view(0, {0});
                                 }),
                                 "use_cache_eviction=true");
}

TEST_F(TestPagedKvViewPipeline, throws_without_kv_cache) {
    class NoCacheInstance : public ContinuousBatchingPipeline::ContinuousBatchingImpl {};
    NoCacheInstance no_cache_pipeline;

    expect_ov_failure_mentioning(capture_failure([&] {
                                     no_cache_pipeline.get_paged_kv_view(0, {0});
                                 }),
                                 "the pipeline has no KV cache");
}
