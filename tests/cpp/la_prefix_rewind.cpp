// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "continuous_batching/cache/cache_orchestrator.hpp"
#include "helper.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/floor_mod.hpp"
#include "openvino/op/one_hot.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "speculation_hook_fixture.hpp"

using namespace ov::genai;
using namespace speculation_hook_test;

namespace {

constexpr size_t VOCAB_SIZE = 8;
// Three full blocks of 4 tokens and one more, so a cached request restores 12 tokens.
const std::vector<int64_t> PROMPT = {1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6};
// Between the checkpoints at 4 and 8, so a linear-attention main cannot stop there.
constexpr size_t HOOK_PREFIX = 6;

GenerationConfig make_rewind_config() {
    GenerationConfig config = make_config(4);
    config.ignore_eos = true;
    return config;
}

ov::Tensor prompt_tensor() {
    ov::Tensor input_ids(ov::element::i64, ov::Shape{PROMPT.size()});
    std::copy(PROMPT.begin(), PROMPT.end(), input_ids.data<int64_t>());
    return input_ids;
}

// Logits row i is one-hot on (position_ids[i] + 1) % VOCAB_SIZE, so the greedy tokens follow the positions run.
std::shared_ptr<ov::Node> make_position_logits(const std::shared_ptr<ov::op::v0::Parameter>& position_ids) {
    const auto one = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
    const auto vocab = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {VOCAB_SIZE});
    const auto token = std::make_shared<ov::op::v1::FloorMod>(std::make_shared<ov::op::v1::Add>(position_ids, one),
                                                              vocab);
    const auto on = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f});
    const auto off = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.0f});
    const auto one_hot = std::make_shared<ov::op::v1::OneHot>(token, vocab, on, off, -1);
    const auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto logits = std::make_shared<ov::op::v0::Unsqueeze>(one_hot, axis);
    logits->output(0).get_tensor().set_names({"logits"});
    return logits;
}

}  // namespace

class TestLaPrefixRewind : public testing::Test, public ContinuousBatchingPipeline {
protected:
    // A core main in validation mode with prefix caching, on a hybrid KV and linear-attention cache or on KV alone.
    class MainInstance : public ContinuousBatchingPipeline::ContinuousBatchingImpl {
    public:
        MainInstance(const std::shared_ptr<ISpeculationHook>& hook, bool linear_attention, bool prefix_caching) {
            SchedulerConfig config;
            config.num_kv_blocks = 32;
            config.num_linear_attention_blocks = 32;
            config.cache_interval_multiplier = 1;
            config.max_num_batched_tokens = 32;
            config.max_num_seqs = 4;
            config.dynamic_split_fuse = false;
            config.enable_prefix_caching = prefix_caching;
            m_orchestrator = linear_attention ? init_hybrid_cache_orchestrator(config, 4, 1, 1)
                                              : init_cache_orchestrator(config, 4, 1);
            m_scheduler = std::make_shared<ContinuousBatchingScheduler>(m_orchestrator, config);
            m_sampler = std::make_shared<Sampler>();
            m_is_validation_mode_enabled = true;
            m_generation_config.set_eos_token_id(0);

            ov::Core core;
            ov::ParameterVector parameters;
            ov::OutputVector outputs;
            if (linear_attention) {
                const std::shared_ptr<ov::Model> cache_model = get_dummy_hybrid_model(core, 1, 1);
                parameters = cache_model->get_parameters();
                outputs = cache_model->outputs();
                for (size_t index = 0; index < outputs.size(); ++index) {
                    if (outputs[index].get_names().empty()) {
                        outputs[index].get_tensor().set_names({"cache_output." + std::to_string(index)});
                    }
                }
            }
            const auto add_input = [&parameters](const std::string& name,
                                                 const ov::element::Type& type,
                                                 const ov::PartialShape& shape) {
                auto parameter = std::make_shared<ov::op::v0::Parameter>(type, shape);
                parameter->output(0).get_tensor().set_names({name});
                parameters.push_back(parameter);
                return parameter;
            };
            add_input("input_ids", ov::element::i64, ov::PartialShape::dynamic(1));
            const auto position_ids = add_input("position_ids", ov::element::i64, ov::PartialShape::dynamic(1));
            add_input("past_lens", ov::element::i32, ov::PartialShape::dynamic(1));
            add_input("subsequence_begins", ov::element::i32, ov::PartialShape::dynamic(1));
            add_input("block_indices", ov::element::i32, ov::PartialShape::dynamic(1));
            add_input("block_indices_begins", ov::element::i32, ov::PartialShape::dynamic(1));
            add_input("max_context_len", ov::element::i32, ov::PartialShape{});
            if (linear_attention) {
                add_input("linear_attention_block_indices", ov::element::i32, ov::PartialShape::dynamic(1));
                add_input("linear_attention_block_indices_begins", ov::element::i32, ov::PartialShape::dynamic(1));
                add_input("linear_attention_past_lens", ov::element::i32, ov::PartialShape::dynamic(1));
                add_input("linear_attention_cache_interval", ov::element::i32, ov::PartialShape::dynamic(1));
            }
            outputs.push_back(make_position_logits(position_ids));
            const auto model = std::make_shared<ov::Model>(outputs, parameters);
            m_model_runner = std::make_shared<ModelRunner>(core.compile_model(model, "CPU").create_infer_request(), 4, 1);
            set_speculation_hook(hook);
        }

        ~MainInstance() override {
            drop_requests();
        }

        void pull() {
            _pull_awaiting_requests();
        }

        SequenceGroup::Ptr request(uint64_t request_id) {
            for (const auto& group : get_awaiting_requests()) {
                if (group->get_request_id() == request_id) {
                    return group;
                }
            }
            for (const auto& group : m_requests) {
                if (group->get_request_id() == request_id) {
                    return group;
                }
            }
            return nullptr;
        }

        size_t live_endpoint(const SequenceGroup::Ptr& request) const {
            return m_orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE)
                .get_linear_attention_live_state(request->get_sequences().front()->get_id())
                .endpoint;
        }

        void run_to_end() {
            while (has_non_finished_requests()) {
                step();
            }
        }

        uint64_t fail_restore_of = UINT64_MAX;

    protected:
        void _restore_awaiting_request_prefix(const SequenceGroup::Ptr& request, size_t ceiling) override {
            if (request->get_request_id() == fail_restore_of) {
                throw std::bad_alloc();
            }
            ContinuousBatchingImpl::_restore_awaiting_request_prefix(request, ceiling);
        }

    private:
        std::shared_ptr<CacheOrchestrator> m_orchestrator;
    };

    std::vector<int64_t> generate(MainInstance& pipeline, uint64_t request_id) {
        GenerationHandle handle = pipeline.add_request(request_id, prompt_tensor(), make_rewind_config());
        pipeline.run_to_end();
        const std::vector<GenerationOutput> outputs = handle->read_all();
        EXPECT_EQ(outputs.size(), 1u);
        return outputs.empty() ? std::vector<int64_t>{} : outputs.front().generated_ids;
    }

    // The greedy tokens of PROMPT on a main without prefix caching.
    std::vector<int64_t> uncached_tokens(bool linear_attention) {
        MainInstance pipeline(std::make_shared<FakeSpeculationHook>(), linear_attention, false);
        return generate(pipeline, 0);
    }

    // A main whose cache already holds PROMPT, and whose hook answers HOOK_PREFIX for every later request.
    std::unique_ptr<MainInstance> make_warm_main(bool linear_attention) {
        hook->pads = false;
        auto pipeline = std::make_unique<MainInstance>(hook, linear_attention, true);
        cold_tokens = generate(*pipeline, 0);
        hook->rewind_to = HOOK_PREFIX;
        return pipeline;
    }

    const std::shared_ptr<FakeSpeculationHook> hook = std::make_shared<FakeSpeculationHook>();
    std::vector<int64_t> cold_tokens;
};

TEST_F(TestLaPrefixRewind, linear_attention_main_restores_a_checkpoint_under_the_hook_prefix) {
    const auto pipeline = make_warm_main(true);
    GenerationHandle handle = pipeline->add_request(1, prompt_tensor(), make_rewind_config());
    const SequenceGroup::Ptr request = pipeline->request(1);
    ASSERT_EQ(request->get_num_processed_tokens(), 12u);
    ASSERT_EQ(pipeline->live_endpoint(request), 12u);

    pipeline->pull();

    // The checkpoint at 4 is the last one at or below the hook's 6, and the live state ends where the KV does.
    EXPECT_EQ(request->get_num_processed_tokens(), 4u);
    EXPECT_EQ(pipeline->live_endpoint(request), 4u);
    EXPECT_EQ(request->get_num_prefix_cache_hit_tokens(), 4u);
    pipeline->run_to_end();
    const std::vector<GenerationOutput> outputs = handle->read_all();
    ASSERT_EQ(outputs.size(), 1u);
    const std::vector<int64_t> expected = uncached_tokens(true);
    EXPECT_EQ(outputs.front().generated_ids, expected);
    EXPECT_EQ(cold_tokens, expected);
}

TEST_F(TestLaPrefixRewind, kv_only_main_rewinds_to_the_hook_prefix) {
    const auto pipeline = make_warm_main(false);
    GenerationHandle handle = pipeline->add_request(1, prompt_tensor(), make_rewind_config());
    const SequenceGroup::Ptr request = pipeline->request(1);
    ASSERT_EQ(request->get_num_processed_tokens(), 12u);

    pipeline->pull();

    // Without linear-attention state the KV rewinds to any position.
    EXPECT_EQ(request->get_num_processed_tokens(), HOOK_PREFIX);
    pipeline->run_to_end();
    const std::vector<GenerationOutput> outputs = handle->read_all();
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_EQ(outputs.front().generated_ids, uncached_tokens(false));
}

TEST_F(TestLaPrefixRewind, kv_only_main_counts_only_the_rewound_prefix_as_cache_hit) {
    const auto pipeline = make_warm_main(false);
    GenerationHandle handle = pipeline->add_request(1, prompt_tensor(), make_rewind_config());
    const SequenceGroup::Ptr request = pipeline->request(1);
    ASSERT_EQ(request->get_num_prefix_cache_hit_tokens(), 12u);

    pipeline->pull();

    EXPECT_EQ(request->get_num_prefix_cache_hit_tokens(), HOOK_PREFIX);
}

TEST_F(TestLaPrefixRewind, allocation_failure_in_the_restore_fails_only_that_request) {
    const auto pipeline = make_warm_main(true);
    hook->lifecycle.clear();
    pipeline->fail_restore_of = 1;
    GenerationHandle failed = pipeline->add_request(1, prompt_tensor(), make_rewind_config());
    GenerationHandle neighbor = pipeline->add_request(2, prompt_tensor(), make_rewind_config());

    pipeline->run_to_end();

    EXPECT_EQ(failed->get_status(), GenerationStatus::FAILED);
    EXPECT_THROW(failed->read_all(), std::bad_alloc);
    const std::string removed = "removed 1 " + std::to_string(static_cast<int>(GenerationStatus::FAILED));
    EXPECT_EQ(std::count(hook->lifecycle.begin(), hook->lifecycle.end(), removed), 1);
    EXPECT_EQ(neighbor->get_status(), GenerationStatus::FINISHED);
    const std::vector<GenerationOutput> outputs = neighbor->read_all();
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_EQ(outputs.front().generated_ids, cold_tokens);
    // The pipeline still runs new requests.
    EXPECT_EQ(generate(*pipeline, 3), cold_tokens);
}
