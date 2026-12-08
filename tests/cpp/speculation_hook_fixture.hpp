// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "continuous_batching/cache/cache_orchestrator.hpp"
#include "continuous_batching/pipeline_impl.hpp"
#include "continuous_batching/scheduler.hpp"
#include "continuous_batching/speculation_hook.hpp"
#include "openvino/genai/continuous_batching_pipeline.hpp"
#include "openvino/genai/generation_config.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "scheduler_test_utils.hpp"
#include "sequence_group.hpp"
#include "utils.hpp"

namespace speculation_hook_test {

using namespace ov::genai;

constexpr size_t NUM_ASSISTANT_TOKENS = 2;
// Every logits row of the default test model is one-hot on this token.
constexpr int64_t PREDICTED_TOKEN = 7;
// A token the model never predicts.
constexpr int64_t DRAFT_TOKEN = 6;
constexpr int64_t PADDING = -1;

inline GenerationConfig make_config(size_t max_new_tokens) {
    auto config = utils::get_greedy_config();
    config.max_new_tokens = max_new_tokens;
    config.num_assistant_tokens = NUM_ASSISTANT_TOKENS;
    return config;
}

inline TokenIds generated_ids(const SequenceGroup::Ptr& request) {
    return request->get_sequences().front()->get_generated_ids();
}

using Events = std::vector<std::string>;

// events keeps windows with candidates and proposals, so one EXPECT_EQ checks their order, arguments and windows.
// lifecycle keeps the other callbacks in the order they arrive.
// calls keeps prepare and propose calls in one ordered log.
class FakeSpeculationHook : public ISpeculationHook {
public:
    bool needs_hidden_states() const override {
        return hidden_states;
    }

    bool pads_short_proposals() const override {
        return pads;
    }

    size_t on_request_added(const SequenceGroup::Ptr& request) override {
        const size_t restored = request->get_num_processed_tokens();
        lifecycle.push_back("added " + std::to_string(request->get_request_id()) + " " + std::to_string(restored));
        added.push_back(request);
        return rewind_to.value_or(restored);
    }

    void on_request_removed(uint64_t request_id, GenerationStatus status) override {
        lifecycle.push_back("removed " + std::to_string(request_id) + " " + std::to_string(static_cast<int>(status)));
    }

    void on_pipeline_failed(std::exception_ptr) noexcept override {
        lifecycle.push_back("pipeline_failed");
    }

    // Logs each added request's processed tokens, which the forward has not advanced yet.
    void before_forward() override {
        std::string event = "before_forward";
        for (const SequenceGroup::Ptr& request : added) {
            event += " " + std::to_string(request->get_request_id()) + ":" +
                     std::to_string(request->get_num_processed_tokens());
        }
        lifecycle.push_back(event);
    }

    void on_step_result(const SequenceGroup::Ptr& request, const SpeculationStepResult& result) override {
        step_results.push_back(result);
        std::string sequences;
        for (const SpeculationSequenceResult& sequence : result.sequences) {
            sequences += " " + std::to_string(sequence.sequence_id);
        }
        lifecycle.push_back("step_result " + std::to_string(request->get_request_id()) + " " +
                            std::to_string(result.window.num_candidates) + "/" +
                            std::to_string(result.window.num_accepted) + " " +
                            std::to_string(result.num_processed_tokens) + sequences);
        if (result.window.num_candidates > 0) {
            events.push_back("validated " + std::to_string(request->get_request_id()) + " " +
                             std::to_string(result.window.num_candidates) + "/" +
                             std::to_string(result.window.num_accepted));
        }
    }

    void prepare_proposals(const std::vector<SequenceGroup::Ptr>& requests) override {
        std::string event = "prepare";
        for (const SequenceGroup::Ptr& request : requests) {
            event += " " + std::to_string(request->get_request_id());
        }
        lifecycle.push_back(event);
        calls.push_back(event);
    }

    SpeculationProposal propose_candidates(const SequenceGroup::Ptr& request,
                                           const Sequence::Ptr&,
                                           size_t max_candidates) override {
        output_visible_at_propose = request->get_generation_stream()->can_read();
        events.push_back("propose " + std::to_string(request->get_request_id()) + " " +
                         std::to_string(max_candidates));
        calls.push_back("propose " + std::to_string(request->get_request_id()));
        if (failure) {
            std::rethrow_exception(failure);
        }
        SpeculationProposal result{proposal};
        result.log_probs = proposal_log_probs;
        result.draft_proposals = proposal_draft_proposals;
        result.tree = proposal_tree;
        return result;
    }

    std::vector<int64_t> proposal;
    std::vector<float> proposal_log_probs;
    std::vector<DraftProposalPtr> proposal_draft_proposals;
    std::shared_ptr<const TreeMetaData> proposal_tree;
    std::exception_ptr failure;
    std::optional<size_t> rewind_to;
    bool pads = true;
    bool hidden_states = false;
    bool output_visible_at_propose = false;
    std::vector<SequenceGroup::Ptr> added;
    std::vector<SpeculationStepResult> step_results;
    Events events;
    Events lifecycle;
    Events calls;
};

}  // namespace speculation_hook_test

class TestSpeculationHook : public testing::Test, public ov::genai::ContinuousBatchingPipeline {
protected:
    using ISpeculationHook = ov::genai::ISpeculationHook;
    using SequenceGroup = ov::genai::SequenceGroup;
    using GenerationConfig = ov::genai::GenerationConfig;
    using GenerationHandle = ov::genai::GenerationHandle;

    // No scheduler or model runner: installing a hook must need neither.
    class BareInstance : public ContinuousBatchingPipeline::ContinuousBatchingImpl {
    public:
        explicit BareInstance(bool validation_mode) {
            m_is_validation_mode_enabled = validation_mode;
        }

        void set_step_hook_member(std::shared_ptr<ov::genai::IStepHook> hook) {
            m_step_hook = std::move(hook);
        }

        void install_step_hook(std::shared_ptr<ov::genai::IStepHook> hook) {
            std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
            _install_step_hook_locked(std::move(hook));
        }
    };

    class PipelineTestInstance : public ContinuousBatchingPipeline::ContinuousBatchingImpl {
    public:
        // The model ignores its inputs; a forward of n tokens reads n consecutive one-hot rows of predicted_tokens.
        // A non-empty hidden_output adds that output with one 2-wide row per logits row.
        // qq_bias_inputs adds the query-to-query bias inputs of an Eagle3 tree main model.
        explicit PipelineTestInstance(const std::shared_ptr<ISpeculationHook>& hook,
                                      const std::vector<int64_t>& predicted_tokens =
                                          {speculation_hook_test::PREDICTED_TOKEN,
                                           speculation_hook_test::PREDICTED_TOKEN,
                                           speculation_hook_test::PREDICTED_TOKEN},
                                      size_t max_num_batched_tokens = 8,
                                      bool enable_prefix_caching = false,
                                      const std::string& hidden_output = "",
                                      bool qq_bias_inputs = false) {
            ov::genai::SchedulerConfig scheduler_config;
            scheduler_config.num_kv_blocks = 8;
            scheduler_config.max_num_batched_tokens = max_num_batched_tokens;
            scheduler_config.max_num_seqs = 4;
            scheduler_config.enable_prefix_caching = enable_prefix_caching;
            m_orchestrator = init_cache_orchestrator(scheduler_config, 4, 1);
            m_scheduler = std::make_shared<ov::genai::ContinuousBatchingScheduler>(m_orchestrator, scheduler_config);
            m_sampler = std::make_shared<ov::genai::Sampler>();
            m_is_validation_mode_enabled = true;
            // add_request() copies the default stop tokens, and the default eos -1 is not a valid one.
            m_generation_config.set_eos_token_id(0);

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
            if (qq_bias_inputs) {
                add_input("qq_bias", ov::element::u8, ov::PartialShape::dynamic(1));
                add_input("qq_bias_begins", ov::element::i32, ov::PartialShape::dynamic(1));
            }

            const size_t vocab_size = 8;
            std::vector<float> rows(predicted_tokens.size() * vocab_size, 0.0f);
            for (size_t row = 0; row < predicted_tokens.size(); ++row) {
                rows[row * vocab_size + static_cast<size_t>(predicted_tokens[row])] = 1.0f;
            }
            const auto logits = ov::op::v0::Constant::create(ov::element::f32,
                                                             ov::Shape{predicted_tokens.size(), 1, vocab_size},
                                                             rows);
            logits->output(0).get_tensor().set_names({"logits"});
            ov::OutputVector outputs{logits};
            if (!hidden_output.empty()) {
                const auto hidden = ov::op::v0::Constant::create(ov::element::f32,
                                                                 ov::Shape{predicted_tokens.size(), 1, 2},
                                                                 std::vector<float>(predicted_tokens.size() * 2, 1.0f));
                hidden->output(0).get_tensor().set_names({hidden_output});
                outputs.push_back(hidden);
            }
            const auto model = std::make_shared<ov::Model>(outputs, parameters);
            ov::InferRequest request = ov::Core().compile_model(model, "CPU").create_infer_request();
            m_model_runner = std::make_shared<ov::genai::ModelRunner>(request, 4, 1);
            // After the model runner, which a hook that needs hidden states switches to their output.
            set_speculation_hook(hook);
        }

        ~PipelineTestInstance() override {
            drop_requests();
        }

        SequenceGroup::Ptr add_test_request(uint64_t request_id,
                                            const std::vector<int64_t>& prompt,
                                            const GenerationConfig& config) {
            ov::Tensor input_ids(ov::element::i64, ov::Shape{prompt.size()});
            std::copy(prompt.begin(), prompt.end(), input_ids.data<int64_t>());
            const auto request = std::make_shared<SequenceGroup>(request_id, input_ids, config);
            m_requests.push_back(request);
            // A dropped handle stops its request, so every handle stays alive with the instance.
            m_handles.emplace(request_id,
                              std::make_shared<ov::genai::GenerationHandleImpl>(request->get_generation_stream(),
                                                                                config));
            return request;
        }

        // Queues the request through add_request(), so the next step pulls it and tells the hook.
        void queue_request(uint64_t request_id, const std::vector<int64_t>& prompt, const GenerationConfig& config) {
            ov::Tensor input_ids(ov::element::i64, ov::Shape{prompt.size()});
            std::copy(prompt.begin(), prompt.end(), input_ids.data<int64_t>());
            m_handles.emplace(request_id, add_request(request_id, input_ids, config));
        }

        GenerationHandle& handle(uint64_t request_id) {
            return m_handles.at(request_id);
        }

        const std::vector<SequenceGroup::Ptr>& running() const {
            return m_requests;
        }

        using ContinuousBatchingImpl::_release_failed_requests;
        using ContinuousBatchingImpl::drop_requests;

        // An active scratch lease makes free_sequence() throw, which a test cannot cause otherwise.
        void lease_scratch_block(uint64_t sequence_id) {
            auto& block_manager = m_orchestrator->get_block_manager(ov::genai::CacheType::KV_CACHE);
            std::ignore = block_manager.reserve_temporary_blocks(sequence_id, 1);
        }

        // Frees a sequence whose free failed under a lease, so the block manager does not report a leak.
        void release_leased_sequence(uint64_t sequence_id) {
            m_orchestrator->get_block_manager(ov::genai::CacheType::KV_CACHE).release_temporary_blocks(sequence_id);
            m_scheduler->free_sequence(sequence_id);
        }

    private:
        std::shared_ptr<ov::genai::CacheOrchestrator> m_orchestrator;
        std::map<uint64_t, GenerationHandle> m_handles;
    };

    const std::shared_ptr<speculation_hook_test::FakeSpeculationHook> hook =
        std::make_shared<speculation_hook_test::FakeSpeculationHook>();
};
