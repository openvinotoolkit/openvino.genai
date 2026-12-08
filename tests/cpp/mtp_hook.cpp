// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "continuous_batching/scheduler.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "scheduler_test_utils.hpp"
#include "sequence_group.hpp"
#include "speculative_decoding/continuous_batching/mtp_draft_pipeline.hpp"
#include "speculative_decoding/continuous_batching/mtp_strategy.hpp"
#include "utils.hpp"

using namespace ov::genai;

namespace {

// The main prompt; the draft copy holds tokens 2..13, one fewer.
const std::vector<int64_t> PROMPT = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
constexpr size_t FIRST_CHUNK = 4;
constexpr int64_t FIRST_TOKEN = 7;
constexpr int64_t CANDIDATE_1 = 4;
constexpr int64_t CANDIDATE_2 = 5;
constexpr int64_t BONUS_TOKEN = 6;
constexpr size_t HIDDEN_SIZE = 2;

GenerationConfig make_config() {
    GenerationConfig config = utils::get_greedy_config();
    config.max_new_tokens = 8;
    config.num_assistant_tokens = 2;
    config.ignore_eos = true;
    config.set_eos_token_id(0);
    return config;
}

// One f32 value per token: the test pipelines turn it back into the token id.
ov::Tensor make_embeddings(const std::vector<int64_t>& tokens) {
    ov::Tensor embeddings(ov::element::f32, {1, tokens.size(), 1});
    for (size_t i = 0; i < tokens.size(); ++i) {
        embeddings.data<float>()[i] = static_cast<float>(tokens[i]);
    }
    return embeddings;
}

ov::Tensor make_prompt_ids(const std::vector<int64_t>& tokens) {
    ov::Tensor prompt_ids(ov::element::i64, {1, tokens.size()});
    std::copy(tokens.begin(), tokens.end(), prompt_ids.data<int64_t>());
    return prompt_ids;
}

ov::Tensor embeddings_to_tokens(const ov::Tensor& embeddings) {
    ov::Tensor tokens(ov::element::i64, {1, embeddings.get_shape()[1]});
    for (size_t i = 0; i < tokens.get_size(); ++i) {
        tokens.data<int64_t>()[i] = static_cast<int64_t>(embeddings.data<const float>()[i]);
    }
    return tokens;
}

// One row per token; the draft takes its row count, the row values stay opaque to these tests.
ov::Tensor make_rows(size_t first_position, size_t count) {
    ov::Tensor rows(ov::element::f32, {count, 1, HIDDEN_SIZE});
    for (size_t row = 0; row < count; ++row) {
        for (size_t i = 0; i < HIDDEN_SIZE; ++i) {
            rows.data<float>()[row * HIDDEN_SIZE + i] = static_cast<float>(first_position + row);
        }
    }
    return rows;
}

// The model ignores its inputs; the core main needs it only to switch its hidden-state output on.
ov::InferRequest compile_one_hot_model(bool with_last_hidden_state) {
    ov::ParameterVector parameters;
    for (const auto& [name, type, shape] :
         std::vector<std::tuple<std::string, ov::element::Type, ov::PartialShape>>{
             {"input_ids", ov::element::i64, ov::PartialShape::dynamic(1)},
             {"position_ids", ov::element::i64, ov::PartialShape::dynamic(1)},
             {"past_lens", ov::element::i32, ov::PartialShape::dynamic(1)},
             {"subsequence_begins", ov::element::i32, ov::PartialShape::dynamic(1)},
             {"block_indices", ov::element::i32, ov::PartialShape::dynamic(1)},
             {"block_indices_begins", ov::element::i32, ov::PartialShape::dynamic(1)},
             {"max_context_len", ov::element::i32, ov::PartialShape{}}}) {
        auto parameter = std::make_shared<ov::op::v0::Parameter>(type, shape);
        parameter->output(0).get_tensor().set_names({name});
        parameters.push_back(parameter);
    }
    constexpr size_t num_rows = 8;
    constexpr size_t vocab_size = 8;
    std::vector<float> logits_data(num_rows * vocab_size, 0.0f);
    for (size_t row = 0; row < num_rows; ++row) {
        logits_data[row * vocab_size + FIRST_TOKEN] = 1.0f;
    }
    const auto logits = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{num_rows, 1, vocab_size}, logits_data);
    logits->output(0).get_tensor().set_names({"logits"});
    ov::OutputVector outputs{logits};
    if (with_last_hidden_state) {
        const auto hidden = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{num_rows, 1, HIDDEN_SIZE}, {1.0f});
        hidden->output(0).get_tensor().set_names({"last_hidden_state"});
        outputs.push_back(hidden);
    }
    const auto model = std::make_shared<ov::Model>(outputs, parameters);
    return ov::Core().compile_model(model, "CPU").create_infer_request();
}

SchedulerConfig make_scheduler_config(bool enable_prefix_caching) {
    SchedulerConfig config;
    config.num_kv_blocks = 16;
    config.max_num_batched_tokens = 16;
    config.max_num_seqs = 4;
    config.enable_prefix_caching = enable_prefix_caching;
    return config;
}

SequenceGroup::Ptr find_request(const std::vector<SequenceGroup::Ptr>& requests, uint64_t request_id) {
    for (const auto& request : requests) {
        if (request->get_request_id() == request_id) {
            return request;
        }
    }
    return nullptr;
}

struct PrefixCase {
    const char* name;
    size_t main_cached;
    size_t draft_cached;
    size_t paired;
};

}  // namespace

class TestMtpHook : public testing::Test, public ov::genai::ContinuousBatchingPipeline {
protected:
    // The MTP draft with a scheduler, a sampler and a model runner that keeps the imported rows; no forward runs.
    class Draft : public ContinuousBatchingPipeline::ContinuousBatchingForMtpDecodingImpl {
    public:
        explicit Draft(const std::shared_ptr<CacheOrchestrator>& cache, const SchedulerConfig& config) {
            m_scheduler = std::make_shared<ContinuousBatchingScheduler>(cache, config);
            m_sampler = std::make_shared<Sampler>();
            m_model_runner = std::make_shared<ModelRunner>(compile_one_hot_model(false), 4, 1);
            m_generation_config.set_eos_token_id(0);
            mtp_mode_enabled = true;
        }

        GenerationHandle add_request(uint64_t request_id,
                                     const ov::Tensor& embeddings,
                                     const GenerationConfig& config,
                                     std::optional<ov::Tensor> = std::nullopt,
                                     std::optional<std::unordered_map<std::string, ov::Tensor>> = std::nullopt) override {
            return ContinuousBatchingImpl::add_request(request_id, embeddings_to_tokens(embeddings), config);
        }

        SequenceGroup::Ptr request(uint64_t request_id) const {
            const SequenceGroup::Ptr running = find_request(m_requests, request_id);
            return running ? running : find_request(m_awaiting_requests, request_id);
        }

        bool is_awaiting(uint64_t request_id) const {
            return find_request(m_awaiting_requests, request_id) != nullptr;
        }

        size_t expected_scheduled_tokens(uint64_t request_id) const {
            return m_scheduler->get_expected_num_scheduled_tokens(request_id);
        }

        // Stands in for one draft forward of n tokens, which also clears the expected count as multistep() does.
        void forward(uint64_t request_id, size_t num_tokens, const std::vector<int64_t>& sampled = {}) {
            const SequenceGroup::Ptr group = request(request_id);
            group->schedule_tokens(num_tokens);
            group->finish_iteration();
            group->set_num_validated_tokens(0);
            m_scheduler->clear_expected_num_scheduled_tokens(request_id);
            auto& logit_processor = m_sampler->get_logit_processor(request_id);
            for (const int64_t token : sampled) {
                group->get_running_sequences().front()->append_token(token, 0.0f);
                logit_processor.register_new_generated_token(token);
            }
        }
    };

    class Main : public ContinuousBatchingPipeline::MtpDecodingImpl::MainPipeline {
    public:
        explicit Main(const std::shared_ptr<CacheOrchestrator>& cache, const SchedulerConfig& config) {
            m_scheduler = std::make_shared<ContinuousBatchingScheduler>(cache, config);
            m_sampler = std::make_shared<Sampler>();
            m_model_runner = std::make_shared<ModelRunner>(compile_one_hot_model(true), 4, 1);
            m_is_validation_mode_enabled = true;
            m_generation_config.set_eos_token_id(0);
        }

        GenerationHandle add_request(uint64_t request_id,
                                     const ov::Tensor& embeddings,
                                     const GenerationConfig& config,
                                     std::optional<ov::Tensor> = std::nullopt,
                                     std::optional<std::unordered_map<std::string, ov::Tensor>> = std::nullopt) override {
            if (fail_add) {
                throw std::runtime_error("main add failure");
            }
            return ContinuousBatchingImpl::add_request(request_id, embeddings_to_tokens(embeddings), config);
        }

        // The pull at the start of a main step, which tells the hook about each request.
        void pull() {
            _pull_awaiting_requests();
        }

        SequenceGroup::Ptr request(uint64_t request_id) {
            std::lock_guard<std::mutex> lock{m_awaiting_requests_mutex};
            const SequenceGroup::Ptr running = find_request(m_requests, request_id);
            return running ? running : find_request(m_awaiting_requests, request_id);
        }

        bool fail_add = false;
    };

    class Strategy : public ContinuousBatchingPipeline::MtpDecodingImpl {
    public:
        Strategy(const std::shared_ptr<Main>& main, const std::shared_ptr<Draft>& draft)
            : MtpDecodingImpl(main, draft) {}

        DraftPipelineHook& hook() {
            return *m_draft_hook;
        }
    };

    void build(bool enable_prefix_caching) {
        const SchedulerConfig config = make_scheduler_config(enable_prefix_caching);
        main_cache = init_cache_orchestrator(config, 4, 1);
        draft_cache = init_cache_orchestrator(config, 4, 1);
        main = std::make_shared<Main>(main_cache, config);
        draft = std::make_shared<Draft>(draft_cache, config);
        strategy = std::make_shared<Strategy>(main, draft);
    }

    // Adds request 0 and pulls it, as the main's first step does.
    void admit() {
        handle = strategy->add_request(0, make_embeddings(PROMPT), make_config(), make_prompt_ids(PROMPT));
        main->pull();
        main_group = main->request(0);
        draft_group = draft->request(0);
        ASSERT_TRUE(main_group && draft_group);
    }

    // A main step that processed num_tokens tokens from first_position and exported their rows.
    SpeculationStepResult step_result(size_t first_position,
                                      size_t num_tokens,
                                      SamplerOutput::ValidatedWindow window = {}) const {
        SpeculationStepResult result;
        result.window = window;
        result.num_processed_tokens = main_group->get_num_processed_tokens();
        SpeculationSequenceResult sequence;
        sequence.sequence_id = main_group->get_running_sequences().front()->get_grouped_id();
        sequence.hidden_states = make_rows(first_position, num_tokens);
        sequence.hidden_states_first_position = first_position;
        result.sequences.push_back(sequence);
        return result;
    }

    // Runs the main prompt in two chunks, the second one sampling FIRST_TOKEN, and hands both to the draft.
    void prefill() {
        main_group->schedule_tokens(FIRST_CHUNK);
        main_group->finish_iteration();
        strategy->hook().on_step_result(main_group, step_result(0, FIRST_CHUNK));
        draft->forward(0, FIRST_CHUNK);

        const size_t second_chunk = PROMPT.size() - FIRST_CHUNK;
        main_group->schedule_tokens(second_chunk);
        main_group->finish_iteration();
        main_group->get_running_sequences().front()->append_token(FIRST_TOKEN, 0.0f);
        strategy->hook().on_step_result(main_group, step_result(FIRST_CHUNK, second_chunk));
    }

    // The draft forwards its last prompt rows with FIRST_TOKEN, then drafts both candidates.
    void draft_candidates() {
        draft->forward(0, PROMPT.size() - FIRST_CHUNK, {CANDIDATE_1});
        draft->forward(0, 1, {CANDIDATE_2});
    }

    // The main validates FIRST_TOKEN and both candidates, keeps the accepted ones and samples BONUS_TOKEN.
    void validate(size_t num_accepted) {
        const Sequence::Ptr sequence = main_group->get_running_sequences().front();
        sequence->append_token(CANDIDATE_1, 0.0f);
        sequence->append_token(CANDIDATE_2, 0.0f);
        main_group->schedule_tokens(3);
        main_group->finish_iteration();
        sequence->remove_last_tokens(2 - num_accepted);
        sequence->append_token(BONUS_TOKEN, 0.0f);
        strategy->hook().on_step_result(main_group, step_result(PROMPT.size(), 3, {2, num_accepted}));
    }

    std::vector<int64_t> draft_generated() const {
        return draft_group->get_running_sequences().front()->get_generated_ids();
    }

    std::shared_ptr<CacheOrchestrator> main_cache;
    std::shared_ptr<CacheOrchestrator> draft_cache;
    std::shared_ptr<Main> main;
    std::shared_ptr<Draft> draft;
    std::shared_ptr<Strategy> strategy;
    GenerationHandle handle;
    SequenceGroup::Ptr main_group;
    SequenceGroup::Ptr draft_group;
};

TEST_F(TestMtpHook, installs_a_hook_that_needs_hidden_states) {
    build(false);
    EXPECT_TRUE(strategy->hook().needs_hidden_states());
}

TEST_F(TestMtpHook, failed_main_add_discards_the_draft_copy) {
    build(false);
    main->fail_add = true;
    EXPECT_THROW(strategy->add_request(0, make_embeddings(PROMPT), make_config(), make_prompt_ids(PROMPT)),
                 std::runtime_error);
    EXPECT_FALSE(strategy->hook().has_draft_request(0));
    EXPECT_EQ(draft->request(0), nullptr);
}

TEST_F(TestMtpHook, pull_rejects_a_pair_that_add_request_did_not_align) {
    build(false);
    handle = strategy->add_request(0, make_embeddings(PROMPT), make_config(), make_prompt_ids(PROMPT));
    // A rewind of the main below a restored linear-attention checkpoint would leave stale state, so it fails loudly.
    main->request(0)->update_processed_tokens_num(4);
    EXPECT_THAT([&] { main->pull(); },
                testing::ThrowsMessage<ov::Exception>(
                    testing::HasSubstr("MTP request 0 reached the pull with main prefix 4 and draft prefix 0")));
}

TEST_F(TestMtpHook, prefill_chunks_hand_their_rows_to_the_draft) {
    build(false);
    admit();
    ASSERT_EQ(draft_group->get_prompt_len(), PROMPT.size() - 1);

    main_group->schedule_tokens(FIRST_CHUNK);
    main_group->finish_iteration();
    const SpeculationStepResult first = step_result(0, FIRST_CHUNK);
    const GeneratedSequences first_handoff = detail::make_generated_sequences(main_group, first);
    ASSERT_EQ(first_handoff.size(), 1u);
    EXPECT_EQ(first_handoff.begin()->second.hidden_states_first_position, 0u);
    EXPECT_EQ(first_handoff.begin()->second.hidden_states.get_shape()[0], FIRST_CHUNK);
    strategy->hook().on_step_result(main_group, first);
    // The draft forwards exactly the rows of the chunk, with no main token yet.
    EXPECT_EQ(draft->expected_scheduled_tokens(0), FIRST_CHUNK);
    EXPECT_TRUE(draft_generated().empty());
    draft->forward(0, FIRST_CHUNK);

    const size_t second_chunk = PROMPT.size() - FIRST_CHUNK;
    main_group->schedule_tokens(second_chunk);
    main_group->finish_iteration();
    main_group->get_running_sequences().front()->append_token(FIRST_TOKEN, 0.0f);
    const SpeculationStepResult second = step_result(FIRST_CHUNK, second_chunk);
    const GeneratedSequences second_handoff = detail::make_generated_sequences(main_group, second);
    EXPECT_EQ(second_handoff.begin()->second.hidden_states_first_position, FIRST_CHUNK);
    EXPECT_EQ(second_handoff.begin()->second.hidden_states.get_shape()[0], second_chunk);
    strategy->hook().on_step_result(main_group, second);
    // The last draft prompt rows and the first main token pair with the second chunk's rows.
    EXPECT_EQ(draft->expected_scheduled_tokens(0), second_chunk);
    EXPECT_EQ(draft_generated(), std::vector<int64_t>{FIRST_TOKEN});
    EXPECT_EQ(draft_group->get_num_tokens_to_validate(), 1u);
}

TEST_F(TestMtpHook, partial_rejection_hands_the_row_of_the_replacement_token) {
    build(false);
    admit();
    prefill();
    draft_candidates();
    const size_t draft_processed = draft_group->get_num_processed_tokens();

    validate(1);
    // make_mtp_draft_update_plan(3, 1): one row for the bonus token, the rejected KV already left unprocessed.
    EXPECT_EQ(draft->expected_scheduled_tokens(0), 1u);
    EXPECT_EQ(draft_generated(), (std::vector<int64_t>{FIRST_TOKEN, CANDIDATE_1, BONUS_TOKEN}));
    EXPECT_EQ(draft_group->get_num_processed_tokens(), draft_processed);
    EXPECT_EQ(draft_group->get_num_tokens_to_validate(), 0u);
}

TEST_F(TestMtpHook, full_acceptance_hands_the_rows_of_the_last_candidate_and_the_bonus) {
    build(false);
    admit();
    prefill();
    draft_candidates();
    const size_t draft_processed = draft_group->get_num_processed_tokens();

    validate(2);
    // make_mtp_draft_update_plan(3, 0): rows for the last candidate and the bonus token, one token to validate.
    EXPECT_EQ(draft->expected_scheduled_tokens(0), 2u);
    EXPECT_EQ(draft_generated(), (std::vector<int64_t>{FIRST_TOKEN, CANDIDATE_1, CANDIDATE_2, BONUS_TOKEN}));
    EXPECT_EQ(draft_group->get_num_processed_tokens(), draft_processed);
    EXPECT_EQ(draft_group->get_num_tokens_to_validate(), 1u);
}

class TestMtpHookPrefix : public TestMtpHook, public testing::WithParamInterface<PrefixCase> {
protected:
    // Publishes the first n prompt tokens of the main and the matching shifted draft blocks.
    void publish(size_t main_cached, size_t draft_cached) {
        const GenerationConfig config = make_config();
        auto parent = std::make_shared<SequenceGroup>(99, PROMPT, config);
        auto shifted = std::make_shared<SequenceGroup>(99, std::vector<int64_t>(PROMPT.begin() + 1, PROMPT.end()), config);
        parent->get_sequences().front()->set_prefix_cache_policy(PROMPT.size());
        shifted->get_sequences().front()->set_prefix_cache_policy(PROMPT.size() - 1,
            [parent](size_t length, size_t block_size) {
                return parent->get_sequences().front()->get_hash(length + 1, block_size);
            });
        for (const auto& [cache, group, cached] : {std::make_tuple(main_cache, parent, main_cached),
                                                   std::make_tuple(draft_cache, shifted, draft_cached)}) {
            if (cached == 0) {
                continue;
            }
            BlockManager& manager = cache->get_block_manager(CacheType::KV_CACHE);
            group->schedule_tokens(cached);
            manager.append_slots(group);
            manager.publish_completed_blocks(group->get_sequences().front(), 0, cached);
            manager.free_sequence(group->get_sequences().front()->get_id());
        }
    }
};

TEST_P(TestMtpHookPrefix, pairs_the_restored_prefixes) {
    const PrefixCase& test_case = GetParam();
    build(true);
    publish(test_case.main_cached, test_case.draft_cached);

    handle = strategy->add_request(0, make_embeddings(PROMPT), make_config(), make_prompt_ids(PROMPT));
    EXPECT_EQ(main->request(0)->get_num_processed_tokens(), test_case.paired);
    EXPECT_EQ(main->request(0)->get_num_prefix_cache_hit_tokens(), test_case.paired);
    EXPECT_EQ(draft->request(0)->get_num_processed_tokens(), test_case.paired);
    // The pull keeps the paired prefix and moves the draft copy to the running requests.
    main->pull();
    EXPECT_EQ(main->request(0)->get_num_processed_tokens(), test_case.paired);
    EXPECT_EQ(draft->request(0)->get_num_processed_tokens(), test_case.paired);
    EXPECT_FALSE(draft->is_awaiting(0));
}

INSTANTIATE_TEST_SUITE_P(Cache,
                         TestMtpHookPrefix,
                         testing::Values(PrefixCase{"draft_shorter", 8, 4, 4},
                                         PrefixCase{"main_shorter", 4, 8, 4},
                                         PrefixCase{"both_equal", 8, 8, 8},
                                         // The 12-token draft copy caps the main restore at 11 tokens, so at block 8.
                                         PrefixCase{"capped_by_draft_prompt", 12, 12, 8},
                                         PrefixCase{"nothing_cached", 0, 0, 0}),
                         [](const testing::TestParamInfo<PrefixCase>& info) {
                             return std::string(info.param.name);
                         });
