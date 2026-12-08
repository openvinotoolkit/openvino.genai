// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "continuous_batching/pipeline_impl.hpp"
#include "continuous_batching/scheduler.hpp"
#include "helper.hpp"
#include "openvino/genai/lora_adapter.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/tanh.hpp"
#include "openvino/opsets/opset13.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/sdpa_to_paged_attention.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"
#include "scheduler_test_utils.hpp"
#include "sequence_group.hpp"
#include "speculative_decoding/continuous_batching/fast_draft_strategy.hpp"
#include "speculative_decoding/continuous_batching/shared_kv_assistant_hook.hpp"
#include "utils.hpp"
#include "visual_language/inputs_embedder.hpp"

using namespace ov::genai;

namespace {

const TokenIds PROMPT = {1, 2, 3};
constexpr size_t EMBEDDING_SIZE = 2;
constexpr size_t HIDDEN_SIZE = 2;
constexpr size_t VOCAB_SIZE = 64;
constexpr size_t BLOCK_SIZE = 4;
// The two cache widths of the test assistant; they stand for the sliding and the full attention layer.
constexpr size_t NARROW_HEAD = 2;
constexpr size_t WIDE_HEAD = 4;
constexpr size_t MAX_NUM_BATCHED_TOKENS = 8;
constexpr uint64_t REQUEST_ID = 0;

// The test assistant drafts round(s) with s = embedding * e[0] + hidden * h[0] + position * p + caches * c, where
// caches sums key_cache.0 and twice key_cache.1. Its last_hidden_state is [s / 4, 0].
struct AssistantWeights {
    float embedding = 1.f;
    float hidden = 4.f;
    float position = 1.f;
    float cache = 1.f;
};

std::shared_ptr<ov::op::v0::Parameter> add_input(ov::ParameterVector& parameters,
                                                 const std::string& name,
                                                 const ov::element::Type& type,
                                                 const ov::PartialShape& shape) {
    auto parameter = std::make_shared<ov::op::v0::Parameter>(type, shape);
    parameter->output(0).get_tensor().set_names({name});
    parameters.push_back(parameter);
    return parameter;
}

ov::Output<ov::Node> sum_all(const ov::Output<ov::Node>& input) {
    const auto axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 2, 3});
    return std::make_shared<ov::op::v1::ReduceSum>(input, axes, false);
}

ov::Output<ov::Node> to_rows(const ov::Output<ov::Node>& input, size_t width) {
    const auto shape = ov::op::v0::Constant::create(ov::element::i64,
                                                    ov::Shape{3},
                                                    std::vector<int64_t>{-1, 1, static_cast<int64_t>(width)});
    return std::make_shared<ov::op::v1::Reshape>(input, shape, false);
}

// The ports of an assistant converted to paged attention as a draft model.
ov::InferRequest compile_assistant(const AssistantWeights& weights) {
    ov::ParameterVector parameters;
    const auto inputs_embeds =
        add_input(parameters, "inputs_embeds", ov::element::f32, ov::PartialShape{-1, EMBEDDING_SIZE + HIDDEN_SIZE});
    const auto position_ids = add_input(parameters, "position_ids", ov::element::i64, ov::PartialShape{-1});
    for (const char* name : {"past_lens", "subsequence_begins", "block_indices", "block_indices_begins"}) {
        add_input(parameters, name, ov::element::i32, ov::PartialShape{-1});
    }
    add_input(parameters, "max_context_len", ov::element::i32, ov::PartialShape{});
    const auto narrow_key = add_input(parameters,
                                      "key_cache.0",
                                      ov::element::f32,
                                      ov::PartialShape{-1, 1, BLOCK_SIZE, NARROW_HEAD});
    add_input(parameters, "value_cache.0", ov::element::f32, ov::PartialShape{-1, 1, BLOCK_SIZE, NARROW_HEAD});
    const auto wide_key =
        add_input(parameters, "key_cache.1", ov::element::f32, ov::PartialShape{-1, 1, BLOCK_SIZE, WIDE_HEAD});
    add_input(parameters, "value_cache.1", ov::element::f32, ov::PartialShape{-1, 1, BLOCK_SIZE, WIDE_HEAD});

    const auto embeds_weights = ov::op::v0::Constant::create(ov::element::f32,
                                                             ov::Shape{EMBEDDING_SIZE + HIDDEN_SIZE, 1},
                                                             {weights.embedding, 0.f, weights.hidden, 0.f});
    const auto from_embeds = std::make_shared<ov::op::v0::MatMul>(inputs_embeds, embeds_weights);
    const auto position_shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {-1, 1});
    const auto position = std::make_shared<ov::op::v1::Reshape>(
        std::make_shared<ov::op::v0::Convert>(position_ids, ov::element::f32),
        position_shape,
        false);
    const auto from_position = std::make_shared<ov::op::v1::Multiply>(
        position,
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {weights.position}));
    const auto two = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.f});
    const auto caches = std::make_shared<ov::op::v1::Add>(sum_all(narrow_key),
                                                          std::make_shared<ov::op::v1::Multiply>(sum_all(wide_key), two));
    const auto from_caches = std::make_shared<ov::op::v1::Multiply>(
        caches,
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {weights.cache}));
    const auto score = std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Add>(from_embeds, from_position),
                                                         from_caches);

    // logits[v] = v * s - v^2 / 2 peaks at v = s for an integer s.
    std::vector<float> slopes(VOCAB_SIZE);
    std::vector<float> offsets(VOCAB_SIZE);
    for (size_t token = 0; token < VOCAB_SIZE; ++token) {
        slopes[token] = static_cast<float>(token);
        offsets[token] = -0.5f * static_cast<float>(token * token);
    }
    const auto logits = std::make_shared<ov::op::v1::Add>(
        std::make_shared<ov::op::v0::MatMul>(score,
                                             ov::op::v0::Constant::create(ov::element::f32, {1, VOCAB_SIZE}, slopes)),
        ov::op::v0::Constant::create(ov::element::f32, {1, VOCAB_SIZE}, offsets));
    const auto hidden =
        std::make_shared<ov::op::v0::MatMul>(score,
                                             ov::op::v0::Constant::create(ov::element::f32, {1, HIDDEN_SIZE}, {0.25f, 0.f}));
    auto logits_rows = to_rows(logits, VOCAB_SIZE);
    logits_rows.get_tensor().set_names({"logits"});
    auto hidden_rows = to_rows(hidden, HIDDEN_SIZE);
    hidden_rows.get_tensor().set_names({"last_hidden_state"});
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{logits_rows, hidden_rows}, parameters);
    return ov::Core().compile_model(model, "CPU").create_infer_request();
}

ov::Tensor filled(const ov::element::Type& type, const ov::Shape& shape, float value) {
    ov::Tensor tensor(type, shape);
    if (type == ov::element::f32) {
        std::fill_n(tensor.data<float>(), tensor.get_size(), value);
    } else {
        std::memset(tensor.data(), 0, tensor.get_byte_size());
    }
    return tensor;
}

// One main cache layer of two blocks whose key cache sums to key_sum.
PagedKvLayer make_layer(size_t layer_id, size_t head_size, float key_sum, const ov::element::Type& type = ov::element::f32) {
    const ov::Shape shape{2, 1, BLOCK_SIZE, head_size};
    ov::Tensor key_cache = filled(type, shape, 0.f);
    if (type == ov::element::f32) {
        key_cache.data<float>()[0] = key_sum;
    }
    return {layer_id, key_cache, filled(type, shape, 0.f)};
}

GenerationConfig make_config(size_t num_assistant_tokens = 3) {
    GenerationConfig config = utils::get_greedy_config();
    config.max_new_tokens = 16;
    config.num_assistant_tokens = num_assistant_tokens;
    config.set_eos_token_id(VOCAB_SIZE - 1);
    return config;
}

// [first_position, first_position + rows.size()) rows of width HIDDEN_SIZE, each [value, 0].
ov::Tensor make_rows(const std::vector<float>& values) {
    ov::Tensor rows(ov::element::f32, ov::Shape{values.size(), 1, HIDDEN_SIZE});
    float* data = rows.data<float>();
    for (size_t row = 0; row < values.size(); ++row) {
        data[row * HIDDEN_SIZE] = values[row];
        data[row * HIDDEN_SIZE + 1] = 0.f;
    }
    return rows;
}

struct RejectedRequestCase {
    const char* name;
    std::function<void(GenerationConfig&)> change;
    const char* message;
};

struct RejectedPipelineCase {
    const char* name;
    bool prefix_caching;
    bool cache_eviction;
    const char* assistant_device;
    const char* message;
};

}  // namespace

class TestSharedKvAssistantHook : public testing::Test, public ov::genai::ContinuousBatchingPipeline {
protected:
    using SharedKvAssistantHook = ContinuousBatchingPipeline::SharedKvAssistantHook;

    void SetUp() override {
        // Two layers of each width; the assistant reads the last of each.
        main_layers = {make_layer(0, NARROW_HEAD, 0.f),
                       make_layer(1, WIDE_HEAD, 0.f),
                       make_layer(2, NARROW_HEAD, 0.f),
                       make_layer(3, WIDE_HEAD, 0.f)};
    }

    std::shared_ptr<SharedKvAssistantHook> make_hook(const AssistantWeights& weights = {}) {
        SharedKvAssistantHook::MainAccess access;
        access.kv_view = [this](uint64_t, const std::vector<size_t>& layer_ids) {
            viewed_layers.push_back(layer_ids);
            PagedKvView view;
            for (const size_t layer_id : layer_ids) {
                view.layers.push_back(main_layers.at(layer_id));
            }
            view.block_indices = {0, 1};
            view.past_len = past_len;
            view.block_size = BLOCK_SIZE;
            return view;
        };
        access.embed_token = make_embedding;
        access.kv_layers = main_layers;
        access.max_num_batched_tokens = MAX_NUM_BATCHED_TOKENS;
        return std::make_shared<SharedKvAssistantHook>(compile_assistant(weights), std::move(access));
    }

    static ov::Tensor make_embedding(int64_t token_id) {
        ov::Tensor embedding = filled(ov::element::f32, ov::Shape{1, 1, EMBEDDING_SIZE}, 0.f);
        embedding.data<float>()[0] = static_cast<float>(token_id);
        return embedding;
    }

    // A running request whose sequence generated tokens; past_len follows it, as the main K/V does.
    SequenceGroup::Ptr make_request(const TokenIds& generated, const GenerationConfig& config = make_config()) {
        auto request = std::make_shared<SequenceGroup>(REQUEST_ID, PROMPT, config);
        const Sequence::Ptr sequence = request->get_running_sequences().front();
        for (const int64_t token : generated) {
            sequence->append_token(token, 0.f);
        }
        past_len = PROMPT.size() + generated.size() - 1;
        return request;
    }

    static SpeculationStepResult step_result(const ov::Tensor& rows, size_t first_position, size_t num_candidates = 0,
                                             size_t num_accepted = 0) {
        SpeculationStepResult result;
        result.window = {num_candidates, num_accepted};
        SpeculationSequenceResult sequence;
        sequence.hidden_states = rows;
        sequence.hidden_states_first_position = first_position;
        result.sequences.push_back(sequence);
        return result;
    }

    std::vector<int64_t> propose(SharedKvAssistantHook& hook, const SequenceGroup::Ptr& request, size_t max_candidates) {
        hook.prepare_proposals({request});
        return hook.propose_candidates(request, request->get_running_sequences().front(), max_candidates).tokens;
    }

    std::vector<PagedKvLayer> main_layers;
    std::vector<std::vector<size_t>> viewed_layers;
    size_t past_len = 0;
};

TEST_F(TestSharedKvAssistantHook, needs_hidden_states) {
    EXPECT_TRUE(make_hook()->needs_hidden_states());
}

TEST_F(TestSharedKvAssistantHook, drafts_greedy_chain_at_fixed_position) {
    const auto hook = make_hook();
    // Prefill rows of positions 0..2; the first token 5 came from row 2.
    const SequenceGroup::Ptr request = make_request({5});
    hook->on_step_result(request, step_result(make_rows({7.f, 7.f, 1.f}), 0));

    // Position 3 for every step: s1 = 5 + 4 * 1 + 3 = 12, then s = s_prev + 4 * (s_prev / 4) + 3. A position that
    // moved with the draft would give 12, 28, 61.
    EXPECT_EQ(propose(*hook, request, 3), (std::vector<int64_t>{12, 27, 57}));
}

TEST_F(TestSharedKvAssistantHook, inputs_embeds_put_token_embedding_before_hidden_row) {
    // Only the embedding half counts: 5 + 3. Swapped halves would give 1 + 3.
    const auto hook = make_hook({1.f, 0.f, 1.f, 1.f});
    const SequenceGroup::Ptr request = make_request({5});
    hook->on_step_result(request, step_result(make_rows({0.f, 0.f, 1.f}), 0));

    EXPECT_EQ(propose(*hook, request, 1), (std::vector<int64_t>{8}));
}

TEST_F(TestSharedKvAssistantHook, proposes_at_most_max_candidates) {
    const auto hook = make_hook();
    const SequenceGroup::Ptr request = make_request({5});
    hook->on_step_result(request, step_result(make_rows({0.f, 0.f, 1.f}), 0));

    EXPECT_EQ(propose(*hook, request, 1), (std::vector<int64_t>{12}));
    EXPECT_EQ(propose(*hook, request, 2), (std::vector<int64_t>{12, 27}));
}

TEST_F(TestSharedKvAssistantHook, stops_after_eos) {
    const auto hook = make_hook();
    GenerationConfig config = make_config();
    config.set_eos_token_id(27);
    const SequenceGroup::Ptr request = make_request({5}, config);
    hook->on_step_result(request, step_result(make_rows({0.f, 0.f, 1.f}), 0));

    EXPECT_EQ(propose(*hook, request, 3), (std::vector<int64_t>{12, 27}));
}

TEST_F(TestSharedKvAssistantHook, recompute_chunk_without_last_row_gives_no_proposal) {
    const auto hook = make_hook();
    // After preemption the first chunk recomputes positions 0..1 only; the row of position 3 comes later.
    const SequenceGroup::Ptr request = make_request({5, 2});
    hook->on_step_result(request, step_result(make_rows({0.f, 0.f}), 0));

    EXPECT_TRUE(propose(*hook, request, 3).empty());
}

TEST_F(TestSharedKvAssistantHook, rejects_window_without_last_accepted_row) {
    const auto hook = make_hook();
    const SequenceGroup::Ptr request = make_request({5, 2});

    EXPECT_THAT([&] { hook->on_step_result(request, step_result(make_rows({0.f, 0.f}), 0, 1, 0)); },
                testing::ThrowsMessage<ov::Exception>(testing::HasSubstr("needs the main hidden row of position 3")));
}

class TestSharedKvAssistantHookRow : public TestSharedKvAssistantHook, public testing::WithParamInterface<size_t> {};

TEST_P(TestSharedKvAssistantHookRow, drafts_from_row_of_last_accepted_candidate) {
    const size_t num_accepted = GetParam();
    const auto hook = make_hook({1.f, 4.f, 1.f, 1.f});
    // Generated 5, then a window of two candidates: num_accepted of them and one main token, all 2 here.
    TokenIds generated = {5};
    generated.insert(generated.end(), num_accepted + 1, 2);
    const SequenceGroup::Ptr request = make_request(generated);
    // The window ran from the token 5 at position 3; its rows hold 1, 2 and 3.
    hook->on_step_result(request, step_result(make_rows({1.f, 2.f, 3.f}), PROMPT.size(), 2, num_accepted));

    const int64_t expected = 2 + 4 * static_cast<int64_t>(num_accepted + 1) + static_cast<int64_t>(past_len);
    EXPECT_EQ(propose(*hook, request, 1), (std::vector<int64_t>{expected}));
}

INSTANTIATE_TEST_SUITE_P(Accepted, TestSharedKvAssistantHookRow, testing::Values(0, 1, 2));

TEST_F(TestSharedKvAssistantHook, binds_last_main_layer_of_each_cache_width) {
    main_layers[0] = make_layer(0, NARROW_HEAD, 20.f);
    main_layers[1] = make_layer(1, WIDE_HEAD, 20.f);
    main_layers[2] = make_layer(2, NARROW_HEAD, 1.f);
    main_layers[3] = make_layer(3, WIDE_HEAD, 2.f);
    const auto hook = make_hook({1.f, 0.f, 0.f, 1.f});
    const SequenceGroup::Ptr request = make_request({5});
    hook->on_step_result(request, step_result(make_rows({0.f, 0.f, 0.f}), 0));

    // 5 + layer 2 + 2 * layer 3.
    EXPECT_EQ(propose(*hook, request, 1), (std::vector<int64_t>{10}));
    EXPECT_EQ(viewed_layers.back(), (std::vector<size_t>{2, 3}));
}

TEST_F(TestSharedKvAssistantHook, no_proposal_without_step_result) {
    const auto hook = make_hook();
    const SequenceGroup::Ptr request = make_request({5});

    EXPECT_TRUE(propose(*hook, request, 3).empty());
}

TEST_F(TestSharedKvAssistantHook, removed_request_gets_no_proposal) {
    const auto hook = make_hook();
    const SequenceGroup::Ptr request = make_request({5});
    hook->on_step_result(request, step_result(make_rows({0.f, 0.f, 1.f}), 0));
    hook->on_request_removed(REQUEST_ID, GenerationStatus::FINISHED);

    EXPECT_TRUE(propose(*hook, request, 3).empty());
}

TEST_F(TestSharedKvAssistantHook, counts_windows_and_draft_steps) {
    const auto hook = make_hook();
    const SequenceGroup::Ptr request = make_request({5, 2, 2});
    hook->on_step_result(request, step_result(make_rows({0.f, 0.f, 1.f}), PROMPT.size(), 3, 1));
    propose(*hook, request, 2);

    const SDPerModelsPerfMetrics metrics = hook->perf_metrics();
    EXPECT_EQ(metrics.num_draft_tokens, 3u);
    EXPECT_EQ(metrics.num_accepted_tokens, 1u);
    EXPECT_EQ(metrics.draft_step_metrics.raw_metrics.m_batch_sizes, (std::vector<size_t>{2}));
    EXPECT_EQ(metrics.draft_model_metrics.raw_metrics.m_batch_sizes, (std::vector<size_t>{1, 1}));
    EXPECT_EQ(hook->generated_tokens(), 3u);
    EXPECT_GT(hook->draft_microseconds(), 0.0);

    hook->reset_perf_metrics();
    EXPECT_EQ(hook->perf_metrics().num_draft_tokens, 0u);
}

TEST_F(TestSharedKvAssistantHook, debug_output_keeps_removed_request_metrics_until_reset) {
    const ScopedLogLevel log_level("3");
    const auto hook = make_hook();
    const SequenceGroup::Ptr request = make_request({5});
    hook->on_step_result(request, step_result(make_rows({0.f, 0.f, 1.f}), 0));
    propose(*hook, request, 3);
    hook->on_request_removed(REQUEST_ID, GenerationStatus::FINISHED);

    EXPECT_EQ(hook->get_metrics().get_requests_id(), std::vector<int64_t>{static_cast<int64_t>(REQUEST_ID)});
    hook->reset_perf_metrics();
    EXPECT_TRUE(hook->get_metrics().get_requests_id().empty());
}

TEST_F(TestSharedKvAssistantHook, rejects_main_kv_length_other_than_cur_len_minus_one) {
    const auto hook = make_hook();
    const SequenceGroup::Ptr request = make_request({5});
    hook->on_step_result(request, step_result(make_rows({0.f, 0.f, 1.f}), 0));
    past_len += 1;

    EXPECT_THAT([&] { propose(*hook, request, 1); },
                testing::ThrowsMessage<ov::Exception>(testing::HasSubstr("but the main model wrote 4")));
}

TEST_F(TestSharedKvAssistantHook, rejects_main_kv_precision_other_than_assistant_at_construction) {
    main_layers[2] = make_layer(2, NARROW_HEAD, 0.f, ov::element::f16);

    EXPECT_THAT([&] { make_hook(); },
                testing::ThrowsMessage<ov::Exception>(testing::HasSubstr("main KV layer 2 holds f16")));
}

// A layer the assistant does not read may hold another precision.
TEST_F(TestSharedKvAssistantHook, accepts_other_precision_in_unread_main_layer) {
    main_layers[0] = make_layer(0, NARROW_HEAD, 0.f, ov::element::f16);

    EXPECT_NO_THROW(make_hook());
}

class TestSharedKvAssistantHookRejectedRequest : public TestSharedKvAssistantHook,
                                                 public testing::WithParamInterface<RejectedRequestCase> {};

TEST_P(TestSharedKvAssistantHookRejectedRequest, validate_request_throws) {
    GenerationConfig config = make_config();
    GetParam().change(config);
    const auto hook = make_hook();

    EXPECT_THAT([&] { hook->validate_request(config); },
                testing::ThrowsMessage<ov::Exception>(testing::HasSubstr(GetParam().message)));
}

INSTANTIATE_TEST_SUITE_P(
    Cases,
    TestSharedKvAssistantHookRejectedRequest,
    testing::Values(
        RejectedRequestCase{"sampling",
                            [](GenerationConfig& config) {
                                config.do_sample = true;
                            },
                            "greedy decoding only, got do_sample=1"},
        RejectedRequestCase{"num_return_sequences",
                            [](GenerationConfig& config) {
                                config.num_return_sequences = 2;
                            },
                            "num_return_sequences=2"},
        RejectedRequestCase{"no_assistant_tokens",
                            [](GenerationConfig& config) {
                                config.num_assistant_tokens = 0;
                                config.assistant_confidence_threshold = 0.4f;
                            },
                            "num_assistant_tokens > 0, got 0 with assistant_confidence_threshold=0.4"},
        RejectedRequestCase{"window_over_batch",
                            [](GenerationConfig& config) {
                                config.num_assistant_tokens = MAX_NUM_BATCHED_TOKENS;
                            },
                            "max_num_batched_tokens > num_assistant_tokens, got 8 and 8"}),
    [](const testing::TestParamInfo<RejectedRequestCase>& info) {
        return std::string(info.param.name);
    });

class TestSharedKvAssistantHookRejectedPipeline : public TestSharedKvAssistantHook,
                                                  public testing::WithParamInterface<RejectedPipelineCase> {};

TEST_P(TestSharedKvAssistantHookRejectedPipeline, validate_pipeline_throws) {
    SchedulerConfig scheduler_config;
    scheduler_config.enable_prefix_caching = GetParam().prefix_caching;
    scheduler_config.use_cache_eviction = GetParam().cache_eviction;

    EXPECT_THAT([&] { SharedKvAssistantHook::validate_pipeline(scheduler_config, "CPU", GetParam().assistant_device); },
                testing::ThrowsMessage<ov::Exception>(testing::HasSubstr(GetParam().message)));
}

INSTANTIATE_TEST_SUITE_P(
    Cases,
    TestSharedKvAssistantHookRejectedPipeline,
    testing::Values(RejectedPipelineCase{"prefix_caching", true, false, "", "enable_prefix_caching=true"},
                    RejectedPipelineCase{"cache_eviction", false, true, "", "use_cache_eviction=true"},
                    RejectedPipelineCase{"other_device", false, false, "GPU", "main device CPU, got GPU"}),
    [](const testing::TestParamInfo<RejectedPipelineCase>& info) {
        return std::string(info.param.name);
    });

TEST_F(TestSharedKvAssistantHook, validate_pipeline_accepts_main_device_or_none) {
    SchedulerConfig scheduler_config;
    scheduler_config.enable_prefix_caching = false;

    EXPECT_NO_THROW(SharedKvAssistantHook::validate_pipeline(scheduler_config, "CPU", ""));
    EXPECT_NO_THROW(SharedKvAssistantHook::validate_pipeline(scheduler_config, "CPU", "CPU"));
}

// The plugin resolves CPU and CPU.0 to one device, as it does GPU and GPU.0.
TEST_F(TestSharedKvAssistantHook, validate_pipeline_accepts_device_with_explicit_id) {
    SchedulerConfig scheduler_config;
    scheduler_config.enable_prefix_caching = false;

    EXPECT_NO_THROW(SharedKvAssistantHook::validate_pipeline(scheduler_config, "CPU", "CPU.0"));
    EXPECT_NO_THROW(SharedKvAssistantHook::validate_pipeline(scheduler_config, "CPU.0", "CPU"));
}

TEST_F(TestSharedKvAssistantHook, exposes_mtp_hidden_state_as_last_hidden_state) {
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1});
    const auto result = std::make_shared<ov::op::v0::Result>(parameter);
    result->output(0).get_tensor().set_names({"mtp_last_hidden_state"});
    const auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{parameter});

    SharedKvAssistantHook::expose_hidden_state_output(model);

    EXPECT_EQ(model->output(0).get_names(),
              (std::unordered_set<std::string>{"mtp_last_hidden_state", "last_hidden_state"}));
}

namespace {

// A Gemma4 lm_head: final norm, MatMul, then soft-capping Divide -> Tanh -> Multiply above it.
std::shared_ptr<ov::Model> make_main_model_with_logits_only(bool with_lm_head) {
    ov::ParameterVector parameters;
    const auto hidden = add_input(parameters, "hidden", ov::element::f32, ov::PartialShape{-1, -1, HIDDEN_SIZE});
    const auto norm = std::make_shared<ov::op::v1::Multiply>(
        hidden,
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{HIDDEN_SIZE}, {2.f, 3.f}));
    ov::Output<ov::Node> projected = norm;
    if (with_lm_head) {
        projected = std::make_shared<ov::op::v0::MatMul>(
            norm,
            ov::op::v0::Constant::create(ov::element::f32, ov::Shape{HIDDEN_SIZE, VOCAB_SIZE}, {1.f}));
    }
    const auto cap = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {30.f});
    const auto capped = std::make_shared<ov::op::v1::Multiply>(
        std::make_shared<ov::op::v0::Tanh>(std::make_shared<ov::op::v1::Divide>(projected, cap)),
        cap);
    capped->output(0).get_tensor().set_names({"logits"});
    return std::make_shared<ov::Model>(ov::OutputVector{capped}, parameters);
}

}  // namespace

TEST_F(TestSharedKvAssistantHook, exposes_lm_head_input_as_last_hidden_state) {
    const std::shared_ptr<ov::Model> model = make_main_model_with_logits_only(true);

    SharedKvAssistantHook::expose_hidden_state_output(model);

    ASSERT_EQ(model->outputs().size(), 2u);
    // The new Result reads the final-norm Multiply, the activation input of the lm_head MatMul.
    const std::shared_ptr<ov::Node> hidden =
        model->output("last_hidden_state").get_node_shared_ptr()->get_input_node_shared_ptr(0);
    EXPECT_TRUE(ov::is_type<ov::op::v1::Multiply>(hidden));
    EXPECT_TRUE(ov::is_type<ov::op::v0::Parameter>(hidden->get_input_node_shared_ptr(0)));
    EXPECT_EQ(model->output("logits").get_names(), (std::unordered_set<std::string>{"logits"}));
}

TEST_F(TestSharedKvAssistantHook, expose_hidden_state_rejects_logits_without_lm_head) {
    const std::shared_ptr<ov::Model> model = make_main_model_with_logits_only(false);

    EXPECT_THAT([&] { SharedKvAssistantHook::expose_hidden_state_output(model); },
                testing::ThrowsMessage<ov::Exception>(testing::HasSubstr("Cannot find the lm_head MatMul")));
}

namespace {

// Every logits row of the main model is one-hot on this token.
constexpr int64_t MAIN_TOKEN = 7;
constexpr size_t MAIN_VOCAB_SIZE = 8;
constexpr size_t MAX_NEW_TOKENS = 5;
constexpr size_t NUM_ASSISTANT_TOKENS = 2;

ov::Tensor prompt_tensor() {
    ov::Tensor input_ids(ov::element::i64, ov::Shape{PROMPT.size()});
    std::copy(PROMPT.begin(), PROMPT.end(), input_ids.data<int64_t>());
    return input_ids;
}

// The model ignores its inputs. Its rows, one per batched token, are logits one-hot on MAIN_TOKEN and zero hidden
// states.
ov::InferRequest compile_main_model() {
    ov::ParameterVector parameters;
    add_input(parameters, "input_ids", ov::element::i64, ov::PartialShape{-1});
    add_input(parameters, "position_ids", ov::element::i64, ov::PartialShape{-1});
    for (const char* name : {"past_lens", "subsequence_begins", "block_indices", "block_indices_begins"}) {
        add_input(parameters, name, ov::element::i32, ov::PartialShape{-1});
    }
    add_input(parameters, "max_context_len", ov::element::i32, ov::PartialShape{});

    std::vector<float> rows(MAX_NUM_BATCHED_TOKENS * MAIN_VOCAB_SIZE, 0.f);
    for (size_t row = 0; row < MAX_NUM_BATCHED_TOKENS; ++row) {
        rows[row * MAIN_VOCAB_SIZE + static_cast<size_t>(MAIN_TOKEN)] = 1.f;
    }
    const auto logits =
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{MAX_NUM_BATCHED_TOKENS, 1, MAIN_VOCAB_SIZE}, rows);
    logits->output(0).get_tensor().set_names({"logits"});
    const auto hidden = ov::op::v0::Constant::create(ov::element::f32,
                                                     ov::Shape{MAX_NUM_BATCHED_TOKENS, 1, HIDDEN_SIZE},
                                                     std::vector<float>(MAX_NUM_BATCHED_TOKENS * HIDDEN_SIZE, 0.f));
    hidden->output(0).get_tensor().set_names({"last_hidden_state"});
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{logits, hidden}, parameters);
    return ov::Core().compile_model(model, "CPU").create_infer_request();
}

// A main model with only logits: x = min(token + 4, 7) per row, the final-norm row [x / 4, 1], then an lm_head
// whose logits v * x - v^2 / 2 peak at token x. The prompt rows hold 5 / 4, 6 / 4 and 7 / 4.
std::shared_ptr<ov::Model> make_main_model_with_lm_head() {
    namespace op = ov::opset13;
    ov::ParameterVector parameters;
    const auto input_ids = add_input(parameters, "input_ids", ov::element::i64, ov::PartialShape{-1});
    add_input(parameters, "position_ids", ov::element::i64, ov::PartialShape{-1});
    for (const char* name : {"past_lens", "subsequence_begins", "block_indices", "block_indices_begins"}) {
        add_input(parameters, name, ov::element::i32, ov::PartialShape{-1});
    }
    add_input(parameters, "max_context_len", ov::element::i32, ov::PartialShape{});

    const auto scalar = [](float value) {
        return op::Constant::create(ov::element::f32, ov::Shape{}, {value});
    };
    const auto tokens = std::make_shared<op::Reshape>(std::make_shared<op::Convert>(input_ids, ov::element::f32),
                                                      op::Constant::create(ov::element::i64, {3}, {-1, 1, 1}),
                                                      false);
    const auto x = std::make_shared<op::Minimum>(std::make_shared<op::Add>(tokens, scalar(4.f)),
                                                 scalar(static_cast<float>(MAIN_TOKEN)));
    const auto ones = std::make_shared<op::Add>(std::make_shared<op::Multiply>(x, scalar(0.f)), scalar(1.f));
    const auto norm =
        std::make_shared<op::Concat>(ov::OutputVector{std::make_shared<op::Multiply>(x, scalar(0.25f)), ones}, 2);
    std::vector<float> lm_head(HIDDEN_SIZE * MAIN_VOCAB_SIZE);
    for (size_t token = 0; token < MAIN_VOCAB_SIZE; ++token) {
        lm_head[token] = 4.f * static_cast<float>(token);
        lm_head[MAIN_VOCAB_SIZE + token] = -0.5f * static_cast<float>(token * token);
    }
    const auto logits = std::make_shared<op::MatMul>(
        norm,
        op::Constant::create(ov::element::f32, ov::Shape{HIDDEN_SIZE, MAIN_VOCAB_SIZE}, lm_head));
    logits->output(0).get_tensor().set_names({"logits"});
    return std::make_shared<ov::Model>(ov::OutputVector{logits}, parameters);
}

}  // namespace

class TestSharedKvAssistantHookForwarder : public testing::Test, public ov::genai::ContinuousBatchingPipeline {
protected:
    using SharedKvAssistantHook = ContinuousBatchingPipeline::SharedKvAssistantHook;

    // A core main in validation mode whose model exports hidden rows.
    class MainInstance : public ContinuousBatchingPipeline::ContinuousBatchingImpl {
    public:
        explicit MainInstance(ov::InferRequest request = compile_main_model()) {
            SchedulerConfig config;
            config.num_kv_blocks = 8;
            config.max_num_batched_tokens = MAX_NUM_BATCHED_TOKENS;
            config.max_num_seqs = 4;
            m_scheduler = std::make_shared<ContinuousBatchingScheduler>(init_cache_orchestrator(config, 4, 1), config);
            m_sampler = std::make_shared<Sampler>();
            m_is_validation_mode_enabled = true;
            // add_request() copies the default stop tokens, and the default eos -1 is not a valid one.
            m_generation_config.set_eos_token_id(0);
            m_generation_config.num_assistant_tokens = NUM_ASSISTANT_TOKENS;
            m_model_runner = std::make_shared<ModelRunner>(std::move(request), 4, 1);
        }

        size_t processed_tokens(uint64_t request_id) const {
            const auto found = std::find_if(m_requests.begin(), m_requests.end(), [request_id](const auto& request) {
                return request->get_request_id() == request_id;
            });
            OPENVINO_ASSERT(found != m_requests.end(), "Request ", request_id, " is not running");
            return (*found)->get_num_processed_tokens();
        }
    };

    class Strategy : public ContinuousBatchingPipeline::SpeculativeDecodingImpl {
    public:
        Strategy(std::shared_ptr<MainInstance> main, std::shared_ptr<SharedKvAssistantHook> hook)
            : SpeculativeDecodingImpl(std::move(main), std::move(hook)) {}
    };

    void SetUp() override {
        // Only the embedding counts, so the assistant drafts the last token again, as the main model generates.
        make_strategy(std::make_shared<MainInstance>(), {1.f, 0.f, 0.f, 0.f});
    }

    void make_strategy(std::shared_ptr<MainInstance> main_instance, const AssistantWeights& weights) {
        main = std::move(main_instance);
        SharedKvAssistantHook::MainAccess access;
        access.kv_view = [this](uint64_t request_id, const std::vector<size_t>& layer_ids) {
            const std::vector<PagedKvLayer> layers = {make_layer(0, NARROW_HEAD, 0.f), make_layer(1, WIDE_HEAD, 0.f)};
            PagedKvView view;
            for (const size_t layer_id : layer_ids) {
                view.layers.push_back(layers.at(layer_id));
            }
            view.past_len = main->processed_tokens(request_id);
            view.block_indices = {0, 1};
            view.block_size = BLOCK_SIZE;
            return view;
        };
        access.embed_token = [](int64_t token_id) {
            ov::Tensor embedding = filled(ov::element::f32, ov::Shape{1, 1, EMBEDDING_SIZE}, 0.f);
            embedding.data<float>()[0] = static_cast<float>(token_id);
            return embedding;
        };
        access.kv_layers = {make_layer(0, NARROW_HEAD, 0.f), make_layer(1, WIDE_HEAD, 0.f)};
        access.max_num_batched_tokens = MAX_NUM_BATCHED_TOKENS;
        auto hook = std::make_shared<SharedKvAssistantHook>(compile_assistant(weights), std::move(access));
        strategy = std::make_shared<Strategy>(main, std::move(hook));
    }

    std::vector<EncodedGenerationResult> generate_one(const GenerationConfig& config) {
        return strategy->generate({prompt_tensor()}, {config}, std::monostate{});
    }

    std::shared_ptr<MainInstance> main;
    std::shared_ptr<Strategy> strategy;
};

TEST_F(TestSharedKvAssistantHookForwarder, generate_matches_main_model_and_accepts_drafts) {
    GenerationConfig config = utils::get_greedy_config();
    config.max_new_tokens = MAX_NEW_TOKENS;
    config.num_assistant_tokens = NUM_ASSISTANT_TOKENS;

    const std::vector<EncodedGenerationResult> results = generate_one(config);

    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].m_generation_ids,
              (std::vector<std::vector<int64_t>>{std::vector<int64_t>(MAX_NEW_TOKENS, MAIN_TOKEN)}));
    // One window after the first token; the two tokens left after it leave no room for candidates.
    EXPECT_EQ(strategy->perf_metrics().num_draft_tokens, NUM_ASSISTANT_TOKENS);
    EXPECT_EQ(strategy->perf_metrics().num_accepted_tokens, NUM_ASSISTANT_TOKENS);
}

// Only the hidden row counts: the assistant drafts round(4 * row[0]) and keeps that value through its own hidden
// state. The row the core exports for the last token, 7 / 4, gives drafts of 7; prompt rows 0 and 1 give 5 and 6.
TEST_F(TestSharedKvAssistantHookForwarder, drafts_from_lm_head_input_row_the_main_model_exports) {
    const std::shared_ptr<ov::Model> main_model = make_main_model_with_lm_head();
    SharedKvAssistantHook::expose_hidden_state_output(main_model);
    make_strategy(std::make_shared<MainInstance>(ov::Core().compile_model(main_model, "CPU").create_infer_request()),
                  {0.f, 4.f, 0.f, 0.f});
    GenerationConfig config = utils::get_greedy_config();
    config.max_new_tokens = MAX_NEW_TOKENS;
    config.num_assistant_tokens = NUM_ASSISTANT_TOKENS;

    const std::vector<EncodedGenerationResult> results = generate_one(config);

    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].m_generation_ids,
              (std::vector<std::vector<int64_t>>{std::vector<int64_t>(MAX_NEW_TOKENS, MAIN_TOKEN)}));
    EXPECT_EQ(strategy->perf_metrics().num_draft_tokens, NUM_ASSISTANT_TOKENS);
    EXPECT_EQ(strategy->perf_metrics().num_accepted_tokens, NUM_ASSISTANT_TOKENS);
}

TEST_F(TestSharedKvAssistantHookForwarder, generate_takes_num_assistant_tokens_from_main_config) {
    GenerationConfig config = utils::get_greedy_config();
    config.max_new_tokens = MAX_NEW_TOKENS;

    generate_one(config);

    EXPECT_EQ(strategy->perf_metrics().num_draft_tokens, NUM_ASSISTANT_TOKENS);
}

TEST_F(TestSharedKvAssistantHookForwarder, add_request_rejects_sampling_before_main) {
    GenerationConfig config = utils::get_greedy_config();
    config.do_sample = true;
    config.num_assistant_tokens = NUM_ASSISTANT_TOKENS;

    EXPECT_THAT([&] { strategy->add_request(REQUEST_ID, prompt_tensor(), config); },
                testing::ThrowsMessage<ov::Exception>(testing::HasSubstr("greedy decoding only")));
    EXPECT_FALSE(strategy->has_non_finished_requests());
}

namespace {

constexpr size_t QUERY_HEADS = 2;

std::pair<std::string, ov::Tensor> serialize_model(const std::shared_ptr<ov::Model>& model) {
    std::ostringstream xml, weights;
    ov::pass::Serialize(xml, weights).run_on_model(model);
    const std::string weights_data = weights.str();
    ov::Tensor weights_tensor(ov::element::u8, {weights_data.size()});
    if (!weights_data.empty()) {
        std::memcpy(weights_tensor.data(), weights_data.data(), weights_data.size());
    }
    return {xml.str(), std::move(weights_tensor)};
}

// The smallest VLM layout an InputsEmbedder accepts; the hook only needs its text embeddings model.
ModelsMap make_embedder_models() {
    namespace op = ov::opset13;
    ov::ParameterVector vision_parameters;
    const auto pixels = add_input(vision_parameters, "pixel_values", ov::element::f32, ov::PartialShape{1, 6});
    add_input(vision_parameters, "image_grid_thw", ov::element::i64, ov::PartialShape{1, 3});
    const auto vision = std::make_shared<ov::Model>(ov::OutputVector{pixels}, vision_parameters);

    ov::ParameterVector text_parameters;
    const auto input_ids = add_input(text_parameters, "input_ids", ov::element::i64, ov::PartialShape{1, -1});
    const auto embeddings = std::make_shared<op::Unsqueeze>(std::make_shared<op::Convert>(input_ids, ov::element::f32),
                                                            op::Constant::create(ov::element::i64, {1}, {2}));
    const auto text = std::make_shared<ov::Model>(ov::OutputVector{embeddings}, text_parameters);
    return {{"vision_embeddings", serialize_model(vision)}, {"text_embeddings", serialize_model(text)}};
}

// An exported SDPA assistant: grouped-query attention over full and sliding K/V inputs, the pattern
// SDPAToPagedAttention converts in draft mode.
std::shared_ptr<ov::Model> make_exported_assistant() {
    namespace op = ov::opset13;
    const auto i64 = [](const std::vector<int64_t>& values) {
        return op::Constant::create(ov::element::i64, {values.size()}, values);
    };
    ov::ParameterVector parameters;
    const auto embeds = add_input(parameters,
                                  "inputs_embeds",
                                  ov::element::f32,
                                  ov::PartialShape{-1, -1, EMBEDDING_SIZE + HIDDEN_SIZE});
    add_input(parameters, "position_ids", ov::element::i64, ov::PartialShape{-1, -1});
    const auto attention_mask = add_input(parameters, "attention_mask", ov::element::i64, ov::PartialShape{-1, -1});

    const auto query_rows = std::make_shared<op::MatMul>(
        embeds,
        op::Constant::create(ov::element::f32, {EMBEDDING_SIZE + HIDDEN_SIZE, QUERY_HEADS * NARROW_HEAD}, {1.f}));
    const auto query = std::make_shared<op::Transpose>(
        std::make_shared<op::Reshape>(query_rows, i64({0, 0, QUERY_HEADS, NARROW_HEAD}), true),
        i64({0, 2, 1, 3}));
    const auto mask = std::make_shared<op::Unsqueeze>(std::make_shared<op::Convert>(attention_mask, ov::element::f32),
                                                      i64({1, 2}));
    const auto repeat_kv = [&](const ov::Output<ov::Node>& kv) {
        const auto shape = std::make_shared<op::ShapeOf>(kv);
        const auto axis = op::Constant::create(ov::element::i64, {}, {0});
        const auto target = std::make_shared<op::Concat>(
            ov::OutputVector{std::make_shared<op::Gather>(shape, i64({0, 1}), axis),
                             i64({QUERY_HEADS}),
                             std::make_shared<op::Gather>(shape, i64({2, 3}), axis)},
            0);
        const auto expanded = std::make_shared<op::Broadcast>(
            std::make_shared<op::Unsqueeze>(kv, op::Constant::create(ov::element::i64, {}, {2})),
            target);
        return std::make_shared<op::Reshape>(expanded, i64({0, QUERY_HEADS, -1, NARROW_HEAD}), true);
    };
    ov::OutputVector attentions;
    for (const std::string kind : {"full", "sliding"}) {
        const ov::PartialShape kv_shape{-1, 1, -1, NARROW_HEAD};
        const auto key = add_input(parameters, kind + "_attention_key", ov::element::f32, kv_shape);
        const auto value = add_input(parameters, kind + "_attention_value", ov::element::f32, kv_shape);
        attentions.push_back(std::make_shared<op::ScaledDotProductAttention>(
            query,
            repeat_kv(key),
            repeat_kv(value),
            mask,
            op::Constant::create(ov::element::f32, {}, {1.f}),
            false));
    }
    const auto attention = std::make_shared<op::Reshape>(
        std::make_shared<op::Transpose>(std::make_shared<op::Add>(attentions[0], attentions[1]), i64({0, 2, 1, 3})),
        i64({0, 0, QUERY_HEADS * NARROW_HEAD}),
        true);
    const auto hidden = std::make_shared<op::MatMul>(
        attention,
        op::Constant::create(ov::element::f32, {QUERY_HEADS * NARROW_HEAD, HIDDEN_SIZE}, {1.f}));
    hidden->output(0).get_tensor().set_names({"last_hidden_state"});
    const auto logits =
        std::make_shared<op::MatMul>(hidden, op::Constant::create(ov::element::f32, {HIDDEN_SIZE, VOCAB_SIZE}, {1.f}));
    logits->output(0).get_tensor().set_names({"logits"});
    // An exported model names each Parameter like its tensor, and the conversion finds inputs by friendly name.
    for (const auto& parameter : parameters) {
        parameter->set_friendly_name(parameter->get_output_tensor(0).get_any_name());
    }
    return std::make_shared<ov::Model>(ov::OutputVector{logits, hidden}, parameters);
}

}  // namespace

class TestSharedKvAssistantHookCreate : public testing::Test, public ov::genai::ContinuousBatchingPipeline {
protected:
    using SharedKvAssistantHook = ContinuousBatchingPipeline::SharedKvAssistantHook;

    class MainWithEmbedder : public ContinuousBatchingPipeline::ContinuousBatchingImpl {
    public:
        MainWithEmbedder(const std::filesystem::path& config_dir, const std::shared_ptr<ov::Model>& converted_main) {
            m_inputs_embedder =
                std::make_shared<InputsEmbedder>(make_embedder_models(), Tokenizer{}, config_dir, "CPU", ov::AnyMap{});
            m_model_runner = std::make_shared<ModelRunner>(
                ov::Core().compile_model(converted_main, "CPU").create_infer_request(),
                BLOCK_SIZE,
                1);
        }
    };

    static void SetUpTestSuite() {
        config_dir = std::filesystem::temp_directory_path() /
                     ("genai-shared-kv-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        ASSERT_TRUE(std::filesystem::create_directory(config_dir));
        std::ofstream(config_dir / "config.json") << R"({"model_type":"muse_glimmer"})";
        std::ofstream(config_dir / "processor_config.json")
            << R"({"image_processor":{"patch_size":1,"merge_size":1,"temporal_patch_size":2},)"
            << R"("video_processor":{"patch_size":1,"merge_size":1,"temporal_patch_size":2}})";
    }

    static void TearDownTestSuite() {
        std::filesystem::remove_all(config_dir);
    }

    // The main model as the main pipeline leaves it: converted to paged attention. The same conversion as the
    // assistant's gives main caches of the layout and precision the assistant ports take.
    static std::shared_ptr<ov::Model> make_converted_main() {
        const std::shared_ptr<ov::Model> model = make_exported_assistant();
        ov::pass::Manager manager;
        manager.register_pass<ov::pass::SDPAToPagedAttention>(false, false, true, false, false, false, false, true);
        manager.run_passes(model);
        return model;
    }

    void SetUp() override {
        main_model = make_converted_main();
        main = std::make_unique<MainWithEmbedder>(config_dir, main_model);
    }

    inline static std::filesystem::path config_dir;
    std::shared_ptr<ov::Model> main_model;
    std::unique_ptr<MainWithEmbedder> main;
};

TEST_F(TestSharedKvAssistantHookCreate, create_restores_exported_inputs_embeds_width) {
    const ModelDesc main_desc(main_model, Tokenizer{}, "CPU");
    const ModelDesc assistant_desc(make_exported_assistant(), Tokenizer{}, "CPU");

    std::shared_ptr<SharedKvAssistantHook> hook;
    // The hook constructor asserts a static inputs_embeds width, which the conversion alone drops.
    ASSERT_NO_THROW(hook = SharedKvAssistantHook::create(*main, main_desc, assistant_desc));
    EXPECT_NE(hook, nullptr);
    // The conversion runs on a clone, so the caller's model keeps its exported shape.
    EXPECT_EQ(assistant_desc.model->input("inputs_embeds").get_partial_shape(),
              (ov::PartialShape{-1, -1, EMBEDDING_SIZE + HIDDEN_SIZE}));
}

TEST_F(TestSharedKvAssistantHookCreate, create_rejects_adapters_in_assistant_properties) {
    const ModelDesc main_desc(main_model, Tokenizer{}, "CPU");
    const ModelDesc assistant_desc(make_exported_assistant(), Tokenizer{}, "CPU", ov::AnyMap{ov::genai::adapters()});

    EXPECT_THAT([&] { SharedKvAssistantHook::create(*main, main_desc, assistant_desc); },
                testing::ThrowsMessage<ov::Exception>(testing::HasSubstr("does not support LoRA adapters, got 0")));
}

// The main applies its own adapters; the assistant compiles without them.
TEST_F(TestSharedKvAssistantHookCreate, create_accepts_adapters_inherited_from_main_properties) {
    const ModelDesc main_desc(main_model, Tokenizer{}, "CPU", ov::AnyMap{ov::genai::adapters()});
    const ModelDesc assistant_desc(make_exported_assistant(), Tokenizer{}, "CPU");

    EXPECT_NO_THROW(SharedKvAssistantHook::create(*main, main_desc, assistant_desc));
}
