// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "continuous_batching/model_runner.hpp"
#include "lm_extra_inputs/extra_input_fillers.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "utils.hpp"

namespace extra_input_test {

using namespace ov::genai;

constexpr size_t EXTRA_INPUTS_HIDDEN_SIZE = 4;

// A DFlash draft reads its target rows from a hidden_states input, which the plain fixture model lacks.
inline std::shared_ptr<ov::Model> create_extra_inputs_model(bool with_hidden_states_input = false) {
    ov::ParameterVector params;
    auto add_input = [&](const std::string& name, const ov::element::Type& type, const ov::PartialShape& pshape) {
        auto p = std::make_shared<ov::op::v0::Parameter>(type, pshape);
        p->output(0).get_tensor().set_names({name});
        params.push_back(p);
    };
    add_input("inputs_embeds", ov::element::f32, ov::PartialShape{-1, static_cast<int64_t>(EXTRA_INPUTS_HIDDEN_SIZE)});
    add_input("position_ids", ov::element::i64, ov::PartialShape::dynamic(1));
    add_input("past_lens", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("subsequence_begins", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("block_indices", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("block_indices_begins", ov::element::i32, ov::PartialShape::dynamic(1));
    add_input("max_context_len", ov::element::i32, ov::PartialShape{});
    add_input("per_layer_inputs", ov::element::f32, ov::PartialShape::dynamic(4));
    add_input("ngram_embeddings", ov::element::f32, ov::PartialShape::dynamic(4));
    add_input("deepstack_visual_embeds", ov::element::f32, ov::PartialShape::dynamic(3));
    add_input("visual_pos_masks", ov::element::boolean, ov::PartialShape{1, -1});
    add_input("token_type_ids", ov::element::i64, ov::PartialShape{-1, 1});
    if (with_hidden_states_input) {
        add_input("hidden_states",
                  ov::element::f32,
                  ov::PartialShape{-1, 1, static_cast<int64_t>(EXTRA_INPUTS_HIDDEN_SIZE)});
    }

    auto logits = ov::op::v0::Constant::create(ov::element::f32, {1, 1, 8}, {0.0f});
    logits->output(0).get_tensor().set_names({"logits"});
    return std::make_shared<ov::Model>(ov::OutputVector{logits}, params);
}

// Prompt embedding values are request_id * 1000 + element index, position ids are 0..prompt_len-1.
inline SequenceGroup::Ptr make_embeddings_group(uint64_t request_id,
                                                size_t prompt_len,
                                                const std::unordered_map<std::string, ov::Tensor>& extras,
                                                const GenerationConfig& config = utils::get_greedy_config()) {
    ov::Tensor prompt(ov::element::f32, {1, prompt_len, EXTRA_INPUTS_HIDDEN_SIZE});
    std::iota(prompt.data<float>(), prompt.data<float>() + prompt.get_size(), static_cast<float>(request_id * 1000));
    ov::Tensor position_ids(ov::element::i64, {1, prompt_len});
    std::iota(position_ids.data<int64_t>(), position_ids.data<int64_t>() + prompt_len, int64_t{0});
    return std::make_shared<SequenceGroup>(request_id, prompt, config, extras, position_ids);
}

inline void append_generated_token(ModelRunner& runner,
                                   const SequenceGroup::Ptr& group,
                                   const Sequence::Ptr& sequence,
                                   int64_t token) {
    sequence->append_token(token, 0.0f);
    ov::Tensor embedding(ov::element::f32, {1, 1, EXTRA_INPUTS_HIDDEN_SIZE});
    std::fill_n(embedding.data<float>(), embedding.get_size(), static_cast<float>(token));
    ov::Tensor position_ids(ov::element::i64, {1, 1});
    position_ids.data<int64_t>()[0] = static_cast<int64_t>(group->get_prompt_len() + sequence->get_generated_len() - 1);
    runner.append_generated_embedding(group, sequence, embedding, position_ids);
}

inline ContinuousBatchingScheduler::Output make_scheduler_output(const std::vector<SequenceGroup::Ptr>& groups) {
    ContinuousBatchingScheduler::Output out;
    for (size_t group_idx = 0; group_idx < groups.size(); ++group_idx) {
        out.m_scheduled_sequence_groups_ids.push_back(group_idx);
        out.m_total_num_scheduled_tokens += groups[group_idx]->get_num_scheduled_tokens();
        for (const auto& sequence : groups[group_idx]->get_running_sequences()) {
            out.set_kv_block_tables(sequence->get_id(), {BlocksPerLayer{std::make_shared<CacheBlock>(0)}});
        }
    }
    return out;
}

inline void schedule_prompts(const std::vector<SequenceGroup::Ptr>& groups) {
    for (const auto& group : groups) {
        group->schedule_tokens(group->get_prompt_len());
    }
}

template <typename TValue>
std::vector<TValue> concat(std::vector<TValue> first, const std::vector<TValue>& second) {
    first.insert(first.end(), second.begin(), second.end());
    return first;
}

template <typename TValue>
std::vector<TValue> request_values(ModelRunner& runner, const std::string& name) {
    const ov::Tensor tensor = runner.get_infer_request().get_tensor(name);
    const TValue* data = tensor.data<const TValue>();
    return std::vector<TValue>(data, data + tensor.get_size());
}

// Rows of a fake callback: token * 100 + element index within the token.
inline ov::Tensor make_token_rows(const ov::Tensor& input_ids, size_t num_layers, size_t dim) {
    const size_t num_tokens = input_ids.get_size();
    ov::Tensor rows(ov::element::f32, {1, num_tokens, num_layers, dim});
    float* dst = rows.data<float>();
    const int64_t* ids = input_ids.data<const int64_t>();
    for (size_t t = 0; t < num_tokens; ++t) {
        for (size_t e = 0; e < num_layers * dim; ++e) {
            dst[t * num_layers * dim + e] = static_cast<float>(ids[t] * 100 + static_cast<int64_t>(e));
        }
    }
    return rows;
}

inline std::vector<int64_t> to_i64_vector(const ov::Tensor& tensor) {
    const int64_t* data = tensor.data<const int64_t>();
    return std::vector<int64_t>(data, data + tensor.get_size());
}

struct NgramCallbackCall {
    std::vector<int64_t> input_ids;
    std::vector<int64_t> ngram_history;
};

class ExtraInputRunnerTest : public testing::Test {
protected:
    static constexpr size_t NUM_LAYERS = 2;
    static constexpr size_t LAYER_DIM = 3;

    ExtraInputRunnerTest() : ExtraInputRunnerTest(create_extra_inputs_model()) {}

    explicit ExtraInputRunnerTest(const std::shared_ptr<ov::Model>& model)
        : m_runner(m_core.compile_model(model, "CPU").create_infer_request(),
                   /*block_size=*/4,
                   /*num_decoder_layers=*/1) {
        m_runner.set_extra_input_fillers(create_extra_input_fillers(
            [this](const ov::Tensor& input_ids) {
                m_per_layer_calls.push_back(to_i64_vector(input_ids));
                return make_token_rows(input_ids, NUM_LAYERS, LAYER_DIM);
            },
            [this](const ov::Tensor& input_ids, const ov::Tensor& ngram_history) {
                m_ngram_calls.push_back({to_i64_vector(input_ids), to_i64_vector(ngram_history)});
                return make_token_rows(input_ids, NUM_LAYERS, LAYER_DIM);
            }));
    }

    const std::vector<std::vector<int64_t>>& per_layer_calls() const {
        return m_per_layer_calls;
    }

    const std::vector<NgramCallbackCall>& ngram_calls() const {
        return m_ngram_calls;
    }

    ov::Core m_core;
    ModelRunner m_runner;

private:
    std::vector<std::vector<int64_t>> m_per_layer_calls;
    std::vector<NgramCallbackCall> m_ngram_calls;
};

}  // namespace extra_input_test
