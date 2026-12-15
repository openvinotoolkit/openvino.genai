// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "openvino/genai/gguf.hpp"
#include "openvino/genai/scheduler_config.hpp"
#include "openvino/genai/tokenizer.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/opsets/opset13.hpp"
#include "openvino/pass/serialize.hpp"

namespace ov::genai::test_utils {

inline constexpr size_t kVocabSize = 270;
inline constexpr size_t kHiddenSize = 8;

template <typename ExceptionType = std::exception, typename Fn>
void expect_throw_contains(Fn&& fn, std::string_view expected_substring) {
    try {
        std::forward<Fn>(fn)();
        FAIL() << "Expected exception containing: " << expected_substring;
    } catch (const ExceptionType& error) {
        const std::string_view msg = error.what();
        EXPECT_NE(msg.find(expected_substring), std::string_view::npos)
            << "Actual exception message:\n"
            << msg << "\ndid not contain:\n"
            << expected_substring;
    }
}

class ScopedTempDir {
public:
    explicit ScopedTempDir(std::string_view prefix = "ov_genai_test_") {
        static const uint64_t proc_seed =
            static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        static std::atomic<uint64_t> counter{0};
        m_path = std::filesystem::temp_directory_path() /
                 (std::string(prefix) + std::to_string(proc_seed) + "_" + std::to_string(counter.fetch_add(1)));
        std::error_code ec;
        std::filesystem::remove_all(m_path, ec);
        std::filesystem::create_directories(m_path);
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(m_path, ec);
    }

    const std::filesystem::path& path() const {
        return m_path;
    }

    void write_file(std::string_view filename, std::string_view contents) const {
        std::ofstream out(m_path / filename, std::ios::binary);
        out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    }

private:
    std::filesystem::path m_path;
};

inline Tokenizer make_test_tokenizer() {
    static const GGUFTokenizerParameters cached_params = []() {
        std::vector<std::string> vocab{
            "<unk>", "<bos>", "<eos>", "<pad>", "<image>", "<|image|>", "<|video|>", "▁", "a", "b", "c", "d"};
        std::vector<int32_t> types{2, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1};
        for (int i = 0; i < 256; ++i) {
            char byte[7];
            std::snprintf(byte, sizeof(byte), "<0x%02X>", i);
            vocab.emplace_back(byte);
            types.push_back(6);
        }
        while (vocab.size() < kVocabSize) {
            vocab.emplace_back("tok" + std::to_string(vocab.size()));
            types.push_back(1);
        }

        ov::Tensor type_tensor(ov::element::i32, {types.size()});
        std::memcpy(type_tensor.data(), types.data(), type_tensor.get_byte_size());
        ov::Tensor scores(ov::element::f32, {types.size()});
        std::fill_n(scores.data<float>(), scores.get_size(), -1.0f);

        const auto scalar_u32 = [](uint32_t value) {
            ov::Tensor tensor(ov::element::u32, {});
            tensor.data<uint32_t>()[0] = value;
            return tensor;
        };
        ov::Tensor flag_false(ov::element::boolean, {});
        flag_false.data<bool>()[0] = false;

        return GGUFTokenizerParameters({{"model", std::string("llama")},
                                        {"tokens", vocab},
                                        {"token_type", type_tensor},
                                        {"scores", scores},
                                        {"unknown_token_id", scalar_u32(0)},
                                        {"bos_token_id", scalar_u32(1)},
                                        {"eos_token_id", scalar_u32(2)},
                                        {"padding_token_id", scalar_u32(3)},
                                        {"add_space_prefix", flag_false},
                                        {"add_bos_token", flag_false},
                                        {"chat_template", std::string("{{ messages[0]['content'] }}")}});
    }();
    return GGUFTokenizer(cached_params);
}

inline std::pair<std::string, ov::Tensor> serialize_model(const std::shared_ptr<ov::Model>& model) {
    std::ostringstream xml, weights;
    ov::pass::Serialize(xml, weights).run_on_model(model);
    const auto weights_data = weights.str();
    ov::Tensor weights_tensor(ov::element::u8, {weights_data.size()});
    if (!weights_data.empty()) {
        std::memcpy(weights_tensor.data(), weights_data.data(), weights_data.size());
    }
    return {xml.str(), std::move(weights_tensor)};
}

inline void save_model_to_dir(const std::shared_ptr<ov::Model>& model,
                              const std::filesystem::path& dir,
                              std::string_view stem) {
    ov::pass::Serialize(dir / (std::string(stem) + ".xml"), dir / (std::string(stem) + ".bin")).run_on_model(model);
}

inline std::vector<float> make_embedding_table() {
    std::vector<float> table(kVocabSize * kHiddenSize, 0.0f);
    for (size_t tok = 0; tok < kVocabSize; ++tok) {
        for (size_t dim = 0; dim < kHiddenSize; ++dim) {
            table[tok * kHiddenSize + dim] = static_cast<float>((tok + dim + 1) % 7) * 0.1f;
        }
    }
    return table;
}

inline std::shared_ptr<ov::Model> make_text_embeddings_model() {
    namespace op = ov::opset13;
    auto input_ids = std::make_shared<op::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
    input_ids->set_friendly_name("input_ids");
    input_ids->output(0).set_names({"input_ids"});

    auto embed_weights = op::Constant::create(ov::element::f32, {kVocabSize, kHiddenSize}, make_embedding_table());
    auto embeds =
        std::make_shared<op::Gather>(embed_weights, input_ids, op::Constant::create(ov::element::i64, {}, {0}));
    auto result = std::make_shared<op::Result>(embeds);
    result->output(0).set_names({"inputs_embeds"});
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input_ids});
}

inline std::shared_ptr<ov::Model> make_vision_embeddings_model(bool pool_to_two_tokens = false) {
    namespace op = ov::opset13;
    auto pixel_values = std::make_shared<op::Parameter>(ov::element::f32, ov::PartialShape{-1, 3, 14, 14});
    pixel_values->set_friendly_name("pixel_values");
    pixel_values->output(0).set_names({"pixel_values"});

    ov::Output<ov::Node> out;
    if (pool_to_two_tokens) {
        auto pooled = std::make_shared<op::ReduceMean>(
            pixel_values, op::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{1, 2, 3}), false);
        auto projected = std::make_shared<op::MatMul>(
            std::make_shared<op::Unsqueeze>(pooled, op::Constant::create(ov::element::i64, {1}, std::vector<int64_t>{1})),
            op::Constant::create(ov::element::f32, {1, 2 * kHiddenSize}, std::vector<float>(2 * kHiddenSize, 0.5f)));
        out = std::make_shared<op::Reshape>(
            projected,
            op::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{-1, 2, static_cast<int64_t>(kHiddenSize)}),
            false);
    } else {
        auto flat = std::make_shared<op::Reshape>(
            pixel_values, op::Constant::create(ov::element::i64, {3}, {0, 1, 3 * 14 * 14}), true);
        auto proj = op::Constant::create(
            ov::element::f32, {3 * 14 * 14, kHiddenSize}, std::vector<float>(3 * 14 * 14 * kHiddenSize, 0.01f));
        out = std::make_shared<op::MatMul>(flat, proj, false, false);
    }
    auto result = std::make_shared<op::Result>(out);
    result->output(0).set_names({"last_hidden_state"});
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{pixel_values});
}

inline std::pair<ov::Output<ov::Node>, ov::SinkVector> append_stateful_sdpa_block(
    const ov::Output<ov::Node>& hidden,
    const std::shared_ptr<ov::opset13::Parameter>& position_ids,
    const std::shared_ptr<ov::opset13::Parameter>& beam_idx,
    std::string_view cache_prefix = "") {
    namespace op = ov::opset13;

    auto pos_f32 = std::make_shared<op::Convert>(position_ids, ov::element::f32);
    auto zero_term = std::make_shared<op::Unsqueeze>(
        std::make_shared<op::Multiply>(pos_f32, op::Constant::create(ov::element::f32, {}, {0.0f})),
        op::Constant::create(ov::element::i64, {1}, {2}));
    auto x = std::make_shared<op::Reshape>(
        std::make_shared<op::Add>(hidden, zero_term),
        op::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{0, 0, static_cast<int64_t>(kHiddenSize)}),
        true);

    // Matches the ReadValue -> Gather(beam_idx) -> Concat -> Assign / Transpose -> SDPA -> Transpose -> Reshape
    // pattern expected by ov::pass::SDPAToPagedAttention.
    auto gather_axis = op::Constant::create(ov::element::i64, {}, {0});
    auto reshape_bshd =
        op::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{0, 0, 1, static_cast<int64_t>(kHiddenSize)});
    auto transpose_order = op::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{0, 2, 1, 3});
    auto current_bshd = std::make_shared<op::Reshape>(x, reshape_bshd, true);

    auto make_cache = [&](const std::string& variable_id) {
        auto variable = std::make_shared<ov::op::util::Variable>(
            ov::op::util::VariableInfo{ov::PartialShape{-1, -1, 1, static_cast<int64_t>(kHiddenSize)},
                                       ov::element::f32,
                                       variable_id});
        auto init_value =
            op::Constant::create(ov::element::f32, {1, 1, 1, kHiddenSize}, std::vector<float>(kHiddenSize, 0.0f));
        auto read = std::make_shared<op::ReadValue>(init_value, variable);
        auto past = std::make_shared<op::Gather>(read, beam_idx, gather_axis);
        auto concat = std::make_shared<op::Concat>(ov::OutputVector{past, current_bshd}, 1);
        auto assign = std::make_shared<op::Assign>(concat, variable);
        auto transposed = std::make_shared<op::Transpose>(concat, transpose_order);
        return std::make_pair(transposed, assign);
    };

    const std::string prefix(cache_prefix);
    auto [key, key_assign] = make_cache(prefix + "key_cache_0");
    auto [value, value_assign] = make_cache(prefix + "value_cache_0");

    auto query = std::make_shared<op::Unsqueeze>(x, op::Constant::create(ov::element::i64, {}, {1}));
    auto sdpa = std::make_shared<op::ScaledDotProductAttention>(
        query, key, value, op::Constant::create(ov::element::f32, {}, {0.0f}), false);
    auto attn_out = std::make_shared<op::Reshape>(
        std::make_shared<op::Transpose>(sdpa, transpose_order),
        op::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{0, 0, -1}),
        true);
    auto resid = std::make_shared<op::Add>(x, attn_out);
    return {resid->output(0), ov::SinkVector{key_assign, value_assign}};
}

inline std::shared_ptr<ov::Model> make_stateful_sdpa_language_model(bool embeddings_input = false) {
    namespace op = ov::opset13;

    ov::ParameterVector params;
    ov::Output<ov::Node> hidden;
    if (embeddings_input) {
        auto inputs_embeds =
            std::make_shared<op::Parameter>(ov::element::f32,
                                            ov::PartialShape{-1, -1, static_cast<int64_t>(kHiddenSize)});
        inputs_embeds->set_friendly_name("inputs_embeds");
        inputs_embeds->output(0).set_names({"inputs_embeds"});
        params.push_back(inputs_embeds);
        hidden = inputs_embeds;
    } else {
        auto input_ids = std::make_shared<op::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
        input_ids->set_friendly_name("input_ids");
        input_ids->output(0).set_names({"input_ids"});
        params.push_back(input_ids);
        auto embed_weights = op::Constant::create(ov::element::f32, {kVocabSize, kHiddenSize}, make_embedding_table());
        embed_weights->set_friendly_name("model.embed_tokens.weight");
        hidden = std::make_shared<op::Gather>(
            embed_weights, input_ids, op::Constant::create(ov::element::i64, {}, {0}));
    }

    auto position_ids = std::make_shared<op::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
    position_ids->set_friendly_name("position_ids");
    position_ids->output(0).set_names({"position_ids"});
    auto beam_idx = std::make_shared<op::Parameter>(ov::element::i32, ov::PartialShape{-1});
    beam_idx->set_friendly_name("beam_idx");
    beam_idx->output(0).set_names({"beam_idx"});
    params.push_back(position_ids);
    params.push_back(beam_idx);

    auto [resid, sinks] = append_stateful_sdpa_block(hidden, position_ids, beam_idx);

    std::vector<float> lm_weights(kHiddenSize * kVocabSize, 0.0f);
    for (size_t dim = 0; dim < kHiddenSize; ++dim) {
        // Deterministically favour non-EOS token 8 ("a") over token 9 ("b") and suppress EOS token 2.
        lm_weights[dim * kVocabSize + 8] = 2.0f;
        lm_weights[dim * kVocabSize + 9] = 1.0f;
        lm_weights[dim * kVocabSize + 2] = -5.0f;
    }
    auto lm_head = std::make_shared<op::MatMul>(
        resid, op::Constant::create(ov::element::f32, {kHiddenSize, kVocabSize}, lm_weights), false, false);
    auto logits = std::make_shared<op::Result>(lm_head);
    logits->output(0).set_names({"logits"});

    return std::make_shared<ov::Model>(ov::ResultVector{logits}, sinks, params);
}

inline std::shared_ptr<ov::Model> make_stateful_sdpa_mtp_draft_model() {
    namespace op = ov::opset13;

    auto hidden_states =
        std::make_shared<op::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, static_cast<int64_t>(kHiddenSize)});
    hidden_states->set_friendly_name("hidden_states");
    hidden_states->output(0).set_names({"hidden_states"});

    auto inputs_embeds =
        std::make_shared<op::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, static_cast<int64_t>(kHiddenSize)});
    inputs_embeds->set_friendly_name("inputs_embeds");
    inputs_embeds->output(0).set_names({"inputs_embeds"});

    auto position_ids = std::make_shared<op::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
    position_ids->set_friendly_name("position_ids");
    position_ids->output(0).set_names({"position_ids"});

    auto beam_idx = std::make_shared<op::Parameter>(ov::element::i32, ov::PartialShape{-1});
    beam_idx->set_friendly_name("beam_idx");
    beam_idx->output(0).set_names({"beam_idx"});

    auto fused = std::make_shared<op::Add>(
        inputs_embeds,
        std::make_shared<op::Multiply>(hidden_states, op::Constant::create(ov::element::f32, {}, {0.5f})));
    auto [resid, sinks] = append_stateful_sdpa_block(fused, position_ids, beam_idx, "mtp_");

    auto last_hidden_state = std::make_shared<op::Result>(resid);
    last_hidden_state->set_friendly_name("last_hidden_state");
    last_hidden_state->output(0).set_names({"last_hidden_state"});

    return std::make_shared<ov::Model>(ov::ResultVector{last_hidden_state},
                                       sinks,
                                       ov::ParameterVector{hidden_states, inputs_embeds, position_ids, beam_idx});
}

inline ov::Tensor make_prompt_ids(std::initializer_list<int64_t> ids) {
    ov::Tensor tensor(ov::element::i64, {1, ids.size()});
    std::copy(ids.begin(), ids.end(), tensor.data<int64_t>());
    return tensor;
}

inline SchedulerConfig make_tiny_scheduler_config() {
    SchedulerConfig cfg;
    cfg.max_num_batched_tokens = 64;
    cfg.num_kv_blocks = 8;
    cfg.dynamic_split_fuse = true;
    cfg.max_num_seqs = 4;
    return cfg;
}

inline void write_vlm_configs(const ScopedTempDir& dir, std::string_view model_type = "llava") {
    std::ostringstream cfg;
    cfg << "{\n"
        << "  \"model_type\": \"" << model_type << "\",\n"
        << "  \"hidden_size\": " << kHiddenSize << ",\n"
        << "  \"num_hidden_layers\": 1,\n"
        << "  \"vision_config\": {\"patch_size\": 14, \"image_size\": 14}\n"
        << "}\n";
    dir.write_file("config.json", cfg.str());
    dir.write_file("preprocessor_config.json", R"({
        "patch_size": 14,
        "crop_size": {"height": 14, "width": 14},
        "do_center_crop": false,
        "do_normalize": false,
        "do_rescale": false,
        "do_resize": true,
        "image_mean": [0.0, 0.0, 0.0],
        "image_std": [1.0, 1.0, 1.0],
        "merge_size": 2,
        "size": {"shortest_edge": 14, "height": 14, "width": 14}
    })");
}

}  // namespace ov::genai::test_utils
