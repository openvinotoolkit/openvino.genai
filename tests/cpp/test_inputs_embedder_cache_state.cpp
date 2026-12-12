// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstring>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/serialize.hpp"
#include "visual_language/llava/classes.hpp"
#include "visual_language/vlm_model_source.hpp"

namespace {

std::pair<std::string, ov::Tensor> serialize_model(const std::shared_ptr<ov::Model>& model) {
    std::ostringstream xml;
    std::ostringstream bin;
    ov::pass::Serialize(xml, bin).run_on_model(model);
    const std::string weights_data = bin.str();
    ov::Tensor weights(ov::element::u8, ov::Shape{weights_data.size()});
    if (!weights_data.empty()) {
        std::memcpy(weights.data(), weights_data.data(), weights_data.size());
    }
    return {xml.str(), weights};
}

ov::genai::ModelsMap make_minimal_llava_models() {
    ov::genai::ModelsMap models;

    auto pixel_values = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 3, 2, 2});
    pixel_values->set_friendly_name("pixel_values");
    pixel_values->output(0).set_names({"pixel_values"});
    auto vision_out = std::make_shared<ov::op::v0::Convert>(pixel_values, ov::element::f32);
    models.emplace(
        "vision_embeddings",
        serialize_model(std::make_shared<ov::Model>(ov::OutputVector{vision_out}, ov::ParameterVector{pixel_values})));

    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    auto text_embeds =
        std::make_shared<ov::op::v0::Unsqueeze>(std::make_shared<ov::op::v0::Convert>(input_ids, ov::element::f32),
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {2}));
    models.emplace(
        "text_embeddings",
        serialize_model(std::make_shared<ov::Model>(ov::OutputVector{text_embeds}, ov::ParameterVector{input_ids})));
    return models;
}

class TestInputsEmbedder : public ov::genai::InputsEmbedderLLaVA {
public:
    explicit TestInputsEmbedder(const ov::genai::ModelsMap& models)
        : ov::genai::InputsEmbedderLLaVA(make_config(),
                                         ov::genai::VLMModelsMapSource{models, {}},
                                         ov::genai::Tokenizer{},
                                         "CPU",
                                         {}) {}

    void set_prev_hist_length(size_t length) {
        m_prev_hist_length = length;
    }

    size_t prev_hist_length() const {
        return m_prev_hist_length;
    }

    void append_tokens(const std::vector<int64_t>& tokens) {
        ov::Tensor tensor(ov::element::i64, {1, tokens.size()});
        std::memcpy(tensor.data<int64_t>(), tokens.data(), tokens.size() * sizeof(int64_t));
        m_cache_state.add_inputs(tensor);
    }

private:
    static ov::genai::VLMConfig make_config() {
        ov::genai::VLMConfig config;
        config.model_type = ov::genai::VLMModelType::LLAVA;
        return config;
    }
};

class InputsEmbedderCacheStateTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        models = make_minimal_llava_models();
    }

    static void TearDownTestSuite() {
        models.clear();
    }

    inline static ov::genai::ModelsMap models;
};

TEST_F(InputsEmbedderCacheStateTest, CancelAfterCacheResetDoesNotUnderflowInNonChatMode) {
    // ContinuousBatchingPipeline leaves InputsEmbedder in non-chat mode and resets m_cache_state
    // after extracting prompt IDs. If m_prev_hist_length was left non-zero (e.g. by CDPruner or a
    // prior turn), update_chat_history(..., CANCEL) must not underflow size_t or zero-fill state.
    TestInputsEmbedder embedder(models);
    embedder.append_tokens({10, 20, 30, 40});
    embedder.set_prev_hist_length(4);
    embedder.get_cache_state().reset_state();

    embedder.update_chat_history("", ov::genai::GenerationStatus::CANCEL);

    EXPECT_EQ(embedder.get_cache_state().num_tokens_to_trim, 0u);
    EXPECT_TRUE(embedder.get_cache_state().get_state().empty());
    EXPECT_EQ(embedder.prev_hist_length(), 0u);
}

TEST_F(InputsEmbedderCacheStateTest, CancelAfterCacheResetInChatModeFallsBackToFullReset) {
    // Even in chat mode, if state.size() < m_prev_hist_length on CANCEL, rollback must avoid
    // unsigned underflow and fall back to a clean full reset.
    TestInputsEmbedder embedder(models);
    embedder.start_chat("");
    embedder.append_tokens({1, 2, 3, 4, 5});
    embedder.set_prev_hist_length(5);
    embedder.get_cache_state().reset_state();

    embedder.update_chat_history("", ov::genai::GenerationStatus::CANCEL);

    EXPECT_EQ(embedder.get_cache_state().num_tokens_to_trim, 0u);
    EXPECT_TRUE(embedder.get_cache_state().get_state().empty());
    EXPECT_TRUE(embedder.get_cache_state().reset_mem_state);
    EXPECT_EQ(embedder.prev_hist_length(), 0u);
}

TEST_F(InputsEmbedderCacheStateTest, ChatModeCancelTrimsTurnAndLifecycleResetsPrevHistLength) {
    TestInputsEmbedder embedder(models);
    embedder.set_prev_hist_length(7);
    embedder.start_chat("");
    EXPECT_EQ(embedder.prev_hist_length(), 0u);

    embedder.append_tokens({10, 11, 12});
    embedder.set_prev_hist_length(3);
    embedder.append_tokens({20, 21});

    embedder.update_chat_history("", ov::genai::GenerationStatus::CANCEL);

    EXPECT_EQ(embedder.get_cache_state().num_tokens_to_trim, 2u);
    EXPECT_EQ(embedder.get_cache_state().get_state(), (std::vector<int64_t>{10, 11, 12}));
    EXPECT_FALSE(embedder.get_cache_state().reset_mem_state);

    embedder.finish_chat();
    EXPECT_TRUE(embedder.get_cache_state().get_state().empty());
    EXPECT_EQ(embedder.prev_hist_length(), 0u);
}

TEST_F(InputsEmbedderCacheStateTest, ResetGuardClearsStateAcrossRepeatedAndThrowingPaths) {
    TestInputsEmbedder embedder(models);

    // Repeated non-chat prompt preparation scopes must never accumulate tokens in m_cache_state.
    for (int iter = 0; iter < 20; ++iter) {
        {
            ov::genai::CacheStateResetGuard guard(embedder.get_cache_state());
            const size_t size_before = embedder.get_cache_state().get_state().size();
            EXPECT_EQ(size_before, 0u);
            embedder.append_tokens({100 + iter, 200 + iter, 300 + iter});
            const auto& cached_ids = embedder.get_cache_state().get_state();
            ASSERT_EQ(cached_ids.size() - size_before, 3u);
            EXPECT_EQ(cached_ids[0], 100 + iter);
        }
        EXPECT_TRUE(embedder.get_cache_state().get_state().empty());
        EXPECT_EQ(embedder.get_cache_state().num_tokens_to_trim, 0u);
    }

    // Exception thrown mid-scope must still leave m_cache_state clean on stack unwind.
    EXPECT_THROW(
        {
            ov::genai::CacheStateResetGuard guard(embedder.get_cache_state());
            embedder.append_tokens({42, 43, 44});
            throw std::runtime_error("simulated embedding failure");
        },
        std::runtime_error);
    EXPECT_TRUE(embedder.get_cache_state().get_state().empty());
    EXPECT_EQ(embedder.get_cache_state().num_tokens_to_trim, 0u);
}

}  // namespace
