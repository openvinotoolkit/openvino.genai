// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "gtest/gtest.h"
#include "model_desc.hpp"
#include "openvino/frontend/gguf/extension/genai.hpp"
#include "openvino/genai/extensions.hpp"
#include "openvino/genai/gguf.hpp"
#include "openvino/genai/llm_pipeline.hpp"
#include "openvino/genai/visual_language/pipeline.hpp"
#include "openvino/openvino.hpp"
#include "utils.hpp"

TEST(GGUFClipAdapter, RejectsDraftModelBeforeLoading) {
    for (const std::string backend : {"SDPA", "PA"}) {
        ov::AnyMap properties{{"draft_model", ov::genai::ModelDesc{}},
                              {"ATTENTION_BACKEND", backend},
                              ov::genai::mmproj_path("unused.gguf")};
        try {
            ov::genai::VLMPipeline pipeline("unused.gguf", "CPU", properties);
            FAIL() << "Expected draft_model rejection";
        } catch (const ov::Exception& error) {
            EXPECT_NE(std::string(error.what()).find("draft_model is not supported for GGUF VLMPipeline"),
                      std::string::npos);
        }
    }
}

TEST(GGUFClipAdapter, RejectsNpuBeforeLoading) {
    ov::AnyMap properties{ov::genai::mmproj_path("unused.gguf")};
    try {
        ov::genai::VLMPipeline pipeline("unused.gguf", "NPU", properties);
        FAIL() << "Expected GGUF NPU rejection";
    } catch (const ov::Exception& error) {
        EXPECT_NE(std::string(error.what()).find("supported on CPU and GPU devices only"), std::string::npos);
    }
}

TEST(GGUFClipAdapter, LanguageAndVisionPipelinesRejectGenAIExtension) {
    const ov::genai::ExtensionList extensions{std::make_shared<ov::frontend::gguf::GenAIExtension>()};
    const auto expect_rejected = [](const auto& create) {
        try {
            create();
            FAIL() << "Expected GenAIExtension rejection";
        } catch (const ov::Exception& error) {
            EXPECT_NE(std::string(error.what()).find("GenAIExtension is not supported"), std::string::npos);
        }
    };
    expect_rejected([&] {
        ov::genai::LLMPipeline("unused.gguf",
                               "CPU",
                               ov::AnyMap{{"GGUF_READER", "FRONTEND"}, ov::genai::extensions(extensions)});
    });
    expect_rejected([&] {
        ov::genai::VLMPipeline("unused.gguf",
                               "CPU",
                               ov::AnyMap{ov::genai::mmproj_path("unused.gguf"), ov::genai::extensions(extensions)});
    });
}

TEST(GGUFClipAdapter, ImageSlotsPreserveTextAndTruncatedImageRows) {
    const std::vector<int64_t> slots{0, 1, 1, 1, 1, 0};
    ov::Tensor first(ov::element::f32, {1, 2, 2}), second(ov::element::f32, {1, 2, 2});
    for (size_t i = 0; i < 4; ++i) {
        first.data<float>()[i] = float(i + 1);
        second.data<float>()[i] = float(i + 5);
    }
    const std::vector<float> expected{.25f, .25f, 1, 2, 3, 4, 5, 6, 7, 8, .25f, .25f};
    for (size_t length : {size_t(6), size_t(4), size_t(2), size_t(1)}) {
        ov::Tensor text(ov::element::f32, {1, length, 2});
        std::fill_n(text.data<float>(), text.get_size(), .25f);
        ov::Tensor ids(ov::element::i64, {1, length});
        std::copy(slots.end() - length, slots.end(), ids.data<int64_t>());
        auto merged = ov::genai::utils::merge_text_and_image_embeddings_llava(ids, text, {first, second}, 1);
        for (size_t i = 0; i < text.get_size(); ++i) {
            EXPECT_FLOAT_EQ(merged.data<float>()[i], expected[expected.size() - text.get_size() + i]);
        }
    }
}
