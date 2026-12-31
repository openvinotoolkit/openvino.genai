// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <string>
#include <system_error>
#include <vector>

#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils.hpp"
#include "visual_language/vlm_chat_context.hpp"

using ov::genai::EncodedAudio;
using ov::genai::EncodedImage;
using ov::genai::EncodedVideo;
using ov::genai::ModalityType;

namespace {

// InputsEmbedder can't be created without models. The tests don't run them, because all media are already encoded.
class TinyModelSource : public ov::genai::VLMModelSource {
public:
    explicit TinyModelSource(const std::filesystem::path& config_dir) : m_config_dir(config_dir) {}

    bool has_model(const std::string&) const override {
        return true;
    }

    std::shared_ptr<ov::Model> read_model(const std::string&, const ov::AnyMap&) const override {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
        auto converted = std::make_shared<ov::op::v0::Convert>(input, ov::element::f32);
        auto axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {2});
        auto output = std::make_shared<ov::op::v0::Unsqueeze>(converted, axis);
        return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
    }

    ov::CompiledModel compile_model(const std::string& name,
                                    const std::string& device,
                                    const ov::AnyMap& properties) const override {
        return ov::genai::utils::singleton_core().compile_model(read_model(name, {}), device, properties);
    }

    const std::filesystem::path& get_config_dir() const override {
        return m_config_dir;
    }

private:
    std::filesystem::path m_config_dir;
};

// Accepts images, videos and audio, and keeps their order. A real embedder supports only the media of its model.
class AnyMediaEmbedder : public ov::genai::InputsEmbedder {
public:
    using InputsEmbedder::InputsEmbedder;
    using InputsEmbedder::normalize_prompt;

    ov::genai::NormalizedPrompt normalize_prompt(const std::string& prompt,
                                                 size_t base_image_id,
                                                 size_t base_video_id,
                                                 size_t base_audio_id,
                                                 const std::vector<EncodedImage>& images,
                                                 const std::vector<EncodedVideo>& videos,
                                                 const std::vector<EncodedAudio>& audios) const override {
        return {prompt,
                make_sequence(base_image_id, images.size()),
                make_sequence(base_video_id, videos.size()),
                make_sequence(base_audio_id, audios.size())};
    }

private:
    static std::vector<size_t> make_sequence(size_t base_id, size_t size) {
        std::vector<size_t> sequence(size);
        std::iota(sequence.begin(), sequence.end(), base_id);
        return sequence;
    }
};

class VLMChatContextMedia : public testing::TestWithParam<ModalityType> {
protected:
    static void SetUpTestSuite() {
        const auto config_dir =
            std::filesystem::temp_directory_path() /
            ("genai-vlm-chat-context-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        ASSERT_TRUE(std::filesystem::create_directory(config_dir));
        std::ofstream(config_dir / "config.json") << R"({"model_type": "llava"})";
        m_embedder = std::make_unique<AnyMediaEmbedder>(TinyModelSource(config_dir),
                                                        ov::genai::Tokenizer{},
                                                        "CPU",
                                                        ov::AnyMap{});
        // The embedder has read the config. Another process can still lock the file, that must not fail the tests.
        std::error_code error;
        std::filesystem::remove_all(config_dir, error);
    }

    static void TearDownTestSuite() {
        m_embedder.reset();
    }

    struct Result {
        std::vector<int> all_media;
        std::vector<int> new_media;
        bool needs_kv_cache_reset;
    };

    // This one is not encoded, and the embedder throws an exception for it.
    static constexpr int INVALID_MEDIA = 0;

    // Processes the history like one generate() call. Each number stands for one image, video or audio.
    Result process(const std::vector<int>& media, bool cancel = false) {
        std::vector<ov::Tensor> tensors;
        std::vector<ov::genai::EmbeddingID> ids;
        for (int number : media) {
            ov::Tensor tensor(ov::element::f32, {4});
            std::fill_n(tensor.data<float>(), tensor.get_size(), static_cast<float>(number));
            tensors.push_back(tensor);
            if (number != INVALID_MEDIA) {
                ids.push_back(register_encoded(tensor));
            }
        }
        const std::vector<ov::Tensor> no_media;
        ov::genai::VLMChatContext context(m_history, m_registry, *m_embedder);
        const auto data = context.process(GetParam() == ModalityType::IMAGE ? tensors : no_media,
                                          GetParam() == ModalityType::VIDEO ? tensors : no_media,
                                          {},
                                          GetParam() == ModalityType::AUDIO ? tensors : no_media);
        if (cancel) {
            context.rollback();
        }
        // Between the calls only the history keeps the media.
        for (const auto& id : ids) {
            m_registry->release_ref(id);
        }
        switch (GetParam()) {
        case ModalityType::IMAGE:
            return {get_numbers(data.encoded_images), get_numbers(data.new_encoded_images), data.needs_kv_cache_reset};
        case ModalityType::VIDEO:
            return {get_numbers(data.encoded_videos), get_numbers(data.new_encoded_videos), data.needs_kv_cache_reset};
        default:
            return {get_numbers(data.encoded_audios), get_numbers(data.new_encoded_audios), data.needs_kv_cache_reset};
        }
    }

    ov::genai::ChatHistory m_history = ov::genai::ChatHistory({{{"role", "user"}, {"content", "What is it?"}}});

private:
    ov::genai::EmbeddingID register_encoded(const ov::Tensor& tensor) {
        switch (GetParam()) {
        case ModalityType::IMAGE: {
            EncodedImage encoded{};
            encoded.resized_source = tensor;
            const auto id = m_registry->register_image(tensor);
            m_registry->set_encoded_image(id, encoded);
            return id;
        }
        case ModalityType::VIDEO: {
            EncodedVideo encoded{};
            encoded.video_features = tensor;
            const auto id = m_registry->register_video(tensor);
            m_registry->set_encoded_video(id, encoded);
            return id;
        }
        default: {
            EncodedAudio encoded{};
            encoded.audio_features = tensor;
            const auto id = m_registry->register_audio(tensor);
            m_registry->set_encoded_audio(id, encoded);
            return id;
        }
        }
    }

    static const ov::Tensor& get_features(const EncodedImage& image) {
        return image.resized_source;
    }

    static const ov::Tensor& get_features(const EncodedVideo& video) {
        return video.video_features;
    }

    static const ov::Tensor& get_features(const EncodedAudio& audio) {
        return audio.audio_features;
    }

    template <typename Encoded>
    static std::vector<int> get_numbers(const std::vector<Encoded>& media) {
        std::vector<int> numbers;
        for (const Encoded& encoded : media) {
            numbers.push_back(static_cast<int>(get_features(encoded).template data<const float>()[0]));
        }
        return numbers;
    }

    std::shared_ptr<ov::genai::EmbeddingsRegistry> m_registry = std::make_shared<ov::genai::EmbeddingsRegistry>();
    inline static std::unique_ptr<AnyMediaEmbedder> m_embedder;
};

}  // namespace

TEST_P(VLMChatContextMedia, NewMediaReplaceMediaOfTheSameMessage) {
    process({1});
    const auto result = process({2, 3});
    EXPECT_EQ(result.all_media, (std::vector<int>{2, 3}));
    EXPECT_EQ(result.new_media, (std::vector<int>{2, 3}));
    EXPECT_TRUE(result.needs_kv_cache_reset);
}

TEST_P(VLMChatContextMedia, NewMediaAreAddedToTheSameMessageWithoutMedia) {
    process({});
    const auto result = process({1});
    EXPECT_EQ(result.all_media, std::vector<int>{1});
    EXPECT_EQ(result.new_media, std::vector<int>{1});
    EXPECT_TRUE(result.needs_kv_cache_reset);
}

TEST_P(VLMChatContextMedia, RepeatedCallKeepsMediaAndResetsKVCache) {
    process({1});
    process({2});
    const auto result = process({});
    EXPECT_EQ(result.all_media, std::vector<int>{2});
    EXPECT_TRUE(result.new_media.empty());
    EXPECT_TRUE(result.needs_kv_cache_reset);
}

TEST_P(VLMChatContextMedia, AssistantMessageContinuesKVCacheWithoutOldMedia) {
    process({1});
    m_history.push_back({{"role", "assistant"}, {"content", "A cat."}});
    const auto result = process({});
    EXPECT_EQ(result.all_media, std::vector<int>{1});
    EXPECT_TRUE(result.new_media.empty());
    EXPECT_FALSE(result.needs_kv_cache_reset);
}

TEST_P(VLMChatContextMedia, CancelledCallDoesNotReplaceMediaOfTheSameMessage) {
    process({1});
    m_history.push_back({{"role", "assistant"}, {"content", "A cat."}});
    process({});
    process({2, 3}, true);
    const auto result = process({});
    EXPECT_EQ(result.all_media, std::vector<int>{1});
    EXPECT_TRUE(result.new_media.empty());
    EXPECT_TRUE(result.needs_kv_cache_reset);
}

TEST_P(VLMChatContextMedia, FailedCallDoesNotReplaceMediaOfTheSameMessage) {
    process({1});
    EXPECT_THROW(process({2, INVALID_MEDIA}), ov::Exception);
    const auto result = process({});
    EXPECT_EQ(result.all_media, std::vector<int>{1});
    EXPECT_TRUE(result.new_media.empty());
}

TEST_P(VLMChatContextMedia, NewMessageAfterCancelledCallKeepsOldMedia) {
    process({1});
    process({2, 3}, true);
    m_history.push_back({{"role", "assistant"}, {"content", "A cat."}});
    m_history.push_back({{"role", "user"}, {"content", "And now?"}});
    const auto result = process({4});
    EXPECT_EQ(result.all_media, (std::vector<int>{1, 4}));
    EXPECT_EQ(result.new_media, std::vector<int>{4});
    EXPECT_FALSE(result.needs_kv_cache_reset);
}

INSTANTIATE_TEST_SUITE_P(AllMedia,
                         VLMChatContextMedia,
                         testing::Values(ModalityType::IMAGE, ModalityType::VIDEO, ModalityType::AUDIO),
                         [](const testing::TestParamInfo<ModalityType>& info) {
                             return info.param == ModalityType::IMAGE   ? "images"
                                    : info.param == ModalityType::VIDEO ? "videos"
                                                                        : "audios";
                         });
