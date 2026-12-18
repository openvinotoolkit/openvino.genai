// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <random>
#include <vector>

#include "visual_language/qwen2vl/classes.hpp"

namespace {

using ov::genai::qwen2_vl_utils::merge_text_and_video_image_embeddings;

constexpr int64_t TEXT_ID = 1;
constexpr int64_t IMAGE_ID = 7;
constexpr int64_t VIDEO_ID = 8;
constexpr size_t HIDDEN = 3;
// Every column of a row holds the same value, so a merged row names its source.
constexpr float TEXT_BASE = 1000.0f;
constexpr float IMAGE_BASE = 2000.0f;
constexpr float VIDEO_BASE = 3000.0f;

ov::Tensor make_ids(const std::vector<int64_t>& ids, const size_t batch) {
    ov::Tensor tensor{ov::element::i64, {batch, ids.size() / batch}};
    std::copy(ids.begin(), ids.end(), tensor.data<int64_t>());
    return tensor;
}

// Row t of the text embeddings holds TEXT_BASE + t.
ov::Tensor make_text_embeds(const size_t num_tokens, const size_t batch) {
    ov::Tensor tensor{ov::element::f32, {batch, num_tokens / batch, HIDDEN}};
    float* data = tensor.data<float>();
    for (size_t token = 0; token < num_tokens; ++token) {
        std::fill_n(data + token * HIDDEN, HIDDEN, TEXT_BASE + static_cast<float>(token));
    }
    return tensor;
}

// Row k of all the tensors together, in the order of the list, holds base + k.
std::vector<ov::Tensor> make_embeds(const float base,
                                    const std::vector<size_t>& rows_per_tensor,
                                    const size_t hidden = HIDDEN) {
    std::vector<ov::Tensor> tensors;
    size_t row = 0;
    for (const size_t rows : rows_per_tensor) {
        ov::Tensor tensor{ov::element::f32, {rows, hidden}};
        for (size_t r = 0; r < rows; ++r, ++row) {
            std::fill_n(tensor.data<float>() + r * hidden, hidden, base + static_cast<float>(row));
        }
        tensors.push_back(tensor);
    }
    return tensors;
}

ov::Tensor concatenate(const std::vector<ov::Tensor>& tensors) {
    size_t rows = 0;
    for (const auto& tensor : tensors) {
        rows += tensor.get_shape()[0];
    }
    ov::Tensor result{ov::element::f32, {rows, HIDDEN}};
    size_t offset = 0;
    for (const auto& tensor : tensors) {
        if (tensor.get_size() > 0) {
            std::memcpy(result.data<float>() + offset, tensor.data<const float>(), tensor.get_byte_size());
        }
        offset += tensor.get_size();
    }
    return result;
}

std::vector<float> to_vector(const ov::Tensor& tensor) {
    const auto* data = tensor.data<const float>();
    return {data, data + tensor.get_size()};
}

// The k-th image pad token takes image row k, the k-th video pad token video row k, any other token its text row.
std::vector<float> expected_merge(const std::vector<int64_t>& ids) {
    std::vector<float> expected;
    size_t image_row = 0;
    size_t video_row = 0;
    for (size_t token = 0; token < ids.size(); ++token) {
        float value = TEXT_BASE + static_cast<float>(token);
        if (ids[token] == VIDEO_ID) {
            value = VIDEO_BASE + static_cast<float>(video_row++);
        } else if (ids[token] == IMAGE_ID) {
            value = IMAGE_BASE + static_cast<float>(image_row++);
        }
        expected.insert(expected.end(), HIDDEN, value);
    }
    return expected;
}

ov::Tensor merge(const std::vector<int64_t>& ids,
                 const std::vector<ov::Tensor>& image_embeds,
                 const std::vector<ov::Tensor>& video_embeds,
                 const size_t batch = 1) {
    return merge_text_and_video_image_embeddings(make_ids(ids, batch),
                                                 make_text_embeds(ids.size(), batch),
                                                 image_embeds,
                                                 video_embeds,
                                                 IMAGE_ID,
                                                 VIDEO_ID);
}

// The merge as it was before the single-pass rewrite: copy the text embeddings, then overwrite the pad token rows.
ov::Tensor reference_merge(const ov::Tensor& input_ids,
                           const ov::Tensor& text_embeds,
                           const ov::Tensor& image_embeds,
                           const ov::Tensor& video_embeds) {
    ov::Tensor merged(text_embeds.get_element_type(), text_embeds.get_shape());
    std::memcpy(merged.data(), text_embeds.data(), text_embeds.get_byte_size());
    const size_t num_tokens = text_embeds.get_shape()[0] * text_embeds.get_shape()[1];
    const int64_t* ids = input_ids.data<const int64_t>();
    size_t image_row = 0;
    size_t video_row = 0;
    for (size_t token = 0; token < num_tokens; ++token) {
        if (ids[token] == VIDEO_ID) {
            std::copy_n(video_embeds.data<const float>() + video_row++ * HIDDEN,
                        HIDDEN,
                        merged.data<float>() + token * HIDDEN);
        } else if (ids[token] == IMAGE_ID) {
            std::copy_n(image_embeds.data<const float>() + image_row++ * HIDDEN,
                        HIDDEN,
                        merged.data<float>() + token * HIDDEN);
        }
    }
    return merged;
}

// Splits `rows` into 1-4 tensors of random sizes, some of them empty, and fills them with random values.
std::vector<ov::Tensor> make_random_embeds(std::mt19937& random, const size_t rows) {
    std::vector<size_t> sizes;
    size_t left = rows;
    for (size_t parts = 1 + random() % 4; parts > 1 && left > 0; --parts) {
        const size_t size = random() % (left + 1);
        sizes.push_back(size);
        left -= size;
    }
    sizes.push_back(left);
    std::vector<ov::Tensor> tensors;
    for (const size_t size : sizes) {
        ov::Tensor tensor{ov::element::f32, {size, HIDDEN}};
        if (size > 0) {
            std::generate_n(tensor.data<float>(), tensor.get_size(), [&] {
                return std::uniform_real_distribution<float>(-1.0f, 1.0f)(random);
            });
        }
        tensors.push_back(tensor);
    }
    return tensors;
}

}  // namespace

TEST(VlmEmbeddingsMerge, PadTokensTakeTheNextRowOfTheirModality) {
    const std::vector<int64_t> ids{TEXT_ID,
                                   IMAGE_ID,
                                   IMAGE_ID,
                                   TEXT_ID,
                                   TEXT_ID,
                                   VIDEO_ID,
                                   VIDEO_ID,
                                   TEXT_ID,
                                   IMAGE_ID,
                                   TEXT_ID,
                                   VIDEO_ID,
                                   IMAGE_ID,
                                   IMAGE_ID};
    // 5 image rows in 3 tensors with an empty one between them, 3 video rows in 2 tensors.
    const auto merged = merge(ids, make_embeds(IMAGE_BASE, {2, 0, 1, 2}), make_embeds(VIDEO_BASE, {1, 2}));
    EXPECT_EQ(merged.get_shape(), (ov::Shape{1, ids.size(), HIDDEN}));
    EXPECT_EQ(to_vector(merged), expected_merge(ids));
}

// The result is bit-identical to the merge it replaces, whatever the mix of text, image and video tokens is and however
// the embeddings are split into tensors.
TEST(VlmEmbeddingsMerge, MatchesTheOriginalMergeOnRandomPrompts) {
    std::mt19937 random(2026);
    for (size_t round = 0; round < 200; ++round) {
        SCOPED_TRACE("round " + std::to_string(round));
        const size_t batch = 1 + random() % 2;
        const size_t tokens_per_sequence = 1 + random() % 64;
        const std::vector<int64_t> pad_choices{TEXT_ID, TEXT_ID, IMAGE_ID, VIDEO_ID};
        std::vector<int64_t> ids(batch * tokens_per_sequence);
        for (auto& id : ids) {
            id = pad_choices[random() % pad_choices.size()];
        }
        const auto image_rows = static_cast<size_t>(std::count(ids.begin(), ids.end(), IMAGE_ID));
        const auto video_rows = static_cast<size_t>(std::count(ids.begin(), ids.end(), VIDEO_ID));
        const auto image_embeds = make_random_embeds(random, image_rows);
        const auto video_embeds = make_random_embeds(random, video_rows);
        ov::Tensor text_embeds{ov::element::f32, {batch, tokens_per_sequence, HIDDEN}};
        std::generate_n(text_embeds.data<float>(), text_embeds.get_size(), [&] {
            return std::uniform_real_distribution<float>(-1.0f, 1.0f)(random);
        });

        const auto expected =
            reference_merge(make_ids(ids, batch), text_embeds, concatenate(image_embeds), concatenate(video_embeds));
        const auto merged = merge_text_and_video_image_embeddings(make_ids(ids, batch),
                                                                  text_embeds,
                                                                  image_embeds,
                                                                  video_embeds,
                                                                  IMAGE_ID,
                                                                  VIDEO_ID);
        ASSERT_EQ(merged.get_shape(), expected.get_shape());
        EXPECT_EQ(std::memcmp(merged.data(), expected.data(), expected.get_byte_size()), 0);
    }
}

TEST(VlmEmbeddingsMerge, PadTokensAtTheEndsAndOnlyPadTokens) {
    for (const auto& ids : {std::vector<int64_t>{IMAGE_ID, TEXT_ID, TEXT_ID, VIDEO_ID},
                            std::vector<int64_t>{VIDEO_ID, IMAGE_ID, TEXT_ID, IMAGE_ID},
                            std::vector<int64_t>{IMAGE_ID, IMAGE_ID, VIDEO_ID, VIDEO_ID}}) {
        SCOPED_TRACE(::testing::PrintToString(ids));
        const auto image_rows = static_cast<size_t>(std::count(ids.begin(), ids.end(), IMAGE_ID));
        const auto video_rows = static_cast<size_t>(std::count(ids.begin(), ids.end(), VIDEO_ID));
        const auto merged = merge(ids, make_embeds(IMAGE_BASE, {image_rows}), make_embeds(VIDEO_BASE, {video_rows}));
        EXPECT_EQ(to_vector(merged), expected_merge(ids));
    }
}

// The merge writes the result without copying the whole text embedding first, so a prompt without vision tokens
// still has to come out complete and in a buffer of its own.
TEST(VlmEmbeddingsMerge, TextOnlyPromptCopiesTheTextEmbeddings) {
    const std::vector<int64_t> ids{TEXT_ID, TEXT_ID, TEXT_ID, TEXT_ID};
    const auto text_embeds = make_text_embeds(ids.size(), 1);
    for (const auto& empty : {std::vector<ov::Tensor>{}, make_embeds(IMAGE_BASE, {0})}) {
        const auto merged =
            merge_text_and_video_image_embeddings(make_ids(ids, 1), text_embeds, empty, empty, IMAGE_ID, VIDEO_ID);
        EXPECT_EQ(to_vector(merged), to_vector(text_embeds));
        EXPECT_NE(merged.data(), text_embeds.data());
    }
}

// The rows are consumed in the flat order of the batch, as in the loop over batch and sequence it replaced.
TEST(VlmEmbeddingsMerge, BatchIsMergedInFlatOrder) {
    const std::vector<int64_t> ids{TEXT_ID, IMAGE_ID, TEXT_ID, VIDEO_ID, IMAGE_ID, TEXT_ID, VIDEO_ID, TEXT_ID};
    const auto merged = merge(ids, make_embeds(IMAGE_BASE, {1, 1}), make_embeds(VIDEO_BASE, {2}), 2);
    EXPECT_EQ(merged.get_shape(), (ov::Shape{2, 4, HIDDEN}));
    EXPECT_EQ(to_vector(merged), expected_merge(ids));
}

// Qwen2-VL and Qwen3-VL pass one tensor per modality; it must give the same result as a list of tensors.
TEST(VlmEmbeddingsMerge, TensorOverloadMatchesListOverload) {
    const std::vector<int64_t> ids{IMAGE_ID, TEXT_ID, IMAGE_ID, IMAGE_ID, VIDEO_ID, TEXT_ID, VIDEO_ID};
    const auto image_embeds = make_embeds(IMAGE_BASE, {1, 2});
    const auto video_embeds = make_embeds(VIDEO_BASE, {2});
    const auto from_tensors = merge_text_and_video_image_embeddings(make_ids(ids, 1),
                                                                    make_text_embeds(ids.size(), 1),
                                                                    concatenate(image_embeds),
                                                                    concatenate(video_embeds),
                                                                    IMAGE_ID,
                                                                    VIDEO_ID);
    EXPECT_EQ(to_vector(from_tensors), to_vector(merge(ids, image_embeds, video_embeds)));
    EXPECT_EQ(to_vector(from_tensors), expected_merge(ids));

    const auto no_vision = ov::Tensor{ov::element::f32, {0, HIDDEN}};
    const std::vector<int64_t> text_ids{TEXT_ID, TEXT_ID};
    const auto text_only = merge_text_and_video_image_embeddings(make_ids(text_ids, 1),
                                                                 make_text_embeds(text_ids.size(), 1),
                                                                 no_vision,
                                                                 no_vision,
                                                                 IMAGE_ID,
                                                                 VIDEO_ID);
    EXPECT_EQ(to_vector(text_only), expected_merge(text_ids));
}

// If both pad ids are equal, the tokens belong to the video, as in the loop this merge replaces; the counts follow the
// same rule.
TEST(VlmEmbeddingsMerge, VideoTakesTheTokensWhenBothPadIdsAreEqual) {
    const std::vector<int64_t> ids{TEXT_ID, VIDEO_ID, VIDEO_ID, TEXT_ID};
    const auto merged = merge_text_and_video_image_embeddings(make_ids(ids, 1),
                                                              make_text_embeds(ids.size(), 1),
                                                              std::vector<ov::Tensor>{},
                                                              make_embeds(VIDEO_BASE, {2}),
                                                              VIDEO_ID,
                                                              VIDEO_ID);
    EXPECT_EQ(to_vector(merged), expected_merge(ids));
}

// The outputs come from a pool that reuses a freed block: an output that is still referenced keeps its rows while other
// merges run, and a reused block holds no stale rows.
TEST(VlmEmbeddingsMerge, OutputBufferIsReusedOnlyAfterItsTensorIsDestroyed) {
    const std::vector<int64_t> kept_ids{TEXT_ID, IMAGE_ID, IMAGE_ID, TEXT_ID, VIDEO_ID, TEXT_ID, TEXT_ID, IMAGE_ID};
    const auto merge_kept_ids = [&] {
        return merge(kept_ids, make_embeds(IMAGE_BASE, {3}), make_embeds(VIDEO_BASE, {1}));
    };
    const auto kept = merge_kept_ids();

    // An output of the same size takes the block of the one that was just destroyed (a temporary here), which no other
    // allocation can take in the meantime.
    const float* freed_block = merge_kept_ids().data<const float>();
    const std::vector<float> same_size(kept_ids.size() * HIDDEN);
    EXPECT_NE(same_size.data(), freed_block);
    EXPECT_EQ(merge_kept_ids().data<const float>(), freed_block);

    for (size_t round = 0; round < 6; ++round) {
        SCOPED_TRACE("round " + std::to_string(round));
        // From the 2nd round on this merge can reuse the block of the previous round's output.
        const size_t image_rows = round % 2 == 0 ? 1 : 0;
        const size_t video_rows = 1 - image_rows;
        std::vector<int64_t> ids(4 + 3 * (round % 3), TEXT_ID);
        ids.front() = image_rows == 1 ? IMAGE_ID : VIDEO_ID;
        const auto merged = merge(ids, make_embeds(IMAGE_BASE, {image_rows}), make_embeds(VIDEO_BASE, {video_rows}));
        EXPECT_NE(merged.data(), kept.data());
        EXPECT_EQ(to_vector(merged), expected_merge(ids));
    }
    EXPECT_EQ(to_vector(kept), expected_merge(kept_ids));
}

// The counts are compared before the first row is copied, so too few embeddings are an error and not a read past
// the last embedding.
TEST(VlmEmbeddingsMerge, EmbeddingCountThatDiffersFromPadTokensIsRejected) {
    const auto merge_with =
        [](const size_t image_pads, const size_t image_rows, const size_t video_pads, const size_t video_rows) {
            std::vector<int64_t> ids{TEXT_ID};
            ids.insert(ids.end(), image_pads, IMAGE_ID);
            ids.insert(ids.end(), video_pads, VIDEO_ID);
            return [=] {
                merge(ids, make_embeds(IMAGE_BASE, {image_rows}), make_embeds(VIDEO_BASE, {video_rows}));
            };
        };
    using testing::HasSubstr;
    using testing::ThrowsMessage;
    EXPECT_THAT(merge_with(3, 2, 0, 0),
                ThrowsMessage<ov::Exception>(
                    HasSubstr("Image embeddings count (2) does not match image pad tokens in prompt (3)")));
    EXPECT_THAT(merge_with(1, 2, 0, 0),
                ThrowsMessage<ov::Exception>(
                    HasSubstr("Image embeddings count (2) does not match image pad tokens in prompt (1)")));
    EXPECT_THAT(merge_with(0, 0, 2, 1),
                ThrowsMessage<ov::Exception>(
                    HasSubstr("Video embeddings count (1) does not match video pad tokens in prompt (2)")));
    EXPECT_THAT(merge_with(0, 0, 1, 3),
                ThrowsMessage<ov::Exception>(
                    HasSubstr("Video embeddings count (3) does not match video pad tokens in prompt (1)")));
}

TEST(VlmEmbeddingsMerge, EmbeddingsOfAnotherWidthAreRejected) {
    const std::vector<int64_t> ids{IMAGE_ID, IMAGE_ID};
    using testing::HasSubstr;
    using testing::ThrowsMessage;
    EXPECT_THAT(
        [&] {
            merge(ids, make_embeds(IMAGE_BASE, {2}, HIDDEN + 1), {});
        },
        ThrowsMessage<ov::Exception>(HasSubstr("does not match hidden size 3")));
    // A [1, rows, hidden] tensor has one row for the merge, not `rows`.
    ov::Tensor three_dimensional{ov::element::f32, {1, 2, HIDDEN}};
    EXPECT_THAT(
        [&] {
            merge(ids, {three_dimensional}, {});
        },
        ThrowsMessage<ov::Exception>(HasSubstr("does not match hidden size 3")));
}
