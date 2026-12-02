// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <ostream>
#include <string>
#include <tuple>

#include "extra_input_test_utils.hpp"

using namespace ov::genai;
using namespace extra_input_test;

namespace {

constexpr size_t LAYERS = 2;
constexpr size_t HIDDEN = EXTRA_INPUTS_HIDDEN_SIZE;
constexpr uint64_t VISION_ID = 1;
constexpr uint64_t TEXT_ID = 2;
constexpr size_t TEXT_LEN = 2;
const std::vector<bool> VISION_MASK{true, false, true};
constexpr size_t VISION_TOKENS = 2;

template <typename TValue>
std::vector<TValue> concat(std::vector<TValue> first, const std::vector<TValue>& second) {
    first.insert(first.end(), second.begin(), second.end());
    return first;
}

ov::Tensor make_mask_tensor(const std::vector<bool>& mask) {
    ov::Tensor tensor(ov::element::boolean, {1, mask.size()});
    std::copy(mask.begin(), mask.end(), tensor.data<bool>());
    return tensor;
}

// Deepstack rows of a group are request_id * 100 + flat index over [layers, vision_tokens, HIDDEN].
ov::Tensor make_deepstack_rows(uint64_t request_id, size_t layers, size_t vision_tokens) {
    ov::Tensor rows(ov::element::f32, {layers, vision_tokens, HIDDEN});
    std::iota(rows.data<float>(), rows.data<float>() + rows.get_size(), static_cast<float>(request_id * 100));
    return rows;
}

// Expected embeds of one group: per layer, its vision rows once per running sequence.
std::vector<float> expected_embeds(uint64_t request_id, size_t vision_tokens, size_t num_sequences) {
    std::vector<float> values;
    for (size_t layer = 0; layer < LAYERS; ++layer) {
        std::vector<float> rows(vision_tokens * HIDDEN);
        std::iota(rows.begin(), rows.end(), static_cast<float>(request_id * 100 + layer * vision_tokens * HIDDEN));
        for (size_t sequence = 0; sequence < num_sequences; ++sequence) {
            values.insert(values.end(), rows.begin(), rows.end());
        }
    }
    return values;
}

void schedule_prompt(const SequenceGroup::Ptr& group) {
    group->schedule_tokens(group->get_prompt_len());
}

class TestDeepstackFiller : public ExtraInputRunnerTest {
protected:
    SequenceGroup::Ptr make_vision_group(uint64_t request_id, size_t layers = LAYERS) {
        return make_embeddings_group(
            request_id,
            VISION_MASK.size(),
            {{"deepstack_visual_embeds", make_deepstack_rows(request_id, layers, VISION_TOKENS)},
             {"visual_pos_masks", make_mask_tensor(VISION_MASK)}});
    }

    // Real Qwen3-VL text turns carry a zero [L, 1, H] tensor and an all-false mask.
    SequenceGroup::Ptr make_carrying_text_group(uint64_t request_id, size_t prompt_len) {
        ov::Tensor embeds(ov::element::f32, {LAYERS, 1, HIDDEN});
        std::fill_n(embeds.data<float>(), embeds.get_size(), 0.0f);
        return make_embeddings_group(request_id,
                                     prompt_len,
                                     {{"deepstack_visual_embeds", embeds},
                                      {"visual_pos_masks", make_mask_tensor(std::vector<bool>(prompt_len, false))}});
    }

    void forward(const std::vector<SequenceGroup::Ptr>& groups) {
        m_runner.forward(groups, make_scheduler_output(groups));
    }

    void prefill_alone(const SequenceGroup::Ptr& group) {
        schedule_prompt(group);
        forward({group});
    }

    // Moves a group past its prompt and schedules one generated token per running sequence: token, token + 1, ...
    void decode_next(const SequenceGroup::Ptr& group, int64_t token) {
        group->finish_iteration();
        group->schedule_tokens(1);
        for (const auto& sequence : group->get_running_sequences()) {
            append_generated_token(m_runner, group, sequence, token++);
        }
    }

    ov::Shape embeds_shape() {
        return m_runner.get_infer_request().get_tensor("deepstack_visual_embeds").get_shape();
    }

    std::vector<float> embeds() {
        return request_values<float>(m_runner, "deepstack_visual_embeds");
    }

    std::vector<char> mask() {
        const auto values = request_values<bool>(m_runner, "visual_pos_masks");
        return std::vector<char>(values.begin(), values.end());
    }
};

struct MixedBatchCase {
    bool vision_first;
    bool vision_decoding;
};

class TestDeepstackFillerMixedBatch : public TestDeepstackFiller, public testing::WithParamInterface<MixedBatchCase> {};

enum class PartialExtras { mask_only, tensor_only };

class TestDeepstackFillerPartialExtras : public TestDeepstackFiller, public testing::WithParamInterface<PartialExtras> {
protected:
    // Non-zero extras, so a group that wrongly carries would leak them into the output.
    SequenceGroup::Ptr make_partial_text_group() {
        if (GetParam() == PartialExtras::mask_only) {
            return make_embeddings_group(TEXT_ID,
                                         TEXT_LEN,
                                         {{"visual_pos_masks", make_mask_tensor(std::vector<bool>(TEXT_LEN, true))}});
        }
        ov::Tensor embeds(ov::element::f32, {LAYERS, 1, HIDDEN});
        std::fill_n(embeds.data<float>(), embeds.get_size(), 1.0f);
        return make_embeddings_group(TEXT_ID, TEXT_LEN, {{"deepstack_visual_embeds", embeds}});
    }
};

}  // namespace

TEST_P(TestDeepstackFillerMixedBatch, text_group_without_extras_gets_false_mask_and_no_rows) {
    const bool vision_decoding = GetParam().vision_decoding;
    const auto vision = make_vision_group(VISION_ID);
    const auto text = make_embeddings_group(TEXT_ID, TEXT_LEN, {});
    if (vision_decoding) {
        // A batch of the vision group alone works on any filler, so only the mixed decode step is under test.
        prefill_alone(vision);
        decode_next(vision, 7);
    } else {
        schedule_prompt(vision);
    }
    schedule_prompt(text);
    const std::vector<SequenceGroup::Ptr> groups = GetParam().vision_first
                                                       ? std::vector<SequenceGroup::Ptr>{vision, text}
                                                       : std::vector<SequenceGroup::Ptr>{text, vision};

    ASSERT_NO_THROW(forward(groups));

    const std::vector<char> text_rows(TEXT_LEN, 0);
    const std::vector<char> vision_rows = vision_decoding ? std::vector<char>{0} : std::vector<char>{1, 0, 1};
    EXPECT_EQ(mask(), GetParam().vision_first ? concat(vision_rows, text_rows) : concat(text_rows, vision_rows));
    if (vision_decoding) {
        EXPECT_EQ(embeds_shape(), (ov::Shape{LAYERS, 1, HIDDEN}));
        EXPECT_EQ(embeds(), std::vector<float>(LAYERS * HIDDEN, 0.0f));
    } else {
        EXPECT_EQ(embeds_shape(), (ov::Shape{LAYERS, VISION_TOKENS, HIDDEN}));
        EXPECT_EQ(embeds(), expected_embeds(VISION_ID, VISION_TOKENS, 1));
    }
}

INSTANTIATE_TEST_SUITE_P(TestDeepstackFiller,
                         TestDeepstackFillerMixedBatch,
                         testing::Values(MixedBatchCase{false, false},
                                         MixedBatchCase{false, true},
                                         MixedBatchCase{true, false},
                                         MixedBatchCase{true, true}),
                         [](const testing::TestParamInfo<MixedBatchCase>& info) {
                             return std::string(info.param.vision_first ? "vision_first" : "text_first") +
                                    (info.param.vision_decoding ? "_vision_decoding" : "_vision_prefill");
                         });

TEST_P(TestDeepstackFillerPartialExtras, text_group_with_partial_extras_does_not_carry) {
    const auto text = make_partial_text_group();
    const auto vision = make_vision_group(VISION_ID);
    schedule_prompt(text);
    schedule_prompt(vision);

    ASSERT_NO_THROW(forward({text, vision}));

    EXPECT_EQ(mask(), concat(std::vector<char>{0, 0}, std::vector<char>{1, 0, 1}));
    EXPECT_EQ(embeds_shape(), (ov::Shape{LAYERS, VISION_TOKENS, HIDDEN}));
    EXPECT_EQ(embeds(), expected_embeds(VISION_ID, VISION_TOKENS, 1));
}

INSTANTIATE_TEST_SUITE_P(TestDeepstackFiller,
                         TestDeepstackFillerPartialExtras,
                         testing::Values(PartialExtras::mask_only, PartialExtras::tensor_only),
                         [](const testing::TestParamInfo<PartialExtras>& info) {
                             return std::string(info.param == PartialExtras::mask_only ? "mask_only" : "tensor_only");
                         });

TEST_F(TestDeepstackFiller, vision_text_vision_batch_keeps_each_group_rows) {
    const auto first = make_vision_group(1);
    const auto text = make_embeddings_group(TEXT_ID, TEXT_LEN, {});
    const auto last = make_vision_group(3);
    schedule_prompt(first);
    schedule_prompt(text);
    schedule_prompt(last);

    ASSERT_NO_THROW(forward({first, text, last}));

    // Layer-major: each layer holds the rows of group 1, then the rows of group 3.
    std::vector<float> expected;
    for (size_t layer = 0; layer < LAYERS; ++layer) {
        for (const uint64_t request_id : {1, 3}) {
            for (size_t i = 0; i < VISION_TOKENS * HIDDEN; ++i) {
                expected.push_back(static_cast<float>(request_id * 100 + layer * VISION_TOKENS * HIDDEN + i));
            }
        }
    }
    EXPECT_EQ(embeds_shape(), (ov::Shape{LAYERS, 2 * VISION_TOKENS, HIDDEN}));
    EXPECT_EQ(embeds(), expected);
    EXPECT_EQ(mask(), (std::vector<char>{1, 0, 1, 0, 0, 1, 0, 1}));
}

TEST_F(TestDeepstackFiller, decoding_beams_of_zero_deepstack_text_group_add_only_false_mask_rows) {
    const auto text = make_carrying_text_group(TEXT_ID, TEXT_LEN);
    prefill_alone(text);
    text->fork_sequence(text->get_running_sequences()[0]);
    ASSERT_EQ(text->num_running_seqs(), 2u);
    decode_next(text, 7);
    const auto vision = make_vision_group(VISION_ID);
    schedule_prompt(vision);

    forward({text, vision});

    EXPECT_EQ(embeds_shape(), (ov::Shape{LAYERS, VISION_TOKENS, HIDDEN}));
    EXPECT_EQ(embeds(), expected_embeds(VISION_ID, VISION_TOKENS, 1));
    EXPECT_EQ(mask(), (std::vector<char>{0, 0, 1, 0, 1}));
}

TEST_F(TestDeepstackFiller, generation_only_batch_overwrites_stale_rows_with_zeros) {
    const auto text = make_embeddings_group(TEXT_ID, TEXT_LEN, {});
    const auto vision = make_vision_group(VISION_ID);
    prefill_alone(text);
    prefill_alone(vision);
    // The vision prompt leaves non-zero rows and true mask positions in the request buffers.
    ASSERT_EQ(embeds(), expected_embeds(VISION_ID, VISION_TOKENS, 1));
    ASSERT_EQ(mask(), (std::vector<char>{1, 0, 1}));
    decode_next(text, 7);
    decode_next(vision, 9);

    ASSERT_NO_THROW(forward({text, vision}));

    EXPECT_EQ(embeds_shape(), (ov::Shape{LAYERS, 1, HIDDEN}));
    EXPECT_EQ(embeds(), std::vector<float>(LAYERS * HIDDEN, 0.0f));
    EXPECT_EQ(mask(), (std::vector<char>{0, 0}));
}

TEST_F(TestDeepstackFiller, vision_group_beams_repeat_rows_sequence_major) {
    const auto vision = make_vision_group(VISION_ID);
    vision->fork_sequence(vision->get_running_sequences()[0]);

    prefill_alone(vision);

    EXPECT_EQ(embeds_shape(), (ov::Shape{LAYERS, 2 * VISION_TOKENS, HIDDEN}));
    EXPECT_EQ(embeds(), expected_embeds(VISION_ID, VISION_TOKENS, 2));
    EXPECT_EQ(mask(), (std::vector<char>{1, 0, 1, 1, 0, 1}));
}

TEST_F(TestDeepstackFiller, carrying_groups_with_different_layer_counts_throw) {
    const auto first = make_vision_group(1, LAYERS);
    const auto second = make_vision_group(2, LAYERS + 1);
    schedule_prompt(first);
    schedule_prompt(second);

    const auto forward_both = [&] {
        forward({first, second});
    };
    EXPECT_THAT(forward_both,
                testing::ThrowsMessage<ov::Exception>(testing::HasSubstr("Inconsistent number of deepstack layers")));
}

// A u8 mask is a likely slip for a mask built in numpy, and the deepstack filler reads the mask as bool.
TEST_F(TestDeepstackFiller, non_boolean_mask_rejected_by_group_constructor) {
    ov::Tensor mask(ov::element::u8, {1, VISION_MASK.size()});
    std::copy(VISION_MASK.begin(), VISION_MASK.end(), mask.data<uint8_t>());
    const ov::Tensor embeds = make_deepstack_rows(VISION_ID, LAYERS, VISION_TOKENS);

    const auto make_group = [&] {
        std::ignore = make_embeddings_group(VISION_ID,
                                            VISION_MASK.size(),
                                            {{"deepstack_visual_embeds", embeds}, {"visual_pos_masks", mask}});
    };
    EXPECT_THAT(make_group,
                testing::ThrowsMessage<ov::Exception>(
                    testing::HasSubstr("visual_pos_masks must have element type boolean")));
}

namespace {

struct MaskRowsMismatchCase {
    std::string label;
    std::vector<bool> mask;
    size_t rows;
    std::string message;
};

void PrintTo(const MaskRowsMismatchCase& test_case, std::ostream* os) {
    *os << test_case.label;
}

}  // namespace

// The filler copies one row per marked position, so any other count would read past or misalign the rows.
class TestDeepstackFillerMaskRowsMismatch : public TestDeepstackFiller,
                                            public testing::WithParamInterface<MaskRowsMismatchCase> {};

TEST_P(TestDeepstackFillerMaskRowsMismatch, carrying_group_throws) {
    const auto group = make_embeddings_group(
        VISION_ID,
        VISION_MASK.size(),
        {{"deepstack_visual_embeds", make_deepstack_rows(VISION_ID, LAYERS, GetParam().rows)},
         {"visual_pos_masks", make_mask_tensor(GetParam().mask)}});
    schedule_prompt(group);

    const auto forward_group = [&] {
        forward({group});
    };
    EXPECT_THAT(forward_group, testing::ThrowsMessage<ov::Exception>(testing::HasSubstr(GetParam().message)));
}

INSTANTIATE_TEST_SUITE_P(
    TestDeepstackFiller,
    TestDeepstackFillerMaskRowsMismatch,
    testing::Values(
        MaskRowsMismatchCase{"more_positions_than_rows",
                             {true, true, true},
                             2,
                             "deepstack_visual_embeds has 2 rows but visual_pos_masks marks 3 vision positions"},
        MaskRowsMismatchCase{"fewer_positions_than_rows",
                             {true, false, false},
                             2,
                             "deepstack_visual_embeds has 2 rows but visual_pos_masks marks 1 vision positions"},
        MaskRowsMismatchCase{"no_positions_with_two_rows",
                             {false, false, false},
                             2,
                             "deepstack_visual_embeds has 2 rows but visual_pos_masks marks 0 vision positions"},
        MaskRowsMismatchCase{"placeholder_rows_with_marked_positions",
                             {true, true, true},
                             1,
                             "deepstack_visual_embeds has 1 rows but visual_pos_masks marks 3 vision positions"},
        MaskRowsMismatchCase{"mask_shorter_than_prompt",
                             {true, false},
                             1,
                             "visual_pos_masks has 2 elements, fewer than the prompt length 3"}),
    [](const testing::TestParamInfo<MaskRowsMismatchCase>& info) {
        return info.param.label;
    });

// The zero [L, 1, H] placeholder of a text turn marks no positions and must still be accepted.
TEST_F(TestDeepstackFiller, zero_placeholder_with_all_false_mask_is_accepted) {
    const auto text = make_carrying_text_group(TEXT_ID, TEXT_LEN);
    schedule_prompt(text);

    ASSERT_NO_THROW(forward({text}));

    EXPECT_EQ(embeds_shape(), (ov::Shape{LAYERS, 1, HIDDEN}));
    EXPECT_EQ(embeds(), std::vector<float>(LAYERS * HIDDEN, 0.0f));
    EXPECT_EQ(mask(), std::vector<char>(TEXT_LEN, 0));
}

namespace {

struct DeepstackTensorCase {
    std::string label;
    ov::element::Type element_type;
    ov::Shape shape;
};

void PrintTo(const DeepstackTensorCase& test_case, std::ostream* os) {
    *os << test_case.label;
}

ov::Tensor make_zero_tensor(const DeepstackTensorCase& test_case) {
    ov::Tensor tensor(test_case.element_type, test_case.shape);
    std::memset(tensor.data(), 0, tensor.get_byte_size());
    return tensor;
}

std::string deepstack_case_name(const testing::TestParamInfo<DeepstackTensorCase>& info) {
    return info.param.label;
}

}  // namespace

class TestDeepstackFillerAcceptedShape : public testing::TestWithParam<DeepstackTensorCase> {};

TEST_P(TestDeepstackFillerAcceptedShape, group_keeps_deepstack_tensor) {
    const auto group = make_embeddings_group(VISION_ID,
                                             VISION_MASK.size(),
                                             {{"deepstack_visual_embeds", make_zero_tensor(GetParam())},
                                              {"visual_pos_masks", make_mask_tensor(VISION_MASK)}});

    EXPECT_EQ(group->get_lm_extra_input("deepstack_visual_embeds").get_shape(), GetParam().shape);
}

INSTANTIATE_TEST_SUITE_P(
    TestDeepstackFiller,
    TestDeepstackFillerAcceptedShape,
    testing::Values(DeepstackTensorCase{"vision_rows", ov::element::f32, {LAYERS, VISION_TOKENS, HIDDEN}},
                    DeepstackTensorCase{"zero_placeholder", ov::element::f32, {LAYERS, 1, HIDDEN}}),
    deepstack_case_name);

// The filler copies get_hidden_size() floats per row, so any other layout would read past the tensor.
class TestDeepstackFillerRejectedTensor : public testing::TestWithParam<DeepstackTensorCase> {};

TEST_P(TestDeepstackFillerRejectedTensor, group_constructor_rejects_tensor) {
    const ov::Tensor embeds = make_zero_tensor(GetParam());
    const auto make_group = [&embeds] {
        std::ignore = make_embeddings_group(
            VISION_ID,
            VISION_MASK.size(),
            {{"deepstack_visual_embeds", embeds}, {"visual_pos_masks", make_mask_tensor(VISION_MASK)}});
    };
    EXPECT_THAT(make_group, testing::ThrowsMessage<ov::Exception>(testing::HasSubstr("deepstack_visual_embeds")));
}

INSTANTIATE_TEST_SUITE_P(
    TestDeepstackFiller,
    TestDeepstackFillerRejectedTensor,
    testing::Values(DeepstackTensorCase{"rank_2", ov::element::f32, {LAYERS * VISION_TOKENS, HIDDEN}},
                    DeepstackTensorCase{"rank_4", ov::element::f32, {1, LAYERS, VISION_TOKENS, HIDDEN}},
                    DeepstackTensorCase{"wider_rows", ov::element::f32, {LAYERS, VISION_TOKENS, HIDDEN + 1}},
                    DeepstackTensorCase{"f16", ov::element::f16, {LAYERS, VISION_TOKENS, HIDDEN}}),
    deepstack_case_name);
