// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "lm_extra_inputs/ngram_embeddings_filler.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <openvino/core/except.hpp>
#include <openvino/runtime/tensor.hpp>
#include <string>
#include <vector>

using namespace ov::genai;

namespace {

const std::vector<int64_t> PROMPT_NGRAM_HISTORY = {10, 11, 12, 13};
const TokenIds GENERATED_IDS = {20, 21, 22, 23, 24, 25};

struct FillNgramHistoryCase {
    std::string name;
    size_t generated_offset;
    std::vector<int64_t> expected;
};

class TestFillNgramHistory : public testing::TestWithParam<FillNgramHistoryCase> {
protected:
    ov::Tensor m_prompt_ngram_history{ov::element::i64, {PROMPT_NGRAM_HISTORY.size()}};
    std::vector<int64_t> m_dst = std::vector<int64_t>(PROMPT_NGRAM_HISTORY.size(), -1);

    void SetUp() override {
        std::copy(PROMPT_NGRAM_HISTORY.begin(), PROMPT_NGRAM_HISTORY.end(), m_prompt_ngram_history.data<int64_t>());
    }
};

TEST_P(TestFillNgramHistory, WindowMatchesPromptHistoryThenGeneratedIds) {
    const auto& test_case = GetParam();
    fill_ngram_history(m_prompt_ngram_history, GENERATED_IDS, test_case.generated_offset, m_dst.data());
    EXPECT_EQ(m_dst, test_case.expected);
}

// dst[i] = index < N ? prompt_history[index] : generated_ids[index - N], index = generated_offset + i, N = 4
INSTANTIATE_TEST_SUITE_P(TestFillNgramHistoryWindows,
                         TestFillNgramHistory,
                         testing::Values(FillNgramHistoryCase{"InsidePromptHistory", 0, {10, 11, 12, 13}},
                                         FillNgramHistoryCase{"CrossesIntoGeneratedIds", 2, {12, 13, 20, 21}},
                                         FillNgramHistoryCase{"InsideGeneratedIds", 5, {21, 22, 23, 24}}),
                         [](const testing::TestParamInfo<FillNgramHistoryCase>& info) {
                             return info.param.name;
                         });

class TestFillNgramHistoryElementType : public testing::TestWithParam<ov::element::Type> {};

TEST_P(TestFillNgramHistoryElementType, NonI64HistoryAsserts) {
    const ov::Tensor prompt_ngram_history(GetParam(), {PROMPT_NGRAM_HISTORY.size()});
    std::vector<int64_t> dst(PROMPT_NGRAM_HISTORY.size());
    EXPECT_THROW(fill_ngram_history(prompt_ngram_history, GENERATED_IDS, 0, dst.data()), ov::AssertFailure);
}

INSTANTIATE_TEST_SUITE_P(TestFillNgramHistoryNonI64,
                         TestFillNgramHistoryElementType,
                         testing::Values(ov::element::i32, ov::element::f32),
                         [](const testing::TestParamInfo<ov::element::Type>& info) {
                             return info.param.get_type_name();
                         });

}  // namespace
