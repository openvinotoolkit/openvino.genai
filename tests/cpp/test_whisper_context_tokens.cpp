// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <numeric>

#include "whisper/context_tokens.hpp"

using namespace ov::genai;

namespace {

// Whisper models have 448 decoder positions, which leaves 223 tokens for the context.
constexpr size_t MAX_TARGET_POSITIONS = 448;
constexpr size_t MAX_CONTEXT_SIZE = 223;

std::vector<int64_t> make_tokens(size_t size, int64_t first) {
    std::vector<int64_t> tokens(size);
    std::iota(tokens.begin(), tokens.end(), first);
    return tokens;
}

}  // namespace

TEST(WhisperContextTokensTest, context_within_limit_is_not_changed) {
    WhisperContextTokens context{make_tokens(200, 0), make_tokens(23, 1000)};
    truncate_context_tokens(context, MAX_TARGET_POSITIONS);
    EXPECT_EQ(context.initial_prompt, make_tokens(200, 0));
    EXPECT_EQ(context.hotwords, make_tokens(23, 1000));
}

TEST(WhisperContextTokensTest, long_initial_prompt_keeps_last_tokens) {
    WhisperContextTokens context{make_tokens(500, 0), {}};
    truncate_context_tokens(context, MAX_TARGET_POSITIONS);
    EXPECT_EQ(context.initial_prompt, make_tokens(MAX_CONTEXT_SIZE, 500 - MAX_CONTEXT_SIZE));
}

TEST(WhisperContextTokensTest, initial_prompt_is_shortened_before_hotwords) {
    WhisperContextTokens context{make_tokens(200, 0), make_tokens(100, 1000)};
    truncate_context_tokens(context, MAX_TARGET_POSITIONS);
    EXPECT_EQ(context.initial_prompt, make_tokens(123, 77));
    EXPECT_EQ(context.hotwords, make_tokens(100, 1000));
}

TEST(WhisperContextTokensTest, long_hotwords_leave_no_room_for_initial_prompt) {
    WhisperContextTokens context{make_tokens(10, 0), make_tokens(300, 1000)};
    truncate_context_tokens(context, MAX_TARGET_POSITIONS);
    EXPECT_TRUE(context.initial_prompt.empty());
    EXPECT_EQ(context.hotwords, make_tokens(MAX_CONTEXT_SIZE, 1000 + 300 - MAX_CONTEXT_SIZE));
}
