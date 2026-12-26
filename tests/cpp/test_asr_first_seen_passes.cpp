// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <vector>

#include "automatic_speech_recognition/models/qwen3-asr/first_seen_passes.hpp"

using ov::genai::assign_first_seen_passes;

namespace {

std::vector<size_t> first_seen_of(const std::string& text, size_t pass) {
    return std::vector<size_t>(text.size(), pass);
}

}  // namespace

TEST(ASRFirstSeenPasses, FirstTailIsFirstSeenInTheCurrentPass) {
    EXPECT_EQ(assign_first_seen_passes("", {}, "abc", 3), first_seen_of("abc", 3));
}

TEST(ASRFirstSeenPasses, UnchangedTailKeepsItsFirstSeenPassAndNewTextIsFirstSeenNow) {
    // "ab" first seen in pass 2, then the next pass kept it and added "cd".
    const std::vector<size_t> previous = first_seen_of("ab", 2);
    EXPECT_EQ(assign_first_seen_passes("ab", previous, "abcd", 3), (std::vector<size_t>{2, 2, 3, 3}));
}

TEST(ASRFirstSeenPasses, RepeatedTailKeepsTheFirstSeenPass) {
    const std::vector<size_t> previous = {2, 2, 3, 3};
    EXPECT_EQ(assign_first_seen_passes("abcd", previous, "abcd", 4), previous);
}

TEST(ASRFirstSeenPasses, TextAfterTheFirstDifferenceIsFirstSeenNow) {
    const std::vector<size_t> previous = {1, 1, 2, 2};
    EXPECT_EQ(assign_first_seen_passes("abXY", previous, "abcd", 5), (std::vector<size_t>{1, 1, 5, 5}));
}

TEST(ASRFirstSeenPasses, ShorterTailKeepsTheSurvivingPrefix) {
    const std::vector<size_t> previous = {1, 1, 2, 2};
    EXPECT_EQ(assign_first_seen_passes("abcd", previous, "ab", 5), (std::vector<size_t>{1, 1}));
}

TEST(ASRFirstSeenPasses, CompletelyDifferentTailIsFirstSeenNow) {
    EXPECT_EQ(assign_first_seen_passes("abc", first_seen_of("abc", 1), "xyz", 4), first_seen_of("xyz", 4));
}

TEST(ASRFirstSeenPasses, NeverSplitsAMultiByteCharacter) {
    const std::string one = "\xE4\xB8\x80";    // U+4E00
    const std::string two = "\xE4\xBA\x8C";    // U+4E8C, shares its first byte with U+4E09
    const std::string three = "\xE4\xB8\x89";  // U+4E09, shares its first two bytes with U+4E00

    // The difference starts inside the second character, so that whole character is first seen in the new pass.
    const std::string previous_text = one + two;
    const std::string text = one + three;
    const std::vector<size_t> first_seen =
        assign_first_seen_passes(previous_text, first_seen_of(previous_text, 1), text, 2);
    ASSERT_EQ(first_seen.size(), text.size());
    for (size_t i = 0; i < 3; ++i) {
        EXPECT_EQ(first_seen[i], 1u);
    }
    for (size_t i = 3; i < 6; ++i) {
        EXPECT_EQ(first_seen[i], 2u);
    }

    // The difference is in the last byte of the first character, so that whole character is first seen in the new
    // pass.
    EXPECT_EQ(assign_first_seen_passes(one, first_seen_of(one, 1), three, 2), first_seen_of(three, 2));
}

TEST(ASRFirstSeenPasses, MismatchedFirstSeenCountThrows) {
    EXPECT_ANY_THROW(assign_first_seen_passes("abc", {1, 1}, "abc", 2));
}
