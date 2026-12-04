// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <string>

#include "gguf_utils/gguf.hpp"

TEST(GGUFFormat, FormatsTypicalTensorNames) {
    EXPECT_EQ(format("blk.%d.attn_q.weight", 7), "blk.7.attn_q.weight");
}

TEST(GGUFFormat, HandlesOutputLongerThanLegacyBuffer) {
    const std::string expected = std::string(2000, 'x') + "42";
    const std::string actual = format(std::string(2000, 'x') + "%d", 42);
    EXPECT_EQ(actual.size(), 2002u);
    EXPECT_EQ(actual, expected);
}

TEST(GGUFFormat, HandlesLegacyBufferBoundaryLengths) {
    const std::string len_999(999, 'a');
    EXPECT_EQ(format("%s", len_999.c_str()), len_999);

    const std::string len_1000(1000, 'b');
    EXPECT_EQ(format("%s", len_1000.c_str()), len_1000);
}

TEST(GGUFFormat, HandlesEmptyAndEscapedPercent) {
    EXPECT_EQ(format(""), "");
    EXPECT_EQ(format("%%"), "%");
}
