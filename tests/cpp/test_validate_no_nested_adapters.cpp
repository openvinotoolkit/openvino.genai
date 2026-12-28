// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include "lora/helper.hpp"

using ov::genai::validate_no_nested_adapters;

namespace {

const ov::AnyMap ADAPTERS{ov::genai::adapters(ov::genai::AdapterConfig{})};

}  // namespace

TEST(ValidateNoNestedAdapters, AcceptsTopLevelAdapters) {
    EXPECT_NO_THROW(validate_no_nested_adapters(ADAPTERS));
}

TEST(ValidateNoNestedAdapters, RejectsSuffixedDeviceProperties) {
    const ov::AnyMap properties{ov::device::properties("GPU", ADAPTERS)};
    ASSERT_EQ(properties.begin()->first, "DEVICE_PROPERTIES_GPU");
    EXPECT_THROW(validate_no_nested_adapters(properties), ov::Exception);
}

TEST(ValidateNoNestedAdapters, RejectsSuffixedDevicePropertiesInModelRole) {
    const ov::AnyMap properties{
        {"MODEL_PROPERTIES", ov::AnyMap{{"vision_embeddings_merger", ov::AnyMap{ov::device::properties("GPU", ADAPTERS)}}}}};
    EXPECT_THROW(validate_no_nested_adapters(properties), ov::Exception);
}
