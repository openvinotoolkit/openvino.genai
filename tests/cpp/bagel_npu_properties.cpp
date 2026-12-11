// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include "bagel/npu/npu_config.hpp"

namespace {

const char* RMSNORM_PRECISION = "NPU_COMPILATION_MODE_PARAMS";
const char* RMSNORM_VALUE = "compute-layers-with-higher-precision=Power,ReduceMean";
const char* MAX_VARIANTS = "NPUW_BAGEL_MAX_LM_VARIANTS";

}  // namespace

// BAGEL's residual stream reaches ~1e4, so x^2 in an f16 RMSNorm overflows and corrupts the KV
// cache from the second layer on. The image pipelines have no NPU device to fall back to, so the
// fix has to be a default here rather than something every caller passes by hand.
TEST(TestBagelNpuProperties, defaults) {
    const ov::AnyMap properties = ov::genai::bagel::npu::compile_properties({});
    EXPECT_EQ(properties.at("NPU_USE_NPUW").as<std::string>(), "YES");
    EXPECT_EQ(properties.at("NPUW_BAGEL").as<std::string>(), "YES");
    EXPECT_EQ(properties.at(RMSNORM_PRECISION).as<std::string>(), RMSNORM_VALUE);
    EXPECT_EQ(properties.at(MAX_VARIANTS).as<std::string>(), "2");
}

TEST(TestBagelNpuProperties, caller_properties_win) {
    const ov::AnyMap properties = ov::genai::bagel::npu::compile_properties(
        {{"NPUW_BAGEL", "NO"},
         {RMSNORM_PRECISION, "compute-layers-with-higher-precision=Power"},
         {MAX_VARIANTS, "0"}});
    EXPECT_EQ(properties.at("NPUW_BAGEL").as<std::string>(), "NO");
    EXPECT_EQ(properties.at(RMSNORM_PRECISION).as<std::string>(), "compute-layers-with-higher-precision=Power");
    EXPECT_EQ(properties.at(MAX_VARIANTS).as<std::string>(), "0");
}
