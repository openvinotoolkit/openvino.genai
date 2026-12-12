// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <filesystem>

#include "continuous_batching/cache/offload_plan.hpp"
#include "openvino/core/except.hpp"

using namespace ov::genai;

TEST(TestOffloadPlan, ConfigRejectsACapacityThatOverflowsTheByteCount) {
    CacheOffloadConfig config;
    config.kv_cache_dir = std::filesystem::temp_directory_path().string();
    config.ssd_cache_capacity_gb = CacheOffloadConfig::MAX_CAPACITY_GB;
    EXPECT_NO_THROW(config.validate());
    config.ssd_cache_capacity_gb = CacheOffloadConfig::MAX_CAPACITY_GB * 2;
    EXPECT_THROW(config.validate(), ov::Exception);
}

TEST(TestOffloadPlan, ResolveConvertsTheBudgetToBytesAndLeavesTheConfigAlone) {
    CacheOffloadConfig config;
    config.ssd_cache_capacity_gb = 1.0 / 1024;  // 1 MiB
    config.kv_cache_dir = std::filesystem::temp_directory_path().string();
    config.write_policy = CacheOffloadWritePolicy::WRITE_THROUGH;
    const CacheOffloadConfig before = config;

    const OffloadSettings settings = resolve_offload_settings(config);
    EXPECT_EQ(settings.capacity_bytes, 1024u * 1024u);
    EXPECT_EQ(settings.kv_cache_dir, config.kv_cache_dir);
    EXPECT_TRUE(settings.store_completed_blocks);

    EXPECT_TRUE(config == before);
}
