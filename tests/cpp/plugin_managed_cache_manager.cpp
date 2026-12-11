// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "continuous_batching/cache/plugin_managed_cache_manager.hpp"

#include <gtest/gtest.h>

#include <map>

namespace {

using namespace ov::genai;

ov::CacheGroupInfo group_of(ov::CacheKind kind) {
    ov::CacheGroupInfo group;
    group.kind = kind;
    return group;
}

// A hybrid model's groups back the KV and the linear attention cache, in whatever order the plugin reports them.
TEST(TestPluginManagedCache, EachGroupBacksTheCacheTypeOfItsKind) {
    const auto types = map_plugin_managed_groups(
        {group_of(ov::CacheKind::LINEAR_ATTENTION_STATE), group_of(ov::CacheKind::KEY_VALUE)});
    const std::map<CacheType, size_t> expected{{CacheType::KV_CACHE, 1}, {CacheType::LINEAR_ATTENTION_CACHE, 0}};
    EXPECT_EQ(types, expected);
}

TEST(TestPluginManagedCache, KeyValueGroupAloneBacksOnlyTheKVCache) {
    const auto types = map_plugin_managed_groups({group_of(ov::CacheKind::KEY_VALUE)});
    const std::map<CacheType, size_t> expected{{CacheType::KV_CACHE, 0}};
    EXPECT_EQ(types, expected);
}

// A cache type has one block pool, so one group at most can back it.
TEST(TestPluginManagedCache, TwoGroupsOfOneKindAreRejected) {
    EXPECT_THROW(map_plugin_managed_groups({group_of(ov::CacheKind::KEY_VALUE), group_of(ov::CacheKind::KEY_VALUE)}),
                 ov::Exception);
}

}  // namespace
