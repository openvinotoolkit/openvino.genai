// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "continuous_batching/cache/kv_cache_disk_layout.hpp"
#include "continuous_batching/cache/kv_cache_store.hpp"
#include "continuous_batching/cache/offload_settings.hpp"

namespace ov::genai {

/**
 * @brief Opens the in-tree DefaultFileGroupStore configured by an OffloadSettings.
 *
 * @param group Names the store and its file within the directory of the store.
 */
std::unique_ptr<IKVCacheStore> open_kv_cache_store(const KVCacheDiskLayout& layout,
                                                   const OffloadSettings& config,
                                                   const std::string& device,
                                                   const std::string& group);

/// One cache group of a pipeline whose store is opened together with the others.
struct StoreGroupSpec {
    std::string name;      ///< "kv" / "la"
    std::string identity;  ///< model, device and cache layout of the group; the namespace of a store of all groups is made of it
    KVCacheDiskLayout layout;
    uint64_t capacity_bytes = 0;
};

/**
 * @brief Opens the stores of all cache groups of a pipeline together, in the directory of @p shared_namespace.
 */
std::unique_ptr<IGroupedKVCacheStore> open_grouped_kv_cache_store(const std::vector<StoreGroupSpec>& groups,
                                                                  const OffloadSettings& config,
                                                                  const std::string& device,
                                                                  const std::string& shared_namespace);

}  // namespace ov::genai
