// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "continuous_batching/cache/store_registry.hpp"

#include <algorithm>
#include <cctype>
#include <memory>
#include <vector>

#include "continuous_batching/cache/default_file_store.hpp"
#include "logger.hpp"

namespace ov::genai {

namespace {

std::string file_stem_of(const std::string& group) {
    std::string stem = group.substr(0, group.find(':'));
    std::replace_if(stem.begin(), stem.end(), [](char c) { return !std::isalnum(static_cast<unsigned char>(c)) && c != '_'; }, '_');
    return stem.empty() ? "group" : stem;
}

}  // namespace

std::unique_ptr<IKVCacheStore> open_kv_cache_store(const KVCacheDiskLayout& layout,
                                                   const OffloadSettings& config,
                                                   const std::string& device,
                                                   const std::string& group) {
    // One group, so the group (kv / la, plus the model digest) is also the namespace of the store.
    return open_grouped_kv_cache_store({StoreGroupSpec{group, group, layout, config.capacity_bytes}}, config, device, group)->group(0);
}

std::unique_ptr<IGroupedKVCacheStore> open_grouped_kv_cache_store(const std::vector<StoreGroupSpec>& groups,
                                                                  const OffloadSettings& config,
                                                                  const std::string& device,
                                                                  const std::string& shared_namespace) {
    OPENVINO_ASSERT(!groups.empty(), "A grouped KV cache store needs at least one group");
    // Device caches are staged through host tensors, so anything the KV cache manager can copy a block out of works;
    // NPU keeps its cache outside of that manager and is therefore excluded.
    OPENVINO_ASSERT(device.find("CPU") != std::string::npos || device.find("GPU") != std::string::npos,
                    "KV cache offload is implemented for CPU and GPU, but the inference device is '", device, "'");
    std::vector<DefaultFileStore::Group> files;
    for (const StoreGroupSpec& group : groups) {
        const size_t block_bytes = group.layout.get_slot_size();
        OPENVINO_ASSERT(block_bytes > 0, "KV cache offload slot size must be greater than 0");
        const size_t capacity_blocks = static_cast<size_t>(group.capacity_bytes / block_bytes);
        GENAI_INFO("[KV_TRACE] kv_cache_store group='%s' capacity_blocks=%zu capacity_bytes=%llu",
                   group.name.c_str(),
                   capacity_blocks,
                   static_cast<unsigned long long>(group.capacity_bytes));
        files.push_back({file_stem_of(group.name), block_bytes, capacity_blocks});
    }
    return std::make_unique<DefaultFileStore>(config.kv_cache_dir, shared_namespace, files, config.persistent, config.reuse_ssd_cache);
}

}  // namespace ov::genai
