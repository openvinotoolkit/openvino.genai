// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "continuous_batching/cache/store_registry.hpp"

#include <algorithm>
#include <cctype>
#include <memory>
#include <string>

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
    // Device caches are staged through host tensors, so anything the KV cache manager can copy a block out of works;
    // NPU keeps its cache outside of that manager and is therefore excluded.
    OPENVINO_ASSERT(device.find("CPU") != std::string::npos || device.find("GPU") != std::string::npos,
                    "KV cache offload is implemented for CPU and GPU, but the inference device is '", device, "'");
    const size_t block_bytes = layout.get_slot_size();
    OPENVINO_ASSERT(block_bytes > 0, "KV cache offload slot size must be greater than 0");
    const size_t capacity_blocks = static_cast<size_t>(config.capacity_bytes / block_bytes);
    GENAI_INFO("[KV_TRACE] kv_cache_store group='%s' capacity_blocks=%zu capacity_bytes=%llu",
               group.c_str(),
               capacity_blocks,
               static_cast<unsigned long long>(config.capacity_bytes));
    return std::make_unique<DefaultFileStore>(config.kv_cache_dir, file_stem_of(group), block_bytes, capacity_blocks);
}

}  // namespace ov::genai
