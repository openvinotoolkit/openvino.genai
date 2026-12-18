// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "continuous_batching/cache/cache_type.hpp"
#include "continuous_batching/cache/i_cache_manager.hpp"
#include "openvino/runtime/compiled_model.hpp"
#include "openvino/runtime/plugin_managed_cache.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov::genai {

/**
 * @brief The plugin-managed cache a compiled model offers (ov::plugin_managed_cache), or an empty facade when the
 *        pipeline has to allocate the caches itself.
 */
inline ov::PluginManagedCache find_plugin_managed_cache(const ov::CompiledModel& compiled_model) {
    const auto supported = compiled_model.get_property(ov::supported_properties);
    if (std::find(supported.begin(), supported.end(), ov::plugin_managed_cache.name()) == supported.end()) {
        return {};
    }
    return compiled_model.get_property(ov::plugin_managed_cache);
}

/// @return The cache type a plugin-managed group of @p kind stands in for.
inline CacheType to_cache_type(ov::CacheKind kind) {
    switch (kind) {
    case ov::CacheKind::KEY_VALUE:
        return CacheType::KV_CACHE;
    case ov::CacheKind::LINEAR_ATTENTION_STATE:
        return CacheType::LINEAR_ATTENTION_CACHE;
    }
    OPENVINO_THROW("Unsupported plugin-managed cache group kind ", static_cast<int>(kind));
}

/**
 * @return For each cache type a plugin-managed cache backs, the index of its group. A group is one block pool,
 *         so a cache type is backed by one group at most.
 */
inline std::map<CacheType, size_t> map_plugin_managed_groups(const std::vector<ov::CacheGroupInfo>& groups) {
    std::map<CacheType, size_t> types;
    for (size_t index = 0; index < groups.size(); ++index) {
        OPENVINO_ASSERT(types.emplace(to_cache_type(groups[index].kind), index).second,
                        "The plugin-managed cache has more than one group of kind ",
                        static_cast<int>(groups[index].kind));
    }
    return types;
}

/**
 * @brief One group of a plugin-managed cache, as the cache manager of the cache type it backs.
 *
 * A tensor-parallel model splits its caches by head across several devices, so they are neither one allocation
 * nor on one device and cannot be built through a single remote context. The plugin keeps the split to itself
 * and answers in model-level terms -- block sizes, shapes and free memory as if the model were not split -- so
 * the scheduler keeps seeing the caches it knows. Every operation addresses the group by its index.
 */
template <class CacheManagerInterface, ov::CacheKind ExpectedKind>
class PluginManagedCacheManager : public CacheManagerInterface {
public:
    PluginManagedCacheManager(ov::PluginManagedCache cache, size_t index, std::string device)
        : m_cache(std::move(cache)),
          m_index(index),
          m_group(validated_group(m_cache, index)),
          m_device(std::move(device)) {
        std::set<size_t> layers;
        for (const auto& tensor : m_group.tensors) {
            layers.insert(tensor.layer);
        }
        m_num_layers = layers.size();
    }

    void allocate_cache_if_needed(size_t num_blocks) override {
        const size_t allocated = m_cache.get_num_allocated_blocks(m_index);
        if (allocated >= num_blocks) {
            return;
        }
        if (allocated == 0) {
            m_cache.allocate(m_index, num_blocks, false);
        } else {
            m_cache.reallocate(m_index, num_blocks, false);
        }
    }

    void copy_blocks(const std::map<size_t, std::list<size_t>>& block_copy_map) override {
        m_cache.copy_blocks(m_index, block_copy_map);
    }

    void zero_blocks(const std::set<size_t>& block_indices) override {
        m_cache.zero_blocks(m_index, block_indices);
    }

    void clear() override {
        m_cache.deallocate(m_index);
    }

    size_t get_num_layers() const override {
        return m_num_layers;
    }

    size_t get_num_cache_tensors() const override {
        return m_group.tensors.size();
    }

    size_t get_block_size() const override {
        return m_group.block_size;
    }

    // Never measured: get_available_memory() always answers.
    std::string get_device() const override {
        return m_device;
    }

    // Always a value: the plugin's estimate for all its groups together, over every device they are split across.
    std::optional<size_t> get_available_memory() const override {
        return m_cache.get_available_memory();
    }

    size_t get_block_size_in_bytes() const override {
        return m_group.block_size_in_bytes;
    }

    size_t get_num_allocated_blocks() const override {
        return m_cache.get_num_allocated_blocks(m_index);
    }

protected:
    const ov::CacheGroupInfo& group() const {
        return m_group;
    }

private:
    static ov::CacheGroupInfo validated_group(const ov::PluginManagedCache& cache, size_t index) {
        OPENVINO_ASSERT(cache, "PluginManagedCache must not be empty");
        const auto groups = cache.get_groups();
        const auto& group = groups.at(index);
        OPENVINO_ASSERT(group.kind == ExpectedKind,
                        "Plugin-managed cache group ",
                        index,
                        " has kind ",
                        static_cast<int>(group.kind),
                        ", expected ",
                        static_cast<int>(ExpectedKind));
        return group;
    }

    ov::PluginManagedCache m_cache;
    size_t m_index;
    ov::CacheGroupInfo m_group;
    std::string m_device;
    size_t m_num_layers = 0;
};

/// The KEY_VALUE group: key_cache.N / value_cache.N.
class PluginManagedKVCacheManager final
    : public PluginManagedCacheManager<IKVCacheManager, ov::CacheKind::KEY_VALUE> {
public:
    using PluginManagedCacheManager::PluginManagedCacheManager;

    size_t get_v_head_size(size_t layer_id) const override {
        const auto name = "value_cache." + std::to_string(layer_id);
        for (const auto& tensor : group().tensors) {
            if (tensor.name == name) {
                OPENVINO_ASSERT(tensor.shape.rank().is_static() && tensor.shape.size() >= 4 &&
                                    tensor.shape[3].is_static(),
                                "The plugin-managed cache tensor ",
                                name,
                                " must have a static head dimension at axis 3, got ",
                                tensor.shape);
                return tensor.shape[3].get_length();
            }
        }
        OPENVINO_THROW("The plugin-managed cache has no ", name);
    }

    // A KEY_VALUE group holds key_cache.N / value_cache.N only.
    bool has_qsa_index_caches() const override {
        return false;
    }
};

/// The LINEAR_ATTENTION_STATE group: <prefix>_state_table.N, one block per sequence.
class PluginManagedLinearAttentionCacheManager final
    : public PluginManagedCacheManager<ICacheManager, ov::CacheKind::LINEAR_ATTENTION_STATE> {
public:
    using PluginManagedCacheManager::PluginManagedCacheManager;
};

}  // namespace ov::genai
