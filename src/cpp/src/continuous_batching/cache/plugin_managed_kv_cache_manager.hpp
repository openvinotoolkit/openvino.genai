// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "continuous_batching/cache/i_cache_manager.hpp"
#include "openvino/runtime/attention_cache.hpp"
#include "openvino/runtime/compiled_model.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov::genai {

/**
 * @brief KV cache whose storage the plugin manages (ov::AttentionCache).
 *
 * A tensor-parallel model splits its cache by KV head across several devices, so it is neither one allocation
 * nor on one device and cannot be built through a single remote context. The plugin keeps the split to itself
 * and answers in model-level terms -- block sizes, shapes and free memory as if the model were not split -- so
 * the scheduler keeps seeing one cache.
 */
class PluginManagedKVCacheManager : public IKVCacheManager {
public:
    PluginManagedKVCacheManager(ov::AttentionCache cache, std::string device) : m_cache(std::move(cache)), m_device(std::move(device)) {
        OPENVINO_ASSERT(m_cache, "Plugin-managed KV cache manager built without a cache");
        const auto groups = m_cache.get_groups();
        OPENVINO_ASSERT(groups.size() == 1 && groups[0].kind == ov::AttentionCache::GroupInfo::Kind::KEY_VALUE,
                        "Only a single plugin-managed KEY_VALUE cache group is supported");
        m_group = groups[0];

        std::set<size_t> layers;
        for (const auto& tensor : m_group.tensors) {
            layers.insert(tensor.layer);
        }
        m_num_layers = layers.size();
    }

    void allocate_cache_if_needed(size_t num_blocks) override {
        const size_t allocated = m_cache.get_num_allocated_blocks(kv_group);
        if (allocated >= num_blocks) {
            return;
        }
        if (allocated == 0) {
            m_cache.allocate(kv_group, num_blocks, false);
        } else {
            m_cache.reallocate(kv_group, num_blocks, false);
        }
    }

    void copy_blocks(const std::map<size_t, std::list<size_t>>& block_copy_map) override {
        std::vector<std::pair<size_t, size_t>> block_copies;
        for (const auto& [source, destinations] : block_copy_map) {
            for (const size_t destination : destinations) {
                block_copies.emplace_back(source, destination);
            }
        }
        m_cache.copy_blocks(kv_group, block_copies);
    }

    void zero_blocks(const std::set<size_t>& block_indices) override {
        m_cache.zero_blocks(kv_group, std::vector<size_t>(block_indices.begin(), block_indices.end()));
    }

    void clear() override {
        m_cache.deallocate(kv_group);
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

    // Always a value: the plugin's estimate over every device the cache is split across.
    std::optional<size_t> get_available_memory() const override {
        // reallocate() builds the whole new cache while the current one is still held.
        const size_t held = m_cache.get_num_allocated_blocks(kv_group) * m_group.block_size_in_bytes;
        const size_t available = m_cache.get_available_memory();
        return available > held ? available - held : 0;
    }

    size_t get_block_size_in_bytes() const override {
        return m_group.block_size_in_bytes;
    }

    size_t get_num_allocated_blocks() const override {
        return m_cache.get_num_allocated_blocks(kv_group);
    }

    size_t get_v_head_size(size_t layer_id) const override {
        const auto name = "value_cache." + std::to_string(layer_id);
        for (const auto& tensor : m_group.tensors) {
            if (tensor.name == name) {
                return tensor.shape[3].get_length();
            }
        }
        OPENVINO_THROW("The plugin-managed cache has no ", name);
    }

    // A KEY_VALUE group holds key_cache.N / value_cache.N only.
    bool has_qsa_index_caches() const override {
        return false;
    }

private:
    static constexpr size_t kv_group = 0;

    ov::AttentionCache m_cache;
    ov::AttentionCache::GroupInfo m_group;
    std::string m_device;
    size_t m_num_layers = 0;
};

}  // namespace ov::genai
