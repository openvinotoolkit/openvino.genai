// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#elif defined(__APPLE__)
#    include <mach-o/dyld.h>
#endif

#include "continuous_batching/cache/cache_orchestrator.hpp"
#include "continuous_batching/cache/plugin_managed_cache_manager.hpp"
#include "continuous_batching/scheduler.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/paged_causal_conv1d.hpp"
#include "openvino/op/paged_gated_delta_net.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/softplus.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/iplugin_managed_cache.hpp"
#include "openvino/runtime/mp/properties.hpp"
#include "openvino/runtime/plugin_managed_cache.hpp"
#include "sequence_group.hpp"
#include "utils.hpp"

namespace {

using namespace ov::genai;
using ::testing::HasSubstr;

constexpr size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
constexpr size_t kDefaultKvBlockSize = 16;

struct GroupCalls {
    size_t allocate_calls = 0;
    size_t reallocate_calls = 0;
    size_t deallocate_calls = 0;
    size_t copy_calls = 0;
    size_t zero_calls = 0;
    bool last_zero_init = false;
    std::map<size_t, std::list<size_t>> last_copy_map;
    std::set<size_t> last_zero_indices;
};

class MockPluginManagedCache : public ov::IPluginManagedCache {
public:
    MockPluginManagedCache(std::vector<ov::CacheGroupInfo> groups,
                           size_t total_budget_bytes,
                           bool deduct_allocations_from_budget = false)
        : m_groups(std::move(groups)),
          m_total_budget_bytes(total_budget_bytes),
          m_deduct_allocations(deduct_allocations_from_budget),
          m_allocated_blocks(m_groups.size(), 0),
          m_calls(m_groups.size()) {}

    std::vector<ov::CacheGroupInfo> get_groups() const override {
        return m_groups;
    }

    size_t get_available_memory() const override {
        ++available_memory_queries;
        if (!m_deduct_allocations) {
            return m_total_budget_bytes;
        }
        size_t used = 0;
        for (size_t i = 0; i < m_groups.size(); ++i) {
            used += m_allocated_blocks[i] * m_groups[i].block_size_in_bytes;
        }
        return m_total_budget_bytes > used ? m_total_budget_bytes - used : 0;
    }

    void allocate(size_t group, size_t num_blocks, bool zero_initialize) override {
        check_group(group);
        OPENVINO_ASSERT(num_blocks > 0, "allocate num_blocks must be > 0");
        OPENVINO_ASSERT(m_allocated_blocks[group] == 0, "group ", group, " already allocated");
        m_allocated_blocks[group] = num_blocks;
        ++m_calls[group].allocate_calls;
        m_calls[group].last_zero_init = zero_initialize;
    }

    void reallocate(size_t group, size_t num_blocks, bool zero_initialize_new_blocks) override {
        check_group(group);
        OPENVINO_ASSERT(num_blocks > 0, "reallocate num_blocks must be > 0");
        OPENVINO_ASSERT(m_allocated_blocks[group] > 0, "group ", group, " is not allocated");
        m_allocated_blocks[group] = num_blocks;
        ++m_calls[group].reallocate_calls;
        m_calls[group].last_zero_init = zero_initialize_new_blocks;
    }

    void deallocate(size_t group) override {
        check_group(group);
        m_allocated_blocks[group] = 0;
        ++m_calls[group].deallocate_calls;
    }

    size_t get_num_allocated_blocks(size_t group) const override {
        check_group(group);
        return m_allocated_blocks[group];
    }

    void copy_blocks(size_t group, const std::map<size_t, std::list<size_t>>& block_copy_map) override {
        check_group(group);
        OPENVINO_ASSERT(m_allocated_blocks[group] > 0, "copy_blocks on unallocated group ", group);
        ++m_calls[group].copy_calls;
        m_calls[group].last_copy_map = block_copy_map;
    }

    void zero_blocks(size_t group, const std::set<size_t>& block_indices) override {
        check_group(group);
        OPENVINO_ASSERT(m_allocated_blocks[group] > 0, "zero_blocks on unallocated group ", group);
        ++m_calls[group].zero_calls;
        m_calls[group].last_zero_indices = block_indices;
    }

    const GroupCalls& calls(size_t group) const {
        return m_calls.at(group);
    }

    mutable size_t available_memory_queries = 0;

private:
    void check_group(size_t group) const {
        OPENVINO_ASSERT(group < m_groups.size(), "invalid cache group ", group);
    }

    std::vector<ov::CacheGroupInfo> m_groups;
    size_t m_total_budget_bytes = 0;
    bool m_deduct_allocations = false;
    std::vector<size_t> m_allocated_blocks;
    std::vector<GroupCalls> m_calls;
};

ov::CacheGroupInfo make_kv_group(size_t num_layers = 4,
                                 size_t num_kv_heads = 2,
                                 size_t block_size = kDefaultKvBlockSize,
                                 size_t head_dim = 64,
                                 ov::element::Type et = ov::element::f16) {
    ov::CacheGroupInfo group;
    group.kind = ov::CacheKind::KEY_VALUE;
    group.block_size = block_size;
    const size_t tensor_block_bytes = num_kv_heads * block_size * head_dim * et.size();
    for (size_t layer = 0; layer < num_layers; ++layer) {
        ov::PartialShape shape{ov::Dimension::dynamic(),
                               static_cast<int64_t>(num_kv_heads),
                               static_cast<int64_t>(block_size),
                               static_cast<int64_t>(head_dim)};
        group.tensors.push_back({"key_cache." + std::to_string(layer), layer, et, shape});
        group.tensors.push_back({"value_cache." + std::to_string(layer), layer, et, shape});
        group.block_size_in_bytes += 2 * tensor_block_bytes;
    }
    return group;
}

ov::CacheGroupInfo make_la_group(size_t num_layers = 4,
                                 bool include_gdn = true,
                                 size_t conv_channels = 256,
                                 size_t conv_window = 4,
                                 size_t gdn_heads = 4,
                                 size_t gdn_v_dim = 16,
                                 size_t gdn_k_dim = 16,
                                 ov::element::Type et = ov::element::f16) {
    ov::CacheGroupInfo group;
    group.kind = ov::CacheKind::LINEAR_ATTENTION_STATE;
    group.block_size = 1;
    for (size_t layer = 0; layer < num_layers; ++layer) {
        ov::PartialShape conv_shape{ov::Dimension::dynamic(),
                                    static_cast<int64_t>(conv_channels),
                                    static_cast<int64_t>(conv_window)};
        group.tensors.push_back({"conv_state_table." + std::to_string(layer), layer, et, conv_shape});
        group.block_size_in_bytes += conv_channels * conv_window * et.size();
        if (include_gdn) {
            ov::PartialShape gdn_shape{ov::Dimension::dynamic(),
                                       static_cast<int64_t>(gdn_heads),
                                       static_cast<int64_t>(gdn_v_dim),
                                       static_cast<int64_t>(gdn_k_dim)};
            group.tensors.push_back({"gated_delta_state_table." + std::to_string(layer), layer, et, gdn_shape});
            group.block_size_in_bytes += gdn_heads * gdn_v_dim * gdn_k_dim * et.size();
        }
    }
    return group;
}

std::shared_ptr<ov::Model> make_dummy_cache_inputs_model(bool with_kv_inputs, bool with_la_inputs) {
    ov::ParameterVector params;
    ov::OutputVector outputs;
    if (with_kv_inputs) {
        auto key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 2, 16, 64});
        auto val = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 2, 16, 64});
        key->output(0).set_names({"key_cache.0"});
        val->output(0).set_names({"value_cache.0"});
        params.push_back(key);
        params.push_back(val);
        outputs.push_back(key);
        outputs.push_back(val);
    }
    if (with_la_inputs) {
        auto conv = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 256, 4});
        conv->output(0).set_names({"conv_state_table.0"});
        params.push_back(conv);
        outputs.push_back(conv);
    }
    if (params.empty()) {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4});
        x->output(0).set_names({"input"});
        params.push_back(x);
        outputs.push_back(x);
    }
    return std::make_shared<ov::Model>(outputs, params, "MockCacheInputsModel");
}

std::filesystem::path resolve_mock_plugin_path() {
    std::filesystem::path exe_dir;
#if defined(_WIN32)
    std::wstring buf(MAX_PATH, L'\0');
    while (true) {
        const DWORD len = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        OPENVINO_ASSERT(len > 0, "GetModuleFileNameW failed");
        if (len < buf.size()) {
            buf.resize(len);
            exe_dir = std::filesystem::path(buf).parent_path();
            break;
        }
        buf.resize(buf.size() * 2);
    }
#elif defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string buf(size, '\0');
    OPENVINO_ASSERT(_NSGetExecutablePath(buf.data(), &size) == 0, "_NSGetExecutablePath failed");
    exe_dir = std::filesystem::weakly_canonical(buf.c_str()).parent_path();
#else
    exe_dir = std::filesystem::read_symlink("/proc/self/exe").parent_path();
#endif
    const auto plugin_path = exe_dir / MOCK_PLUGIN_MANAGED_CACHE_FILENAME;
    OPENVINO_ASSERT(std::filesystem::exists(plugin_path),
                    "Mock plugin not found next to test executable: ",
                    plugin_path.string());
    return plugin_path;
}

ov::InferRequest compile_mock_request(const std::shared_ptr<ov::Model>& model,
                                      const std::shared_ptr<MockPluginManagedCache>& mock_cache,
                                      const std::vector<std::string>& execution_devices = {"GPU.0", "GPU.1"}) {
    ov::Core core;
    core.register_plugin(resolve_mock_plugin_path().string(), "MOCK_MP");
    ov::AnyMap props{{"MOCK_EXECUTION_DEVICES", execution_devices}};
    if (mock_cache) {
        props["MOCK_PLUGIN_MANAGED_CACHE"] = ov::PluginManagedCache(mock_cache);
    }
    return core.compile_model(model, "MOCK_MP", props).create_infer_request();
}

// ============================================================================
// Suite 1: Direct manager unit tests (zero GPUs)
// ============================================================================

TEST(TestPluginManagedCacheManagers, PureKeyValueGroupLifecycleRegression) {
    const auto kv_group = make_kv_group(/*num_layers=*/3, /*num_kv_heads=*/4, /*block_size=*/16, /*head_dim=*/64);
    auto mock = std::make_shared<MockPluginManagedCache>(std::vector<ov::CacheGroupInfo>{kv_group}, 4 * kGiB);
    ov::PluginManagedCache facade(mock);

    PluginManagedKVCacheManager mgr(facade, 0, "GPU.0");
    EXPECT_EQ(mgr.get_num_layers(), 3u);
    EXPECT_EQ(mgr.get_num_cache_tensors(), 6u);
    EXPECT_EQ(mgr.get_block_size(), 16u);
    EXPECT_EQ(mgr.get_block_size_in_bytes(), kv_group.block_size_in_bytes);
    EXPECT_EQ(mgr.get_device(), "GPU.0");
    EXPECT_EQ(mgr.get_available_memory(), std::optional<size_t>{4 * kGiB});
    EXPECT_EQ(mgr.get_v_head_size(0), 64u);
    EXPECT_EQ(mgr.get_v_head_size(2), 64u);
    EXPECT_FALSE(mgr.has_qsa_index_caches());
    EXPECT_EQ(mgr.get_num_allocated_blocks(), 0u);

    mgr.allocate_cache_if_needed(8);
    EXPECT_EQ(mgr.get_num_allocated_blocks(), 8u);
    EXPECT_EQ(mock->calls(0).allocate_calls, 1u);
    EXPECT_EQ(mock->calls(0).reallocate_calls, 0u);

    // No-op when already >= requested.
    mgr.allocate_cache_if_needed(8);
    mgr.allocate_cache_if_needed(4);
    EXPECT_EQ(mock->calls(0).allocate_calls, 1u);
    EXPECT_EQ(mock->calls(0).reallocate_calls, 0u);

    // Growth triggers reallocate.
    mgr.allocate_cache_if_needed(16);
    EXPECT_EQ(mgr.get_num_allocated_blocks(), 16u);
    EXPECT_EQ(mock->calls(0).reallocate_calls, 1u);

    const std::map<size_t, std::list<size_t>> copy_map{{1, {2, 3}}};
    mgr.copy_blocks(copy_map);
    EXPECT_EQ(mock->calls(0).copy_calls, 1u);
    EXPECT_EQ(mock->calls(0).last_copy_map, copy_map);

    const std::set<size_t> zero_set{4, 5};
    mgr.zero_blocks(zero_set);
    EXPECT_EQ(mock->calls(0).zero_calls, 1u);
    EXPECT_EQ(mock->calls(0).last_zero_indices, zero_set);

    mgr.clear();
    EXPECT_EQ(mgr.get_num_allocated_blocks(), 0u);
    EXPECT_EQ(mock->calls(0).deallocate_calls, 1u);
}

TEST(TestPluginManagedCacheManagers, HybridMultiPrefixLinearAttentionManagerLifecycle) {
    // Qwen3.5-like layout: 12 KV layers + 36 LA layers with BOTH conv_state_table and gated_delta_state_table.
    const auto kv_group = make_kv_group(/*num_layers=*/12);
    const auto la_group = make_la_group(/*num_layers=*/36, /*include_gdn=*/true);
    auto mock = std::make_shared<MockPluginManagedCache>(std::vector<ov::CacheGroupInfo>{kv_group, la_group}, 8 * kGiB);
    ov::PluginManagedCache facade(mock);

    PluginManagedKVCacheManager kv_mgr(facade, 0, "GPU.0");
    PluginManagedLinearAttentionCacheManager la_mgr(facade, 1, "GPU.0");

    EXPECT_EQ(kv_mgr.get_num_layers(), 12u);
    EXPECT_EQ(kv_mgr.get_num_cache_tensors(), 24u);
    // Multi-prefix LA group: 36 unique layers across 72 state tables (conv + gdn), matching LinearAttentionCacheManager.
    EXPECT_EQ(la_mgr.get_num_layers(), 36u);
    EXPECT_EQ(la_mgr.get_num_cache_tensors(), 72u);
    EXPECT_EQ(la_mgr.get_block_size(), 1u);
    EXPECT_EQ(la_mgr.get_block_size_in_bytes(), la_group.block_size_in_bytes);
    EXPECT_EQ(la_mgr.get_device(), "GPU.0");
    EXPECT_EQ(la_mgr.get_available_memory(), std::optional<size_t>{8 * kGiB});
    EXPECT_EQ(la_mgr.get_num_allocated_blocks(), 0u);

    la_mgr.allocate_cache_if_needed(4);
    EXPECT_EQ(la_mgr.get_num_allocated_blocks(), 4u);
    EXPECT_EQ(kv_mgr.get_num_allocated_blocks(), 0u);
    EXPECT_EQ(mock->calls(1).allocate_calls, 1u);
    EXPECT_EQ(mock->calls(0).allocate_calls, 0u);

    // No-op on equal or smaller block count.
    la_mgr.allocate_cache_if_needed(4);
    la_mgr.allocate_cache_if_needed(2);
    EXPECT_EQ(mock->calls(1).allocate_calls, 1u);
    EXPECT_EQ(mock->calls(1).reallocate_calls, 0u);

    // Growth triggers reallocate on group 1 only.
    la_mgr.allocate_cache_if_needed(10);
    EXPECT_EQ(la_mgr.get_num_allocated_blocks(), 10u);
    EXPECT_EQ(mock->calls(1).reallocate_calls, 1u);
    EXPECT_EQ(mock->calls(0).reallocate_calls, 0u);

    const std::map<size_t, std::list<size_t>> la_copy{{0, {1, 2}}};
    la_mgr.copy_blocks(la_copy);
    EXPECT_EQ(mock->calls(1).copy_calls, 1u);
    EXPECT_EQ(mock->calls(1).last_copy_map, la_copy);
    EXPECT_EQ(mock->calls(0).copy_calls, 0u);

    const std::set<size_t> la_zero{3, 7};
    la_mgr.zero_blocks(la_zero);
    EXPECT_EQ(mock->calls(1).zero_calls, 1u);
    EXPECT_EQ(mock->calls(1).last_zero_indices, la_zero);
    EXPECT_EQ(mock->calls(0).zero_calls, 0u);

    la_mgr.clear();
    EXPECT_EQ(la_mgr.get_num_allocated_blocks(), 0u);
    EXPECT_EQ(mock->calls(1).deallocate_calls, 1u);
    EXPECT_EQ(mock->calls(0).deallocate_calls, 0u);
}

TEST(TestPluginManagedCacheManagers, ReversedGroupOrderLaAt0KvAt1) {
    const auto la_group = make_la_group(/*num_layers=*/3);
    const auto kv_group = make_kv_group(/*num_layers=*/2);
    auto mock = std::make_shared<MockPluginManagedCache>(std::vector<ov::CacheGroupInfo>{la_group, kv_group}, 4 * kGiB);
    ov::PluginManagedCache facade(mock);

    PluginManagedLinearAttentionCacheManager la_mgr(facade, 0, "GPU.0");
    PluginManagedKVCacheManager kv_mgr(facade, 1, "GPU.0");

    la_mgr.allocate_cache_if_needed(5);
    kv_mgr.allocate_cache_if_needed(12);

    EXPECT_EQ(mock->get_num_allocated_blocks(0), 5u);
    EXPECT_EQ(mock->get_num_allocated_blocks(1), 12u);
    EXPECT_EQ(la_mgr.get_num_allocated_blocks(), 5u);
    EXPECT_EQ(kv_mgr.get_num_allocated_blocks(), 12u);

    la_mgr.zero_blocks({0, 4});
    kv_mgr.copy_blocks({{1, {2}}});
    EXPECT_EQ(mock->calls(0).zero_calls, 1u);
    EXPECT_EQ(mock->calls(1).zero_calls, 0u);
    EXPECT_EQ(mock->calls(1).copy_calls, 1u);
    EXPECT_EQ(mock->calls(0).copy_calls, 0u);

    la_mgr.clear();
    EXPECT_EQ(mock->get_num_allocated_blocks(0), 0u);
    EXPECT_EQ(mock->get_num_allocated_blocks(1), 12u);
}

TEST(TestPluginManagedCacheManagers, ValidationRejectsInvalidConstruction) {
    // Empty facade throws ov::Exception via PluginManagedCache::get_groups().
    EXPECT_THROW(PluginManagedKVCacheManager(ov::PluginManagedCache{}, 0, "GPU.0"), ov::Exception);
    EXPECT_THROW(PluginManagedLinearAttentionCacheManager(ov::PluginManagedCache{}, 0, "GPU.0"), ov::Exception);

    // Out-of-bounds group index throws std::out_of_range.
    const auto kv_group = make_kv_group(2);
    const auto la_group = make_la_group(2);
    auto mock = std::make_shared<MockPluginManagedCache>(std::vector<ov::CacheGroupInfo>{kv_group, la_group}, 2 * kGiB);
    ov::PluginManagedCache facade(mock);

    EXPECT_THROW(PluginManagedKVCacheManager(facade, 2, "GPU.0"), std::out_of_range);
    EXPECT_THROW(PluginManagedLinearAttentionCacheManager(facade, 2, "GPU.0"), std::out_of_range);

    // Mismatched CacheKind for the chosen group index throws ov::Exception.
    EXPECT_THROW(PluginManagedKVCacheManager(facade, 1, "GPU.0"), ov::Exception);
    EXPECT_THROW(PluginManagedLinearAttentionCacheManager(facade, 0, "GPU.0"), ov::Exception);

    // Group mapping rejects duplicate and unsupported CacheKind values.
    EXPECT_THROW(map_plugin_managed_groups({la_group, la_group}), ov::Exception);
    ov::CacheGroupInfo unknown_group = kv_group;
    unknown_group.kind = static_cast<ov::CacheKind>(99);
    EXPECT_THROW(map_plugin_managed_groups({unknown_group}), ov::Exception);
}

// ============================================================================
// Suite 2: Full CacheOrchestrator & ContinuousBatchingScheduler mock tests
// ============================================================================

TEST(TestPluginManagedCacheOrchestrator, PureKeyValueGroupRegression) {
    const auto kv_group = make_kv_group(/*num_layers=*/4);
    auto mock = std::make_shared<MockPluginManagedCache>(std::vector<ov::CacheGroupInfo>{kv_group}, 4 * kGiB);
    auto request = compile_mock_request(make_dummy_cache_inputs_model(/*with_kv=*/true, /*with_la=*/false), mock);

    bool fallback_called = false;
    auto fallback_mem = [&](const std::string&, size_t) -> size_t {
        fallback_called = true;
        return 0;
    };

    SchedulerConfig config;
    config.cache_size = 1;
    auto orchestrator = CacheOrchestrator::create(request, config, fallback_mem);

    EXPECT_FALSE(fallback_called);
    EXPECT_TRUE(orchestrator->has_kv_cache());
    EXPECT_FALSE(orchestrator->has_linear_attention_cache());
    EXPECT_EQ(orchestrator->get_num_kv_layers(), 4u);
    EXPECT_EQ(orchestrator->get_available_memory(), std::optional<size_t>{4 * kGiB});
    EXPECT_EQ(config.num_kv_blocks, kGiB / kv_group.block_size_in_bytes);

    orchestrator->allocate_cache_if_needed();
    EXPECT_EQ(mock->get_num_allocated_blocks(0), config.num_kv_blocks);
    orchestrator->copy_blocks({{CacheType::KV_CACHE, {{0, {1}}}}});
    EXPECT_EQ(mock->calls(0).copy_calls, 1u);
    orchestrator->clear();
    EXPECT_EQ(mock->get_num_allocated_blocks(0), 0u);
}

TEST(TestPluginManagedCacheOrchestrator, HybridDetectionAndLifecycleBothGroupOrders) {
    for (const bool reversed : {false, true}) {
        SCOPED_TRACE(reversed ? "LA_at_0_KV_at_1" : "KV_at_0_LA_at_1");
        const auto kv_group = make_kv_group(/*num_layers=*/2);
        const auto la_group = make_la_group(/*num_layers=*/6, /*include_gdn=*/true);
        const size_t kv_idx = reversed ? 1 : 0;
        const size_t la_idx = reversed ? 0 : 1;
        std::vector<ov::CacheGroupInfo> groups =
            reversed ? std::vector<ov::CacheGroupInfo>{la_group, kv_group}
                     : std::vector<ov::CacheGroupInfo>{kv_group, la_group};

        auto mock = std::make_shared<MockPluginManagedCache>(groups, 8 * kGiB);
        auto request = compile_mock_request(make_dummy_cache_inputs_model(/*with_kv=*/true, /*with_la=*/true), mock);

        bool fallback_called = false;
        auto fallback_mem = [&](const std::string&, size_t) -> size_t {
            fallback_called = true;
            return 0;
        };

        SchedulerConfig config;
        config.num_kv_blocks = 32;
        config.num_linear_attention_blocks = 4;
        config.enable_prefix_caching = false;
        config.max_num_seqs = 4;
        config.max_num_batched_tokens = 64;

        auto orchestrator = CacheOrchestrator::create(request, config, fallback_mem);
        EXPECT_FALSE(fallback_called);
        EXPECT_TRUE(orchestrator->has_kv_cache());
        EXPECT_TRUE(orchestrator->has_linear_attention_cache());
        EXPECT_EQ(orchestrator->get_num_kv_layers(), 2u);
        EXPECT_EQ(orchestrator->get_cache_manager(CacheType::LINEAR_ATTENTION_CACHE).get_num_layers(), 6u);
        EXPECT_EQ(orchestrator->get_cache_manager(CacheType::LINEAR_ATTENTION_CACHE).get_num_cache_tensors(), 12u);

        // Shared memory budget returned once (not summed across KV + LA managers).
        const size_t queries_before = mock->available_memory_queries;
        EXPECT_EQ(orchestrator->get_available_memory(), std::optional<size_t>{8 * kGiB});
        EXPECT_EQ(mock->available_memory_queries, queries_before + 1);

        // Allocation routes to the right group index regardless of group order.
        orchestrator->allocate_cache_if_needed();
        EXPECT_EQ(mock->get_num_allocated_blocks(kv_idx), 32u);
        EXPECT_EQ(mock->get_num_allocated_blocks(la_idx), 4u);

        // Scheduling a new sequence queues initial LA block zeroing.
        ContinuousBatchingScheduler scheduler(orchestrator, config);
        std::vector<int64_t> tokens = {1, 2, 3, 4};
        auto sg = std::make_shared<SequenceGroup>(
            0, ov::Tensor(ov::element::i64, {tokens.size()}, tokens.data()), utils::get_greedy_config());
        std::vector<SequenceGroup::Ptr> requests{sg};
        std::ignore = scheduler.schedule(requests);
        EXPECT_EQ(mock->calls(la_idx).zero_calls, 1u);
        EXPECT_EQ(mock->calls(kv_idx).zero_calls, 0u);

        // Copy blocks routes independently to KV and LA groups.
        orchestrator->copy_blocks({{CacheType::KV_CACHE, {{0, {1}}}}, {CacheType::LINEAR_ATTENTION_CACHE, {{0, {2}}}}});
        EXPECT_EQ(mock->calls(kv_idx).copy_calls, 1u);
        EXPECT_EQ(mock->calls(la_idx).copy_calls, 1u);

        for (auto& seq : sg->get_sequences()) {
            scheduler.free_sequence(seq->get_id());
        }
        orchestrator->clear();
        EXPECT_EQ(mock->get_num_allocated_blocks(kv_idx), 0u);
        EXPECT_EQ(mock->get_num_allocated_blocks(la_idx), 0u);
    }
}

TEST(TestPluginManagedCacheOrchestrator, NormalizeBlockCountsCacheSizeAndExplicitPrefixOffAndOn) {
    const auto kv_group = make_kv_group(/*num_layers=*/4, /*num_kv_heads=*/2, /*block_size=*/16, /*head_dim=*/64);
    const auto la_group = make_la_group(/*num_layers=*/12, /*include_gdn=*/true);

    // 1) cache_size = 1 GiB, prefix caching OFF.
    {
        auto mock = std::make_shared<MockPluginManagedCache>(std::vector<ov::CacheGroupInfo>{kv_group, la_group}, 2 * kGiB);
        auto req = compile_mock_request(make_dummy_cache_inputs_model(true, true), mock);
        SchedulerConfig cfg;
        cfg.cache_size = 1;
        cfg.enable_prefix_caching = false;
        cfg.max_num_seqs = 4;
        cfg.max_num_batched_tokens = 128;

        auto orch = CacheOrchestrator::create(req, cfg, [](const std::string&, size_t) -> size_t { return 0; });
        EXPECT_EQ(cfg.num_linear_attention_blocks, 4u);
        const size_t expected_kv = (kGiB - 4 * la_group.block_size_in_bytes) / kv_group.block_size_in_bytes;
        EXPECT_EQ(cfg.num_kv_blocks, expected_kv);
        EXPECT_LE(cfg.num_kv_blocks * kv_group.block_size_in_bytes +
                      cfg.num_linear_attention_blocks * la_group.block_size_in_bytes,
                  kGiB);
    }

    // 2) cache_size = 1 GiB, prefix caching ON (balanced binary search across KV + LA checkpoints).
    {
        auto mock = std::make_shared<MockPluginManagedCache>(std::vector<ov::CacheGroupInfo>{kv_group, la_group}, 2 * kGiB);
        auto req = compile_mock_request(make_dummy_cache_inputs_model(true, true), mock);
        SchedulerConfig cfg;
        cfg.cache_size = 1;
        cfg.enable_prefix_caching = true;
        cfg.cache_interval_multiplier = 4;

        auto orch = CacheOrchestrator::create(req, cfg, [](const std::string&, size_t) -> size_t { return 0; });
        EXPECT_GT(cfg.num_kv_blocks, 0u);
        EXPECT_GT(cfg.num_linear_attention_blocks, 0u);
        EXPECT_LE(cfg.num_kv_blocks * kv_group.block_size_in_bytes +
                      cfg.num_linear_attention_blocks * la_group.block_size_in_bytes,
                  kGiB);
    }

    // 3) cache_size exceeds shared plugin available memory -> throws.
    {
        auto mock = std::make_shared<MockPluginManagedCache>(std::vector<ov::CacheGroupInfo>{kv_group, la_group},
                                                             512ULL * 1024ULL * 1024ULL);
        auto req = compile_mock_request(make_dummy_cache_inputs_model(true, true), mock);
        SchedulerConfig cfg;
        cfg.cache_size = 1;
        EXPECT_THROW(CacheOrchestrator::create(req, cfg, [](const std::string&, size_t) -> size_t { return 4 * kGiB; }),
                     ov::Exception);
    }

    // 4) Explicit num_kv_blocks with prefix caching ON -> derives LA blocks and validates combined footprint.
    {
        constexpr size_t kv_blocks = 16;
        constexpr size_t multiplier = 2;
        const size_t expected_la = (kv_blocks * kv_group.block_size + kv_group.block_size * multiplier - 1) /
                                   (kv_group.block_size * multiplier);
        const size_t exact_bytes =
            kv_blocks * kv_group.block_size_in_bytes + expected_la * la_group.block_size_in_bytes;

        auto mock_fit = std::make_shared<MockPluginManagedCache>(std::vector<ov::CacheGroupInfo>{kv_group, la_group},
                                                                 exact_bytes);
        auto req_fit = compile_mock_request(make_dummy_cache_inputs_model(true, true), mock_fit);
        SchedulerConfig cfg_fit;
        cfg_fit.num_kv_blocks = kv_blocks;
        cfg_fit.enable_prefix_caching = true;
        cfg_fit.cache_interval_multiplier = multiplier;
        EXPECT_NO_THROW(CacheOrchestrator::create(req_fit, cfg_fit, [](const std::string&, size_t) -> size_t { return 0; }));
        EXPECT_EQ(cfg_fit.num_kv_blocks, kv_blocks);
        EXPECT_EQ(cfg_fit.num_linear_attention_blocks, expected_la);

        // One byte short -> throws!
        auto mock_short = std::make_shared<MockPluginManagedCache>(std::vector<ov::CacheGroupInfo>{kv_group, la_group},
                                                                   exact_bytes - 1);
        auto req_short = compile_mock_request(make_dummy_cache_inputs_model(true, true), mock_short);
        SchedulerConfig cfg_short;
        cfg_short.num_kv_blocks = kv_blocks;
        cfg_short.enable_prefix_caching = true;
        cfg_short.cache_interval_multiplier = multiplier;
        EXPECT_THROW(
            CacheOrchestrator::create(req_short, cfg_short, [](const std::string&, size_t) -> size_t { return 4 * kGiB; }),
            ov::Exception);
    }
}

TEST(TestPluginManagedCacheOrchestrator, HybridDynamicGrowthRespectsSharedAvailableMemory) {
    for (const bool enable_prefix_caching : {false, true}) {
        SCOPED_TRACE(enable_prefix_caching ? "prefix_caching_ON" : "prefix_caching_OFF");
        const auto kv_group = make_kv_group(/*num_layers=*/2, /*num_kv_heads=*/2, /*block_size=*/16, /*head_dim=*/32);
        const auto la_group = make_la_group(/*num_layers=*/2, /*include_gdn=*/true);

        // Deduct allocations from the shared pool to mirror MP CacheController (ADR 0003).
        auto mock = std::make_shared<MockPluginManagedCache>(
            std::vector<ov::CacheGroupInfo>{kv_group, la_group}, 512ULL * 1024ULL * 1024ULL, /*deduct=*/true);
        auto request = compile_mock_request(make_dummy_cache_inputs_model(true, true), mock);

        SchedulerConfig config;
        config.num_kv_blocks = 0;
        config.cache_size = 0;
        config.enable_prefix_caching = enable_prefix_caching;
        if (enable_prefix_caching) {
            config.cache_interval_multiplier = 2;
        }
        config.max_num_seqs = 4;
        config.max_num_batched_tokens = 128;

        auto orchestrator = CacheOrchestrator::create(request, config, [](const std::string&, size_t) -> size_t {
            ADD_FAILURE() << "Device memory fallback must not be called for plugin-managed cache";
            return 0;
        });

        ContinuousBatchingScheduler scheduler(orchestrator, config);

        // Prompt 1 -> initial allocation (allocate).
        std::vector<int64_t> p1_tokens(24, 7);
        auto sg1 = std::make_shared<SequenceGroup>(
            0, ov::Tensor(ov::element::i64, {p1_tokens.size()}, p1_tokens.data()), utils::get_greedy_config());
        std::vector<SequenceGroup::Ptr> requests{sg1};
        const auto out1 = scheduler.schedule(requests);
        EXPECT_GT(out1.m_total_num_scheduled_tokens, 0u);
        EXPECT_EQ(mock->calls(0).allocate_calls, 1u);
        EXPECT_EQ(mock->calls(1).allocate_calls, 1u);
        EXPECT_GT(mock->get_num_allocated_blocks(0), 0u);
        EXPECT_GT(mock->get_num_allocated_blocks(1), 0u);
        const size_t initial_kv_blocks = mock->get_num_allocated_blocks(0);
        const size_t initial_la_blocks = mock->get_num_allocated_blocks(1);
        sg1->get_running_sequences()[0]->append_token(42, 0.0f);
        sg1->finish_iteration();

        // Prompt 2 (longer) -> triggers dynamic growth (reallocate) on both groups while keeping shared budget intact.
        std::vector<int64_t> p2_tokens(96, 9);
        auto sg2 = std::make_shared<SequenceGroup>(
            1, ov::Tensor(ov::element::i64, {p2_tokens.size()}, p2_tokens.data()), utils::get_greedy_config());
        requests.push_back(sg2);
        const auto out2 = scheduler.schedule(requests);
        EXPECT_GT(out2.m_total_num_scheduled_tokens, 0u);
        EXPECT_GT(mock->get_num_allocated_blocks(0), initial_kv_blocks);
        EXPECT_GE(mock->calls(0).reallocate_calls, 1u);
        EXPECT_GE(mock->get_num_allocated_blocks(1), initial_la_blocks);
        EXPECT_LT(*orchestrator->get_available_memory(), 512ULL * 1024ULL * 1024ULL);
        for (auto& req : requests) {
            for (auto& seq : req->get_sequences()) {
                scheduler.free_sequence(seq->get_id());
            }
        }
        if (!enable_prefix_caching) {
            orchestrator->clear();
            EXPECT_EQ(mock->get_num_allocated_blocks(0), 0u);
            EXPECT_EQ(mock->get_num_allocated_blocks(1), 0u);
        }
    }
}

TEST(TestPluginManagedCacheOrchestrator, PureLinearAttentionPluginManagedUsesPluginBudget) {
    const auto la_group = make_la_group(/*num_layers=*/4, /*include_gdn=*/true);
    auto mock = std::make_shared<MockPluginManagedCache>(std::vector<ov::CacheGroupInfo>{la_group}, 2 * kGiB);
    auto request = compile_mock_request(make_dummy_cache_inputs_model(/*with_kv=*/false, /*with_la=*/true), mock);

    bool fallback_called = false;
    auto fallback_mem = [&](const std::string&, size_t) -> size_t {
        fallback_called = true;
        return 0;
    };

    SchedulerConfig config;
    config.cache_size = 1;
    config.enable_prefix_caching = false;
    config.max_num_seqs = 3;
    config.max_num_batched_tokens = 64;

    auto orchestrator = CacheOrchestrator::create(request, config, fallback_mem);
    EXPECT_FALSE(fallback_called);
    EXPECT_FALSE(orchestrator->has_kv_cache());
    EXPECT_TRUE(orchestrator->has_linear_attention_cache());
    EXPECT_EQ(config.num_linear_attention_blocks, 3u);
    EXPECT_EQ(orchestrator->get_available_memory(), std::optional<size_t>{2 * kGiB});

    orchestrator->allocate_cache_if_needed();
    EXPECT_EQ(mock->get_num_allocated_blocks(0), 3u);
}

TEST(TestPluginManagedCacheOrchestrator, RefusesHalfManagedHybridModels) {
    // Plugin reports KEY_VALUE only, but model still exposes unmanaged *_state_table.* inputs.
    {
        const auto kv_group = make_kv_group(/*num_layers=*/1);
        auto mock = std::make_shared<MockPluginManagedCache>(std::vector<ov::CacheGroupInfo>{kv_group}, 4 * kGiB);
        auto request = compile_mock_request(make_dummy_cache_inputs_model(/*with_kv=*/true, /*with_la=*/true), mock);
        SchedulerConfig config;
        config.num_kv_blocks = 8;
        EXPECT_THROW(CacheOrchestrator::create(request, config, [](const std::string&, size_t) -> size_t { return 4 * kGiB; }),
                     ov::Exception);
    }

    // Plugin reports LINEAR_ATTENTION_STATE only, but model still exposes unmanaged key_cache.*/value_cache.* inputs.
    {
        const auto la_group = make_la_group(/*num_layers=*/1);
        auto mock = std::make_shared<MockPluginManagedCache>(std::vector<ov::CacheGroupInfo>{la_group}, 4 * kGiB);
        auto request = compile_mock_request(make_dummy_cache_inputs_model(/*with_kv=*/true, /*with_la=*/true), mock);
        SchedulerConfig config;
        config.num_linear_attention_blocks = 4;
        EXPECT_THROW(CacheOrchestrator::create(request, config, [](const std::string&, size_t) -> size_t { return 4 * kGiB; }),
                     ov::Exception);
    }
}

TEST(TestPluginManagedCacheOrchestrator, RefusesDuplicateCacheGroupKinds) {
    // Two KEY_VALUE groups.
    {
        auto mock = std::make_shared<MockPluginManagedCache>(
            std::vector<ov::CacheGroupInfo>{make_kv_group(1), make_kv_group(1)}, 4 * kGiB);
        auto request = compile_mock_request(make_dummy_cache_inputs_model(true, false), mock);
        SchedulerConfig config;
        config.num_kv_blocks = 8;
        EXPECT_THROW(CacheOrchestrator::create(request, config, [](const std::string&, size_t) -> size_t { return 4 * kGiB; }),
                     ov::Exception);
    }

    // Two LINEAR_ATTENTION_STATE groups.
    {
        auto mock = std::make_shared<MockPluginManagedCache>(
            std::vector<ov::CacheGroupInfo>{make_la_group(1), make_la_group(1)}, 4 * kGiB);
        auto request = compile_mock_request(make_dummy_cache_inputs_model(false, true), mock);
        SchedulerConfig config;
        config.num_linear_attention_blocks = 4;
        EXPECT_THROW(CacheOrchestrator::create(request, config, [](const std::string&, size_t) -> size_t { return 4 * kGiB; }),
                     ov::Exception);
    }
}

// ============================================================================
// Suite 3: Live 1x GPU OV_MP_TP_SHARD_ONLY=1 Hybrid CacheOrchestrator smoke
// ============================================================================

class ScopedEnvVar {
public:
    ScopedEnvVar(const char* name, const char* value) : m_name(name) {
        if (const char* prev = std::getenv(name)) {
            m_had_prev = true;
            m_prev = prev;
        }
#ifdef _WIN32
        _putenv_s(name, value);
#else
        setenv(name, value, 1);
#endif
    }
    ~ScopedEnvVar() {
#ifdef _WIN32
        _putenv_s(m_name.c_str(), m_had_prev ? m_prev.c_str() : "");
#else
        if (m_had_prev) {
            setenv(m_name.c_str(), m_prev.c_str(), 1);
        } else {
            unsetenv(m_name.c_str());
        }
#endif
    }

private:
    std::string m_name;
    bool m_had_prev = false;
    std::string m_prev;
};

std::shared_ptr<ov::Model> make_live_hybrid_gpu_model(size_t hidden = 64,
                                                      size_t num_heads = 4,
                                                      size_t num_kv_heads = 2,
                                                      size_t head_dim = 16) {
    ov::ParameterVector params;
    auto named_param = [&](const std::string& name, ov::element::Type et, const ov::PartialShape& shape) {
        auto p = std::make_shared<ov::op::v0::Parameter>(et, shape);
        p->set_friendly_name(name);
        p->output(0).set_names({name});
        params.push_back(p);
        return p;
    };
    auto make_weight = [](const ov::Shape& shape, float scale) {
        std::vector<float> vals(ov::shape_size(shape));
        for (size_t i = 0; i < vals.size(); ++i) {
            vals[i] = scale * static_cast<float>(static_cast<int>(i % 7) - 3) * 0.05f;
        }
        return ov::op::v0::Constant::create(ov::element::f32, shape, vals);
    };
    auto make_lin = [&](const ov::Output<ov::Node>& in, size_t in_dim, size_t out_dim, float scale, const std::string& name) {
        auto w = make_weight({out_dim, in_dim}, scale);
        auto mm = std::make_shared<ov::op::v0::MatMul>(in, w, false, true);
        mm->set_friendly_name(name);
        return mm;
    };
    auto reshape_2d = [](const ov::Output<ov::Node>& x, size_t features) {
        return std::make_shared<ov::op::v1::Reshape>(
            x,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{-1, static_cast<int64_t>(features)}),
            false);
    };
    auto reshape_to_heads = [](const ov::Output<ov::Node>& x, size_t heads, size_t hdim) {
        return std::make_shared<ov::op::v1::Reshape>(
            x,
            ov::op::v0::Constant::create(ov::element::i64,
                                         ov::Shape{4},
                                         std::vector<int64_t>{0, 0, static_cast<int64_t>(heads), static_cast<int64_t>(hdim)}),
            /*special_zero=*/true);
    };
    auto transpose_heads = [](const ov::Output<ov::Node>& x) {
        return std::make_shared<ov::op::v1::Transpose>(
            x, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{0, 2, 1, 3}));
    };
    auto flatten_heads = [&](const ov::Output<ov::Node>& heads) {
        return std::make_shared<ov::op::v1::Reshape>(
            transpose_heads(heads),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{0, -1}),
            /*special_zero=*/true);
    };

    const size_t q_features = num_heads * head_dim;
    const size_t kv_features = num_kv_heads * head_dim;

    auto data = named_param("input", ov::element::f32, ov::PartialShape{ov::Dimension::dynamic(), 1, static_cast<int64_t>(hidden)});
    auto q = make_lin(data, hidden, q_features, 1.0f, "q_proj");
    auto k = make_lin(data, hidden, kv_features, 1.1f, "k_proj");
    auto v = make_lin(data, hidden, kv_features, 0.9f, "v_proj");

    auto q_heads = transpose_heads(reshape_to_heads(q, num_heads, head_dim));
    auto k_heads = transpose_heads(reshape_to_heads(k, num_kv_heads, head_dim));
    auto v_heads = transpose_heads(reshape_to_heads(v, num_kv_heads, head_dim));

    auto key_cache = named_param("key_cache.0", ov::element::dynamic, ov::PartialShape::dynamic(4));
    auto value_cache = named_param("value_cache.0", ov::element::dynamic, ov::PartialShape::dynamic(4));
    auto past_lens = named_param("past_lens", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
    auto subsequence_begins = named_param("subsequence_begins", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
    auto block_indices = named_param("block_indices", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
    auto block_indices_begins = named_param("block_indices_begins", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
    auto max_context_len = named_param("max_context_len", ov::element::i32, ov::PartialShape{});

    auto scalar_i32 = [](int32_t value) {
        return ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, std::vector<int32_t>{value});
    };
    auto empty_i32 = []() {
        return ov::op::v0::Constant::create(ov::element::i32, ov::Shape{0}, std::vector<int32_t>{});
    };
    auto empty_f32 = []() {
        return ov::op::v0::Constant::create(ov::element::f32, ov::Shape{0}, std::vector<float>{});
    };

    const ov::OutputVector pa_args{
        flatten_heads(q_heads),
        flatten_heads(k_heads),
        flatten_heads(v_heads),
        key_cache,
        value_cache,
        past_lens,
        subsequence_begins,
        block_indices,
        block_indices_begins,
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, std::vector<float>{1.0f / std::sqrt(static_cast<float>(head_dim))}),
        scalar_i32(0),
        empty_f32(),
        max_context_len,
        empty_i32(),
        empty_i32(),
        empty_i32(),
        empty_f32(),
        empty_f32(),
        scalar_i32(0),
        scalar_i32(0),
        empty_f32(),
        scalar_i32(0),
        empty_i32(),
        empty_i32(),
        empty_i32(),
        empty_i32(),
        ov::op::v0::Constant::create(ov::element::u8, ov::Shape{0}, std::vector<uint8_t>{}),
        empty_i32(),
    };
    auto pa = std::make_shared<ov::op::PagedAttentionExtension>(pa_args);
    pa->set_friendly_name("paged_attention.0");
    pa->get_rt_info()["num_k_heads"] = num_kv_heads;
    pa->get_rt_info()["num_v_heads"] = num_kv_heads;
    pa->get_rt_info()["k_head_size"] = head_dim;
    pa->get_rt_info()["v_head_size"] = head_dim;

    auto key_shape = std::make_shared<ov::op::v3::ShapeOf>(k_heads, ov::element::i64);
    auto hdim_node = std::make_shared<ov::op::v0::Unsqueeze>(
        std::make_shared<ov::op::v8::Gather>(
            key_shape,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{-1}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0})),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0}));
    auto restored = std::make_shared<ov::op::v1::Reshape>(
        pa->output(0),
        std::make_shared<ov::op::v0::Concat>(
            ov::OutputVector{ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{0}),
                             ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1}),
                             ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1}),
                             hdim_node},
            0),
        /*special_zero=*/true);
    auto pa_3d = std::make_shared<ov::op::v1::Reshape>(
        transpose_heads(restored),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{0, 1, static_cast<int64_t>(q_features)}),
        /*special_zero=*/true);
    auto o_proj = make_lin(pa_3d, q_features, hidden, 0.8f, "o_proj");
    auto after_attn = reshape_2d(std::make_shared<ov::op::v1::Add>(data, o_proj), hidden);

    // Gated MLP (column-parallel gate/up -> row-parallel down).
    const size_t mlp_inter = hidden * 2;
    auto gate_proj = make_lin(after_attn, hidden, mlp_inter, 0.7f, "mlp_gate_proj");
    auto up_proj = make_lin(after_attn, hidden, mlp_inter, 0.6f, "mlp_up_proj");
    auto mlp_act = std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(gate_proj), up_proj);
    auto down_proj = make_lin(mlp_act, mlp_inter, hidden, 0.5f, "mlp_down_proj");
    auto after_mlp = std::make_shared<ov::op::v1::Add>(after_attn, down_proj);

    // Replicated linear-attention layer: PagedCausalConv1D + PagedGatedDeltaNet.
    const size_t la_heads = 4;
    const size_t la_k_dim = 16;
    const size_t la_v_dim = 16;
    const size_t qkv_dim = la_heads * (2 * la_k_dim + la_v_dim);
    const size_t z_dim = la_heads * la_v_dim;

    auto la_block_indices = named_param("la.block_indices", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
    auto la_block_begins = named_param("la.block_indices_begins", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
    auto la_past_lens = named_param("la.past_lens", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
    auto la_cache_interval = named_param("la.cache_interval", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});

    auto in_qkv = make_lin(after_mlp, hidden, qkv_dim, 0.5f, "la_in_proj_qkv");
    auto in_a = make_lin(after_mlp, hidden, la_heads, 0.4f, "la_in_proj_a");
    auto in_b = make_lin(after_mlp, hidden, la_heads, 0.4f, "la_in_proj_b");
    auto in_z = make_lin(after_mlp, hidden, z_dim, 0.5f, "la_in_proj_z");

    auto conv_state = named_param("conv_state_table.1",
                                  ov::element::dynamic,
                                  ov::PartialShape{ov::Dimension::dynamic(), static_cast<int64_t>(qkv_dim), 4});
    auto conv_w = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{qkv_dim, 1, 4}, std::vector<float>(qkv_dim * 4, 0.05f));
    auto conv_b = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{qkv_dim}, std::vector<float>(qkv_dim, 0.0f));
    auto conv = std::make_shared<ov::op::internal::PagedCausalConv1D>(
        ov::OutputVector{in_qkv, conv_state, conv_w, conv_b, subsequence_begins, la_block_indices, la_block_begins, la_past_lens, la_cache_interval});
    auto conv_act = std::make_shared<ov::op::v4::Swish>(conv);

    auto qkv_split = std::make_shared<ov::op::v1::VariadicSplit>(
        conv_act,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{-1}),
        ov::op::v0::Constant::create(ov::element::i64,
                                     ov::Shape{3},
                                     std::vector<int64_t>{static_cast<int64_t>(la_heads * la_k_dim),
                                                          static_cast<int64_t>(la_heads * la_k_dim),
                                                          static_cast<int64_t>(la_heads * la_v_dim)}));
    auto reshape_la_3d = [&](const ov::Output<ov::Node>& t, size_t d) {
        return std::make_shared<ov::op::v1::Reshape>(
            t,
            ov::op::v0::Constant::create(ov::element::i64,
                                         ov::Shape{3},
                                         std::vector<int64_t>{-1, static_cast<int64_t>(la_heads), static_cast<int64_t>(d)}),
            false);
    };
    auto q_la = reshape_la_3d(qkv_split->output(0), la_k_dim);
    auto k_la = reshape_la_3d(qkv_split->output(1), la_k_dim);
    auto v_la = reshape_la_3d(qkv_split->output(2), la_v_dim);

    auto dt_bias = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{la_heads}, std::vector<float>(la_heads, 0.1f));
    auto a_scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{la_heads}, std::vector<float>(la_heads, -0.5f));
    auto gate_la = std::make_shared<ov::op::v1::Multiply>(
        std::make_shared<ov::op::v4::SoftPlus>(std::make_shared<ov::op::v1::Add>(in_a, dt_bias)),
        a_scale);
    auto beta_la = std::make_shared<ov::op::v0::Sigmoid>(in_b);

    auto gdn_state = named_param("gated_delta_state_table.1",
                                 ov::element::dynamic,
                                 ov::PartialShape{ov::Dimension::dynamic(),
                                                  static_cast<int64_t>(la_heads),
                                                  static_cast<int64_t>(la_v_dim),
                                                  static_cast<int64_t>(la_k_dim)});
    auto gdn = std::make_shared<ov::op::internal::PagedGatedDeltaNet>(
        ov::OutputVector{q_la, k_la, v_la, gdn_state, gate_la, beta_la, subsequence_begins, la_block_indices, la_block_begins, la_past_lens, la_cache_interval});
    auto gdn_flat = reshape_2d(gdn->output(0), z_dim);
    auto z_gated = std::make_shared<ov::op::v1::Multiply>(gdn_flat, std::make_shared<ov::op::v4::Swish>(in_z));
    auto la_out = make_lin(z_gated, z_dim, hidden, 0.5f, "la_out_proj");
    auto out = std::make_shared<ov::op::v1::Add>(after_mlp, la_out);

    return std::make_shared<ov::Model>(ov::OutputVector{out}, params, "GenAIHybridMPShardOnlySmoke");
}

TEST(TestPluginManagedCacheGPU, HybridCacheOrchestratorShardOnlyPrefillDecodeSmoke) {
    ov::Core core;
    const auto devices = core.get_available_devices();
    std::string gpu_dev;
    for (const auto& d : devices) {
        if (d == "GPU" || d.rfind("GPU.", 0) == 0) {
            gpu_dev = (d == "GPU") ? "GPU.0" : d;
            break;
        }
    }
    if (gpu_dev.empty()) {
        GTEST_SKIP() << "No GPU device available for live MP shard-only hybrid smoke test";
    }

    ScopedEnvVar shard_only("OV_MP_TP_SHARD_ONLY", "1");

    constexpr size_t hidden = 64;
    auto model = make_live_hybrid_gpu_model(hidden);
    const std::string mp_dev = "MP:" + gpu_dev + "," + gpu_dev;
    auto compiled = core.compile_model(
        model,
        mp_dev,
        ov::AnyMap{
            ov::mp::parallelism(ov::mp::Parallelism::TENSOR),
            ov::device::properties("GPU",
                                   ov::hint::inference_precision(ov::element::f16),
                                   ov::hint::kv_cache_precision(ov::element::f16)),
        });
    auto request = compiled.create_infer_request();

    bool fallback_called = false;
    auto fallback_mem = [&](const std::string&, size_t) -> size_t {
        fallback_called = true;
        return 0;
    };

    SchedulerConfig config;
    config.num_kv_blocks = 8;
    config.num_linear_attention_blocks = 3;
    config.enable_prefix_caching = false;
    config.max_num_seqs = 2;
    config.max_num_batched_tokens = 32;

    auto orchestrator = CacheOrchestrator::create(request, config, fallback_mem);
    ASSERT_FALSE(fallback_called);
    ASSERT_TRUE(orchestrator->has_kv_cache());
    ASSERT_TRUE(orchestrator->has_linear_attention_cache());
    ASSERT_TRUE(orchestrator->get_available_memory().has_value());
    EXPECT_GT(*orchestrator->get_available_memory(), 0u);

    const auto& kv_mgr = orchestrator->get_cache_manager(CacheType::KV_CACHE);
    const auto& la_mgr = orchestrator->get_cache_manager(CacheType::LINEAR_ATTENTION_CACHE);
    EXPECT_EQ(kv_mgr.get_num_layers(), 1u);
    EXPECT_EQ(kv_mgr.get_num_cache_tensors(), 2u);
    EXPECT_EQ(la_mgr.get_num_layers(), 1u);
    EXPECT_EQ(la_mgr.get_num_cache_tensors(), 2u);  // conv_state_table.1 + gated_delta_state_table.1
    EXPECT_EQ(la_mgr.get_block_size(), 1u);

    // Schedule prompt through ContinuousBatchingScheduler -> allocates both KV and LA groups + zeroes initial LA block.
    ContinuousBatchingScheduler scheduler(orchestrator, config);
    std::vector<int64_t> prompt_tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    auto sg = std::make_shared<SequenceGroup>(
        0, ov::Tensor(ov::element::i64, {prompt_tokens.size()}, prompt_tokens.data()), utils::get_greedy_config());
    std::vector<SequenceGroup::Ptr> requests{sg};
    const auto sched_out = scheduler.schedule(requests);
    ASSERT_EQ(sched_out.m_total_num_scheduled_tokens, prompt_tokens.size());
    EXPECT_EQ(kv_mgr.get_num_allocated_blocks(), 8u);
    EXPECT_EQ(la_mgr.get_num_allocated_blocks(), 3u);

    auto make_input = [&](size_t tokens, float bias) {
        ov::Tensor t(ov::element::f32, ov::Shape{tokens, 1, hidden});
        float* ptr = t.data<float>();
        for (size_t i = 0; i < t.get_size(); ++i) {
            ptr[i] = bias + 0.01f * static_cast<float>(static_cast<int>(i % 13) - 6);
        }
        return t;
    };
    auto set_i32 = [&](const std::string& name, const std::vector<int32_t>& vals) {
        ov::Tensor t(ov::element::i32, ov::Shape{vals.size()});
        std::copy(vals.begin(), vals.end(), t.data<int32_t>());
        request.set_tensor(name, t);
    };
    auto set_scalar_i32 = [&](const std::string& name, int32_t val) {
        ov::Tensor t(ov::element::i32, ov::Shape{});
        *t.data<int32_t>() = val;
        request.set_tensor(name, t);
    };
    auto check_finite = [&](size_t expected_tokens) {
        const auto out = request.get_output_tensor(0);
        ov::Tensor host(out.get_element_type(), out.get_shape());
        out.copy_to(host);
        ASSERT_EQ(host.get_shape(), (ov::Shape{expected_tokens, hidden}));
        const float* data = host.data<float>();
        for (size_t i = 0; i < host.get_size(); ++i) {
            ASSERT_TRUE(std::isfinite(data[i])) << "non-finite output at index " << i;
        }
    };

    const int32_t la_row = static_cast<int32_t>(orchestrator->get_linear_attention_latest_row(sg->get_running_sequences()[0]->get_id()));
    const int32_t prefill_tokens = static_cast<int32_t>(prompt_tokens.size());

    // Prefill inference on live MP:GPU.0,GPU.0 (SHARD_ONLY=1).
    request.set_tensor("input", make_input(static_cast<size_t>(prefill_tokens), 0.1f));
    set_i32("past_lens", {0});
    set_i32("subsequence_begins", {0, prefill_tokens});
    set_i32("block_indices", {0, 1});
    set_i32("block_indices_begins", {0, 2});
    set_scalar_i32("max_context_len", prefill_tokens);
    set_i32("la.block_indices", {la_row, la_row});
    set_i32("la.block_indices_begins", {0, 2});
    set_i32("la.past_lens", {0});
    set_i32("la.cache_interval", {0});
    EXPECT_NO_THROW(request.infer());
    check_finite(static_cast<size_t>(prefill_tokens));

    // Exercise copy_blocks on both groups via CacheOrchestrator.
    EXPECT_NO_THROW(orchestrator->copy_blocks({{CacheType::KV_CACHE, {{0, {2}}}},
                                               {CacheType::LINEAR_ATTENTION_CACHE, {{static_cast<size_t>(la_row), {2}}}}}));

    // Decode inference (1 token).
    request.set_tensor("input", make_input(1, 0.2f));
    set_i32("past_lens", {prefill_tokens});
    set_i32("subsequence_begins", {0, 1});
    set_i32("block_indices", {0, 1});
    set_i32("block_indices_begins", {0, 2});
    set_scalar_i32("max_context_len", prefill_tokens + 1);
    set_i32("la.block_indices", {la_row, la_row});
    set_i32("la.block_indices_begins", {0, 2});
    set_i32("la.past_lens", {prefill_tokens});
    set_i32("la.cache_interval", {0});
    EXPECT_NO_THROW(request.infer());
    check_finite(1);

    // Free sequence and clear deallocates both groups on the MP plugin.
    for (auto& seq : sg->get_sequences()) {
        scheduler.free_sequence(seq->get_id());
    }
    orchestrator->clear();
    EXPECT_EQ(kv_mgr.get_num_allocated_blocks(), 0u);
    EXPECT_EQ(la_mgr.get_num_allocated_blocks(), 0u);
}

}  // namespace
