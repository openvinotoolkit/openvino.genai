// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "continuous_batching/paged_kv_view.hpp"

namespace ov::genai {

PagedKvView make_paged_kv_view(const KVCacheManager& kv_cache_manager,
                               const BlocksPerLayer& block_table,
                               size_t past_len,
                               const std::vector<size_t>& layer_ids) {
    OPENVINO_ASSERT(!layer_ids.empty(), "A paged K/V view needs at least one layer id");
    const size_t num_layers = kv_cache_manager.get_num_layers();
    const size_t block_size = kv_cache_manager.get_block_size();
    const size_t num_used_blocks = (past_len + block_size - 1) / block_size;
    OPENVINO_ASSERT(num_used_blocks <= block_table.size(),
                    "The block table holds ", block_table.size(), " blocks of ", block_size,
                    " tokens, which is fewer than past_len ", past_len);

    PagedKvView view;
    view.past_len = past_len;
    view.block_size = block_size;
    view.block_indices.reserve(num_used_blocks);
    for (size_t logical_block = 0; logical_block < num_used_blocks; ++logical_block) {
        view.block_indices.push_back(block_table[logical_block]->get_index());
    }
    view.layers.reserve(layer_ids.size());
    for (const size_t layer_id : layer_ids) {
        OPENVINO_ASSERT(layer_id < num_layers,
                        "Paged K/V view layer id ", layer_id, " is out of range, the model has ", num_layers,
                        " KV cache layers");
        view.layers.push_back({layer_id, kv_cache_manager.get_key_cache(layer_id),
                               kv_cache_manager.get_value_cache(layer_id)});
    }
    return view;
}

}  // namespace ov::genai
