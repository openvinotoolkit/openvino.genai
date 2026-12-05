// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include "continuous_batching/cache/block_manager.hpp"
#include "continuous_batching/cache/kv_cache_manager.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::genai {

/// The live paged caches of one decoder layer, as bound to the main infer request.
struct PagedKvLayer {
    size_t layer_id = 0;
    ov::Tensor key_cache;
    ov::Tensor value_cache;
};

/// Read access to the paged K/V of one sequence, for an assistant model that reads the main model's caches in place.
/// After a cache reallocation the tensors go stale and keep the old buffer alive: rebuild the view each draft round.
struct PagedKvView {
    std::vector<PagedKvLayer> layers;
    /// Physical block ids in logical order, only the blocks that hold the first past_len tokens.
    std::vector<int32_t> block_indices;
    /// Number of K/V entries the main model has written for the sequence.
    size_t past_len = 0;
    size_t block_size = 0;
};

/// @brief Builds the view of layer_ids from the cache manager and the block table of one sequence.
/// Throws if layer_ids is empty, a layer is out of range or the table holds fewer than past_len tokens.
PagedKvView make_paged_kv_view(const KVCacheManager& kv_cache_manager,
                               const BlocksPerLayer& block_table,
                               size_t past_len,
                               const std::vector<size_t>& layer_ids);

}  // namespace ov::genai
