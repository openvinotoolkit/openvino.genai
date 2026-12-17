// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "model_desc.hpp"
#include "openvino/core/model.hpp"
#include "speculative_decoding/dflash_model_transforms.hpp"

namespace ov::genai::utils::draft {

/// Source of token embeddings for a speculative draft model.
struct DraftEmbeddingSource {
    std::shared_ptr<ov::Model> target_model;          ///< Non-null on ModelInputType::TOKENS
    std::shared_ptr<InputsEmbedder> inputs_embedder;  ///< Non-null on ModelInputType::EMBEDDINGS

    static DraftEmbeddingSource from_target_model(std::shared_ptr<ov::Model> model) {
        DraftEmbeddingSource src;
        src.target_model = std::move(model);
        return src;
    }

    static DraftEmbeddingSource from_inputs_embedder(std::shared_ptr<InputsEmbedder> embedder) {
        DraftEmbeddingSource src;
        src.inputs_embedder = std::move(embedder);
        return src;
    }

    bool uses_external_embedder() const {
        return inputs_embedder != nullptr;
    }
};

/// Layer-extraction mode for `expose_target_hidden_layers(...)`.
enum class TargetHiddenLayerMode {
    /// Exposes the `mtp_hidden_states` JSON-annotated producer when present, otherwise `lm_head` MatMul input(0).
    LAST_OR_ANNOTATED,
    /// Exposes one or more intermediate decoder layers (concatenated along axis -1 when > 1).
    DECODER_LAYERS,
};

/// Specification for `expose_target_hidden_layers(...)`.
struct TargetHiddenLayerSpec {
    TargetHiddenLayerMode mode = TargetHiddenLayerMode::LAST_OR_ANNOTATED;
    std::vector<int32_t> layer_ids;
    std::optional<std::vector<utils::dflash::DFlashHiddenStateLocator>> retained_locators;
    std::string concat_friendly_name = "hidden_states_concat";
    std::string single_layer_pattern = "midlayer";
    bool require_all_layers = true;
};

/// Deep-clones `node` and its entire Constant/decompression input subgraph by value (no shared Constants).
std::shared_ptr<ov::Node> clone_weight_subgraph(
    const std::shared_ptr<ov::Node>& node,
    std::unordered_map<ov::Node*, std::shared_ptr<ov::Node>>& cloned_nodes,
    const std::string& name_suffix = "_cloned_for_draft");

/// Finds the token-embedding `GatherBase` node in `model` (`[vocab, hidden]` gathered by `input_ids`).
std::shared_ptr<ov::Node> find_token_embedding_gather(const std::shared_ptr<ov::Model>& model);

/// Scales an `inputs_embeds`-native draft's `inputs_embeds` input by `input_embedding_scale` when != 1.0f.
void scale_draft_inputs_embeds(const std::shared_ptr<ov::Model>& draft_model,
                               float input_embedding_scale = 1.0f);

/**
 * @brief Primitive 1: Exposes hidden layer(s) on `target_model` as a `last_hidden_state` Result
 *        annotated with `manually_added_output = true`.
 *
 * Supports both final/MTP-annotated hidden states (`LAST_OR_ANNOTATED`) and multi-layer residual
 * or JSON-annotated decoder layer concatenation (`DECODER_LAYERS`).
 */
void expose_target_hidden_layers(const std::shared_ptr<ov::Model>& target_model,
                                 const TargetHiddenLayerSpec& spec);

/**
 * @brief Primitive 2: Attaches token embeddings to `draft_model` from `source`.
 *
 * - When `source.uses_external_embedder()` is true (`EMBEDDINGS` frontend): keeps `draft_model`
 *   `inputs_embeds`-native (applying `input_embedding_scale` when != 1.0f) and returns `ModelInputType::EMBEDDINGS`.
 * - When `source` provides a token-ID `target_model` (`TOKEN_IDS` frontend):
 *   - If `draft_model` has `inputs_embeds`, deep-clones `target_model`'s token-embedding `Gather`
 *     weight subgraph and splices `Parameter("input_ids") -> Gather -> optional scale` in place of `inputs_embeds`.
 *   - If `draft_model` already has `input_ids` and a placeholder `Gather`, replaces its weight input
 *     with the deep-cloned target embedding weight subgraph.
 *   Returns `ModelInputType::TOKENS`.
 */
ModelInputType attach_draft_token_embeddings(const std::shared_ptr<ov::Model>& draft_model,
                                             const DraftEmbeddingSource& source,
                                             float input_embedding_scale = 1.0f);

/**
 * @brief Primitive 3: Grafts `target_model`'s `lm_head` weight subgraph onto `draft_model`'s `last_hidden_state`
 *        output, adding a `logits` Result (`manually_added_output = true`) and optionally retaining `last_hidden_state`.
 */
void attach_draft_lm_head(const std::shared_ptr<ov::Model>& draft_model,
                          const std::shared_ptr<ov::Model>& target_model,
                          bool keep_hidden_state = false,
                          const std::string& matmul_friendly_name = "draft_grafted_lm_head");

/**
 * @brief Primitive 4: Constructs the post-verification `kv_cache_reorder_model` (`Gather` + `ScatterUpdate` + `Concat`
 *        per KV cache pair) for tree-verification KV compaction.
 */
std::shared_ptr<ov::Model> build_tree_kv_compactor(const std::shared_ptr<ov::Model>& target_model);

}  // namespace ov::genai::utils::draft
