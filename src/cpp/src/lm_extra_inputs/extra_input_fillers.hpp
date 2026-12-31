// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <memory>
#include <openvino/runtime/tensor.hpp>
#include <utility>
#include <vector>

#include "lm_extra_inputs/deepstack_filler.hpp"
#include "lm_extra_inputs/extra_input_filler.hpp"
#include "lm_extra_inputs/ngram_embeddings_filler.hpp"
#include "lm_extra_inputs/per_layer_inputs_filler.hpp"
#include "lm_extra_inputs/token_type_ids_filler.hpp"

namespace ov::genai {

// The callbacks may be null; a filler asserts only when a group carries its input.
inline std::vector<std::shared_ptr<ExtraInputFiller>> create_extra_input_fillers(
    std::function<ov::Tensor(const ov::Tensor& input_ids)> per_layer_embeddings_callback,
    std::function<ov::Tensor(const ov::Tensor& input_ids, const ov::Tensor& ngram_history)> ngram_embeddings_callback) {
    return {
        std::make_shared<DeepstackFiller>(),
        std::make_shared<PerLayerInputsFiller>(std::move(per_layer_embeddings_callback)),
        std::make_shared<NgramEmbeddingsFiller>(std::move(ngram_embeddings_callback)),
        std::make_shared<TokenTypeIdsFiller>(),
    };
}

}  // namespace ov::genai
