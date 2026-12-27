// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <optional>
#include <string>

#include <openvino/runtime/properties.hpp>

#include "openvino/genai/generation_config.hpp"
#include "openvino/genai/les_predictor.hpp"
#include "openvino/genai/scheduler_config.hpp"
#include "openvino/genai/tokenizer.hpp"

namespace ov {
class Model;

namespace genai {
class InputsEmbedder;

enum class ModelInputType {
    TOKENS,
    EMBEDDINGS
};

struct ContinuousBatchingProperties {
    std::optional<size_t> sampler_num_threads;
    std::optional<LESPredictor> les_predictor;

    bool empty() const {
        return !sampler_num_threads.has_value() && !les_predictor.has_value();
    }

    ContinuousBatchingProperties with_inherited_from(const ContinuousBatchingProperties& main_properties,
                                                     bool inherits_main_properties) const {
        return {sampler_num_threads.has_value()
                    ? sampler_num_threads
                    : (inherits_main_properties ? main_properties.sampler_num_threads : std::nullopt),
                les_predictor};
    }
};

struct ModelDesc {
    std::shared_ptr<ov::Model> model = nullptr;
    ov::genai::Tokenizer tokenizer;
    std::shared_ptr<ov::genai::InputsEmbedder> inputs_embedder;
    std::string device;
    ov::AnyMap properties;
    ov::genai::SchedulerConfig scheduler_config;
    ov::genai::GenerationConfig generation_config;
    ContinuousBatchingProperties cb_properties;

    bool inherits_main_properties() const {
        return properties.empty() && cb_properties.empty();
    }

    ModelDesc(const std::shared_ptr<ov::Model>& model,
              const ov::genai::Tokenizer& tokenizer,
              const std::string& device = {},
              const ov::AnyMap& properties = {},
              const ov::genai::SchedulerConfig& scheduler_config = {},
              const ov::genai::GenerationConfig& generation_config = {},
              ContinuousBatchingProperties cb_properties = {})
        : model(model),
          tokenizer(tokenizer),
          device(device),
          properties(properties),
          scheduler_config(scheduler_config),
          generation_config(generation_config),
          cb_properties(std::move(cb_properties)) {}

    ModelDesc(const std::shared_ptr<ov::Model>& model,
              const ov::genai::Tokenizer& tokenizer,
              std::shared_ptr<ov::genai::InputsEmbedder> inputs_embedder,
              const std::string& device = {},
              const ov::AnyMap& properties = {},
              const ov::genai::SchedulerConfig& scheduler_config = {},
              const ov::genai::GenerationConfig& generation_config = {},
              ContinuousBatchingProperties cb_properties = {})
        : model(model),
          tokenizer(tokenizer),
          inputs_embedder(std::move(inputs_embedder)),
          device(device),
          properties(properties),
          scheduler_config(scheduler_config),
          generation_config(generation_config),
          cb_properties(std::move(cb_properties)) {}

    ModelDesc() = default;
};

ov::genai::ModelDesc get_draft_model_from_config(const ov::AnyMap& config);

ov::genai::ModelDesc extract_draft_model_from_config(ov::AnyMap& config);

}  // namespace genai
}  // namespace ov
