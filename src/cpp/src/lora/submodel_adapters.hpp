// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "openvino/genai/lora_adapter.hpp"

namespace ov::genai {

// LoRA for a sub-model whose adapter tensors are nested under one of the given module paths.
class SubmodelAdapters {
public:
    // `modules` are alternative paths of the same module, for example from different transformers versions.
    explicit SubmodelAdapters(std::vector<std::string> modules);

    bool has_tensors(const AdapterConfig& adapters) const;

    // Patches `model` if `adapters` have tensors of the sub-model.
    void init(const std::shared_ptr<ov::Model>& model,
              const std::string& device,
              const std::optional<AdapterConfig>& adapters);

    // Selects the adapters for the next generation.
    void set(const std::optional<AdapterConfig>& adapters);

    // Uploads the LoRA state into a request taken from the pool. Does nothing in the static modes.
    void apply(ov::InferRequest& request);

    // Prefix of the sub-model tensors if init() enabled LoRA.
    const std::optional<std::string>& get_tensor_prefix() const;

private:
    std::optional<std::string> find_prefix(const AdapterConfig& adapters) const;
    AdapterConfig to_submodel_config(AdapterConfig adapters, const std::optional<std::string>& prefix) const;

    std::vector<std::string> m_modules;
    // Kept alive because in the dynamic modes the adapter weights live in the infer request state.
    std::optional<AdapterController> m_controller;
    std::optional<AdapterConfig> m_adapters;
    std::optional<std::string> m_tensor_prefix;
};

}  // namespace ov::genai
