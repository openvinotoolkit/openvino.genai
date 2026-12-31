// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "lora/submodel_adapters.hpp"

#include "lora/helper.hpp"

namespace ov::genai {

SubmodelAdapters::SubmodelAdapters(std::vector<std::string> modules) : m_modules{std::move(modules)} {}

bool SubmodelAdapters::has_tensors(const AdapterConfig& adapters) const {
    return find_prefix(adapters).has_value();
}

void SubmodelAdapters::init(const std::shared_ptr<ov::Model>& model,
                            const std::string& device,
                            const std::optional<AdapterConfig>& adapters) {
    const auto prefix = adapters ? find_prefix(*adapters) : std::nullopt;
    if (!prefix) {
        return;
    }
    const auto config = to_submodel_config(*adapters, prefix);
    m_tensor_prefix = config.get_tensor_name_prefix();
    m_controller = AdapterController(model, config, device);
}

void SubmodelAdapters::set(const std::optional<AdapterConfig>& adapters) {
    const auto prefix = adapters ? find_prefix(*adapters) : std::nullopt;
    OPENVINO_ASSERT(m_controller || !prefix,
                    "LoRA adapters for ", m_modules.front(), " were not enabled when this pipeline was created. ",
                    "Pass them to the pipeline constructor before using them in generate().");
    m_adapters = adapters ? std::optional(to_submodel_config(*adapters, prefix)) : std::nullopt;
}

void SubmodelAdapters::apply(ov::InferRequest& request) {
    if (m_controller) {
        m_controller->apply(request, m_adapters);
    }
}

const std::optional<std::string>& SubmodelAdapters::get_tensor_prefix() const {
    return m_tensor_prefix;
}

std::optional<std::string> SubmodelAdapters::find_prefix(const AdapterConfig& adapters) const {
    std::optional<std::string> found;
    for (const std::string& module : m_modules) {
        if (find_lora_tensor_name_for_modules(adapters, {module})) {
            OPENVINO_ASSERT(!found, "LoRA adapters mix tensors named ", *found, "* and ", module, ".*");
            found = module + ".";
        }
    }
    return found;
}

AdapterConfig SubmodelAdapters::to_submodel_config(AdapterConfig adapters,
                                                   const std::optional<std::string>& prefix) const {
    adapters.set_tensor_name_prefix(prefix.value_or(m_modules.front() + "."));
    set_foreign_tensor_name_prefix(adapters, std::nullopt);
    return adapters;
}

}  // namespace ov::genai
