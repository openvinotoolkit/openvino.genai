// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "lora/helper.hpp"

namespace ov {
namespace genai {


ov::AnyMap split_adapters_from_properties(const ov::AnyMap& properties, std::optional<AdapterConfig>& adapters) {
    validate_no_nested_adapters(properties);
    return *extract_adapters_from_properties(properties, &adapters);
}

utils::SharedOptional<const AnyMap> extract_adapters_from_properties (const AnyMap& properties, std::optional<AdapterConfig>* adapter_config) {
    auto adapters_iter = properties.find(AdaptersProperty::name());
    utils::SharedOptional<const AnyMap> filtered_properties(&properties);
    if (adapters_iter != properties.end()) {
        if(adapter_config) {
            *adapter_config = adapters_iter->second.as<AdapterConfig>();
        }
        filtered_properties.fork().erase(AdaptersProperty::name());
    }
    return filtered_properties;
}

bool update_adapters_from_properties (const AnyMap& properties, std::optional<AdapterConfig>& adapter_config) {
    auto adapters_iter = properties.find(AdaptersProperty::name());
    if (adapters_iter != properties.end()) {
        adapter_config = adapters_iter->second.as<AdapterConfig>();
        return true;
    }
    return false;
}

void validate_no_nested_adapters(const AnyMap& properties) {
    const std::string device_properties = ov::device::properties.name();
    const auto validate_target = [&](const std::string& property_name, const std::string& target, const Any& value) {
        const auto& config = value.as<AnyMap>();
        OPENVINO_ASSERT(config.count(AdaptersProperty::name()) == 0,
                        "LoRA adapters can't be set for a single ",
                        property_name == utils::PER_MODEL_PROPERTIES ? "model role" : "device",
                        " ('", target, "') in ", property_name, ". Pass them as the top-level '",
                        AdaptersProperty::name(), "' property.");
        validate_no_nested_adapters(config);
    };
    for (const auto& [key, value] : properties) {
        if (key == utils::PER_MODEL_PROPERTIES || key == device_properties) {
            for (const auto& [target, target_properties] : value.as<AnyMap>()) {
                validate_target(key, target, target_properties);
            }
        } else if (key.starts_with(device_properties + "_")) {
            // ov::device::properties(device, ...) encodes the device in the key: DEVICE_PROPERTIES_<device>.
            validate_target(key, key.substr(device_properties.size() + 1), value);
        }
    }
}

void update_adapters_in_properties(utils::SharedOptional<const AnyMap>& properties, const AdapterConfigAction& action) {
    std::optional<AdapterConfig> adapter_config;
    if(update_adapters_from_properties(*properties, adapter_config)) {
        if(auto result = action(*adapter_config)) {
            properties.fork()[AdaptersProperty::name()] = *result;
        }
    }
}

utils::SharedOptional<const AnyMap> update_adapters_in_properties(const AnyMap& properties, const AdapterConfigAction& action) {
    utils::SharedOptional<const AnyMap> updated_properties(properties);
    update_adapters_in_properties(updated_properties, action);
    return updated_properties;
}


std::optional<AdapterConfig> derived_adapters(const AdapterConfig& adapters, const AdapterAction& action) {
    std::optional<AdapterConfig> updated_adapters;
    auto adapters_vector = adapters.get_adapters_and_alphas();
    if(!adapters_vector.empty()) {
        for(auto& adapter: adapters_vector) {
            adapter.first = action(adapter.first);
        }
        updated_adapters = AdapterConfig(adapters_vector, adapters.get_mode());
        updated_adapters->set_tensor_name_prefix(adapters.get_tensor_name_prefix());
    }
    return updated_adapters;
}

void set_foreign_tensor_name_prefix(AdapterConfig& config, const std::optional<std::string>& prefix) {
    config.foreign_tensor_name_prefix = prefix;
}

// HF module paths, relative to the model root, of VLM parts that no inputs embedder applies LoRA to.
// Extend it when a new VLM architecture is added.
const std::vector<std::string> VLM_MODULES_WITHOUT_LORA = {
    "visual.patch_embed", "visual.pos_embed", "vision_tower", "vision_model", "vision_backbone",
    "vision_embed_tokens", "multi_modal_projector", "mm_projector", "projector", "mlp1", "vpm", "resampler",
    "sam_model", "embed_tokens_extend", "embed_vision", "embed_audio", "audio_tower"};

void validate_vlm_lora_targets(const std::optional<AdapterConfig>& adapters) {
    if (!adapters) {
        return;
    }
    std::vector<std::string> modules;
    for (const std::string& module : VLM_MODULES_WITHOUT_LORA) {
        // transformers>=4.52 nests the submodules of VLMs under "model."
        modules.push_back("base_model.model." + module);
        modules.push_back("base_model.model.model." + module);
    }
    const auto tensor = find_lora_tensor_name_for_modules(*adapters, modules);
    OPENVINO_ASSERT(!tensor,
                    "LoRA tensor '", tensor.value_or(""), "' targets a model part that this model doesn't apply LoRA to. ",
                    "Remove the tensors of this part from the adapter.");
}

}
}
