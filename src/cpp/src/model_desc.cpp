// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "model_desc.hpp"

#include "gguf_utils/gguf_tokenizer.hpp"
#include "gguf_utils/gguf_utils.hpp"
#include "openvino/genai/llm_pipeline.hpp"
#include "utils.hpp"

namespace ov {
namespace genai {
namespace {

std::filesystem::path get_draft_model_path(const ov::Any& value) {
    if (value.is<std::filesystem::path>())
        return value.as<std::filesystem::path>();
    return value.as<std::string>();
}

bool has_mtp_mode(const ov::genai::ModelDesc& draft) {
    const auto mtp_mode = draft.properties.find("mtp_mode");
    return mtp_mode != draft.properties.end() && mtp_mode->second.as<bool>();
}

void validate_mtp_target(const std::filesystem::path& models_path, const ov::genai::ModelDesc& draft) {
    OPENVINO_ASSERT(!has_mtp_mode(draft) || !is_gguf_model(models_path),
                    "An OpenVINO IR MTP draft cannot be paired with a GGUF target. For a GGUF with MTP layers, "
                    "pass the GGUF file as the model and set speculative_type=\"mtp\".");
}

struct SpeculativeRequest {
    std::optional<std::string> type;
    std::optional<std::filesystem::path> draft_path;
};

// Removes speculative_type and draft_model_path, validating what every target requires of them.
SpeculativeRequest take_speculative_request(ov::AnyMap& properties) {
    SpeculativeRequest request;
    if (const auto it = properties.find(ov::genai::speculative_type.name()); it != properties.end()) {
        request.type = it->second.as<std::string>();
        OPENVINO_ASSERT(*request.type == "mtp",
                        "Unsupported speculative_type '",
                        *request.type,
                        "'. Supported value: 'mtp'.");
        properties.erase(it);
    }
    if (const auto it = properties.find(ov::genai::draft_model_path.name()); it != properties.end()) {
        request.draft_path = get_draft_model_path(it->second);
        properties.erase(it);
    }
    if (request.type || request.draft_path) {
        OPENVINO_ASSERT(properties.find(utils::DRAFT_MODEL_ARG_NAME) == properties.end(),
                        "draft_model cannot be combined with speculative_type or draft_model_path.");
        const auto prompt_lookup_it = properties.find(ov::genai::prompt_lookup.name());
        OPENVINO_ASSERT(prompt_lookup_it == properties.end() || !prompt_lookup_it->second.as<bool>(),
                        "Speculative decoding and prompt lookup decoding are mutually exclusive.");
    }
    return request;
}

}  // namespace

bool is_gguf_mtp_request(const std::filesystem::path& models_path, const ov::AnyMap& properties) {
    if (!is_gguf_model(models_path))
        return false;
    if (properties.count(ov::genai::speculative_type.name()))
        return true;
    const auto it = properties.find(ov::genai::draft_model_path.name());
    return it != properties.end() && is_gguf_model(get_draft_model_path(it->second));
}

void strip_gguf_mtp_request(const std::filesystem::path& models_path, ov::AnyMap& properties) {
    if (const auto draft_path = take_speculative_request(properties).draft_path) {
        std::error_code ec;
        const bool same_file = std::filesystem::equivalent(*draft_path, models_path, ec) && !ec;
        OPENVINO_ASSERT(is_gguf_model(*draft_path) && same_file,
                        "A GGUF target runs MTP with the draft layers of the same file. Set speculative_type=\"mtp\" "
                        "or pass the same GGUF file as draft_model_path.");
    }
    properties.erase(ov::genai::prompt_lookup.name());
}

ov::genai::ModelDesc get_draft_model_from_config(const ov::AnyMap& config) {
    ov::genai::ModelDesc draft_model;
    if (config.find(utils::DRAFT_MODEL_ARG_NAME) != config.end()) {
        draft_model = config.at(utils::DRAFT_MODEL_ARG_NAME).as<ov::genai::ModelDesc>();
    }
    return draft_model;
}

ov::genai::ModelDesc extract_draft_model_from_config(ov::AnyMap& config) {
    ov::genai::ModelDesc draft_model;
    if (config.find(ov::genai::utils::DRAFT_MODEL_ARG_NAME) != config.end()) {
        draft_model = config.at(ov::genai::utils::DRAFT_MODEL_ARG_NAME).as<ov::genai::ModelDesc>();
        config.erase(ov::genai::utils::DRAFT_MODEL_ARG_NAME);
    }
    return draft_model;
}

ov::AnyMap resolve_draft_model_request(const std::filesystem::path& models_path,
                                       const std::string& device,
                                       const ov::AnyMap& properties) {
    ov::AnyMap resolved = properties;
    const auto request = take_speculative_request(resolved);
    if (!request.type && !request.draft_path) {
        const auto draft_it = resolved.find(utils::DRAFT_MODEL_ARG_NAME);
        if (draft_it != resolved.end()) {
            validate_mtp_target(models_path, draft_it->second.as<ov::genai::ModelDesc>());
        }
        return resolved;
    }

    const auto source = request.draft_path.value_or(models_path);
    OPENVINO_ASSERT(!is_gguf_model(source),
                    "A GGUF MTP draft runs only with its own GGUF target. Pass the GGUF file as the model and set "
                    "speculative_type=\"mtp\".");
    if (request.type) {
        OPENVINO_ASSERT(std::filesystem::exists(source / "openvino_mtp_model.xml"),
                        "speculative_type='mtp' requires MTP layers, but none were found in '",
                        source.string(),
                        "'. An IR directory must contain openvino_mtp_model.xml.");
    }

    // The draft is read here, so extensions must be registered first. The main model keeps them for its own reader.
    ov::AnyMap draft_properties = resolved;
    const bool gguf_frontend_registers_extensions_separately =
        is_gguf_model(models_path) && !gguf_utils::extract_gguf_properties(resolved).use_legacy_reader();
    utils::extract_extensions_to_core(draft_properties, gguf_frontend_registers_extensions_separately);
    for (const auto& name : {ov::genai::scheduler_config.name(),
                             ov::genai::prompt_lookup.name(),
                             utils::CONFIG_ARG_NAME.c_str(),
                             utils::STREAMER_ARG_NAME.c_str(),
                             "ATTENTION_BACKEND"}) {
        draft_properties.erase(name);
    }
    // An IR draft must not receive the GGUF reader options.
    draft_properties.erase(ov::genai::gguf_reader.name());
    draft_properties.erase(ov::genai::enable_save_ov_model.name());
    const auto draft = ov::genai::draft_model(source, device, draft_properties);
    validate_mtp_target(models_path, draft.second.as<ov::genai::ModelDesc>());
    resolved.insert(draft);
    return resolved;
}
}  // namespace genai
}  // namespace ov
