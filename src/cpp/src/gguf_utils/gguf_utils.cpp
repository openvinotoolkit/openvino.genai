// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "gguf_utils.hpp"

#include <vector>

#include "openvino/genai/llm_pipeline.hpp"
#include "utils.hpp"

#ifdef ENABLE_GGUF
#include "gguf_modeling.hpp"
#endif

namespace ov::genai {

const std::string FRONTEND_GGUF_READER = "FRONTEND";
const std::string LEGACY_GGUF_READER = "LEGACY";

namespace gguf_utils {
const std::string GGUF_MODEL_PART = "gguf_model_part";
const std::string GGUF_MODEL_PART_MTP = "mtp";
}  // namespace gguf_utils

namespace gguf_utils {

GGUFProperties extract_gguf_properties(const ov::AnyMap& external_properties) {
    GGUFProperties result;
    auto [rest, enable_save_ov_model] = utils::extract_gguf_properties(external_properties);
    result.rest = std::move(rest);
    result.enable_save_ov_model = enable_save_ov_model;

    auto reader_it = result.rest.find(ov::genai::gguf_reader.name());
    if (reader_it != result.rest.end()) {
        const auto reader = reader_it->second.as<std::string>();
        OPENVINO_ASSERT(reader == FRONTEND_GGUF_READER || reader == LEGACY_GGUF_READER,
                        "GGUF reader must be either '",
                        FRONTEND_GGUF_READER,
                        "' or '",
                        LEGACY_GGUF_READER,
                        "', got '",
                        reader,
                        "'");
        result.legacy_reader = reader == LEGACY_GGUF_READER;
        result.rest.erase(reader_it);
    }

    // GGUF frontend load options, forwarded to FrontEnd::load(path, options)
    for (const auto& key : {GGUF_MODEL_PART, std::string("gguf_hidden_states_output"), std::string("gguf_mtp_lm_head")}) {
        auto it = result.rest.find(key);
        if (it != result.rest.end()) {
            result.load_options[key] = it->second;
            result.rest.erase(it);
        }
    }
    if (!result.load_options.empty()) {
        // the options exist only in the frontend
        OPENVINO_ASSERT(!result.legacy_reader.value_or(false),
                        "GGUF load options (e.g. '", GGUF_MODEL_PART, "') require ov::genai::gguf_reader(\"",
                        FRONTEND_GGUF_READER, "\")");
        result.legacy_reader = false;
    }

    return result;
}

bool GGUFProperties::is_mtp_part() const {
    const auto it = load_options.find(GGUF_MODEL_PART);
    return it != load_options.end() && it->second.as<std::string>() == GGUF_MODEL_PART_MTP;
}

GGUFModels read_gguf_models_with_embeddings(const std::filesystem::path& model_path,
                                            const GGUFProperties& properties,
                                            const ov::genai::ExtensionList& frontend_extensions) {
#ifdef ENABLE_GGUF
    OPENVINO_ASSERT(!properties.legacy_reader.value_or(false),
                    "An embeddings-input GGUF model (e.g. for MTP) needs ov::genai::gguf_reader(\"", FRONTEND_GGUF_READER, "\")");
    return create_models_from_gguf(model_path.string(), properties.load_options, frontend_extensions);
#else
    OPENVINO_THROW("GGUF support is switched off. Please, recompile with 'cmake -DENABLE_GGUF=ON'");
#endif
}

std::shared_ptr<ov::Model> read_gguf_model(const std::filesystem::path& model_path,
                                         const GGUFProperties& properties,
                                         const ov::genai::ExtensionList& frontend_extensions) {
#ifdef ENABLE_GGUF
    try {
        return create_from_gguf(model_path.string(),
                                properties.enable_save_ov_model,
                                properties.use_legacy_reader(),
                                frontend_extensions,
                                properties.load_options);
    } catch (const std::exception& error) {
        if (!properties.legacy_reader.has_value()) {
            OPENVINO_THROW(error.what(),
                           "\nThe default legacy GGUF reader failed to load this model. "
                           "Try GGUF_READER=\"FRONTEND\" (Python) or "
                           "ov::genai::gguf_reader(\"FRONTEND\") (C++). "
                           "The OpenVINO GGUF frontend should provide better model quality and broader "
                           "architecture support, but it is in preview and may have limitations.");
        }
        throw;
    }
#else
    OPENVINO_THROW("GGUF support is switched off. Please, recompile with 'cmake -DENABLE_GGUF=ON'");
#endif
}

bool has_gguf_recurrent_states(const ov::Model& model) {
    const auto recurrent_states = model.get_rt_info().find("gguf_recurrent_states");
    return recurrent_states != model.get_rt_info().end() &&
           !recurrent_states->second.as<std::vector<std::string>>().empty();
}

}  // namespace gguf_utils
}  // namespace ov::genai
