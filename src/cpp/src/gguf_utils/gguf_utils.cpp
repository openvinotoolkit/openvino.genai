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

    return result;
}

std::shared_ptr<ov::Model> read_gguf_model(const std::filesystem::path& model_path,
                                         const GGUFProperties& properties,
                                         const ov::genai::ExtensionList& frontend_extensions) {
#ifdef ENABLE_GGUF
    try {
        return create_from_gguf(model_path.string(),
                                properties.enable_save_ov_model,
                                properties.use_legacy_reader(),
                                frontend_extensions);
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

bool has_gguf_ngram_embeddings_model(const std::shared_ptr<ov::Model>& model) {
    return model && model->get_rt_info().count(NGRAM_EMBEDDINGS_MODEL_RT_KEY) > 0;
}

std::shared_ptr<ov::Model> take_gguf_ngram_embeddings_model(const std::shared_ptr<ov::Model>& model) {
    if (!has_gguf_ngram_embeddings_model(model))
        return nullptr;
    auto& rt_info = model->get_rt_info();
    auto ngram = rt_info.at(NGRAM_EMBEDDINGS_MODEL_RT_KEY).as<std::shared_ptr<ov::Model>>();
    rt_info.erase(NGRAM_EMBEDDINGS_MODEL_RT_KEY);
    return ngram;
}

ov::CompiledModel compile_gguf_ngram_embeddings_model(const std::shared_ptr<ov::Model>& ngram_model,
                                                      const ov::AnyMap& properties) {
    ov::AnyMap overlays;
    for (const auto& key : {utils::PER_MODEL_PROPERTIES, std::string(ov::device::properties.name())}) {
        if (const auto it = properties.find(key); it != properties.end())
            overlays.insert(*it);
    }
    auto compiled = utils::singleton_core().compile_model(
        ngram_model, "CPU", utils::get_model_properties(overlays, "ngram_embeddings", "CPU"));
    utils::print_compiled_model_properties(compiled, "GGUF n-gram embeddings model");
    return compiled;
}

}  // namespace gguf_utils
}  // namespace ov::genai
