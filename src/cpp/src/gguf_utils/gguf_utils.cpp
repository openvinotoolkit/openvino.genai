// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "gguf_utils.hpp"

#include <vector>

#include "openvino/genai/llm_pipeline.hpp"
#include "utils.hpp"

#ifdef ENABLE_GGUF
#include "gguf_modeling.hpp"
#include "openvino/frontend/manager.hpp"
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

GGUFMtpModels read_gguf_mtp_models(const std::filesystem::path& model_path,
                                   const GGUFProperties& properties,
                                   const ov::genai::ExtensionList& frontend_extensions) {
#ifdef ENABLE_GGUF
    OPENVINO_ASSERT(!properties.legacy_reader.value_or(false), "GGUF MTP drafts require GGUF_READER=\"FRONTEND\".");
    OPENVINO_ASSERT(!properties.enable_save_ov_model, "Saving a GGUF MTP draft is not supported.");
    ov::frontend::FrontEndManager manager;
    auto frontend = load_gguf_frontend(manager, frontend_extensions);
    ov::frontend::gguf::GenAIAdaptOptions adapt_options;
    adapt_options.input = ov::frontend::gguf::pass::AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS_TEXT;
    adapt_options.split_ngram_embeddings = true;
    const auto models = convert_gguf_with_frontend(*frontend,
                                                   model_path.string(),
                                                   adapt_options,
                                                   ov::frontend::gguf::LoadOptions{true});
    for (const auto& [name, model] : models) {
        OPENVINO_ASSERT(name == "language" || name == "text_embeddings" || name == "text_embeddings_ngram" ||
                            name == "mtp_draft",
                        "GGUF MTP does not support the '",
                        name,
                        "' model that the GGUF frontend returned for ",
                        model_path.string());
    }
    OPENVINO_ASSERT(models.count("language"),
                    "A GGUF MTP file must contain the target model with its MTP layers: ",
                    model_path.string());
    const auto draft = models.find("mtp_draft");
    OPENVINO_ASSERT(draft != models.end(),
                    "A GGUF draft model must contain supported MTP layers (<arch>.nextn_predict_layers > 0): ",
                    model_path.string());
    const auto embeddings = models.find("text_embeddings");
    OPENVINO_ASSERT(embeddings != models.end(), "The GGUF frontend did not return text embeddings for an MTP model.");
    const auto ngram = models.find("text_embeddings_ngram");
    return {models.at("language"), embeddings->second, draft->second, ngram == models.end() ? nullptr : ngram->second};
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

}  // namespace gguf_utils
}  // namespace ov::genai
