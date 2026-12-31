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
    OPENVINO_ASSERT(!properties.legacy_reader.value_or(false), "GGUF MTP requires GGUF_READER=\"FRONTEND\".");
    OPENVINO_ASSERT(!properties.enable_save_ov_model, "Saving a GGUF MTP model is not supported.");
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

GGUFNgramLookup::GGUFNgramLookup(const std::shared_ptr<ov::Model>& model, const ov::AnyMap& properties) {
    const auto& history = model->input("ngram_history").get_partial_shape();
    OPENVINO_ASSERT(history.rank().is_static() && history.size() == 2 && history[1].is_static(),
                    "ngram_history must have shape [batch, n - 1], got ",
                    history);
    m_context_length = static_cast<size_t>(history[1].get_length());
    m_padding_token = model->get_rt_info<int64_t>("ngram_padding_token_id");
    ov::AnyMap overlays;
    for (const auto& key : {utils::PER_MODEL_PROPERTIES, std::string(ov::device::properties.name())}) {
        if (const auto it = properties.find(key); it != properties.end())
            overlays.insert(*it);
    }
    auto compiled =
        utils::singleton_core().compile_model(model,
                                              "CPU",
                                              utils::get_model_properties(overlays, "ngram_embeddings", "CPU"));
    utils::print_compiled_model_properties(compiled, "GGUF n-gram embeddings model");
    m_request = compiled.create_infer_request();
}

void GGUFNgramLookup::fill_history(std::span<const int64_t> preceding, int64_t* dst) const {
    const size_t count = std::min(preceding.size(), m_context_length);
    std::fill_n(dst, m_context_length - count, m_padding_token);
    std::copy(preceding.end() - count, preceding.end(), dst + m_context_length - count);
}

ov::Tensor GGUFNgramLookup::make_history(std::span<const int64_t> preceding) const {
    ov::Tensor history(ov::element::i64, {1, m_context_length});
    fill_history(preceding, history.data<int64_t>());
    return history;
}

ov::Tensor GGUFNgramLookup::lookup(const ov::Tensor& input_ids, const ov::Tensor& history, ov::Tensor* new_history) {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_request.set_tensor("input_ids", input_ids);
    m_request.set_tensor("ngram_history", history);
    m_request.infer();
    // Copies: the request reuses its output buffers on the next call.
    const auto copy = [](const ov::Tensor& source) {
        ov::Tensor target(source.get_element_type(), source.get_shape());
        source.copy_to(target);
        return target;
    };
    if (new_history)
        *new_history = copy(m_request.get_tensor("new_ngram_history"));
    return copy(m_request.get_tensor("ngram_embeddings"));
}

}  // namespace gguf_utils
}  // namespace ov::genai
