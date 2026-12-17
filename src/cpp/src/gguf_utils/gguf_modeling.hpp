// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstring>

#include "openvino/frontend/gguf/adapt_to_genai.hpp"
#include "openvino/openvino.hpp"
#include "openvino/genai/extensions.hpp"

namespace ov::frontend {
class FrontEnd;
class FrontEndManager;
}

/// \brief Load the GGUF frontend from \p manager and register the GGUF frontend extensions on it.
std::shared_ptr<ov::frontend::FrontEnd> load_gguf_frontend(ov::frontend::FrontEndManager& manager,
                                                           const ov::genai::ExtensionList& extensions);

/// \brief Load a .gguf file with the given GGUF frontend and adapt it to GenAI.
///
/// Returns the named models from ov::frontend::gguf::adapt_to_genai for a decoder GGUF.
/// Non-empty load_options are forwarded to FrontEnd::load to select a model part.
ov::frontend::gguf::ModelMap convert_gguf_with_frontend(ov::frontend::FrontEnd& frontend,
                                                        const std::string& model_path,
                                                        const ov::frontend::gguf::GenAIAdaptOptions& options = {},
                                                        const ov::AnyMap& load_options = {});

std::shared_ptr<ov::Model> get_gguf_language_model(const ov::frontend::gguf::ModelMap& models,
                                                   const std::string& model_path);

/// \brief Convert a decoder .gguf for an embeddings-input pipeline (MTP): returns "language" (inputs_embeds ->
/// logits) and "text_embeddings" (the token lookup), with the tokenizer rt_info on "language".
std::map<std::string, std::shared_ptr<ov::Model>> create_models_from_gguf(const std::string& model_path,
                                                                          const ov::AnyMap& load_options,
                                                                          const ov::genai::ExtensionList& frontend_extensions);

/// \brief Convert a .gguf file into an ov::Model.
///
/// \param model_path            path to the .gguf file.
/// \param enable_save_ov_model  serialize the converted model next to the .gguf for re-use.
/// \param use_legacy_reader     select the pre-frontend GGUF reader instead of the OpenVINO GGUF
///                              frontend (ov::genai::gguf_reader property). Temporary fallback;
///                              its output model lacks the frontend's tokenizer rt_info, so
///                              callers must build the tokenizer from the .gguf path instead.
std::shared_ptr<ov::Model> create_from_gguf(const std::string& model_path,
                                            bool enable_save_ov_model,
                                            bool use_legacy_reader,
                                            const ov::genai::ExtensionList& frontend_extensions,
                                            const ov::AnyMap& load_options = {});
