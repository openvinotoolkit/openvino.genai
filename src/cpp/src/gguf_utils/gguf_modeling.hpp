// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstring>

#include "openvino/frontend/gguf/adapt_to_genai.hpp"
#include "openvino/openvino.hpp"
#include "openvino/genai/extensions.hpp"

/// \brief Load a .gguf file with the OpenVINO GGUF frontend and adapt it to GenAI.
///
/// Returns the named models from ov::frontend::gguf::adapt_to_genai for a decoder GGUF.
/// Extensions are registered with this frontend instance before loading the model. Non-empty
/// load_options are passed to FrontEnd::load (e.g. gguf_model_part); options.input selects the
/// language model's input contract (EMBEDS_TO_LOGITS also returns "text_embeddings").
ov::frontend::gguf::ModelMap convert_gguf_with_frontend(const std::string& model_path,
                                                        const ov::genai::ExtensionList& frontend_extensions,
                                                        const ov::AnyMap& load_options = {},
                                                        const ov::frontend::gguf::GenAIAdaptOptions& options = {});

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
