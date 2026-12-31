// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstring>

#include "openvino/frontend/gguf/adapt_to_genai.hpp"
#include "openvino/frontend/gguf/frontend.hpp"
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
/// With load_options.include_mtp_draft, the result also holds "mtp_draft" for a file with NextN layers.
ov::frontend::gguf::ModelMap convert_gguf_with_frontend(ov::frontend::FrontEnd& frontend,
                                                        const std::string& model_path,
                                                        const ov::frontend::gguf::GenAIAdaptOptions& options = {},
                                                        const ov::frontend::gguf::LoadOptions& load_options = {});

std::shared_ptr<ov::Model> get_gguf_language_model(const ov::frontend::gguf::ModelMap& models,
                                                   const std::string& model_path);

/// \brief Convert a .gguf file into an ov::Model.
///
/// \param model_path            path to the .gguf file.
/// \param enable_save_ov_model  serialize the converted model next to the .gguf for re-use.
/// \param use_legacy_reader     select the pre-frontend GGUF reader instead of the OpenVINO GGUF
///                              frontend (ov::genai::gguf_reader property). Temporary fallback;
///                              its output model lacks the frontend's tokenizer rt_info, so
///                              callers must build the tokenizer from the .gguf path instead.
///
/// A hashed n-gram lookup (Qwen4) is split from the language model, which then takes
/// ngram_embeddings, and travels with it in rt_info; see gguf_utils::take_gguf_ngram_embeddings_model.
/// It stays in the language model when enable_save_ov_model is set.
std::shared_ptr<ov::Model> create_from_gguf(const std::string& model_path,
                                            bool enable_save_ov_model,
                                            bool use_legacy_reader,
                                            const ov::genai::ExtensionList& frontend_extensions);
