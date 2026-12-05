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
/// Extensions are registered with this frontend instance before loading the model.
/// With split_ngram_embeddings, a hashed n-gram lookup (Qwen4) is returned as "text_embeddings_ngram".
ov::frontend::gguf::ModelMap convert_gguf_with_frontend(const std::string& model_path,
                                                        const ov::genai::ExtensionList& frontend_extensions,
                                                        bool split_ngram_embeddings = false);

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
/// ngram_embeddings, and travels with it in rt_info; see take_gguf_ngram_embeddings_model.
/// It stays in the language model when enable_save_ov_model is set.
std::shared_ptr<ov::Model> create_from_gguf(const std::string& model_path,
                                            bool enable_save_ov_model,
                                            bool use_legacy_reader,
                                            const ov::genai::ExtensionList& frontend_extensions);

/// \brief Whether a model from create_from_gguf carries a split n-gram lookup model.
bool has_gguf_ngram_embeddings_model(const std::shared_ptr<ov::Model>& model);

/// \brief Remove and return the n-gram lookup model carried by a model from create_from_gguf, or null.
///
/// The lookup maps input_ids [B,T] and ngram_history [B,n-1] to ngram_embeddings [B,T,1,W] and
/// new_ngram_history; its "ngram_padding_token_id" rt_info fills the history of a new sequence.
std::shared_ptr<ov::Model> take_gguf_ngram_embeddings_model(const std::shared_ptr<ov::Model>& model);
