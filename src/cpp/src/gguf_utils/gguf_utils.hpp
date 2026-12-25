// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <string>

#include "openvino/core/any.hpp"
#include "openvino/core/model.hpp"
#include "openvino/genai/extensions.hpp"

namespace ov::genai {

extern const std::string FRONTEND_GGUF_READER;
extern const std::string LEGACY_GGUF_READER;

namespace gguf_utils {

inline constexpr char LOGITS_VOCAB_EXTENSION[] = "genai_logits_vocab_extension";

struct GGUFProperties {
    ov::AnyMap rest;
    bool enable_save_ov_model = false;
    std::optional<bool> legacy_reader;

    bool use_legacy_reader() const {
        return legacy_reader.value_or(true);
    }
};

GGUFProperties extract_gguf_properties(const ov::AnyMap& properties);
std::shared_ptr<ov::Model> read_gguf_model(const std::filesystem::path& model_path,
                                         const GGUFProperties& properties,
                                         const ov::genai::ExtensionList& frontend_extensions);
bool has_gguf_recurrent_states(const ov::Model& model);
struct GGUFMtpModels {
    std::shared_ptr<ov::Model> target;
    std::shared_ptr<ov::Model> text_embeddings;
    std::shared_ptr<ov::Model> draft;
    /// Hashed n-gram lookup (Qwen4) split from the target, or null.
    std::shared_ptr<ov::Model> ngram_embeddings;
};
/// Converts the target, its token embeddings and its MTP draft once, with shared weight buffers.
GGUFMtpModels read_gguf_mtp_models(const std::filesystem::path& model_path,
                                   const GGUFProperties& properties,
                                   const ov::genai::ExtensionList& frontend_extensions);

/// rt_info key of the hashed n-gram lookup (Qwen4) that create_from_gguf splits from the language model.
inline constexpr char NGRAM_EMBEDDINGS_MODEL_RT_KEY[] = "genai_gguf_ngram_embeddings_model";

/// \brief Whether a model from create_from_gguf carries a split n-gram lookup model.
bool has_gguf_ngram_embeddings_model(const std::shared_ptr<ov::Model>& model);

/// \brief Remove and return the n-gram lookup model carried by a model from create_from_gguf, or null.
///
/// The lookup maps input_ids [B,T] and ngram_history [B,n-1] to ngram_embeddings [B,T,1,W] and
/// new_ngram_history; its "ngram_padding_token_id" rt_info fills the history of a new sequence.
std::shared_ptr<ov::Model> take_gguf_ngram_embeddings_model(const std::shared_ptr<ov::Model>& model);

}  // namespace gguf_utils
}  // namespace ov::genai
