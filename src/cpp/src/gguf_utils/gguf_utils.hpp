// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>

#include "openvino/core/any.hpp"
#include "openvino/core/model.hpp"
#include "openvino/genai/extensions.hpp"
#include "openvino/runtime/infer_request.hpp"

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

/// \brief Runs a split n-gram lookup on CPU, where its 64-bit hash is exact.
///
/// Only DEVICE_PROPERTIES["CPU"] and MODEL_PROPERTIES["ngram_embeddings"] from \p properties apply;
/// the other properties target the language model's device.
class GGUFNgramLookup {
public:
    GGUFNgramLookup(const std::shared_ptr<ov::Model>& model, const ov::AnyMap& properties);

    size_t context_length() const {
        return m_context_length;
    }
    int64_t padding_token() const {
        return m_padding_token;
    }

    /// Writes the n - 1 tokens that precede a token to \p dst: the tail of \p preceding, left-padded.
    void fill_history(std::span<const int64_t> preceding, int64_t* dst) const;
    ov::Tensor make_history(std::span<const int64_t> preceding) const;

    /// Returns ngram_embeddings for \p input_ids after \p history, and new_ngram_history if requested.
    ov::Tensor lookup(const ov::Tensor& input_ids, const ov::Tensor& history, ov::Tensor* new_history = nullptr);

private:
    ov::InferRequest m_request;
    std::mutex m_mutex;
    size_t m_context_length = 0;
    int64_t m_padding_token = 0;
};

}  // namespace gguf_utils
}  // namespace ov::genai
