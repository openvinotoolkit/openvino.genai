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
};
/// Converts the target, its token embeddings and its MTP draft once, with shared weight buffers.
GGUFMtpModels read_gguf_mtp_models(const std::filesystem::path& model_path,
                                   const GGUFProperties& properties,
                                   const ov::genai::ExtensionList& frontend_extensions);

}  // namespace gguf_utils
}  // namespace ov::genai
