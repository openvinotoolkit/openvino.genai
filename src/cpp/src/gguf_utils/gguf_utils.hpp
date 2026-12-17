// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <map>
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

/// Load options of the OpenVINO GGUF frontend (FrontEnd::load(path, ov::AnyMap)) that GenAI forwards as is.
/// "gguf_model_part" = "mtp" selects the NextN (MTP) draft model of a file that carries one.
extern const std::string GGUF_MODEL_PART;
extern const std::string GGUF_MODEL_PART_MTP;

inline constexpr char LOGITS_VOCAB_EXTENSION[] = "genai_logits_vocab_extension";

struct GGUFProperties {
    ov::AnyMap rest;
    bool enable_save_ov_model = false;
    std::optional<bool> legacy_reader;
    ov::AnyMap load_options;

    bool use_legacy_reader() const {
        return legacy_reader.value_or(true);
    }
    bool is_mtp_part() const;
};

using GGUFModels = std::map<std::string, std::shared_ptr<ov::Model>>;

GGUFProperties extract_gguf_properties(const ov::AnyMap& properties);
std::shared_ptr<ov::Model> read_gguf_model(const std::filesystem::path& model_path,
                                         const GGUFProperties& properties,
                                         const ov::genai::ExtensionList& frontend_extensions);
/// Reads a decoder .gguf with the GGUF frontend for an embeddings-input pipeline (MTP): "language" takes
/// inputs_embeds, and "text_embeddings" is the token lookup it was split from.
GGUFModels read_gguf_models_with_embeddings(const std::filesystem::path& model_path,
                                            const GGUFProperties& properties,
                                            const ov::genai::ExtensionList& frontend_extensions);
bool has_gguf_recurrent_states(const ov::Model& model);

}  // namespace gguf_utils
}  // namespace ov::genai
