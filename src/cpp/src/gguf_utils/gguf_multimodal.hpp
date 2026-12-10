// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <map>
#include <set>

#include <nlohmann/json.hpp>

#include "openvino/core/model.hpp"
#include "openvino/genai/generation_config.hpp"
#include "openvino/genai/gguf.hpp"
#include "openvino/genai/tokenizer.hpp"
#include "visual_language/vlm_model_source.hpp"

namespace ov::genai {
struct GGUFMultimodalModels {
    std::shared_ptr<ov::Model> language;
    VLMModelMap vlm_models;
    nlohmann::json config;
    nlohmann::json preprocessor_config;
    nlohmann::json video_preprocessor_config;
    nlohmann::json processor_config;
    Tokenizer tokenizer;
    std::set<int64_t> stop_token_ids;

    /// Default generation config: the vocabulary's EOS and end-of-generation tokens.
    GenerationConfig generation_config() const {
        GenerationConfig config;
        config.set_eos_token_id(tokenizer.get_eos_token_id());
        config.stop_token_ids.insert(stop_token_ids.begin(), stop_token_ids.end());
        return config;
    }
};

void validate_gguf_clip_language(const std::shared_ptr<ov::Model>& model);

size_t add_gguf_image_token(ov::AnyMap& metadata, const std::string& token);
void map_gguf_image_token_for_embeddings(const std::shared_ptr<ov::Model>& model, size_t token_id);
void extend_gguf_language_logits_for_token(const std::shared_ptr<ov::Model>& model, size_t token_id);

bool is_supported_gguf_language_projector(const std::string& architecture,
                                         const std::string& projector,
                                         bool has_audio_projector);

void validate_gguf_multimodal_dimensions(const std::shared_ptr<ov::Model>& language, const VLMModelMap& models);

GGUFMultimodalModels read_gguf_multimodal(const std::filesystem::path& language, ov::AnyMap& properties);
}  // namespace ov::genai
