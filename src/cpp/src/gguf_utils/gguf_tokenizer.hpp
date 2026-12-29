// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <functional>
#include <map>
#include <set>
#include <tuple>
#include <unordered_map>

#include "gguf_metadata.hpp"
#include "openvino/core/any.hpp"
#include "openvino/core/model.hpp"

using FactoryCreateType = ov::OutputVector (*)(const std::string& op_type,
                                               const ov::OutputVector& inputs,
                                               const ov::AnyMap& attributes);

namespace ov {
namespace genai {
// GGUF token_type values (llama_token_type), used as stored in the file.
enum GGUFTokenType : int32_t {
    GGUF_TOKEN_NORMAL = 1,
    GGUF_TOKEN_UNKNOWN = 2,
    GGUF_TOKEN_CONTROL = 3,
    GGUF_TOKEN_USER_DEFINED = 4,
    GGUF_TOKEN_UNUSED = 5,
    GGUF_TOKEN_BYTE = 6,
};

// Tokens matched as a whole during encoding instead of being split by the model.
bool is_atomic_token(int32_t token_type);

bool is_gguf_model(const std::filesystem::path& file_path);

std::map<std::string, GGUFMetaData> tokenizer_config_from_meta(
    const std::unordered_map<std::string, GGUFMetaData>& metadata);

std::tuple<std::shared_ptr<ov::Model>, std::shared_ptr<ov::Model>, std::map<std::string, GGUFMetaData>>
create_tokenizer_from_config(const std::shared_ptr<void>& shared_object_ov_tokenizers,
                             const std::filesystem::path& gguf_model_path);

/// \brief Build the OpenVINO tokenizer/detokenizer from a .gguf file's tokenizer metadata,
///        without re-reading the file.
/// \param shared_object_ov_tokenizers loaded openvino_tokenizers shared object
/// \param tokenizer_metadata the `tokenizer.*` metadata (see ov::genai::GGUFTokenizerParameters)
/// \return (tokenizer model, detokenizer model, tokenizer_config map for token ids/chat template)
std::tuple<std::shared_ptr<ov::Model>, std::shared_ptr<ov::Model>, std::map<std::string, GGUFMetaData>>
create_tokenizer_from_parameters(const std::shared_ptr<void>& shared_object_ov_tokenizers,
                                 const ov::AnyMap& tokenizer_metadata);

/// \brief Read the GGUF tokenizer metadata the GGUF frontend attached to a converted model's
///        runtime info. Throws if the model is null or carries no such metadata.
const ov::AnyMap& gguf_tokenizer_metadata_from_model(const std::shared_ptr<ov::Model>& model);

/// \brief Same, but moves the metadata out of the model and drops the runtime info entry. It holds
///        the whole vocabulary (tens of MB for large ones) and nothing reads it once the Tokenizer
///        is built, so hand ownership to the Tokenizer rather than copying and keeping both.
ov::AnyMap take_gguf_tokenizer_metadata(const std::shared_ptr<ov::Model>& model);

// Token ids that end generation, as llama.cpp determines them from the GGUF vocabulary.
std::set<int64_t> gguf_stop_token_ids(const ov::AnyMap& tokenizer_metadata);

/// \brief Drop that metadata without reading it, for callers that build the Tokenizer some other
///        way. No-op if absent.
void erase_gguf_tokenizer_metadata(const std::shared_ptr<ov::Model>& model);

std::shared_ptr<void> load_shared_object(const std::filesystem::path& path);

void* get_symbol(const std::shared_ptr<void>& shared_object, const char* symbolName);

template <typename T>
const T* get_if_exist(const std::map<std::string, GGUFMetaData>& tokenizer_config, const std::string& attribute_name) {
    if (tokenizer_config.count(attribute_name)) {
        auto val = std::get_if<T>(&tokenizer_config.at(attribute_name));
        return val;
    }
    return nullptr;
}

/**
 * @brief This function aim to patch the chat template stored in gguf model to
 * be consistent with chat template stored in the original tokenizer_config.json of huggingface models.
 * If certain mismatched pattern found, then the pattern will be replaced with a specific substring.
 * Otherwise, the original chat template is returned.
 * Current this function is used to patch the chat template for Qwen2.5 models, but the logic can be extended to other
 * models
 *
 *
 * Example: The function finds the substring for Qwen2.5:
 * "{{\"name\": <function-name>, \"arguments\": <args-json-object>}}"
 * in the input string (str1_content) and replaces it with:
 * "{\"name\": <function-name>, \"arguments\": <args-json-object>}"
 *
 * This assumes that "<function-name>" and "<args-json-object>" are literal
 * parts of the substring to be found.
 *
 * @param chat_template A string contains original chat template stored in gguf models
 * @return patched_chat_template A new string contains updated chat template with the specific replacement made if
 * pattern matched.
 */
std::string patch_gguf_chat_template(const std::string& chat_template);

/// \brief Returns the model-specific chat template patcher selected by the GGUF tokenizer metadata,
///        or an empty function if the tokenizer needs none.
std::function<std::string(const std::string&)> gguf_chat_template_patcher(
    const std::map<std::string, GGUFMetaData>& tokenizer_config);

}  // namespace genai
}  // namespace ov
