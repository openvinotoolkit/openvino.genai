// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "decoder.hpp"

#include <algorithm>

#include "utils.hpp"

namespace {

constexpr size_t TEXT_TOKEN_BUDGET = 128;
constexpr size_t PROMPT_LEN_ALIGNMENT = 64;

bool uses_fixed_prompt_capacity(const ov::AnyMap& properties) {
    return properties.count("MAX_PROMPT_LEN") || properties.count("NPUW_LLM_MAX_PROMPT_LEN") ||
           properties.count("NPUW_LLM_MIN_RESPONSE_LEN") || properties.count("BLOB_PATH") ||
           properties.count("EXPORT_BLOB");
}

ov::InferRequest create_decoder_request(const std::shared_ptr<ov::Model>& model,
                                        const ov::AnyMap& properties,
                                        const ov::genai::utils::KVAxesPosition& kv_pos) {
    auto compiled_model = ov::genai::utils::compile_decoder_for_npu(model, properties, kv_pos).first;
    ov::genai::utils::print_compiled_model_properties(compiled_model, "qwen3-asr decoder model");
    return compiled_model.create_infer_request();
}

void reshape_encoder_hidden_states(const std::shared_ptr<ov::Model>& model) {
    if (!ov::genai::utils::has_input(model, "encoder_hidden_states")) {
        return;
    }
    auto shape = model->input("encoder_hidden_states").get_partial_shape();
    OPENVINO_ASSERT(shape.rank().is_static() && shape.rank().get_length() >= 2,
                    "Unexpected rank for 'encoder_hidden_states' input.");
    shape[0] = 1;
    shape[1] = ov::Dimension::dynamic();
    model->reshape({{"encoder_hidden_states", shape}});
}

}  // namespace

namespace ov::genai {

Qwen3ASRDecoderNPU::Qwen3ASRDecoderNPU(const std::filesystem::path& models_path,
                                       const ov::AnyMap& properties,
                                       size_t max_encoder_len) {
    OPENVINO_ASSERT(max_encoder_len > 0, "NPUW_QWEN3_ASR_MAX_ENCODER_LEN must be > 0, got ", max_encoder_len);
    auto model = read_model(models_path, properties);
    const auto kv_pos = utils::get_kv_axes_pos(model);
    reshape_encoder_hidden_states(model);

    auto npu_properties = properties;
    npu_properties["NPUW_QWEN3_ASR_MAX_ENCODER_LEN"] = static_cast<int64_t>(max_encoder_len);
    const size_t max_prompt_len = ((max_encoder_len + TEXT_TOKEN_BUDGET + PROMPT_LEN_ALIGNMENT - 1) /
                                   PROMPT_LEN_ALIGNMENT) * PROMPT_LEN_ALIGNMENT;
    utils::set_config_default(npu_properties, "MAX_PROMPT_LEN", static_cast<int64_t>(max_prompt_len));
    utils::set_config_default(npu_properties, "NPUW_QWEN3_ASR", std::string{"YES"});
    utils::set_config_default(npu_properties, "NPUW_LLM_PREFILL_HINT", std::string{"STATIC"});
    if (uses_fixed_prompt_capacity(properties)) {
        m_request = create_decoder_request(model, npu_properties, kv_pos);
        return;
    }

    m_max_prompt_len = max_prompt_len;
    m_min_response_len = utils::get_npu_min_response_len(npu_properties);
    m_model = std::move(model);
    m_properties = std::move(npu_properties);
}

size_t Qwen3ASRDecoderNPU::select_prompt_bucket(size_t prompt_len,
                                               size_t max_new_tokens,
                                               size_t max_prompt_len,
                                               size_t min_response_len) {
    OPENVINO_ASSERT(prompt_len > 0 && prompt_len <= max_prompt_len,
                    "Qwen3-ASR prompt length must be in [1, ",
                    max_prompt_len,
                    "], got ",
                    prompt_len);
    const size_t extra_tokens = max_new_tokens > min_response_len ? max_new_tokens - min_response_len : 0;
    if (extra_tokens > max_prompt_len - prompt_len) {
        return max_prompt_len;
    }
    const size_t required_capacity = prompt_len + extra_tokens;
    size_t bucket = std::min(PROMPT_LEN_ALIGNMENT, max_prompt_len);
    while (bucket < required_capacity) {
        bucket = bucket > max_prompt_len / 2 ? max_prompt_len : bucket * 2;
    }
    return bucket;
}

void Qwen3ASRDecoderNPU::prepare_for_prompt(size_t prompt_len, const ASRGenerationConfig& config) {
    if (!m_model) {
        return;
    }
    const size_t bucket =
        select_prompt_bucket(prompt_len, config.get_max_new_tokens(prompt_len), m_max_prompt_len, m_min_response_len);
    auto request = m_prompt_requests.find(bucket);
    if (request == m_prompt_requests.end()) {
        auto properties = m_properties;
        properties["MAX_PROMPT_LEN"] = static_cast<int64_t>(bucket);
        auto model = m_model->clone();
        const auto kv_pos = utils::get_kv_axes_pos(model);
        request = m_prompt_requests.emplace(bucket, create_decoder_request(model, properties, kv_pos)).first;
    }
    m_request = request->second;
}

}  // namespace ov::genai
