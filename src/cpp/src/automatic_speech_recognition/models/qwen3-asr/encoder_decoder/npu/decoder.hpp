// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <map>

#include "../decoder.hpp"

namespace ov::genai {

class Qwen3ASRDecoderNPU final : public Qwen3ASRDecoder {
public:
    Qwen3ASRDecoderNPU(const std::filesystem::path& models_path, const ov::AnyMap& properties, size_t max_encoder_len);

    static size_t select_prompt_bucket(size_t prompt_len,
                                       size_t max_new_tokens,
                                       size_t max_prompt_len,
                                       size_t min_response_len);

protected:
    void prepare_for_prompt(size_t prompt_len, const ASRGenerationConfig& config) override;

private:
    std::shared_ptr<ov::Model> m_model;
    ov::AnyMap m_properties;
    size_t m_max_prompt_len = 0;
    size_t m_min_response_len = 0;
    std::map<size_t, ov::InferRequest> m_prompt_requests;
};

}  // namespace ov::genai
