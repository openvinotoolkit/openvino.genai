// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "whisper/whisper_utils.hpp"

#include <algorithm>

namespace ov {
namespace genai {
namespace utils {

void infer_with_perf_metrics(ov::InferRequest& request,
                             ov::genai::RawPerfMetrics& raw_metrics,
                             std::vector<ov::genai::MicroSeconds>& extra_durations) {
    const auto infer_start = std::chrono::steady_clock::now();
    request.infer();
    const auto infer_end = std::chrono::steady_clock::now();
    const auto infer_ms = ov::genai::PerfMetrics::get_microsec(infer_end - infer_start);
    raw_metrics.m_inference_durations[0] += MicroSeconds(infer_ms);
    raw_metrics.m_token_infer_durations.emplace_back(infer_ms);
    raw_metrics.m_new_token_times.emplace_back(infer_end);
    raw_metrics.m_batch_sizes.emplace_back(1);
    extra_durations.emplace_back(infer_ms);
}

int64_t argmax(const ov::Tensor& logits, const size_t batch_idx) {
    if (logits.get_shape()[0] <= batch_idx) {
        OPENVINO_THROW("logits batch size doesn't match the number of beams");
    }

    size_t vocab_size = logits.get_shape().back();
    size_t batch_offset = batch_idx * logits.get_shape()[1] * vocab_size;
    size_t sequence_offset = (logits.get_shape()[1] - 1) * vocab_size;
    const float* logits_data = logits.data<const float>() + batch_offset + sequence_offset;

    int64_t out_token = std::max_element(logits_data, logits_data + vocab_size) - logits_data;
    float max_logit = logits_data[out_token];

    return out_token;
}

ov::genai::WhisperGenerationConfig prepare_per_generate_config(
    const ov::genai::WhisperGenerationConfig& base_config,
    const ov::genai::OptionalWhisperGenerationConfig& per_generate_config) {
    if (!per_generate_config.has_value()) {
        base_config.validate();
        return base_config;
    }

    ov::genai::WhisperGenerationConfig result_config = *per_generate_config;

    // If stop_token_ids were not provided, take value from base_config
    if (result_config.stop_token_ids.empty()) {
        result_config.stop_token_ids = base_config.stop_token_ids;
    }

    // If eos_token_id was not provided, take value from base_config
    if (result_config.eos_token_id == -1) {
        result_config.set_eos_token_id(base_config.eos_token_id);
    }

    // default constructed WhisperGenerationConfig has no lang_to_id map
    if (result_config.lang_to_id.empty()) {
        result_config.lang_to_id = base_config.lang_to_id;
    }

    result_config.validate();
    return result_config;
}

std::string find_language_by_token_id(const std::map<std::string, int64_t>& lang_to_id, int64_t token_id) {
    for (const auto& [language, id] : lang_to_id) {
        if (id == token_id) {
            return language;
        }
    }

    OPENVINO_THROW("Language token id ", token_id, " not found in lang_to_id map.");
}

int64_t get_or_throw_token_id_by_language(const std::map<std::string, int64_t>& lang_to_id,
                                          const std::string& language) {
    // Normalize plain language codes to the wrapped form used by lang_to_id.
    constexpr size_t delimiter_size = 2;
    const bool is_wrapped = language.size() > 2 * delimiter_size &&
                            language.compare(0, delimiter_size, "<|") == 0 &&
                            language.compare(language.size() - delimiter_size, delimiter_size, "|>") == 0;

    const std::string wrapped_language = is_wrapped ? language : "<|" + language + "|>";

    const auto it = lang_to_id.find(wrapped_language);
    OPENVINO_ASSERT(it != lang_to_id.end(), "'language' ", language, " must be provided in 'lang_to_id' map.");

    return it->second;
}

std::string to_unescaped_language(const std::string& language) {
    // "<|en|>" -> "en"
    std::string result = language;
    result.erase(std::remove_if(result.begin(),
                                result.end(),
                                [](char c) {
                                    return c == '|' || c == '<' || c == '>';
                                }),
                 result.end());
    return result;
}

float get_avg_logprob(float sum_logprob,
                      const std::vector<int64_t>& generated_tokens,
                      const ov::genai::WhisperGenerationConfig& config) {
    OPENVINO_ASSERT(!generated_tokens.empty(), "Whisper processing window has no generated tokens");
    const bool ends_with_eot = !config.ignore_eos && generated_tokens.back() == config.eos_token_id;
    const size_t num_tokens_before_eot = generated_tokens.size() - (ends_with_eot ? 1 : 0);
    return sum_logprob / static_cast<float>(num_tokens_before_eot + 1);
}

}  // namespace utils
}  // namespace genai
}  // namespace ov
