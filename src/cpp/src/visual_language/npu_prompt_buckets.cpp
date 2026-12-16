#include "visual_language/npu_prompt_buckets.hpp"

#include <algorithm>
#include <array>
#include <utility>

namespace ov::genai::utils {

NpuPromptBuckets::NpuPromptBuckets(const std::shared_ptr<ov::Model>& model,
                                   ov::AnyMap&& properties,
                                   const KVAxesPosition& kv_pos)
    : m_model(model), m_properties(std::move(properties)), m_kv_pos(kv_pos) {}

bool NpuPromptBuckets::has_fixed_capacity(const ov::AnyMap& properties) {
    constexpr std::array capacity_keys{"MAX_PROMPT_LEN", "MIN_RESPONSE_LEN", "NPUW_LLM_MAX_PROMPT_LEN",
                                       "NPUW_LLM_MIN_RESPONSE_LEN"};
    if (std::any_of(capacity_keys.begin(), capacity_keys.end(), [&](const char* key) {
        return properties.count(key) || properties.count(std::string{"++"} + key);
    })) {
        return true;
    }

    auto blob_properties = properties;
    const auto blob_path = pop_or_default(blob_properties, "BLOB_PATH", std::string{});
    const bool export_blob = pop_or_default(blob_properties, "EXPORT_BLOB", false);
    return export_blob || !blob_path.empty();
}

ov::InferRequest NpuPromptBuckets::prepare(size_t prompt_len, const GenerationConfig& generation_config) {
    constexpr std::array<size_t, 5> capacities{64, 128, 256, 512, DEFAULT_NPU_MAX_PROMPT_LEN};
    const size_t max_new_tokens = generation_config.get_max_new_tokens(prompt_len);
    const size_t min_response_len = DEFAULT_NPU_MIN_RESPONSE_LEN;
    const size_t extra_tokens = max_new_tokens > min_response_len ? max_new_tokens - min_response_len : 0;
    const size_t required_capacity = prompt_len + std::min(extra_tokens, capacities.back() - prompt_len);
    const size_t capacity = *std::lower_bound(capacities.begin(), capacities.end(), required_capacity);

    auto request = m_requests.find(capacity);
    if (request == m_requests.end()) {
        auto properties = m_properties;
        properties["MAX_PROMPT_LEN"] = static_cast<int>(capacity);
        auto compiled = compile_decoder_for_npu(m_model->clone(), properties, m_kv_pos).first;
        const auto title = "VLM language model (prompt capacity " + std::to_string(capacity) + ")";
        print_compiled_model_properties(compiled, title.c_str());
        request = m_requests.emplace(capacity, compiled.create_infer_request()).first;
    } else {
        request->second.reset_state();
    }
    request->second.get_tensor("attention_mask").set_shape({1, 0});
    return request->second;
}

}  // namespace ov::genai::utils