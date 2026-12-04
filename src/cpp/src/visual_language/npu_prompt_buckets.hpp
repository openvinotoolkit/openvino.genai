#pragma once

#include <map>

#include "utils.hpp"

namespace ov::genai::utils {

class NpuPromptBuckets {
public:
    NpuPromptBuckets(const std::shared_ptr<ov::Model>& model, ov::AnyMap&& properties, const KVAxesPosition& kv_pos);

    static bool has_fixed_capacity(const ov::AnyMap& properties);
    ov::InferRequest prepare(size_t prompt_len, const GenerationConfig& generation_config);

private:
    std::shared_ptr<ov::Model> m_model;
    ov::AnyMap m_properties;
    KVAxesPosition m_kv_pos;
    std::map<size_t, ov::InferRequest> m_requests;
};

}  // namespace ov::genai::utils