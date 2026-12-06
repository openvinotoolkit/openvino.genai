// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "speculative_decoding/gemma4_mtp_detection.hpp"

#include <algorithm>
#include <string>
#include <unordered_set>

namespace {

bool model_has_ports(const std::shared_ptr<ov::Model>& model,
                     const std::unordered_set<std::string>& required_names,
                     bool check_inputs) {
    if (!model) {
        return false;
    }

    std::unordered_set<std::string> actual_names;
    const auto ports = check_inputs ? model->inputs() : model->outputs();
    for (const auto& port : ports) {
        for (const auto& name : port.get_names()) {
            actual_names.insert(name);
        }
    }

    return std::all_of(required_names.begin(), required_names.end(), [&](const std::string& name) {
        return actual_names.count(name) > 0;
    });
}

}  // namespace

namespace ov::genai {

bool is_gemma4_mtp_assistant(const std::shared_ptr<ov::Model>& draft_model) {
    static const std::unordered_set<std::string> draft_inputs = {
        "inputs_embeds",
        "position_ids",
        "attention_mask",
        "full_attention_key",
        "full_attention_value",
        "sliding_attention_key",
        "sliding_attention_value",
    };
    static const std::unordered_set<std::string> draft_outputs = {"logits", "last_hidden_state"};

    return model_has_ports(draft_model, draft_inputs, true) && model_has_ports(draft_model, draft_outputs, false);
}

bool is_gemma4_mtp_model_pair(const std::shared_ptr<ov::Model>& target_model,
                              const std::shared_ptr<ov::Model>& draft_model) {
    static const std::unordered_set<std::string> target_outputs = {
        "logits",
        "mtp_last_hidden_state",
        "mtp_full_attention_key",
        "mtp_full_attention_value",
        "mtp_sliding_attention_key",
        "mtp_sliding_attention_value",
    };

    return model_has_ports(target_model, target_outputs, false) && is_gemma4_mtp_assistant(draft_model);
}

}  // namespace ov::genai
