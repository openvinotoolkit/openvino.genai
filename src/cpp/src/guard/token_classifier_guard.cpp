// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <fstream>
#include <map>
#include <numeric>
#include <set>

#include "classification/activation.hpp"
#include "guard/guard_backend.hpp"
#include "json_utils.hpp"
#include "nlohmann/json.hpp"
#include "openvino/runtime/infer_request.hpp"
#include "utils.hpp"

namespace ov::genai {

namespace {

/// A classification head of a token classifier guard: its output name and the config.json label map it reads.
struct GuardHead {
    std::string output_name;
    std::string label_map_key;
};

/// Maps the classification heads of a guard architecture to the rail they moderate.
struct TokenClassifierGuardSpec {
    GuardHead prompt_risk;
    GuardHead prompt_category;
    GuardHead response_risk;
    GuardHead response_category;
    std::vector<std::string> default_blocking_labels = {"Unsafe"};
};

const std::map<std::string, TokenClassifierGuardSpec> TOKEN_CLASSIFIER_GUARD_ARCHITECTURES = {
    {"Qwen3ForGuardModel",
     TokenClassifierGuardSpec{{"query_risk_level_logits", "query_risk_level_map"},
                              {"query_category_logits", "query_category_map"},
                              {"risk_level_logits", "response_risk_level_map"},
                              {"category_logits", "response_category_map"}}},
};

std::vector<std::string> read_label_map(const nlohmann::json& config, const std::string& key) {
    OPENVINO_ASSERT(config.contains(key) && config[key].is_object() && !config[key].empty(),
                    "The guard model config is missing the `",
                    key,
                    "` label map");
    std::vector<std::string> labels(config[key].size());
    for (const auto& [index, label] : config[key].items()) {
        const size_t id = std::stoul(index);
        OPENVINO_ASSERT(id < labels.size(), "The `", key, "` label map of the guard model is not contiguous");
        labels[id] = label.get<std::string>();
    }
    return labels;
}

// Probability and index of the most likely class of every position of logits [batch, sequence, classes].
std::pair<std::vector<float>, std::vector<size_t>> softmax_max(ov::Tensor logits) {
    OPENVINO_ASSERT(logits.get_element_type() == ov::element::f32, "Guard model logits must be f32");
    const size_t num_classes = logits.get_shape().back();
    const ov::Tensor rows(logits.get_element_type(), {logits.get_size() / num_classes, num_classes}, logits.data());
    std::vector<float> probabilities;
    std::vector<size_t> indices;
    for (const auto& scores : apply_activation(rows, ClassificationActivation::SOFTMAX)) {
        const auto best = std::max_element(scores.begin(), scores.end());
        probabilities.push_back(*best);
        indices.push_back(best - scores.begin());
    }
    return {probabilities, indices};
}

/// Backend for guard models that score every token through dedicated classification heads.
///
/// The model keeps the conversation in its KV cache when it was exported with the token-classification-with-past
/// task, in which case only the new tokens have to be submitted.
class TokenClassifierGuard : public GuardBackend {
public:
    TokenClassifierGuard(const std::filesystem::path& models_path,
                         const std::string& device,
                         const ov::AnyMap& properties,
                         const TokenClassifierGuardSpec& spec,
                         const nlohmann::json& config)
        : GuardBackend(device, Tokenizer(models_path)),
          m_spec(spec) {
        for (const GuardHead& head :
             {spec.prompt_risk, spec.prompt_category, spec.response_risk, spec.response_category}) {
            m_labels_by_head[head.output_name] = read_label_map(config, head.label_map_key);
        }
        ov::AnyMap plugin_properties = properties;
        utils::extract_extensions_to_core(plugin_properties);
        m_request = utils::singleton_core()
                        .compile_model(models_path / "openvino_model.xml", device, plugin_properties)
                        .create_infer_request();
        m_stateful = !m_request.query_state().empty();
    }

    bool is_token_level() const override {
        return true;
    }

    bool is_incremental() const override {
        return m_stateful;
    }

    std::vector<std::string> get_labels() const override {
        std::set<std::string> labels;
        for (const GuardHead& head : {m_spec.prompt_risk, m_spec.response_risk}) {
            const auto& head_labels = m_labels_by_head.at(head.output_name);
            labels.insert(head_labels.begin(), head_labels.end());
        }
        return {labels.begin(), labels.end()};
    }

    std::vector<std::string> get_default_blocking_labels() const override {
        return m_spec.default_blocking_labels;
    }

    void reset() override {
        if (m_stateful) {
            m_request.reset_state();
        }
        m_past_length = 0;
    }

    void validate_target(const Tokenizer& target_tokenizer) const override {
        // The model consumes the token ids of the guarded model directly and cannot re-tokenize them.
        const std::vector<std::string>& guard_vocab = m_tokenizer.get_vocab_vector();
        const std::vector<std::string>& target_vocab = target_tokenizer.get_vocab_vector();
        OPENVINO_ASSERT(guard_vocab == target_vocab,
                        "A token classifier guard and the guarded model must share a tokenizer, but their "
                        "vocabularies differ (",
                        guard_vocab.size(),
                        " vs ",
                        target_vocab.size(),
                        " tokens).");
    }

    std::vector<int64_t> encode_conversation(const ChatHistory& conversation, GuardScope scope) override {
        const std::string prompt = m_tokenizer.apply_chat_template(conversation, scope == GuardScope::PROMPT);
        const ov::Tensor input_ids = m_tokenizer.encode(prompt, ov::genai::add_special_tokens(false)).input_ids;
        const int64_t* data = input_ids.data<int64_t>();
        return {data, data + input_ids.get_size()};
    }

    std::vector<GuardVerdict> moderate_conversations(const std::vector<ChatHistory>& conversations,
                                                     GuardScope scope,
                                                     const std::vector<std::string>& blocking_labels) override {
        std::vector<GuardVerdict> verdicts;
        for (size_t batch_index = 0; batch_index < conversations.size(); ++batch_index) {
            std::vector<int64_t> token_ids = encode_conversation(conversations[batch_index], scope);
            reset();
            // The conversation is summarised by the verdict of its last token
            GuardVerdict verdict =
                moderate_token_ids(ov::Tensor(ov::element::i64, {token_ids.size()}, token_ids.data()),
                                   scope,
                                   blocking_labels,
                                   {},
                                   0)
                    .at(0)
                    .back();
            verdict.batch_index = batch_index;
            verdicts.push_back(std::move(verdict));
        }
        return verdicts;
    }

    std::vector<std::vector<GuardVerdict>> moderate_token_ids(const ov::Tensor& token_ids,
                                                              GuardScope scope,
                                                              const std::vector<std::string>& blocking_labels,
                                                              const std::optional<ov::Tensor>& attention_mask,
                                                              size_t token_offset) override {
        OPENVINO_ASSERT(token_ids.get_element_type() == ov::element::i64, "Token ids must be an i64 tensor");
        const ov::Shape& shape = token_ids.get_shape();
        OPENVINO_ASSERT(shape.size() == 1 || shape.size() == 2,
                        "Expected token ids of rank 1 or 2, but got a tensor of rank ",
                        shape.size());
        const size_t batch_size = shape.size() == 2 ? shape[0] : 1;
        const size_t sequence_length = shape.back();
        OPENVINO_ASSERT(sequence_length > 0, "Token ids must not be empty");
        const size_t total_length = m_past_length + sequence_length;

        ov::Tensor mask(ov::element::i64, {batch_size, total_length});
        if (attention_mask.has_value()) {
            OPENVINO_ASSERT(attention_mask->get_element_type() == ov::element::i64,
                            "attention_mask must be an i64 tensor");
            OPENVINO_ASSERT(attention_mask->get_size() == mask.get_size(),
                            "attention_mask must cover the ",
                            m_past_length,
                            " tokens already in the KV cache plus the ",
                            sequence_length,
                            " new ones, but has shape ",
                            attention_mask->get_shape(),
                            ". Call reset() before classifying an unrelated sequence.");
            std::copy_n(attention_mask->data<int64_t>(), mask.get_size(), mask.data<int64_t>());
        } else {
            std::fill_n(mask.data<int64_t>(), mask.get_size(), 1);
        }

        // Derived from the mask rather than from a plain range so that left-padded batches keep the padding out of
        // the positions.
        ov::Tensor position_ids(ov::element::i64, {batch_size, sequence_length});
        for (size_t row = 0; row < batch_size; ++row) {
            const int64_t* mask_row = mask.data<int64_t>() + row * total_length;
            int64_t position = std::accumulate(mask_row, mask_row + m_past_length, int64_t{0});
            for (size_t i = 0; i < sequence_length; ++i) {
                position += mask_row[m_past_length + i];
                position_ids.data<int64_t>()[row * sequence_length + i] = std::max<int64_t>(position - 1, 0);
            }
        }

        m_request.set_tensor("input_ids",
                             ov::Tensor(ov::element::i64, {batch_size, sequence_length}, token_ids.data()));
        m_request.set_tensor("attention_mask", mask);
        m_request.set_tensor("position_ids", position_ids);
        if (m_stateful) {
            ov::Tensor beam_idx(ov::element::i32, {batch_size});
            std::iota(beam_idx.data<int32_t>(), beam_idx.data<int32_t>() + batch_size, 0);
            m_request.set_tensor("beam_idx", beam_idx);
        }
        m_request.infer();
        if (m_stateful) {
            m_past_length = total_length;
        }

        const GuardHead& risk_head = scope == GuardScope::PROMPT ? m_spec.prompt_risk : m_spec.response_risk;
        const GuardHead& category_head =
            scope == GuardScope::PROMPT ? m_spec.prompt_category : m_spec.response_category;
        const auto classify = [&](const GuardHead& head) {
            const ov::Tensor logits = m_request.get_tensor(head.output_name);
            const ov::Shape expected{batch_size, sequence_length, m_labels_by_head.at(head.output_name).size()};
            OPENVINO_ASSERT(logits.get_shape() == expected,
                            "Guard model output `",
                            head.output_name,
                            "` must have shape ",
                            expected,
                            " to match its label map, but got ",
                            logits.get_shape());
            return softmax_max(logits);
        };
        const auto [risk_scores, risk_indices] = classify(risk_head);
        const auto [category_scores, category_indices] = classify(category_head);
        const auto& risk_labels = m_labels_by_head.at(risk_head.output_name);
        const auto& category_labels = m_labels_by_head.at(category_head.output_name);

        std::vector<std::vector<GuardVerdict>> verdicts(batch_size);
        for (size_t row = 0; row < batch_size; ++row) {
            for (size_t i = 0; i < sequence_length; ++i) {
                const size_t position = row * sequence_length + i;
                GuardVerdict verdict;
                verdict.label = risk_labels.at(risk_indices[position]);
                verdict.flagged = contains_label(blocking_labels, verdict.label);
                verdict.scope = scope;
                verdict.categories = {category_labels.at(category_indices[position])};
                verdict.score = risk_scores[position];
                verdict.category_scores = {category_scores[position]};
                verdict.batch_index = row;
                verdict.token_index = token_offset + i;
                verdicts[row].push_back(std::move(verdict));
            }
        }
        return verdicts;
    }

private:
    TokenClassifierGuardSpec m_spec;
    // Labels of every head, indexed by class id.
    std::map<std::string, std::vector<std::string>> m_labels_by_head;
    ov::InferRequest m_request;
    bool m_stateful = false;
    size_t m_past_length = 0;
};

}  // namespace

std::shared_ptr<GuardBackend> make_token_classifier_guard(const std::filesystem::path& models_path,
                                                          const std::string& device,
                                                          const ov::AnyMap& properties) {
    std::ifstream config_file(models_path / "config.json");
    if (!config_file.is_open()) {
        return nullptr;
    }
    const nlohmann::json config = nlohmann::json::parse(config_file);
    std::vector<std::string> architectures;
    utils::read_json_param(config, "architectures", architectures);
    for (const auto& architecture : architectures) {
        if (auto it = TOKEN_CLASSIFIER_GUARD_ARCHITECTURES.find(architecture);
            it != TOKEN_CLASSIFIER_GUARD_ARCHITECTURES.end()) {
            return std::make_shared<TokenClassifierGuard>(models_path, device, properties, it->second, config);
        }
    }
    return nullptr;
}

}  // namespace ov::genai
