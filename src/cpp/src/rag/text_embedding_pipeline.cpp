// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "openvino/genai/rag/text_embedding_pipeline.hpp"

#include <fstream>
#include <utility>

#include <nlohmann/json.hpp>

#include "json_utils.hpp"
#include "logger.hpp"
#include "npu/text_embedding_pipeline.hpp"
#include "openvino/core/except.hpp"
#include "openvino/genai/tokenizer.hpp"
#include "text_embedding_utils.hpp"
#include "utils.hpp"

namespace {
using namespace ov::genai;
using namespace ov;

std::optional<size_t> read_max_position_embeddings(const std::filesystem::path& models_path) {
    // config.json not found. Skip parameters initialization from file, use defaults.
    const std::filesystem::path& json_path = models_path / "config.json";
    if (!std::filesystem::exists(json_path)) {
        return std::nullopt;
    }

    using ov::genai::utils::read_json_param;

    std::ifstream f(json_path);
    OPENVINO_ASSERT(f.is_open(), "Failed to open '", json_path);

    nlohmann::json data = nlohmann::json::parse(f);

    std::optional<size_t> max_position_embeddings;
    read_json_param(data, "max_position_embeddings", max_position_embeddings);
    return max_position_embeddings;
}

}  // namespace

namespace ov {
namespace genai {
using utils::read_anymap_param;

TextEmbeddingPipeline::Config::Config(const ov::AnyMap& properties) {
    read_anymap_param(properties, ov::genai::max_length.name(), max_length);
    read_anymap_param(properties, ov::genai::pad_to_max_length.name(), pad_to_max_length);
    read_anymap_param(properties, ov::genai::batch_size.name(), batch_size);
    read_anymap_param(properties, ov::genai::pooling_type.name(), pooling_type);
    read_anymap_param(properties, ov::genai::normalize.name(), normalize);
    read_anymap_param(properties, ov::genai::embed_instruction.name(), embed_instruction);
    read_anymap_param(properties, ov::genai::query_instruction.name(), query_instruction);
    read_anymap_param(properties, ov::genai::padding_side.name(), padding_side);
};

void TextEmbeddingPipeline::Config::validate() const {
    if (max_length.has_value()) {
        OPENVINO_ASSERT(max_length.value() > 0, "max_length should be greater than 0");
    }

    if (batch_size.has_value()) {
        OPENVINO_ASSERT(batch_size.value() > 0, "batch_size should be greater than 0");
    }
}

class TextEmbeddingPipeline::TextEmbeddingPipelineImpl {
public:
    TextEmbeddingPipelineImpl(const std::filesystem::path& models_path,
                              const std::string& device,
                              const Config& config,
                              const ov::AnyMap& properties = {})
        : m_config{config},
          m_tokenizer{models_path},
          m_max_position_embeddings{read_max_position_embeddings(models_path)} {
        m_config.validate();

        ov::Core core = utils::singleton_core();

        auto model = core.read_model(models_path / "openvino_model.xml", {}, std::as_const(properties));

        bool is_seq_len_fixed = true;
        m_tokenization_params.insert({truncation.name(), true});

        if (m_config.max_length) {
            m_tokenization_params.insert({max_length.name(), *m_config.max_length});
        } else {
            is_seq_len_fixed = false;
        }

        if (m_config.pad_to_max_length) {
            m_tokenization_params.insert({pad_to_max_length.name(), *m_config.pad_to_max_length});
            is_seq_len_fixed &= m_config.pad_to_max_length.value();
        } else {
            is_seq_len_fixed = false;
        }

        if (m_config.padding_side) {
            m_tokenization_params.insert({padding_side.name(), *m_config.padding_side});
        }

        if (device == "NPU") {
            m_request = create_text_embedding_npu_request(model,
                                                          m_config,
                                                          properties,
                                                          m_max_position_embeddings,
                                                          is_seq_len_fixed);
            m_post_request = create_text_embedding_npu_post_request(model, m_config);
        } else {
            if (m_config.batch_size.has_value() || m_config.max_length.has_value()) {
                utils::reshape_model(model, m_config, m_max_position_embeddings);
            }
            model = utils::apply_postprocessing(model, m_config);
            auto compiled_model = core.compile_model(model, device, properties);
            utils::print_compiled_model_properties(compiled_model, "text embedding model");
            m_request = compiled_model.create_infer_request();
        }
    };

    EmbeddingResults embed_documents(const std::vector<std::string>& texts) {
        start_embed_documents_async(texts);
        return wait_embed_documents();
    };

    EmbeddingResults embed(const std::vector<std::string>& texts, const std::string& prompt) {
        auto formatted_texts = format_texts(texts, prompt);
        start_embed_async(formatted_texts);
        return wait_embed_documents();
    };

    void start_embed_documents_async(const std::vector<std::string>& texts) {
        auto formatted_texts = format_texts(texts);
        start_embed_async(formatted_texts);
    };

    EmbeddingResults wait_embed_documents() {
        return wait_embed();
    };

    EmbeddingResult embed_query(const std::string& text) {
        start_embed_query_async(text);
        return wait_embed_query();
    };

    void start_embed_query_async(const std::string& text) {
        std::vector<std::string> formatted_query{format_query(text)};
        start_embed_async(formatted_query);
    };

    EmbeddingResult wait_embed_query() {
        const EmbeddingResults results = wait_embed();
        if (auto floats = std::get_if<std::vector<std::vector<float>>>(&results)) {
            return (*floats)[0];
        } else if (auto int8s = std::get_if<std::vector<std::vector<int8_t>>>(&results)) {
            return (*int8s)[0];
        } else if (auto uint8s = std::get_if<std::vector<std::vector<uint8_t>>>(&results)) {
            return (*uint8s)[0];
        }
        OPENVINO_THROW("Embedding result type is not supported");
    };

private:
    Tokenizer m_tokenizer;
    InferRequest m_request;
    InferRequest m_post_request;
    Config m_config;
    AnyMap m_tokenization_params;
    std::optional<size_t> m_max_position_embeddings;
    ov::Tensor m_attention_mask;

    ov::Tensor post_model_infer(const ov::Tensor& input) {
        if (!m_post_request) {
            return input;
        }

        const auto input_shape = input.get_shape();
        const size_t batch_size = input_shape[0];
        const size_t sequence_length = input_shape[1];
        const auto mask_shape = m_attention_mask.get_shape();
        OPENVINO_ASSERT(mask_shape.size() == 2 && mask_shape[0] == batch_size,
                        "Attention mask batch mismatch: expected ",
                        batch_size,
                        " rows, but got shape ",
                        mask_shape);
        const size_t original_sequence_length = mask_shape[1];
        OPENVINO_ASSERT(sequence_length >= original_sequence_length,
                        "Attention mask size mismatch: expected at least ",
                        original_sequence_length,
                        " elements, but got ",
                        sequence_length);

        // Create attention mask tensor matching the embedding output shape
        ov::Tensor attention_mask_tensor{ov::element::i64, {batch_size, sequence_length}};
        int64_t* attention_mask_data = attention_mask_tensor.data<int64_t>();

        // When prefill-chunk is enabled, the input sequence length is aligned to the chunk size.
        // For example, if the input sequence length is 3800 and the chunk size is 1024, the input
        // sequence length will be reset to 4096. In this case, each row of attention_mask_tensor has
        // 4096 elements, which is more than the original 3800. The remaining elements of every row
        // are zero-filled to ensure correct masking behavior.
        std::fill_n(attention_mask_data, attention_mask_tensor.get_size(), 0);

        // Copy original attention mask row by row
        const int64_t* original_mask_data = m_attention_mask.data<const int64_t>();
        for (size_t batch = 0; batch < batch_size; ++batch) {
            std::copy_n(original_mask_data + batch * original_sequence_length,
                        original_sequence_length,
                        attention_mask_data + batch * sequence_length);
        }

        // Run post-processing inference
        m_post_request.set_tensor("attention_mask", attention_mask_tensor);
        m_post_request.set_tensor("embedding_hidden_state", input);
        m_post_request.infer();

        return m_post_request.get_tensor("last_hidden_state");
    }

    void start_embed_async(std::vector<std::string>& texts) {
        // an empty batch would run inference on 0-row tensors and read back an uninitialized or stale output
        OPENVINO_ASSERT(!texts.empty(), "List of texts passed to pipeline should not be empty");

        if (m_config.batch_size.has_value()) {
            // if batch_size is set, model shape is fixed
            // provide user friendly error message if number of texts is not equal to batch_size
            OPENVINO_ASSERT(texts.size() == *m_config.batch_size,
                            "Number of texts passed to pipeline should be equal to batch_size(",
                            *m_config.batch_size,
                            ")");
        }

        const auto encoded = m_tokenizer.encode(texts, m_tokenization_params);
        m_request.set_tensor("input_ids", encoded.input_ids);
        m_request.set_tensor("attention_mask", encoded.attention_mask);

        m_attention_mask = encoded.attention_mask;

        // fill token_type_ids
        // todo: pass token_type_ids from tokenizer
        if (utils::has_token_type_ids_input(m_request.get_compiled_model().inputs())) {
            ov::Tensor token_type_ids{ov::element::i64, encoded.input_ids.get_shape()};
            std::fill_n(token_type_ids.data<int64_t>(), encoded.input_ids.get_size(), 0);
            m_request.set_tensor("token_type_ids", token_type_ids);
        }

        m_request.start_async();
    };

    EmbeddingResults wait_embed() {
        m_request.wait();

        // [batch_size, hidden_size]
        const auto last_hidden_state = m_request.get_tensor("last_hidden_state");
        return to_embedding_result(post_model_infer(last_hidden_state));
    };

    std::vector<std::string> format_texts(const std::vector<std::string>& texts) {
        if (!m_config.embed_instruction) {
            return texts;
        }

        std::vector<std::string> formatted;
        formatted.reserve(texts.size());

        for (auto& text : texts) {
            formatted.emplace_back(*m_config.embed_instruction + text);
        }
        return formatted;
    }

    std::vector<std::string> format_texts(const std::vector<std::string>& texts, const std::string& prompt) {
        std::vector<std::string> formatted;
        formatted.reserve(texts.size());

        for (const std::string& text : texts) {
            formatted.emplace_back(prompt + text);
        }
        return formatted;
    }

    std::string format_query(const std::string& text) {
        if (!m_config.query_instruction) {
            return text;
        }

        return *m_config.query_instruction + text;
    }

    EmbeddingResults to_embedding_result(const Tensor& last_hidden_state) {
        const float* last_hidden_state_data = last_hidden_state.data<float>();

        std::vector<std::vector<float>> result;
        const auto shape = last_hidden_state.get_shape();

        const size_t batch_size = shape[0];
        const size_t hidden_size = shape[1];

        for (size_t batch = 0; batch < batch_size; batch++) {
            const auto batch_offset = batch * hidden_size;
            const float* batch_data = last_hidden_state_data + batch_offset;
            const std::vector<float> batch_result(batch_data, batch_data + hidden_size);
            result.push_back(batch_result);
        }

        return result;
    }
};

TextEmbeddingPipeline::TextEmbeddingPipeline(const std::filesystem::path& models_path,
                                             const std::string& device,
                                             const Config& config,
                                             const ov::AnyMap& properties) {
    m_impl = std::make_unique<TextEmbeddingPipelineImpl>(models_path, device, config, properties);
};

TextEmbeddingPipeline::TextEmbeddingPipeline(const std::filesystem::path& models_path,
                                             const std::string& device,
                                             const ov::AnyMap& properties) {
    const auto plugin_properties = utils::remove_config_properties(properties);

    m_impl = std::make_unique<TextEmbeddingPipelineImpl>(models_path, device, Config(properties), plugin_properties);
};

EmbeddingResults TextEmbeddingPipeline::embed_documents(const std::vector<std::string>& texts) {
    return m_impl->embed_documents(texts);
}

EmbeddingResults TextEmbeddingPipeline::embed(const std::vector<std::string>& texts, const std::string& prompt) {
    return m_impl->embed(texts, prompt);
}

void TextEmbeddingPipeline::start_embed_documents_async(const std::vector<std::string>& texts) {
    return m_impl->start_embed_documents_async(texts);
}

EmbeddingResults TextEmbeddingPipeline::wait_embed_documents() {
    return m_impl->wait_embed_documents();
}

EmbeddingResult TextEmbeddingPipeline::embed_query(const std::string& text) {
    return m_impl->embed_query(text);
}

void TextEmbeddingPipeline::start_embed_query_async(const std::string& text) {
    return m_impl->start_embed_query_async(text);
}

EmbeddingResult TextEmbeddingPipeline::wait_embed_query() {
    return m_impl->wait_embed_query();
}

TextEmbeddingPipeline::~TextEmbeddingPipeline() = default;

}  // namespace genai
}  // namespace ov
