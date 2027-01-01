// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <functional>
#include <iomanip>
#include <numeric>

#include "openvino/genai/rag/text_embedding_pipeline.hpp"

int main(int argc, char* argv[]) try {
    if (argc < 3) {
        throw std::runtime_error(std::string{"Usage: "} + argv[0] + " <MODEL_DIR> '<TEXT 1>' ['<TEXT 2>' ...]");
    }
    auto documents = std::vector<std::string>(argv + 2, argv + argc);
    std::string models_path = argv[1];

    std::string device = "CPU";  // GPU can be used as well

    ov::genai::TextEmbeddingPipeline::Config config;
    // BAAI/bge-small-en-v1.5 from the README uses CLS pooling. Use MEAN for models trained with mean pooling.
    config.pooling_type = ov::genai::TextEmbeddingPipeline::PoolingType::CLS;

    ov::genai::TextEmbeddingPipeline pipeline(models_path, device, config);

    ov::genai::EmbeddingResults documents_embeddings = pipeline.embed_documents(documents);
    std::string query = "What is the capital of France?";
    ov::genai::EmbeddingResult query_embedding = pipeline.embed_query(query);

    // The default config returns float embeddings
    const auto& documents_vectors = std::get<std::vector<std::vector<float>>>(documents_embeddings);
    const auto& query_vector = std::get<std::vector<float>>(query_embedding);

    // Embeddings are L2-normalized by default, so the dot product is the cosine similarity
    std::cout << "Similarity to the query: " << query << '\n';
    std::cout << std::fixed << std::setprecision(4);
    for (size_t index = 0; index < documents_vectors.size(); ++index) {
        double similarity = std::inner_product(query_vector.begin(),
                                               query_vector.end(),
                                               documents_vectors[index].begin(),
                                               0.0,
                                               std::plus<>(),
                                               [](float q, float d) {
                                                   return static_cast<double>(q) * d;
                                               });
        std::cout << "Document " << index << " (score: " << similarity << "): " << documents[index] << '\n';
    }
    std::cout << std::defaultfloat;
} catch (const std::exception& error) {
    try {
        std::cerr << error.what() << '\n';
    } catch (const std::ios_base::failure&) {
    }
    return EXIT_FAILURE;
} catch (...) {
    try {
        std::cerr << "Non-exception object thrown\n";
    } catch (const std::ios_base::failure&) {
    }
    return EXIT_FAILURE;
}
