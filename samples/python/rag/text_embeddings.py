#!/usr/bin/env python3
# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import argparse
import openvino_genai


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    parser.add_argument("texts", nargs="+")
    args = parser.parse_args()

    device = "CPU"  # GPU can be used as well

    config = openvino_genai.TextEmbeddingPipeline.Config()
    # BAAI/bge-small-en-v1.5 from the README uses CLS pooling. Use MEAN for models trained with mean pooling.
    config.pooling_type = openvino_genai.TextEmbeddingPipeline.PoolingType.CLS

    pipeline = openvino_genai.TextEmbeddingPipeline(args.model_dir, device, config)

    documents_embeddings = pipeline.embed_documents(args.texts)
    query = "What is the capital of France?"
    query_embedding = pipeline.embed_query(query)

    # Embeddings are L2-normalized by default, so the dot product is the cosine similarity
    print(f"Similarity to the query: {query}")
    for index, document_embedding in enumerate(documents_embeddings):
        similarity = sum(q * d for q, d in zip(query_embedding, document_embedding))
        print(f"Document {index} (score: {similarity:.4f}): {args.texts[index]}")


if "__main__" == __name__:
    main()
