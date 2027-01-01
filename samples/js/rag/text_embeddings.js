// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { TextEmbeddingPipeline, PoolingType } from 'openvino-genai-node';
import { basename } from 'node:path';

main();

async function main() {
    const modelPath = process.argv[2];
    const texts = process.argv.slice(3);

    const usageCommand = `Usage: node ${basename(process.argv[1])} <MODEL_DIR> '<TEXT 1>' ['<TEXT 2>' ...]`;
    if (!modelPath) {
        console.error('Please specify path to model directory');
        console.error(usageCommand);
        process.exit(1);
    }
    if (!texts.length) {
        console.error('Please specify prompt');
        console.error(usageCommand);
        process.exit(1);
    }

    const device = 'CPU'; // GPU can be used as well
    const config = {
        // BAAI/bge-small-en-v1.5 from the README uses CLS pooling. Use MEAN for models trained with mean pooling.
        'pooling_type': PoolingType.CLS
    };

    const pipeline = await TextEmbeddingPipeline(modelPath, device, config);

    const documentsEmbeddings = await pipeline.embedDocuments(texts);
    const query = 'What is the capital of France?';
    const queryEmbedding = await pipeline.embedQuery(query);

    // Embeddings are L2-normalized by default, so the dot product is the cosine similarity
    console.log(`Similarity to the query: ${query}`);
    documentsEmbeddings.forEach((documentEmbedding, index) => {
        let similarity = 0;
        for (let i = 0; i < queryEmbedding.length; i++) {
            similarity += queryEmbedding[i] * documentEmbedding[i];
        }
        console.log(`Document ${index} (score: ${similarity.toFixed(4)}): ${texts[index]}`);
    });
}
