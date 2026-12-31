// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert";
import { describe, it, before } from "node:test";
import { createTestImageTensor, createTestVideoTensor } from "./utils.js";
import {
  Tokenizer,
  VLMPipeline,
  DecodedResults,
  VLMDecodedResults,
  ChatHistory,
} from "../dist/index.js";
import { VLMPipeline as VLM } from "../dist/pipelines/vlmPipeline.js";

const { VLM_PATH } = process.env;

if (!VLM_PATH) {
  throw new Error("Please set VLM_PATH environment variable to run the tests.");
}

describe("VLMPipeline stream() error handling", () => {
  it("rejects next() with a generation error that arrives while the consumer is busy", async () => {
    const pipe = new VLM(VLM_PATH, "CPU", {});
    // Mock the native pipeline: two chunks arrive, then a generation error.
    pipe.pipeline = {
      generate(_inputs, _images, _videos, streamer, _config, callback) {
        streamer("a");
        streamer("b");
        setTimeout(() => callback(new Error("generation failed")), 0);
      },
    };

    const stream = pipe.stream("prompt");
    // Let both chunks and the error arrive before the first next() call.
    await new Promise((resolve) => setTimeout(resolve, 20));

    const chunks = [];
    await assert.rejects(async () => {
      for await (const chunk of stream) {
        chunks.push(chunk);
      }
    }, /generation failed/);
    assert.deepStrictEqual(chunks, ["a", "b"]);
  });
});

// Skip tests on macOS due to insufficient memory
describe("VLMPipeline", { skip: process.platform === "darwin" }, () => {
  let pipeline, testImage1, testImage2, testVideo1, testVideo2;

  before(async () => {
    pipeline = await VLMPipeline(VLM_PATH, "CPU");
    testImage1 = createTestImageTensor();
    testImage2 = createTestImageTensor(50, 50);
    testVideo1 = createTestVideoTensor();
    testVideo2 = createTestVideoTensor(6, 64, 64);
  });

  it("should generate text without images", async () => {
    const result = await pipeline.generate("What is 2+2?", {
      generationConfig: {
        max_new_tokens: 20,
      },
    });

    assert.ok(result instanceof DecodedResults, "Result should be instance of DecodedResults");
    assert.ok(
      result instanceof VLMDecodedResults,
      "Result should be instance of VLMDecodedResults",
    );
    assert.ok(result.texts.length > 0, "Should generate some output");
  });

  it("should generate text with images", async () => {
    const result = await pipeline.generate("Compare these two images.", {
      images: [testImage1, testImage2],
      generationConfig: { max_new_tokens: 20 },
    });

    assert.strictEqual(result.texts.length, 1, "Should generate comparison");
  });

  it("should generate text with ChatHistory", async () => {
    const history = new ChatHistory();
    history.push({ role: "user", content: "What is in the image?" });
    const result = await pipeline.generate(history, {
      images: [testImage1],
      generationConfig: { max_new_tokens: 20 },
    });
    assert.ok(result instanceof VLMDecodedResults);
    assert.strictEqual(result.texts.length, 1);
  });

  it("should generate text with video input", async () => {
    const result = await pipeline.generate("Describe what happens in this video.", {
      videos: [testVideo1],
      generationConfig: {
        max_new_tokens: 20,
        temperature: 0,
      },
    });

    assert.strictEqual(result.texts.length, 1);
  });

  it("should generate with both image and video", async () => {
    const result = await pipeline.generate("Compare the image and video.", {
      images: [testImage1],
      videos: [testVideo2],
      generationConfig: { max_new_tokens: 20, temperature: 0 },
    });

    assert.strictEqual(result.texts.length, 1);
  });

  it("throw error on invalid streamer", async () => {
    await assert.rejects(
      pipeline.generate("What is 2+2?", {
        generationConfig: { max_new_tokens: 20 },
        streamer: () => {
          throw new Error("Test error");
        },
      }),
      /Test error/,
    );
  });

  it("throw error with invalid generationConfig", async () => {
    await assert.rejects(
      pipeline.generate("What is 2+2?", {
        generationConfig: { max_new_tokens: "five" },
      }),
      /vlm_inference_thread error/,
    );
  });

  it("should support streaming generation", async () => {
    const chunks = [];

    const stream = pipeline.stream("What do you see?", {
      images: [testImage1],
      generationConfig: {
        max_new_tokens: 15,
        temperature: 0,
      },
    });

    for await (const chunk of stream) {
      chunks.push(chunk);
    }

    assert.ok(chunks.length > 0, "Should receive streaming chunks");
    const fullOutput = chunks.join("");
    assert.ok(fullOutput.length > 0, "Combined chunks should form output");
  });

  it("should support streaming generation with ChatHistory", async () => {
    const history = new ChatHistory();
    history.push({ role: "user", content: "What do you see?" });
    const chunks = [];

    const stream = pipeline.stream(history, {
      images: [testImage1],
      generationConfig: {
        max_new_tokens: 15,
        temperature: 0,
      },
    });

    for await (const chunk of stream) {
      chunks.push(chunk);
    }

    assert.ok(chunks.length > 0, "Should receive streaming chunks with ChatHistory");
    const fullOutput = chunks.join("");
    assert.ok(fullOutput.length > 0, "Combined chunks should form output");
  });

  it("should return VLMDecodedResults with perfMetrics", async () => {
    const result = await pipeline.generate("Describe the image.", {
      images: [testImage2],
      generationConfig: {
        max_new_tokens: 10,
        temperature: 0,
      },
    });

    assert.ok(result, "Should return result");
    assert.ok(result.perfMetrics, "Should have perfMetrics");
    // Property from base PerformanceMetrics
    const numTokens = result.perfMetrics.getNumGeneratedTokens();
    assert.ok(typeof numTokens === "number", "getNumGeneratedTokens should return number");
    assert.ok(
      0 < numTokens && numTokens <= 10,
      "Number of tokens should be between 0 and max_new_tokens",
    );
    // VLM-specific properties
    const metricAndRawPairs = [
      [
        result.perfMetrics.getPrepareEmbeddingsDuration(),
        result.perfMetrics.vlmRawMetrics.prepareEmbeddingsDurations,
      ],
      [
        result.perfMetrics.getVisionEncodingDuration(),
        result.perfMetrics.vlmRawMetrics.visionEncodingDurations,
      ],
      [
        result.perfMetrics.getTextEmbeddingDuration(),
        result.perfMetrics.vlmRawMetrics.textEmbeddingDurations,
      ],
    ];

    for (const [metric, raw] of metricAndRawPairs) {
      assert.ok(typeof metric.mean === "number", "Metric should have mean value");
      assert.ok(Array.isArray(raw), "Raw metric should be an array");
      assert.ok(raw.length > 0, "Raw metric should have at least one value");
    }

    const audioEncodingDuration = result.perfMetrics.getAudioEncodingDuration();
    assert.ok(
      typeof audioEncodingDuration.mean === "number",
      "Audio encoding duration should be a number",
    );
    const { audioEncodingDurations } = result.perfMetrics.vlmRawMetrics;
    assert.ok(
      Array.isArray(audioEncodingDurations),
      "Raw audio encoding durations should be an array",
    );

    const totalImageSliceCount = result.perfMetrics.getTotalImageSliceCount();
    assert.ok(
      typeof totalImageSliceCount === "number",
      "Total image slice count should be a number",
    );
    const { perImageSliceCounts } = result.perfMetrics.vlmRawMetrics;
    assert.ok(
      Array.isArray(perImageSliceCounts),
      "perImageSliceCounts raw metric should be an array",
    );
    assert.ok(
      perImageSliceCounts.length > 0,
      "perImageSliceCounts raw metric should have at least one value",
    );
  });

  it("should accumulate VLM-specific perf metrics with add()", async () => {
    const generationConfig = { max_new_tokens: 10, temperature: 0 };
    const firstResult = await pipeline.generate("Describe the image.", {
      images: [testImage1],
      generationConfig,
    });
    const secondResult = await pipeline.generate("Compare these images.", {
      images: [testImage1, testImage2],
      generationConfig,
    });

    const firstMetrics = firstResult.perfMetrics;
    const secondMetrics = secondResult.perfMetrics;
    const rawMetricNames = [
      "prepareEmbeddingsDurations",
      "visionEncodingDurations",
      "audioEncodingDurations",
      "textEmbeddingDurations",
      "perImageSliceCounts",
    ];
    const expected = Object.fromEntries(
      rawMetricNames.map((name) => [
        name,
        [...firstMetrics.vlmRawMetrics[name], ...secondMetrics.vlmRawMetrics[name]],
      ]),
    );
    const expectedSliceCount =
      firstMetrics.getTotalImageSliceCount() + secondMetrics.getTotalImageSliceCount();

    // Populate cached statistics before add() to verify that accumulation refreshes them.
    firstMetrics.getPrepareEmbeddingsDuration();
    firstMetrics.getVisionEncodingDuration();
    firstMetrics.getTextEmbeddingDuration();
    firstMetrics.add(secondMetrics);

    for (const name of rawMetricNames) {
      assert.deepStrictEqual(
        firstMetrics.vlmRawMetrics[name],
        expected[name],
        `Should accumulate VLM raw metric ${name}`,
      );
    }
    assert.strictEqual(
      firstMetrics.getTotalImageSliceCount(),
      expectedSliceCount,
      "Should accumulate the total image slice count",
    );

    const durationMetrics = [
      ["prepareEmbeddingsDurations", () => firstMetrics.getPrepareEmbeddingsDuration()],
      ["visionEncodingDurations", () => firstMetrics.getVisionEncodingDuration()],
      ["textEmbeddingDurations", () => firstMetrics.getTextEmbeddingDuration()],
    ];
    for (const [rawMetricName, getMetric] of durationMetrics) {
      // Raw durations are in microseconds, the calculated statistics are in milliseconds.
      const durations = expected[rawMetricName].map((duration) => duration / 1000);
      const expectedMean =
        durations.reduce((sum, duration) => sum + duration, 0) / durations.length;
      assert.ok(
        Math.abs(getMetric().mean - expectedMean) < 1e-3,
        `Should recalculate the mean for ${rawMetricName} after accumulation`,
      );
    }
  });

  it("should get tokenizer from pipeline", () => {
    const tokenizer = pipeline.getTokenizer();
    assert.ok(tokenizer instanceof Tokenizer, "Should return tokenizer");
  });

  it("getGenerationConfig returns object with expected fields", async () => {
    const config = pipeline.getGenerationConfig();
    const result = await pipeline.generate("What is OpenVINO?", {
      generationConfig: { ...config, max_new_tokens: 5 },
    });
    assert.strictEqual(result.texts.length, 1);
  });

  it("setGenerationConfig updates config, getGenerationConfig returns updated values", async () => {
    const original = pipeline.getGenerationConfig();
    const originalMaxNewTokens = original.max_new_tokens;
    const config = { ...original, max_new_tokens: 5 };
    pipeline.setGenerationConfig(config);
    const newConfig = pipeline.getGenerationConfig();
    assert.deepEqual(config, newConfig);
    assert.notEqual(newConfig.max_new_tokens, originalMaxNewTokens);
    const result = await pipeline.generate("What is OpenVINO?", { generationConfig: newConfig });
    assert.strictEqual(result.texts.length, 1);
  });
});
