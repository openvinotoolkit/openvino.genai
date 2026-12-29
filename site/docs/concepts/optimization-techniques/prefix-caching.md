---
sidebar_position: 4
---

# Prefix Caching

## Overview
**Prefix Caching** reuses the KV cache of a prompt prefix that an earlier request already processed, instead of computing it again. When a new prompt starts with the same tokens as a previous one, only the new part of the prompt goes through prefill, which reduces time to first token (TTFT). It helps most when long prefixes repeat across requests, for example:

* the same system prompt sent with every request,
* the same document queried several times in a RAG pipeline,
* the earlier turns of a chat that are resent with each new message.

:::info
Prefix caching requires the PagedAttention backend, see [Continuous Batching](./continuous-batching.md).
:::

## How Prefixes Are Reused
With PagedAttention, the KV cache is stored in fixed-size blocks. Each full block gets a hash computed from its own content and the hash of the block before it, so two blocks have the same hash only if the whole prefix up to and including that block is the same. When a new request arrives, the pipeline looks up the hashes of its prompt blocks, restores the longest matching prefix from the cache, and starts prefill after it.

Because a block hash depends on everything before it, reuse always starts from the first token of the prompt. A prompt that shares text with an earlier prompt only in the middle or at the end does not benefit. When two prompts diverge, reuse stops at the last full block they share, so a common prefix shorter than one block (for example, 32 tokens on CPU) is not reused.

:::info
For `VLMPipeline`, block hashes are computed from the input embeddings rather than only from token IDs, so images and videos are part of the prefix. Matching text alone is not enough: a cached prefix is reused only if both the text and the visual inputs in it are identical. Changing an image invalidates the cache from the position where that image appears onwards.
:::

## Enable or Disable Prefix Caching
When no `SchedulerConfig` is passed, `LLMPipeline` and `VLMPipeline` on CPU and GPU use the PagedAttention backend where supported, with a latency-oriented scheduler configuration that has prefix caching enabled. `ContinuousBatchingPipeline` always takes a `SchedulerConfig`, and a newly created `SchedulerConfig` has prefix caching disabled.

Prefix caching is not supported for VLMs with bidirectional image attention, such as Gemma 3. For these models it is disabled by default, and `VLMPipeline` fails to initialize if `enable_prefix_caching` is set to `True`.

Passing your own `SchedulerConfig` replaces the default configuration entirely, so set `enable_prefix_caching` explicitly whenever you pass one:

<LanguageTabs>
    <TabItemPython>
        ```python showLineNumbers
        import openvino_genai as ov_genai

        scheduler_config = ov_genai.SchedulerConfig()
        # highlight-next-line
        scheduler_config.enable_prefix_caching = True
        scheduler_config.cache_size = 2  # KV cache budget, in GB

        pipe = ov_genai.LLMPipeline(models_path, "CPU", scheduler_config=scheduler_config)

        system_prompt = (
            "You are a support assistant for OpenVINO users. "
            "Answer in plain English and use at most three sentences. "
            "If you are not sure about the answer, say so instead of guessing, "
            "and point the user to the documentation.\n"
        )
        for question in ["What is OpenVINO?", "What is a KV cache?"]:
            # The second call reuses the KV cache of the shared system prompt
            result = pipe.generate([system_prompt + question], max_new_tokens=50)
            print(result.texts[0])
            print(f"TTFT: {result.perf_metrics.get_ttft().mean:.2f} ms")
        ```
    </TabItemPython>
    <TabItemCpp>
        ```cpp showLineNumbers
        #include "openvino/genai/llm_pipeline.hpp"

        ov::genai::SchedulerConfig scheduler_config;
        // highlight-next-line
        scheduler_config.enable_prefix_caching = true;
        scheduler_config.cache_size = 2;  // KV cache budget, in GB

        ov::genai::LLMPipeline pipe(models_path, "CPU", ov::genai::scheduler_config(scheduler_config));

        std::string system_prompt =
            "You are a support assistant for OpenVINO users. "
            "Answer in plain English and use at most three sentences. "
            "If you are not sure about the answer, say so instead of guessing, "
            "and point the user to the documentation.\n";
        for (const std::string question : {"What is OpenVINO?", "What is a KV cache?"}) {
            // The second call reuses the KV cache of the shared system prompt
            auto result = pipe.generate(std::vector<std::string>{system_prompt + question}, ov::genai::max_new_tokens(50));
            std::cout << result.texts[0] << std::endl;
            std::cout << "TTFT: " << result.perf_metrics.get_ttft().mean << " ms" << std::endl;
        }
        ```
    </TabItemCpp>
</LanguageTabs>

:::tip
The same `scheduler_config` argument is accepted by `VLMPipeline` and `ContinuousBatchingPipeline`.
:::

:::info
`VLMPipeline` on NPU does not use the PagedAttention backend and does not accept `scheduler_config`.
:::

See [Supported Pipelines and Configuration](./continuous-batching.md#supported-pipelines-and-configuration) for how the attention backend is selected, and [`scheduler_config.hpp`](https://github.com/openvinotoolkit/openvino.genai/blob/master/src/cpp/include/openvino/genai/scheduler_config.hpp) for all `SchedulerConfig` parameters and their defaults.

## Cache Capacity and Eviction
With prefix caching enabled, the KV cache blocks of a finished request are not released. They stay in the cache, indexed by their hashes, so that later requests can reuse them. As a result, cache memory usage grows up to the configured limit instead of shrinking when requests finish.

The limit is set by `cache_size` (in GB) or `num_kv_blocks`. When both are `0`, the cache is allocated dynamically. When the cache is full and a new block is needed, the least recently used cached block is overwritten, so a prefix that has not been used for a long time may need to be computed again.

This overwriting of reusable cached blocks is separate from two related mechanisms:

* For models that combine attention layers with linear-attention layers, prefix caching also changes how the linear-attention state is stored, see [Hybrid Attention Model Cache Management](./hybrid-attention-models-cache.md).
* [KVCache Token Eviction](./kvcache-eviction-algorithm.md) limits the KV cache size of each individual sequence during generation, rather than managing cached blocks shared between requests.
