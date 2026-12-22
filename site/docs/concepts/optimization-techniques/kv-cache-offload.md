---
sidebar_position: 6
---

# KV Cache Offload

## Overview

With [prefix caching](./prefix-caching.md), a block of the paged KV cache can be reused by a later request that starts with the same tokens, but only while the block is still in device memory. **KV cache offload** adds a second level behind it: a block that is about to be overwritten is first copied to a store on an SSD, and a later request that shares the prefix reads it back instead of recomputing it. It is available in `ContinuousBatchingPipeline`, and in `LLMPipeline` and `VLMPipeline` when they run on the PagedAttention backend (see [Continuous Batching](./continuous-batching.md)).

Offload is best effort. A store that fails or runs out of space only costs recomputation of the affected blocks; it never fails a request.

## Enabling Offload

Offload is configured through `SchedulerConfig`:

```python
import openvino_genai as ov_genai

scheduler_config = ov_genai.SchedulerConfig()
scheduler_config.enable_prefix_caching = True   # offloaded blocks are found again through the prefix hash
scheduler_config.cache_offload = ov_genai.CacheOffloadConfig(
    ssd_cache_capacity_gb=16,                   # budget of the SSD tier, in GiB
    kv_cache_dir="/mnt/ssd/kv_cache",           # existing, writable directory
)

pipe = ov_genai.ContinuousBatchingPipeline(models_path, scheduler_config, "GPU")
```

```cpp
#include "openvino/genai/continuous_batching_pipeline.hpp"

ov::genai::SchedulerConfig scheduler_config;
scheduler_config.enable_prefix_caching = true;
ov::genai::CacheOffloadConfig offload;
offload.ssd_cache_capacity_gb = 16;
offload.kv_cache_dir = "/mnt/ssd/kv_cache";
scheduler_config.cache_offload = offload;

ov::genai::ContinuousBatchingPipeline pipe(models_path, scheduler_config, "GPU");
```

Offload needs `enable_prefix_caching`. It cannot be combined with `use_cache_eviction`, `use_sparse_attention`, or models whose sparse attention keeps an index cache per block; the pipeline rejects these configurations at creation.

Setting `cache_offload` enables offload. The size of the store is set with `ssd_cache_capacity_gb` (GiB, fractions allowed), and `kv_cache_dir` has to name an existing, writable directory. All fields are described in [src/cpp/include/openvino/genai/cache_offload.hpp](../../../../src/cpp/include/openvino/genai/cache_offload.hpp).

## What Is Reused, and When

The default store is a set of files in a private directory under `kv_cache_dir`. The directory belongs to one pipeline and is deleted when the pipeline is destroyed, so blocks are reused within one run: when a block has been evicted from device memory and the same prefix comes back. A block that was never evicted is not in the store, unless `write_policy=CacheOffloadWritePolicy.WRITE_THROUGH` stores every block right after the forward pass that completed it instead of only when it is about to be overwritten.

```python
scheduler_config.cache_offload = ov_genai.CacheOffloadConfig(
    ssd_cache_capacity_gb=16,
    kv_cache_dir="/mnt/ssd/kv_cache",
    write_policy=ov_genai.CacheOffloadWritePolicy.WRITE_THROUGH,
)
```

## Behavior Changes

* A model with linear attention layers is offloaded as a hybrid model without any further setting: the linear-attention state is stored beside the KV blocks under one shared budget (see below).
* Offload is configured with the flat fields of `CacheOffloadConfig` (`ssd_cache_capacity_gb`, `kv_cache_dir`, `write_policy`); there is no per-tier setting.

## Hybrid Models

For models with linear attention layers (see [Hybrid Attention Models Cache](./hybrid-attention-models-cache.md)), offload covers the linear-attention state as well. The budget is shared: the host splits `ssd_cache_capacity_gb` over the KV blocks and the checkpoints so that both cover the same number of tokens, and the pipeline fails to start when the budget cannot hold one block of each.

## Related Material

* [Prefix Caching](./prefix-caching.md)
* [Continuous Batching](./continuous-batching.md)
