---
sidebar_position: 4
---

# Prefix Caching

> **Note:** This page is a work in progress.

## Eviction order

When no free cache block is left, a new block overwrites a cached block that no running request uses:

- The blocks of the request that finished longest ago are overwritten first. Blocks that a request restored from
  the cache count as used again when that request finishes.
- Within one request, the KV cache overwrites the last block first. A block can be restored only while all blocks
  before it are cached, so what stays cached is always a prefix that a later request can restore.
- For [hybrid-attention models](./hybrid-attention-models-cache.md), the linear-attention cache overwrites the
  earliest checkpoints of a request first. A request restores from its latest checkpoint; the earlier ones help
  only a prompt that shares a shorter prefix.

## Concurrent requests with a shared prefix

A request reuses the prompt blocks that earlier requests have already computed. Requests that arrive together,
such as agents started at the same time with the same instructions, find nothing computed yet, so by default each
of them computes the shared prefix. Set `share_in_flight_prefix` to compute it once:

```python
scheduler_config.enable_prefix_caching = True
scheduler_config.share_in_flight_prefix = True
```

A request whose next prompt block another running request is computing waits: it takes no token budget and no KV
blocks. It restores the block from the prefix cache once the block is computed, and stops waiting when the other
request finishes, is cancelled or is preempted. The generated text doesn't change;
`perf_metrics.get_num_prefix_cache_hit_tokens()` shows the tokens each request reused.

- Sharing works on whole KV cache blocks, so a shared prefix shorter than one block gives no gain.
- For [hybrid-attention models](./hybrid-attention-models-cache.md), a waiting request can continue only from a
  linear-attention checkpoint, so it reuses the shared prefix up to the last checkpoint inside it.
- Speculative decoding and prompt lookup decoding don't support `share_in_flight_prefix`; the pipeline throws.
