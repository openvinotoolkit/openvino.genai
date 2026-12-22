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
