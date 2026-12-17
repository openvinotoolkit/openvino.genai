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

## Keeping cached prefixes for later requests

A request can ask the prefix cache to keep its blocks longer after it finishes, or to overwrite them first, with
`cache_retention`. This helps when the caller knows which context will be reused, for example an agent that waits for a
tool result and then continues the same conversation:

```python
import datetime
import openvino_genai as ov_genai

# Keep this context for up to 5 minutes after the request finishes.
generation_config.cache_retention = ov_genai.CacheRetentionConfig(priority=10, ttl=datetime.timedelta(minutes=5))
# The last call of a task that won't be continued: its blocks are overwritten first.
last_call_config.cache_retention = ov_genai.CacheRetentionConfig(priority=-1)
```

- Blocks with a lower retention priority are overwritten first; blocks without a hint have priority 0. Among blocks
  of the same priority, the [eviction order](#eviction-order) above applies.
- A block shared by several requests keeps the highest unexpired priority among them, so one request's negative hint
  doesn't drop a prefix that other requests share.
- After `ttl` the hint expires. A `ttl` of 0 expires at once, so the context isn't protected ("no pin"). Without `ttl`
  the hint doesn't expire: it lasts until the block is overwritten or its scope updates or releases it, so set a `ttl`
  for per-session hints.
- A request without a hint adds priority 0, so a block that an earlier request marked `-1` but that is used again is
  no longer overwritten first.
- The hint changes only which cached block is overwritten first. It never delays or preempts a running request.
- A cancelled request adds no hint: cancelling means its context isn't needed. An agent that pauses, for example to
  wait for a tool, should let its request finish so that the hint applies.

### Changing a hint after the request finished

Each hint is a hold on the request's cached blocks: a "keep this" note with an owner, a priority and an expiry. A
block can carry holds of several owners and counts as its highest unexpired one. Give a hint a `scope`, for example an
agent or session id, to change or remove that owner's holds later through `get_prefix_cache()`:

```python
config.cache_retention = ov_genai.CacheRetentionConfig(priority=30, ttl=datetime.timedelta(minutes=5), scope="agent-1")
# ... the request finishes; later the agent waits for a tool:
prefix_cache = pipe.get_prefix_cache()
prefix_cache.update_retention(ov_genai.CacheRetentionConfig(priority=20, ttl=datetime.timedelta(minutes=1), scope="agent-1"))
# The agent is done:
prefix_cache.release_retention("agent-1")
```

- A block keeps one hold per scope: a later hint or update of the same scope replaces it.
- `release_retention()` removes only that scope's holds. A prefix that other scopes share keeps their holds.
- Neither call frees a block: they change only the order in which the cache overwrites blocks no request uses.
- Each call waits for the current `step()` and returns the number of KV blocks it changed.
- Scope names are not authenticated. A serving layer must keep the scopes of different tenants apart, for example with
  a tenant prefix.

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
