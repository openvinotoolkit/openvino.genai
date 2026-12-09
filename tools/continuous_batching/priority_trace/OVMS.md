# Agentic serving features with KV cache offload: notes for OVMS testing

Branch `as/agentic-aware-scheduling-with-offloading-poc`. It combines the priority scheduling POC
([poc_report](poc_report/README.md)), the KV cache offload draft
([openvinotoolkit/openvino.genai#4680](https://github.com/openvinotoolkit/openvino.genai/pull/4680)) and the changes
that let them work together ([poc_offloading_integration](poc_offloading_integration/README.md)). It is a
proof of concept for testing; the offload API can still change in the review of #4680.

Everything below is continuous batching (`ContinuousBatchingPipeline` and `LLMPipeline` with the paged attention
backend). Every feature is off by default.

## Features

| Feature | What it does | How to enable |
|---|---|---|
| Request priority | Schedules higher-priority requests first; with `KEEP_IF_POSSIBLE`, takes KV cache from lower-priority requests when the higher ones need it. A released request continues from what stayed in the prefix cache. | `SchedulerConfig::priority_scheduling_config` (`preemption_mode`, `preemption_threshold`, `max_lower_priority_tokens_per_step`); per request `GenerationConfig::priority` (larger is higher) |
| Retention hints | When a request finishes, its cached blocks get a hold: the prefix cache overwrites blocks with lower priority first. Use a positive value for a session that will continue, a negative one for a last call. | Per request `GenerationConfig::cache_retention` = `CacheRetentionConfig{priority, ttl}`; set a `ttl` for per-session hints |
| In-flight prefix sharing | A request whose prefix another running request is computing waits for it instead of computing it again (parallel subagents, branches). | `SchedulerConfig::share_in_flight_prefix = true` (needs prefix caching) |
| Message-boundary checkpoints (hybrid models such as Qwen3.5) | Saves the linear-attention state at the end of the system prompt, at the start of the reply and at the end of the prefix cache hit, so the next turn continues from there. The default `INTERVAL` mode saves it every few thousand tokens and on Qwen3.5-4B reuses nothing for prompts below 2880 tokens. | `SchedulerConfig::linear_attention_checkpoint_mode = MESSAGE_BOUNDARY` (needs prefix caching; prompts rendered with the model's chat template) |
| KV cache offload | Copies KV blocks and linear-attention states from device memory to an SSD store and reads them back when a prompt needs them: after they were overwritten in device memory, or after a restart. | `SchedulerConfig::cache_offload` = `CacheOffloadConfig` (see below) |
| Offload store counters | Blocks written, read back and dropped, for KV and linear attention. | `PipelineMetrics::offload_kv_blocks_stored`, `offload_kv_blocks_loaded`, `offload_la_blocks_stored`, `offload_la_blocks_loaded`, `offload_blocks_dropped` |

How the features work together with offload:

- A request released by priority scheduling waits without KV blocks until the higher-priority requests leave it room,
  then reads the part of its context that was overwritten meanwhile back from the store instead of recomputing it.
- Retention hints decide what is written: blocks with a negative hint are never written, blocks with a positive hint
  are written when their request finishes.
- Message-boundary states are written and read back like KV blocks, keyed by the prefix that ends at the boundary.
- Only blocks whose tokens are all computed are written.

### `CacheOffloadConfig`

| Field | Meaning |
|---|---|
| `ssd_cache_capacity_gb`, `kv_cache_dir` | Size and directory of the SSD store. The built-in store allocates the whole capacity on disk when it opens. |
| `write_policy` | `ON_EVICT` (default): a block is written when it is about to be overwritten in device memory. `WRITE_THROUGH`: every block is written when its forward pass completes. |
| `reuse_ssd_cache` | Whether a store left by an earlier run of the same model is used (default) or purged. |
| `dram_cache_capacity_gb` | A host-memory tier; only a store plugin that supports it uses it. The built-in store has none. |
| `plugin` | A third-party store library; unset uses the built-in file store. |

The store keeps a copy: a block read back stays in the store, so evicting it again writes nothing.

## Suggested configurations

| Use case | Configuration |
|---|---|
| Agents and chats on a hybrid model | prefix caching, `MESSAGE_BOUNDARY`, retention hints per session, offload with `ON_EVICT` |
| More sessions than device memory holds | as above; offload is what keeps the sessions' contexts (section 6.1 of the integration report: −28% wall time, time to first token at step 4 from 9 s to 2.4 s) |
| Contexts that survive a restart | offload with `WRITE_THROUGH`; with `ON_EVICT`, a block that was never overwritten before the restart is lost |
| Interactive and batch requests on one server | priority scheduling with `KEEP_IF_POSSIBLE`, interactive requests with a higher `GenerationConfig::priority` |

## What changed compared to the POC branch

- **A released request resumes later.** On the POC branch a request released by priority scheduling took its blocks
  back at the next step and was often released again. Now it waits until the free and cached KV blocks cover its
  context and what the higher-priority requests still need to reach `max_new_tokens`. This applies with priority
  scheduling, prefix caching, `dynamic_split_fuse` and a fixed cache size (`cache_size` or `num_kv_blocks`), with or
  without offload. In our pressure test it cut the releases of a batch job from 3 to 1 and its slowdown from +36% to
  +14% (+7% with offload). With a large or unset `max_new_tokens`, a released request may wait until all
  higher-priority requests finish; new lower-priority requests are admitted as before.

## Not supported or not tested

- Rejected: offload together with retention hints on speculative decoding and prompt lookup, with
  `use_cache_eviction`, with `use_sparse_attention`, and on models with sparse-attention index caches (QSA).
- Fails: offload with a draft model that is the main model itself, since both open the same store directory.
- Two pipelines or processes can't share a store directory of the built-in store; sharing needs a store plugin.
- A retention hint's `ttl` is not kept across a restart.
- Tested on CPU only, with the built-in file store and Qwen3.5-4B / TinyLlama. Not tested: GPU (the target of
  #4680), store plugins, restarts across processes, many concurrent requests under memory pressure.

## Known risk: concurrency with offload on

With offload on, three kinds of threads write the device cache: the threads that call `add_request` (they read a
prompt's prefix from the store and write it into device blocks), a prefix fetch worker (prefixes of requests resumed
after priority scheduling released them) and the step loop. They share one execution lock, which a step holds for the
whole step. The lock is not fair, so a step lets a waiting prefix read go first for up to 50 ms.

What can go wrong under load, none of which our single-threaded tests would show:

- **Slower steps**: with many requests arriving at once, the steps of running requests wait for prefix reads, so time
  per output token and its p99 grow.
- **Slow prefix reads**: the other way round, a prefix read waits behind steps, which delays the request's first token.
- **A hang**: if any path holds the execution lock and waits for a prefix read. The known paths are avoided (restores
  inside a step read only device memory), but there is no multi-threaded stress test yet.
- **A stalled pipeline on a slow store**: when every request waits for a store read, the step loop waits too; there is
  no timeout yet.

Wrong output is not expected from these: outputs were checked against runs without prefix caching. Without offload,
there is no worker thread and only the step loop takes the execution lock, so there is no contention.

A fix is designed: only the step loop writes the device cache, the other threads only read the store into host
memory. It removes the shared lock and the 50 ms yield. It is not implemented yet. Until then, please watch p99 time
per output token, requests that never finish, and requests that stay in `store_read_wait` in the scheduler trace.

## What would help us

- Time to first token, prefix cache hit tokens and the offload counters for multi-session agent workloads, with and
  without offload, at a KV cache size that holds fewer sessions than the workload has.
- The same after a server restart with `WRITE_THROUGH`.
- A load test with offload on: 16–64 concurrent sessions, a KV cache that holds fewer of them, p99 time to first token
  and time per output token compared with offload off.
- Priority scheduling results compared with the POC branch, especially with many concurrent requests.
- GPU results.

A step-by-step trace of the scheduler: set `OV_GENAI_SCHEDULER_TRACE=<file prefix>`; each pipeline writes
`<prefix>.<index>.jsonl`, which `visualize_scheduler_trace.py` (in this folder) draws.
