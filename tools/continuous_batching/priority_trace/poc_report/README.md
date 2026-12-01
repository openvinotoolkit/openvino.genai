# POC: request-aware scheduling and prefix-cache retention for continuous batching

Draft POC; it will be split into dedicated PRs. This report and its images are for review only and will be dropped
before merge.

Motivation:

- OVMS: isolate interactive requests from batch jobs in one pipeline.
- Agent serving: sub-agents fan out with a shared prefix, and agent contexts must survive tool calls.

| # | Feature | API | Default | Commit |
|---|---|---|---|---|
| 1 | Request priority scheduling | `SchedulerConfig::priority_scheduling_config`, `GenerationConfig::priority` | off | `Add policy` |
| 2 | Restore only computed prefix-cache blocks (bug fix) | none | always on | `Add in-flight prefix` |
| 3 | In-flight prefix sharing | `SchedulerConfig::share_in_flight_prefix` | off | `Add in-flight prefix` |
| 4 | Prefix-cache LRU fix: release order, leaf first | none | always on | `Add retention policy` |
| 5 | Prefix-cache retention hints | `GenerationConfig::cache_retention` | no hint | `Add retention policy` |

Setup for all charts:

- TinyLlama-1.1B-Chat on CPU (Intel Core i9-14900), Debug GenAI build, so compare relative changes.
- 256 tokens per step, prefix caching and chunked prefill on.
- Workloads come from `samples/cpp/text_generation/priority_serving_scenario.cpp`.
- Every compared run uses the same request stream, with a 60 s pause before each run so the CPU starts idle.
- `check_priority_run.py` passes for every run: the runs produce the same outputs, within greedy-decoding noise for
  the priority runs.

How to read the timelines:

- Top panel: one row per request; the color shows what the scheduler did with it in each step, and a dot marks the
  first token.
- Below it: tokens computed per step, step duration and, where shown, KV cache blocks.

## 1. Request priority scheduling

Each step fills its token budget class by class, from the highest priority down, so lower priorities use what is
left. When a higher-priority prompt doesn't fit in the KV cache, lower-priority requests are released, lowest
priority and newest first, and only if together they free enough blocks. A released request resumes by restoring
its surviving blocks from the prefix cache.

The cap `max_lower_priority_tokens_per_step` bounds how much lower-priority work rides along in a step. The policy
is a `SchedulingPolicy` strategy; the scheduler keeps the KV mechanics.

![default vs priority scheduling](default_vs_priority.png)

| `demo` workload (5 chat users, 8 batch jobs) | Default | Priority, no cap | Priority, cap 32 | Priority, cap 0 |
|---|---|---|---|---|
| Chat time to first token, mean | 1502 ms | −84% | −65% | −64% |
| Chat time between tokens, mean | 47 ms | +95% | +53% | +8% |
| Chat time to full answer, mean | 2429 ms | −9% | −24% | −40% |
| Batch time to full answer, mean | 4984 ms | +1% | +13% | +50% |
| Generated tokens per second | 58.4 | +6% | −6% | −12% |

With a cache too small for the load (56 blocks), a batch job is released for a chat. On resume it restores 288 of
644 context tokens from the prefix cache; before this POC it recomputed all 644.

![memory pressure](memory_pressure.png)

## 2. Restore only computed prefix-cache blocks (bug fix in master)

A block is registered in the prefix cache when it is allocated, before the forward pass computes it. A request that
arrives while another one is prefilling the same prefix could therefore restore KV that was never written.

The fix tracks a computed-token count per block and stops a restore at the first block that isn't computed yet.
`test_prefix_caching_restores_only_computed_blocks` reproduces the bug: without the fix the late request generates
`[0, 0, 0, 0]`; with it, the same tokens as when it runs alone. This replaces the POC's earlier workaround in the
pipeline.

## 3. In-flight prefix sharing

Requests that arrive together with the same prompt prefix, such as sub-agents of one task, each compute the prefix,
because nothing is cached yet. With `share_in_flight_prefix`, a request whose next prompt block another running
request is computing waits: it takes no token budget and allocates no blocks. It then restores the block once it is
computed.

- No leader election and no timeout: the writer is found per block and is always scheduled before its waiters.
- With priority scheduling, the writer inherits its waiters' priority.
- A finished or cancelled writer releases its waiters.

`fanout` workload: 6 batch jobs plus 3 groups of 4 sub-agents. The agents of a group arrive together and share a
960-token prefix.

![default vs prefix sharing](default_vs_sharing.png)

| Metric | Default | Priority | Priority + sharing | Sharing only |
|---|---|---|---|---|
| Prompt tokens computed / reused | 11922 / 4864 | 11666 / 5120 | 5778 / 11008 | 5778 / 11008 |
| Agent time to first token, mean | 19.8 s | −49% | −90% | −57% |
| Agent time to full answer, mean | 31.3 s | −30% | −81% | −57% |
| Batch time to full answer, mean | 30.7 s | +11% | −48% | −52% |
| Workload duration | 37.3 s | −5% | −53% | −56% |

Sharing halves prompt compute, and every waiting agent reuses all 960 shared tokens. Combined with priority
scheduling, agents get their first token in about 2 s and the whole workload still finishes in half the time.

![priority with and without sharing](fanout.png)

## 4. Prefix-cache LRU fix

The prefix cache overwrites the block with the oldest timestamp, but timestamps weren't refreshed when a block was
released, and blocks from the free pool kept the pool's creation time. It also evicted the first block of a chain
first. Block hashes are chained, so that makes the rest of the request's blocks unreachable, though they still take
space.

Now a block is timestamped when it is released, and a request releases its KV blocks last block first. The least
recently released request loses only the end of its chain. Linear-attention checkpoints keep the old order, because
the latest one alone restores the most state.

![LRU fix](lru_fix.png)

Two requests hold two blocks each; B was released before A, and a new request needs one block:

| | Evicted block | A's prompt restores | B's prompt restores |
|---|---|---|---|
| Before | A0 | 0 of 8 tokens | 8 of 8 |
| After | B1 | 8 of 8 | 4 of 8 |

The "before" result comes from a probe on the old code; the "after" result is the
`PrefixCacheEvictsLeastRecentlyReleasedChainFromItsEnd` unit test.

## 5. Prefix-cache retention hints

`GenerationConfig::cache_retention = CacheRetentionConfig{priority, ttl}`:

- **When it applies:** when the request finishes, to its cached blocks (KV, linear-attention checkpoints and the
  draft model's blocks).
- **Eviction order:** lowest retention priority first, then least recently released.
- **Shared blocks:** a block keeps the highest unexpired hint, so a shared prefix isn't dropped by one request's
  negative hint.
- **TTL:** after `ttl` the hint expires and the block falls back to release order.
- **Soft:** the hint never delays or preempts a running request.
- **Independent** of the scheduling priority.
- Same shape as TensorRT-LLM `KvCacheRetentionConfig` and the open vLLM `kv.retain` proposal. OVMS can map OpenAI's
  `prompt_cache_retention` onto it.

`retention` workload:

- 3 agents; each turn ends with an 8 s tool call before the next one.
- 12 batch jobs, one every 2.5 s.
- 112 KV blocks: room for the running requests but not for every finished context.
- The hint run maps events to hints as an agent framework would:
  - a call ending in a tool call: `{10, 16 s}`;
  - the final answer and batch jobs: `{-1}`, evict first.

![LRU vs LRU + retention hints](lru_vs_retention.png)

| Metric | LRU fix, no hints | LRU fix + hints |
|---|---|---|
| Resumed agent turns: prompt reused | 76% | 88% |
| Resumed agent turns: time to first token, mean | 1.90 s | 0.59 s (−69%) |
| Agent time to full answer, mean | 6.3 s | 4.9 s (−21%) |
| Batch time to full answer, mean | 3.5 s | 2.8 s (−20%) |
| Workload duration | 35.8 s | 31.6 s (−12%) |

The KV panel stacks the cached blocks that no request uses by retention priority:

- Red (evicted first) and gray (no hint) are overwritten before green (kept).
- Without hints everything cached is gray.
- With hints, the agents' contexts (green) survive the tool waits.
- The no-hint run varies between runs: in an identical earlier run, all three agents restored only the shared 320
  tokens on turn 2.

## 6. Validation

- C++ `tests_continuous_batching`: 995 passed. The new tests cover the sharing gate, priority inheritance, the
  computed-block restore, LRU order, retention order, TTL and the shared-block maximum. The only failures are 5
  tests that also fail on the base commit (GGUF tokenizer, uninstantiated suites).
- Python `test_continuous_batching.py` (CB subset: prefix caching, preemption, chat, split-fuse, speculative,
  Eagle3, prompt lookup, sharing, retention): 86 passed, 6 skipped.

## 7. Not in this POC

- Python bindings for priority scheduling: `GenerationConfig::priority`, `PrioritySchedulingConfig`,
  `PriorityPreemptionMode`.
- Docs and Python tests for priority scheduling.
- C and JS bindings for all three APIs.
- Priority scheduling with speculative decoding or prompt lookup: the pipeline throws.
- Retention: token ranges, per-session release, and a pipeline test on a hybrid model (Qwen3.5).
- `OV_GENAI_SCHEDULER_TRACE`: a debug trace inside the library, used to produce these charts. Not meant to be merged
  as is.
- Release-build numbers on a customer workload.

## 8. Reproduce

```sh
M=<TinyLlama-1.1B-Chat OpenVINO dir>
T=tools/continuous_batching/priority_trace
OV_GENAI_SCHEDULER_TRACE=/tmp/demo ./build/bin/priority_serving_scenario $M KEEP_IF_POSSIBLE demo 1 32
OV_GENAI_SCHEDULER_TRACE=/tmp/fan  ./build/bin/priority_serving_scenario $M KEEP_IF_POSSIBLE fanout 1 32
OV_GENAI_SCHEDULER_TRACE=/tmp/ret  ./build/bin/priority_serving_scenario $M KEEP_IF_POSSIBLE retention
python $T/check_priority_run.py /tmp/fan          # likewise for /tmp/demo and /tmp/ret
python $T/visualize_scheduler_trace.py /tmp/fan.0.jsonl /tmp/fan.3.jsonl --titles default "prefix sharing" --kv -o s.png
python $T/visualize_scheduler_trace.py /tmp/ret.0.jsonl /tmp/ret.1.jsonl \
    --titles "LRU, no hints" "LRU + retention hints" --kv --retention -o r.png
```

The `demo` and `memory_pressure` charts are from the earlier POC run, made before features 2–5 were added. Features
2–5 change nothing when sharing is off and no hints are set, apart from the LRU order.
