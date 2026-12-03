# POC: request-aware scheduling and prefix-cache retention for continuous batching

Draft POC; it will be split into dedicated PRs. This report and its images are for review only and will be dropped
before merge.

Motivation:

- OVMS: isolate interactive requests from batch jobs in one pipeline.
- Agent serving: sub-agents fan out with a shared prefix, and agent contexts must survive tool calls.
- Hybrid models (Qwen3.5): a resumed conversation must reuse its prefix, not only the part up to the last
  linear-attention checkpoint.

| # | Feature | API | Default | Commit |
|---|---|---|---|---|
| 1 | Request priority scheduling | `SchedulerConfig::priority_scheduling_config`, `GenerationConfig::priority` | off | `Add policy` |
| 2 | Restore only computed prefix-cache blocks (bug fix) | none | always on | `Add in-flight prefix` |
| 3 | In-flight prefix sharing | `SchedulerConfig::share_in_flight_prefix` | off | `Add in-flight prefix` |
| 4 | Prefix-cache LRU fix: release order, leaf first | none | always on | `Add retention policy` |
| 5 | Prefix-cache retention hints | `GenerationConfig::cache_retention` | no hint | `Add retention policy` |
| 6 | Linear-attention checkpoints at message boundaries | `SchedulerConfig::linear_attention_checkpoint_mode` | `INTERVAL` | `Add message-boundary linear-attention checkpoints` |

Setup for the charts of features 1–5 (feature 6 has its own setup in its section):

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

## 6. Linear-attention checkpoints at message boundaries

A hybrid model such as Qwen3.5 (Gated DeltaNet layers) can continue a cached prefix only where its linear-attention
(LA) state was saved. KV blocks alone aren't enough: the recurrent state at that token is needed too. The current
`INTERVAL` mode saves the state every `KV block size × cache_interval_multiplier` tokens. A saved state is a full
recurrent state (20 MB for Qwen3.5-0.8B, 50 MB for Qwen3.5-4B), so the automatic multiplier spaces them far apart:
93 blocks, 2976 tokens, for Qwen3.5-0.8B. A conversation shorter than that reuses nothing, and a longer one recomputes
everything after the last multiple of 2976.

`LinearAttentionCheckpointMode::MESSAGE_BOUNDARY` saves the state where the next request is likely to continue:

| Saved at | Matches the next prompt when |
|---|---|
| End of the first message (system prompt and tools) | Other users or sub-agents share the system prompt |
| Start of the generation prompt (`<\|im_start\|>assistant\n`) | Always: the next turn repeats the prompt up to there |
| End of the request's KV prefix-cache hit | Later requests share a longer prefix, e.g. branches of a conversation |
| End of the request, at its last full KV block | The reply comes back unchanged: tool loops, thinking off |

Positions are rounded down to a KV block, so the KV prefix cache restores whole blocks and no KV block is copied.
Example, agent tool loop on Qwen3.5-0.8B:

```text
step 1 prompt, 1786 tokens:
[system + tools][user task][<|im_start|>assistant\n<think>\n\n</think>\n\n]
                ▲ saved     ▲ saved          the reply ends at 1817 → state saved at 1792
step 2 prompt, 2649 tokens:
[system + tools][user task][assistant: reply 1][tool_response 1][generation prompt]
└──── same tokens as step 1 up to 1817 ─────┘
restores 1792 tokens, computes 25 of reply 1 again (block rounding) and 832 new ones
```

How it works, without changes to the LA ops: with cache interval 0, the ops read the state from one block and write
the state after the step to another (`block_indices = {read, write}`). A step that ends at a checkpoint writes to a
fresh row, which becomes the saved state; the next step reads it and writes the sequence's own row again. Saving
copies nothing, and a request restored from a saved state reads it in its first step. The scheduler ends a prefill
chunk at each checkpoint. Saved states are evicted least recently used first, and their rows go back to running
sequences when the pool is full.

Both modes use an `ILinearAttentionCheckpointStrategy`. `INTERVAL` keeps its existing block-manager checkpoints and
can write several checkpoints in one forward pass. `MESSAGE_BOUNDARY` uses `MessageBoundaryPlacement` to plan prefill
cuts and `LinearAttentionCheckpointCache` to manage detached rows. It writes one row per forward pass.

When a cache budget is configured, `MESSAGE_BOUNDARY` shares the derived LA block ceiling across live rows,
saved states and pending writes. If the pool is full and no saved block can be reclaimed, the step skips the
optional checkpoint and writes to the live row. Hybrid restore prepares both KV and LA before committing either.

Setup: Qwen3.5-0.8B, int8 weights, CPU, Release build, 256 tokens per step, 32 generated tokens per request, prompts
of 1.5k to 5.3k tokens. Workloads are from `hybrid_checkpoint_workload.py`. Both modes have the same LA memory: they
peaked at 23 rows, 475 MB.

![INTERVAL vs MESSAGE_BOUNDARY](hybrid_checkpoints.png)

Each bar is a request's prompt. Orange hatching shows tokens an earlier request already computed but this one computed
again, because no LA state was saved there; dashed lines are the positions `INTERVAL` mode saves the state at. The time
to first token is written after each bar; for requests that arrive together (`shared system`, `branches`) it includes
waiting for the requests before them.

| Workload: prompt tokens computed / sum of times to first token | No prefix caching | `INTERVAL` | `MESSAGE_BOUNDARY` |
|---|---|---|---|
| Chat, 5 turns, reply appended verbatim | 13023 / 34.3 s | 10047 / 28.9 s | 3615 / 10.1 s (−65%) |
| Chat, 5 turns, template with thinking (drops past `<think>`) | 12851 / 40.0 s | 9875 / 27.8 s | 3699 / 11.0 s (−60%) |
| Chat, 5 turns, template, thinking off | 13013 / 35.7 s | 10037 / 28.0 s | 3765 / 10.7 s (−62%) |
| Agent, 5 steps of tool calls | 17589 / 48.6 s | 11637 / 32.4 s | 5205 / 15.0 s (−54%) |
| 5 users of one 2.9k-token system prompt, 4 at once | 15623 / 124.7 s | 15623 / 124.2 s | 4231 / 23.9 s (−81%) |
| Conversation of 3 turns, then 3 branches at once | 15535 / 82.0 s | 15535 / 82.2 s | 4303 / 23.3 s (−72%) |

Percentages compare with `INTERVAL`. In the agent loop each step takes about 2.5 s with `MESSAGE_BOUNDARY`; with
`INTERVAL` steps get slower until the conversation passes 2976 tokens, and again after that. `INTERVAL` reuses as many
tokens only at multiplier 1, a saved state every 32 tokens, which needs 2048 rows (42 GB) in this run.

What is still computed again:

- Up to 31 tokens per request from rounding to a KV block (1792 instead of 1817 above). Removing it needs a copy of
  the partly filled KV block at each checkpoint.
- With thinking on, the 3 tokens of `<|im_start|>assistant\n` after the boundary: the template keeps them but drops
  the `<think>` part after them.

Output: 3 of 31 requests generate a different token, at token 2, 7 or 18, from the run without prefix caching. Interval
mode at multiplier 1 restores at the same positions and differs at the same tokens, so this is greedy-decoding noise
from a different chunking of the prefill, not from the new mode.

## 7. Validation

- C++ `tests_continuous_batching`: 995 passed. The new tests cover the sharing gate, priority inheritance, the
  computed-block restore, LRU order, retention order, TTL and the shared-block maximum. The only failures are 5
  tests that also fail on the base commit (GGUF tokenizer, uninstantiated suites).
- Python `test_continuous_batching.py` (CB subset: prefix caching, preemption, chat, split-fuse, speculative,
  Eagle3, prompt lookup, sharing, retention): 86 passed, 6 skipped.
- Feature 6: 104 targeted `tests_continuous_batching` tests passed on CPU, 37 `tests_cache_allocation_failure` tests
  passed, and all 5 tests in `test_hybrid_message_checkpoints.py` passed with the offline tiny Qwen3.5 export.
  At multiplier 64 with 512 KV blocks, all five tiny-model workloads stayed within the eight-block physical LA
  budget, and all 29 requests matched a run without prefix caching.

## 8. Not in this POC

- Python bindings for priority scheduling: `GenerationConfig::priority`, `PrioritySchedulingConfig`,
  `PriorityPreemptionMode`.
- Docs and Python tests for priority scheduling.
- C and JS bindings for all three APIs.
- Priority scheduling with speculative decoding or prompt lookup: the pipeline throws.
- Retention: token ranges, per-session release, and a pipeline test on a hybrid model (Qwen3.5).
- `OV_GENAI_SCHEDULER_TRACE`: a debug trace inside the library, used to produce these charts. Not meant to be merged
  as is.
- Release-build numbers on a customer workload.
- `MESSAGE_BOUNDARY` with speculative decoding or prompt lookup (the pipeline throws), beam search, or without
  `dynamic_split_fuse` (only the end-of-request checkpoint is saved).
- `MESSAGE_BOUNDARY` docs, `.pyi` stubs, C and JS bindings, and a CI job for its Python test.
- Token-id input with the Qwen3.5 VLM-based pipeline fails with `Tensor was not initialized`, so the workloads send
  text prompts. Seems unrelated to this POC.

## 9. Reproduce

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

Feature 6 (export with the `VLM (qwen3.5)` CI recipe: `transformers==5.15.1`, optimum-intel `7995031`):

```sh
optimum-cli export openvino --model Qwen/Qwen3.5-0.8B --task image-text-to-text --weight-format int8 qwen35-0.8b
W="--model qwen35-0.8b --scale 4 --turns 5 --num-kv-blocks 2048 --max-new-tokens 32"
python $T/hybrid_checkpoint_workload.py $W --no-prefix-caching --out nopc.json --label "no prefix caching"
python $T/hybrid_checkpoint_workload.py $W --out interval.json --label INTERVAL
python $T/hybrid_checkpoint_workload.py $W --check --mode MESSAGE_BOUNDARY --out msg.json --label MESSAGE_BOUNDARY
python $T/visualize_hybrid_checkpoints.py interval.json msg.json --intervals 2976 0 \
    --workloads agent_tool_loop chat_template_thinking shared_system_prompt branch_conversation -o h.png
```

The images are 1500 px wide, 256-color PNG.
