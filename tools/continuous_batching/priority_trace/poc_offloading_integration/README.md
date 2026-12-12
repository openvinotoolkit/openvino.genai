# Baseline: POC features with KV cache offload, before the integration

Branch `as/agentic-aware-scheduling-with-offloading-poc`: the priority scheduling POC
([poc_report](../poc_report/README.md)) and the KV cache offload draft
([openvinotoolkit/openvino.genai#4680](https://github.com/openvinotoolkit/openvino.genai/pull/4680)) merged, plus
integration step I-0 of the integration plan (steps I-0 to I-7; the plan itself is not part of the branch):

- Restores that run during a step (priority resume, sharing waiters) read only device memory, never the store.
- Offload is rejected together with `share_in_flight_prefix`, with `MESSAGE_BOUNDARY` on a hybrid model, and with
  `cache_retention` on a speculative decoding pipeline.

So the features run side by side but don't use each other yet. These runs are the "before" numbers that the
integration steps I-1 to I-7 of the plan have to improve. This report and its images are for review only.

## Setup

- TinyLlama-1.1B-Chat (int8 export) on CPU (Intel Core i9-14900), Debug GenAI build, so compare relative changes.
- `samples/cpp/text_generation/priority_serving_scenario.cpp`, 256 tokens per step, prefix caching and chunked
  prefill on, priority runs with `KEEP_IF_POSSIBLE`.
- `PRIORITY_SERVING_OFFLOAD_DIR` runs every run a second time with `SchedulerConfig::cache_offload`: the in-tree file
  store, 1 GB, an empty directory per run, so no run reads what an earlier one stored. Each chart puts a run next to
  its offload pair.
- Every run starts after a 60 s pause, so the paired runs see the same CPU state. Without the pause, a run's speed
  depends on its position in the sequence, which changes the arrival of later turns (they arrive a think time after
  the previous turn ends) and with it when the cache fills up.
- One run per configuration. `check_priority_run.py` passes for every run.

## What the trace adds for offload

`OV_GENAI_SCHEDULER_TRACE` now also records, with offload on:

- Per step, `offload.kv` and `offload.la`: blocks each tier wrote to its store (`stored`), read back from it
  (`loaded`), found already stored (`already_present`), dropped because no staging buffer was free (`dropped`) and
  failed to write (`failed`) since the previous step.
- Per request, `offload_hit`: prompt tokens of its prefix restore that came from the store. They are part of
  `cached`, the prompt tokens reused from the prefix cache.

`visualize_scheduler_trace.py --offload` shows them:

- Titles split the reused prompt tokens: "reused from prefix cache X (from store Y)".
- A request that read from the store is labelled "from store N".
- The bottom panel accumulates the KV blocks written to the store (brown) and read back (cyan) over the run.

A block reaches the store when the device prefix cache overwrites it: it held a finished or released request's
prompt, and a new block was needed. This is not the same as a release in the timeline (red, "evicted: KV cache
released"), where priority scheduling frees a running request's blocks; a released request's blocks go to the
prefix cache first and reach the store only once they are overwritten.

KV block: 32 tokens, 405 504 bytes in the store (22 layers × K and V × 4 KV heads × 32 tokens × 64 u8 values plus an
8-byte scale and zero point).

## 1. Offload overhead: `demo` and `fanout`

Both workloads keep the default cache size, so no block is overwritten and the store stays empty. They show what
offload costs when it is idle.

![demo](demo.png)

![fanout](fanout.png)

| Metric | `demo` default | + offload | `demo` priority (cap 32) | + offload | `fanout` default | + offload | `fanout` priority (cap 32) | + offload |
|---|---|---|---|---|---|---|---|---|
| Interactive time to first token, mean | 1372 ms | −0% | 284 ms | −0% | 5347 ms | −2% | 2973 ms | +0% |
| Batch time to full answer, mean | 4785 ms | −1% | 5138 ms | −1% | 10350 ms | −3% | 12566 ms | +1% |
| Workload duration | 7527 ms | −1% | 7410 ms | −0% | 13835 ms | −2% | 13974 ms | +0% |
| KV blocks written / read | — | 0 / 0 | — | 0 / 0 | — | 0 / 0 | — | 0 / 0 |

Every pair is within noise; prompt tokens computed and reused are identical.

The `fanout` priority-with-sharing and sharing-only runs have no offload pair: the combination is rejected until
I-3.

**Same behavior as the POC branch with offload off.** `fanout` from `as/request_priority_poc` (`dd3ba0828`), run
on the same machine right after these runs, schedules identically: the same number of steps (one run differs by
one step) and the same prompt tokens computed and reused in all four runs. Agent time to first token: priority
2982 ms (here 2973 ms), priority + sharing 823 ms (819 ms), sharing 2103 ms (2095 ms). Its default run took 6379 ms
(here 5347 ms) with the same schedule, because its full steps took 342 ms against 244 ms in its other runs: the
first run of a process has no pause before it, and its speed varies in both directions (in `retention` here the
first run's steps are 5% faster than the others').

The POC report's `fanout` numbers are 3–4× higher (default agent time to first token 19.8 s, workload 37 s) because
its full steps took about 750–800 ms, against about 245 ms now, while its `demo` steps took about 220 ms like now.
The scheduling matches (same prompt tokens reused with sharing); the machine was slower in that run.

## 2. Released requests: `pressure`

The `pressure` workload (2 batch jobs, 2 chats of 2 turns) at its own size of 56 KV blocks peaks at 49 blocks on an
idle CPU: nothing is released and nothing reaches the store. These runs use 40 blocks
(`PRIORITY_SERVING_NUM_KV_BLOCKS=40`).

![pressure](pressure.png)

| Metric | default | + offload | priority | + offload |
|---|---|---|---|---|
| Chat time to first token, mean | 456 ms | 439 ms | 186 ms | 150 ms |
| Chat time to full answer, mean | 965 ms | 928 ms | 794 ms | 729 ms |
| Batch time to full answer, mean | 2366 ms | 2362 ms | 3219 ms | 3147 ms |
| Prompt tokens computed / reused | 2028 / 1449 | 1932 / 1545 | 2672 / 1353 | 2512 / 1513 |
| Reused from the store | — | 96 | — | 160 |
| KV blocks written / read / already stored | — | 26 / 3 / 1 | — | 33 / 5 / 15 |
| batch-1: tokens recomputed after its releases | 32 | 32 | 384 | 384 |

- Each pair releases and rebuilds the same requests at the same times.
- The store helps only through `add_request`: chat-0's second turn reads back the blocks of its first turn that
  were overwritten meanwhile, 96 tokens (default) and 160 tokens (priority).
- The released batch job gets nothing from the store. In the priority runs it is released three times and resumes
  with 416 of 448, 416 of 608 and 448 of 608 context tokens, the same with and without offload: in I-0 a resume
  reads only device memory, and its overwritten blocks are recomputed.

## 3. Retention hints and offload: `retention`

3 agents with 8 s tool calls between turns, 12 batch jobs, 112 KV blocks. Retention hints: `{10, 16 s}` for a call
that ends with a tool call, `{-1}` (evict first) for an agent's last call and for batch jobs.

![retention](retention.png)

| Metric | LRU | LRU + offload | LRU + hints | LRU + hints + offload |
|---|---|---|---|---|
| Resumed agent turns: prompt reused | 77% | 87% | 88% | 88% |
| Resumed agent turns: time to first token, mean | 0.60 s | 0.35 s | 0.29 s | 0.29 s |
| Agent turn 3: prompt tokens reused (agent-0, -1, -2) | 320, 832, 892 | 864, 864, 864 | 893, 895, 892 | 893, 895, 892 |
| of them from the store | — | 544 each | — | 0 |
| KV blocks written / read | — | 216 / 51 | — | 172 / 0 |
| Store bytes written | — | 84 MiB | — | 66 MiB |

- Without hints, offload brings most of an overwritten agent context back: turn 3 reuses 864 tokens, 544 of them
  from the store. Resumed turns get their first token 40% sooner.
- The store holds whole blocks only: 864 = 27 blocks, where the device cache with hints also reuses the cached part
  of the 28th block (893 tokens).
- With hints, the agents' contexts stay in device memory and nothing is read back, but 172 blocks (66 MiB) are still
  written: the blocks that the hints mark "evict first", batch jobs and agents' last calls, which no request reads
  again. That is point C of the plan.

## 4. Numbers the integration steps have to change

| Step | Baseline here | Expected after the step |
|---|---|---|
| I-1: priority resume and swap-out through the store | `pressure` priority + offload: batch-1 recomputes 384 tokens over three releases, with the store on | Its overwritten blocks are read back: close to 0 recomputed, at the cost of the store reads |
| I-1 / Core: store reads off the step | `pressure`: chat time to first token 150 ms with offload | No regression when reads move to a background fetch |
| I-3: sharing with offload | rejected | `fanout` sharing runs with an offload pair, and a shared prefix from the store read once |
| I-5: retention as the write policy | `retention` hints + offload: 172 blocks (66 MiB) written, 0 read | "Evict first" blocks not written; resumed turns unchanged at 88% and 0.29 s |
| I-5: hints across restarts | not measured | A restarted pipeline reads the kept contexts back |
| I-6: `MESSAGE_BOUNDARY` in the store | rejected | Hybrid model runs, see "Not covered" |
| Overhead | `demo`, `fanout`: within ±3% of the runs without offload | Stays within noise |

## 5. After the integration

Same branch, after the steps of the plan that don't need the #4680 arch review (commits `f2b2b78a3`..`df02b9cc4`):

| Step | What changed |
|---|---|
| I-2 | Only overwritten blocks whose tokens are all computed reach the store. |
| I-4 | Test: the store gets the tail of the least recently released chain. |
| I-5 | A negative retention hint keeps a block out of the store; a positive one writes the request's blocks through when it finishes. |
| I-6a | Saved `MESSAGE_BOUNDARY` states are evicted by retention priority, then least recently used. |
| Core + I-1 | A released request reads its prefix back from the store on a worker thread, off the steps, and resumes after it; warm-ups take the execution lock only to write blocks they read, and a step lets a waiting one go first. |
| Deferred resume (feature 1) | A released request waits without blocks until the higher-priority requests leave it room, instead of taking its blocks back at the next step. |
| I-3 | In-flight prefix sharing is allowed with offload. |

New requests still restore their prefix in `add_request`, as #4680 does: on the worker they missed the next step and
waited a whole one (chat time to first token +120 ms in `demo`).

### `pressure`, 40 KV blocks

![integrated pressure](integrated_pressure.png)

| Metric | baseline priority + offload | integrated priority | integrated priority + offload |
|---|---|---|---|
| batch-1 releases | 3 | 1 | 1 |
| batch-1 context back at resume | 416, 416, 448 of 608 (device only) | 384 of 608 (device), 224 recomputed | 608: 384 device, 224 store |
| Chat time to first token, mean / worst | 150 / 173 ms | 185 / 313 ms | 152 / 175 ms |
| Batch time to full answer vs default | +33% | +14% | +7% |
| Prompt tokens computed | 2512 | 2284 | 1868 |
| KV blocks written / read | 33 / 5 | — | 27 / 13 |

The deferred resume removes the repeated releases with and without offload. While the batch job waits, the chats
overwrite 224 of its 608 context tokens. Without offload it recomputes them; with offload it reads them back from the
store and recomputes nothing: the fewest prompt tokens computed of all runs.

### `retention`

![integrated retention](integrated_retention.png)

| Metric | baseline hints + offload | integrated hints + offload |
|---|---|---|
| Agent turn 3: prompt tokens reused | 893, 895, 892 | 893, 895, 892 |
| KV blocks written / found already stored / read | 172 / 0 / 0 | 61 / 89 / 0 |
| Store bytes written | 66 MiB | 24 MiB |

The blocks hints mark "evict first" (batch jobs, agents' last calls) are no longer written. The 61 written are the kept
agent contexts, written through when each call finishes; later calls find most of them already stored. They come back
from the store when the device has no room for them, which this workload doesn't reach (see "Not covered").

### `demo` and `fanout`: overhead and sharing

![integrated fanout sharing](integrated_fanout_sharing.png)

| Run, agent or chat time to first token (mean) | without offload | with offload |
|---|---|---|
| `demo` priority (cap 32) | 284 ms | 283 ms |
| `fanout` priority | 3626 ms | 3640 ms |
| `fanout` priority + sharing | 950 ms | 951 ms |
| `fanout` sharing | 2817 ms | 2797 ms |

Every pair is within noise, now including the sharing runs; no block is overwritten in these workloads, so the store
stays empty. The absolute `fanout` times are about 25% above the baseline's for every run, offload or not: machine
state, see section 1.

### Still open

- I-7 (retention hints with offload on speculative pipelines) is still rejected.
- Retention holds don't reach the store (plugin ABI, #4680 arch review), and no workload yet keeps more contexts than
  the device holds, which is where write-through pays off.
- A prefetch policy that bounds how long a resumed request waits for the store.

## 6. Hybrid model: checkpoint modes with and without offload (I-6)

Qwen3.5-4B, CPU, Release build, `hybrid_checkpoint_workload.py`, one run per configuration. A KV block is 32 tokens
(584 KiB); a linear-attention (LA) state is 51 MiB. Six configurations: three checkpoint modes, each without and with
offload.

| Mode | Where it saves the LA state |
|---|---|
| default `INTERVAL` | every 2880 tokens (automatic `cache_interval_multiplier` 90 for this model) |
| `INTERVAL` ×4 | every 128 tokens (`cache_interval_multiplier=4`) |
| `MESSAGE_BOUNDARY` | end of the system prompt, end of the last message, end of the request, rounded down to a KV block |

Offload only matters when the device loses a prefix, so the configurations run in two scenarios:

- **Memory pressure** (6.1): more contexts than the device cache holds. Offload writes what is evicted (`ON_EVICT`, the
  default) and reads it back.
- **Restart** (6.2): the pipeline is replaced before every batch of requests, so the device cache starts empty.
  Offload writes every block (`WRITE_THROUGH`; with `ON_EVICT` a cache that never fills writes nothing and a restart
  finds an empty store). The configurations without offload keep one pipeline: they show what the same mode reaches
  on a server that never restarts.

`summarize_hybrid_runs.py` draws the time to first token per agent step, the prompt tokens computed and reused, and
the device cache next to the store traffic (`PipelineMetrics.offload_*`).

### 6.1 Memory pressure: 5 interleaved agent sessions

`interleaved_agents`: five coding-agent sessions share the system prompt and the tools and each has its own task. They
are served round-robin, step 1 of every session, then step 2, up to step 4; each step adds a tool response of 200
words. The device holds 96 KV blocks (3072 tokens, about two contexts) and 16 LA states for every mode, 871 MiB in
total. `INTERVAL` ×4 needs about 12 LA states for one 1.5k-token context, so with 8 states a request didn't fit.

![Memory pressure](hybrid_pressure.png)

| Config | Prompt tokens computed | Reused (of ideal) | Mean TTFT | Wall | Device cache | Store writes KV / LA | Store reads KV / LA | Written | Read |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| default interval | 21052 | 0 (0%) | 9.99 s | 283 s | 871 MiB | 0 / 0 | 0 / 0 | 0 MiB | 0 MiB |
| default interval + offload | 21052 | 0 (0%) | 9.99 s | 283 s | 871 MiB | 145 / 5 | 185 / 0 | 338 MiB | 106 MiB |
| interval x4 | 11068 | 9984 (60%) | 5.21 s | 187 s | 871 MiB | 0 / 0 | 0 / 0 | 0 MiB | 0 MiB |
| interval x4 + offload | 5564 | 15488 (94%) | 2.71 s | 138 s | 871 MiB | 136 / 48 | 154 / 13 | 2526 MiB | 751 MiB |
| MESSAGE_BOUNDARY | 10204 | 10848 (66%) | 4.83 s | 180 s | 871 MiB | 0 / 0 | 0 / 0 | 0 MiB | 0 MiB |
| MESSAGE_BOUNDARY + offload | 4764 | 16288 (99%) | 2.28 s | 129 s | 871 MiB | 136 / 27 | 150 / 0 | 1455 MiB | 86 MiB |

- **Offload pays off under pressure.** Without it, a session's own context is evicted while the other four run, and from
  step 3 on only the shared system prompt (512 tokens) is reused: the time to first token grows to 9 s at step 4. With
  offload it stays at 2.3–3 s, the wall time drops by 26% (×4) and 28% (`MESSAGE_BOUNDARY`).
- **`MESSAGE_BOUNDARY` + offload is the best configuration**: 99% of the ideal reuse, 0.4 s less time to first token than
  ×4 + offload, with 42% less data written to the store and 89% less read back. Its LA states fit in device memory
  (no LA state was read back); only the KV prefix came from the store. ×4 writes and reads 51 MiB states every 128
  tokens.
- **Default `INTERVAL` reuses nothing**, with or without offload: no prompt reaches 2880 tokens. With offload it still
  reads 185 KV blocks back (106 MiB) for nothing, since a hybrid restore needs an LA state under them. The KV warm-up
  could stop at the latest LA checkpoint the store or the device has.

### 6.2 Restart

The four workloads of the POC report, 512 KV blocks; the LA pool follows from them (`num_linear_attention_blocks` 0):
6 states for default and `MESSAGE_BOUNDARY`, 128 for ×4.

![Restart](hybrid_restart_summary.png)

| Config | Prompt tokens computed | Reused (of ideal) | Mean TTFT | Wall | Device cache | Store writes KV / LA | Store reads KV / LA | Written | Read |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| default interval | 15201 | 0 (0%) | 13.37 s | 231 s | 598 MiB | 0 / 0 | 0 / 0 | 0 MiB | 0 MiB |
| default interval + offload, restart | 15201 | 0 (0%) | 13.64 s | 253 s | 598 MiB | 163 / 2 | 213 / 0 | 195 MiB | 121 MiB |
| interval x4 | 5601 | 9600 (90%) | 4.50 s | 127 s | 6820 MiB | 0 / 0 | 0 / 0 | 0 MiB | 0 MiB |
| interval x4 + offload, restart | 5601 | 9600 (90%) | 4.88 s | 151 s | 6820 MiB | 163 / 34 | 213 / 10 | 1827 MiB | 631 MiB |
| MESSAGE_BOUNDARY | 4833 | 10368 (97%) | 3.86 s | 122 s | 598 MiB | 0 / 0 | 0 / 0 | 0 MiB | 0 MiB |
| MESSAGE_BOUNDARY + offload, restart | 4833 | 10368 (97%) | 4.16 s | 147 s | 598 MiB | 163 / 4 | 213 / 10 | 297 MiB | 631 MiB |

The time-to-first-token panel shows `agent_tool_loop`, the only workload with agent steps.

- **With offload, a restart keeps all of the reuse.** Each mode restores after a restart exactly the tokens it restores
  on a pipeline that keeps running. The restart costs 20–25 s of wall time over 15 new pipelines (compile and store
  open), and 0.3–0.4 s of mean time to first token for the reads.
- **`MESSAGE_BOUNDARY` reuses 8% more than ×4 with 11× less device memory** (598 MiB against 6.8 GiB), since ×4 keeps a
  51 MiB state every 128 tokens of every sequence.
- Default `INTERVAL` again reuses nothing.

![INTERVAL x4 vs MESSAGE_BOUNDARY across restarts, per request](hybrid_restart.png)

Each bar is a request's prompt: green is restored from the store, hatched orange was computed by an earlier request
but computed again because no LA state was saved there, blue is new. ×4 saves the state at every dashed line (128
tokens). `MESSAGE_BOUNDARY` saves it at the triangles: the end of the system prompt and the end of the last message,
rounded down to a KV block. The green of a request ends at the last triangle of the request before it: that state was
written to the store, and the new pipeline read it back. ×4 stops at the dashed line before that point.

### 6.3 Correctness

`--check` compares the generated tokens with a pipeline without prefix caching (run on `agent_tool_loop` and
`branch_conversation`). `MESSAGE_BOUNDARY` + offload with restarts and device-only `MESSAGE_BOUNDARY` diverge on the
same three requests at the same token (`agent_tool_loop` step 2 at token 18, step 3 at token 5, `branch_conversation`
branch 2 at token 20), and match on the other seven. A state read back from the store gives the same output as the one
kept in device memory. The divergences come from prefix caching itself (a restored prefix is computed in other chunks
than a full prefill) and exist on the POC branch.

### 6.4 Caveats

- One run per configuration. The runs without reuse (default) are within 1% of each other; differences of a few
  percent elsewhere are within noise.
- With restarts, the store writes are undercounted: a pipeline's counters are read before it closes, and the writes it
  still had queued complete afterwards. That is why the restart rows read more than they wrote.
- `INTERVAL` ×4 needs an LA pool that holds a whole context at 128-token steps; with 8 states for 1.5k-token prompts a
  request didn't fit (6.1). `MESSAGE_BOUNDARY` needs one state per message boundary.

## Not covered

- Hybrid models in the TinyLlama scenarios above, and the tiny Qwen3.5 / LFM2 Python tests: the local environment can't
  export them (transformers 5.5.4); they need the CI export recipe.
- The same comparison with the POC branch for `demo`, `pressure` and `retention`; only `fanout` was run on both.
- Repeated runs: one run per configuration; the paired runs follow the same schedule, but small differences (a few
  percent) are within run-to-run noise. The first run of a process starts without a pause, so its step times vary
  more: compare it with care.
- A restart in the TinyLlama scenarios; section 6 restarts in one process (a new pipeline on the same store), not
  across processes.
- Hybrid pressure with fewer LA states than sessions need for `MESSAGE_BOUNDARY` (LA states read back from the store);
  the hooks for that path are covered by unit tests only.

## Reproduce

```sh
M=<TinyLlama-1.1B-Chat OpenVINO dir>
T=tools/continuous_batching/priority_trace
OV_GENAI_SCHEDULER_TRACE=/tmp/demo PRIORITY_SERVING_OFFLOAD_DIR=/tmp/store_demo \
    ./build/bin/priority_serving_scenario $M KEEP_IF_POSSIBLE demo 1 32
OV_GENAI_SCHEDULER_TRACE=/tmp/fanout PRIORITY_SERVING_OFFLOAD_DIR=/tmp/store_fanout \
    ./build/bin/priority_serving_scenario $M KEEP_IF_POSSIBLE fanout 1 32
OV_GENAI_SCHEDULER_TRACE=/tmp/pressure PRIORITY_SERVING_OFFLOAD_DIR=/tmp/store_pressure \
    PRIORITY_SERVING_NUM_KV_BLOCKS=40 ./build/bin/priority_serving_scenario $M KEEP_IF_POSSIBLE pressure
OV_GENAI_SCHEDULER_TRACE=/tmp/retention PRIORITY_SERVING_OFFLOAD_DIR=/tmp/store_retention \
    ./build/bin/priority_serving_scenario $M KEEP_IF_POSSIBLE retention
python $T/check_priority_run.py /tmp/pressure    # likewise for the other prefixes
```

Run order in the traces: the workload's runs first (`demo`, `pressure`: 0 default, 1 priority; `fanout`: 0 default,
1 priority, 2 priority + sharing, 3 sharing; `retention`: 0 default, 1 retention hints), then their offload pairs
in the same order; `<prefix>.runs.json` lists the names.

```sh
python $T/visualize_scheduler_trace.py /tmp/pressure.0.jsonl /tmp/pressure.2.jsonl /tmp/pressure.1.jsonl \
    /tmp/pressure.3.jsonl --titles default "default + offload" priority "priority + offload" --kv --offload -o p.png
python $T/visualize_scheduler_trace.py /tmp/retention.0.jsonl /tmp/retention.2.jsonl /tmp/retention.1.jsonl \
    /tmp/retention.3.jsonl --titles "LRU, no hints" "LRU + offload" "LRU + retention hints" \
    "LRU + retention hints + offload" --kv --retention --offload -o r.png
```

The images are 1500 px wide, 256-color PNG.

Section 6, Release build. Each mode is `--mode INTERVAL` (default), `--mode INTERVAL --multiplier 4` or
`--mode MESSAGE_BOUNDARY`; add `--check` to compare the tokens with a run without prefix caching. Shown for
`MESSAGE_BOUNDARY`:

```sh
Q=<Qwen3.5-4B OpenVINO dir>
export PYTHONPATH=build-release
H="python $T/hybrid_checkpoint_workload.py --model $Q --mode MESSAGE_BOUNDARY"
# 6.1 memory pressure, without and with offload
$H --workloads interleaved_agents --num-kv-blocks 96 --num-la-blocks 16 --out p_mb.json --label MESSAGE_BOUNDARY
$H --workloads interleaved_agents --num-kv-blocks 96 --num-la-blocks 16 --offload-dir /tmp/store_p_mb \
    --out p_mb_offload.json --label "MESSAGE_BOUNDARY + offload"
# 6.2 one pipeline, then offload with a restart before every batch
W="agent_tool_loop chat_template_thinking shared_system_prompt branch_conversation"
$H --workloads $W --out r_mb.json --label MESSAGE_BOUNDARY
$H --workloads $W --offload-dir /tmp/store_r_mb --offload-write-through --restart --out r_mb_offload.json \
    --label "MESSAGE_BOUNDARY + offload, restart"
# figures: list the six JSON files of a scenario
python $T/summarize_hybrid_runs.py p_default.json p_default_offload.json p_x4.json p_x4_offload.json p_mb.json \
    p_mb_offload.json -o hybrid_pressure.png
python $T/visualize_hybrid_checkpoints.py r_x4_offload.json r_mb_offload.json --workloads $W -o hybrid_restart.png
```
