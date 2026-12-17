# In-flight prefix sharing

## What it does

Agent frameworks often start several requests at the same time with the same beginning: sub-agents that share a system
prompt and tool schemas, or several users of one long instruction. The prefix cache can reuse a prefix only after it
has been computed, so requests that start together normally all compute it.

With in-flight prefix sharing, the shared prefix is computed once. A request whose next prompt tokens another running
request is already computing waits for them, then reuses them from the prefix cache. While it waits it takes no
compute budget and no cache memory, so it doesn't slow down the request doing the work.

## How to enable

```python
import openvino_genai as ov_genai

scheduler_config = ov_genai.SchedulerConfig()
scheduler_config.enable_prefix_caching = True
scheduler_config.share_in_flight_prefix = True     # default: False

pipe = ov_genai.ContinuousBatchingPipeline(models_path, scheduler_config, "CPU")
```

```cpp
ov::genai::SchedulerConfig scheduler_config;
scheduler_config.enable_prefix_caching = true;
scheduler_config.share_in_flight_prefix = true;
```

No change to requests is needed, and the generated text is the same. `perf_metrics.get_num_prefix_cache_hit_tokens()`
reports how many prompt tokens each request reused.

## Behaviour

```text
step 1:  A computes P1 P2           B: P1 is being computed by A -> waits
step 2:  A computes P3 P4, a1       B: reuses P1 P2; P3 is being computed by A -> waits
step 3:  A generates                B: reuses P1..P4; b1 is new -> computes it
```

- Works for requests that arrive in the same step and for requests that arrive while the prefix is being computed.
- No leader election and no timeout: a request waits only while another request is actually computing its next shared
  tokens. If that request finishes, is cancelled or is preempted, the waiting request continues on its own.
- Sharing works on whole KV cache blocks (32 tokens on CPU); a shared prefix shorter than one block gives nothing.
- Requests without a shared prefix are not affected.

### Hybrid models (Qwen3.5, Qwen3.6, Qwen3.8-27B)

These models can continue from the cache only where their linear-attention state was saved, every
`32 × cache_interval_multiplier` tokens. A waiting request reuses the shared prefix up to the last saved state inside
it, and computes the rest.

When `cache_interval_multiplier` isn't set, the spacing is chosen from the model's state size and can be several
thousand tokens for large models, longer than a typical shared system prompt. Set it explicitly for agent workloads:

```python
scheduler_config.cache_interval_multiplier = 16   # a state every 512 tokens on CPU
```

Each saved state costs memory (about 66 MB for Qwen3.6-35B-A3B), so a smaller spacing trades memory for reuse.

## Limitations

- Requires `enable_prefix_caching`.
- Not available with speculative decoding or prompt lookup decoding; the pipeline raises an error.
- C and JS APIs are not available yet.

## Results: agent fan-out

N agents start at the same time on an empty cache, with the same system prompt and tool schemas and a different task
each. Each configuration runs in a fresh pipeline, with prefix caching on.

Setup: Intel Core i9-14900 (CPU), development (Debug) build of OpenVINO GenAI, 256 tokens per step, one run per
configuration. Relative changes are meaningful; absolute times are not production numbers.

### Qwen3.6-35B-A3B (int4), 3 agents, 638-token shared prefix

| | Prompt tokens computed / reused | Time to first token, mean / max | All agents done | Same output |
|---|---|---|---|---|
| Sharing off | 1975 / 0 | 26.4 s / 38.5 s | 39.2 s | — |
| Sharing on, state every 512 tokens | 951 / 1024 (−52%) | 14.3 s (−46%) / 16.6 s (−57%) | 17.3 s (−56%) | 3 of 3 |

![Qwen3.6 fan-out](./images/qwen36_35b_a3b_3agents.png)

### Qwen3.5-4B, 4 agents, 2055-token shared prefix

| | Prompt tokens computed / reused | Time to first token, mean / max | All agents done |
|---|---|---|---|
| Sharing off | 8300 / 0 | 63.1 s / 111.4 s | 114.6 s |
| Sharing on, default state spacing | 8300 / 0 | 66.3 s / 114.5 s | 117.7 s |
| Sharing on, state every 512 tokens | 2156 / 6144 (−74%) | 20.9 s (−67%) / 20.9 s (−81%) | 24.6 s (−79%) |

![Qwen3.5-4B fan-out](./images/qwen35_4b_4agents.png)

- With the default state spacing nothing is reused: it's wider than the 2055-token prefix.
- With a state every 512 tokens, each waiting agent reuses 2048 of the 2055 shared tokens, and all four agents get
  their first token in the same step.
- Two of the four agents generate slightly different text than with sharing off (from token 0 and token 28). The same
  happens without sharing when an agent resumes from a saved state, because the prompt is processed in different
  chunks; it isn't caused by sharing.

## Benchmark script

```sh
python fanout_benchmark.py --model <model dir> --agents 3 --multipliers 16 --skip-default --plot fanout.png
```

Options: `--agents`, `--rules` and `--tools` (size of the shared prompt), `--multipliers` (state spacings to compare),
`--max-num-batched-tokens`.
