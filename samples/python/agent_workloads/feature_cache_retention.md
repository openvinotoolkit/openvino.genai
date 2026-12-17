# Prefix-cache retention hints

## What it does

When the KV cache is full, the prefix cache overwrites the cached prompts that were used least recently. It doesn't
know which of them will be needed again:

- An agent waiting for a tool result loses its context to newer, unrelated requests, and has to recompute it when it
  resumes.
- A sub-agent that has just finished is the most recently used, so its context is kept, while an older context that is
  still needed, such as a main agent waiting for its sub-agents, is overwritten.

The application knows more: which context is paused, which one is done, which one is shared. Retention hints let it
tell the cache which contexts to keep and which to drop first.

## Holds

A hint creates a **hold**: a "please keep this" note on the request's cached blocks, saying **who** wants them
(scope), **how much** (priority) and **until when** (TTL).

- When a request finishes, each of its blocks that stays in the cache gets the request's hold.
- A block can carry holds of several owners, for example a system prompt shared by several agents. It counts as its
  highest hold that hasn't expired, or priority 0 with none.
- When the cache needs space, it overwrites the lowest priority first, and among equal priorities the least recently
  used block, starting from the end of a request's tokens.
- An owner can later change or remove its own holds. Nobody can change another owner's holds, so releasing one agent
  never drops a prefix that other agents still hold.
- Holds only change which cached block is overwritten first. They never free memory, never reserve memory, and never
  delay or interrupt a running request.

```text
block S (system prompt, used by agents A, B, C)
after A, B, C finish:  S: A{30}, B{20}, C{20} -> 30     A's own blocks: A{30} -> 30
release A:             S: B{20}, C{20}        -> 20     A's own blocks: none  -> 0   (overwritten first)
```

## API

### Hint at submission

```python
import datetime
import openvino_genai as ov_genai

config = ov_genai.GenerationConfig(max_new_tokens=256)
config.cache_retention = ov_genai.CacheRetentionConfig(
    priority=30,
    ttl=datetime.timedelta(minutes=5),
    scope="session-42/main"
)
```

```cpp
ov::genai::GenerationConfig config;
config.cache_retention = ov::genai::CacheRetentionConfig{30, std::chrono::minutes(5), "session-42/main"};
```

| Field | Meaning |
|---|---|
| `priority` | Larger values are kept longer. Negative values are overwritten before blocks without a hint, for example the last call of an agent. Default 0. |
| `ttl` | How long the hold lasts after the request finishes; must not be negative. 0: the hold expires at once, so the context isn't protected ("no pin"). Not set: the hold doesn't expire; it lasts until the block is overwritten or its scope updates or releases it. Set it for per-session hints. |
| `scope` | Owner of the hold, for example an agent or session id. A block keeps one hold per scope; a later hint of the same scope replaces it. Empty: a hold that can't be changed later and only expires. |

- A request without a hint adds priority 0. So a block that an earlier request marked `-1` (overwrite first) but that is
  used again by a request without a hint goes back to 0.
- A cancelled request leaves no hold: cancelling means its context isn't needed. An agent that pauses, for example to
  wait for a tool, should let its request finish (e.g. with a tool call) so that the hint applies.

### Changing hints later

```python
prefix_cache = pipe.get_prefix_cache()

# The agent waits for a tool: keep its context, but below active agents.
prefix_cache.update_retention(
    ov_genai.CacheRetentionConfig(priority=20, ttl=datetime.timedelta(minutes=1), scope="session-42/agent-a")
)

# The agent is done: its context can go.
result = prefix_cache.release_retention("session-42/agent-a")
print(result.num_blocks)
```

```cpp
ov::genai::PrefixCache prefix_cache = pipe.get_prefix_cache();
prefix_cache.update_retention({20, std::chrono::minutes(1), "session-42/agent-a"});
prefix_cache.release_retention("session-42/agent-a");
```

| Method | Effect |
|---|---|
| `update_retention(config)` | Replaces the hold of `config.scope` on every cached block that scope still holds. A `ttl` of 0 removes them, like `release_retention`. |
| `release_retention(scope)` | Removes the holds of `scope`. Blocks that other scopes hold keep those holds. |

- Both return the number of cache blocks they changed (`num_blocks`), so the application can check the effect.
  Releasing a scope that holds nothing returns 0.
- Both can be called from any thread. They wait for the current generation step to finish and apply before the next.
- Both raise an error if prefix caching is off, if the scope is empty, or if `ttl` isn't positive.
- Scope names are not checked against users: a server shared by several tenants must keep their scopes apart, for
  example with a tenant prefix.

### Typical agent lifecycle

| Event | Call |
|---|---|
| Agent request | `cache_retention = {30, ttl, scope=agent}` |
| Request that ends in a tool call | `cache_retention = {20, tool ttl, scope=agent}` |
| Last request of an agent, if known in advance | `cache_retention = {-1, scope=agent}` |
| Agent waits for a tool or a confirmation | `update_retention({20 or lower, ttl, scope=agent})` |
| Agent is done | `release_retention(agent)` |
| Main agent after its sub-agents returned | `update_retention({10, ttl, scope=main})` |
| Prefix shared by several agents | Nothing extra: it stays protected while any of them holds it |

## Supported configurations

- `ContinuousBatchingPipeline` with `SchedulerConfig.enable_prefix_caching = True`.
- Hybrid models (Qwen3.5, Qwen3.6, Qwen3.8-27B): holds apply to the saved linear-attention states too.
- Speculative decoding: the draft model's cache follows the same holds.
- C and JS APIs are not available yet.

## Results: agent lifecycle under memory pressure

A main agent M spawns sub-agents A, B and C. All four share a 638-token system prompt with tool schemas, and each works
on its own 512-token file or specification. A finishes first while B and C still wait for their tools; then unrelated
batch jobs fill the cache, once after A finishes and once after B and C finish. The cache size is chosen so that each
batch phase must overwrite part of the agents' contexts.

```text
M1          main agent turn 1, spawns A, B, C                  hint +30, scope M
A1 B1 C1    sub-agents step 1, each ends in a tool call         hint +20, scope A / B / C
A2          A resumes and finishes                              hint +20, scope A    then release(A)
batch jobs  fill the cache                                      hint -1
B2 C2       B and C resume and finish                           hint +20, scope B/C  then release(B), release(C)
batch jobs  fill the cache                                      hint -1
M2          main agent combines the results of A, B, C          hint +30, scope M    then update(M, 10)
```

Three runs with the same requests:

| Run | Hints | `PrefixCache` calls |
|---|---|---|
| No hints | none | none |
| Hints at submission | as above | none |
| Hints + lifecycle calls | as above | release when an agent is done, update after the main agent combined the results |

At submission the application can't know which step of a sub-agent is its last, so every sub-agent step gets the
tool-wait hint.

Setup: Intel Core i9-14900 (CPU), development (Debug) build of OpenVINO GenAI, a saved linear-attention state every
128 tokens, 256 tokens per step, 8 generated tokens per request, one run per configuration.

### Qwen3.6-35B-A3B (int4)

Prompt tokens restored from the cache (of the most that could be restored) and time to first token:

| Request | No hints | Hints at submission | Hints + lifecycle calls |
|---|---|---|---|
| B2, resuming after a tool | 1152 / 1173, 3.1 s | **512** / 1173, **12.9 s** | 1152 / 1173, 3.1 s |
| C2, resuming after a tool | 1152 / 1176, 3.1 s | 1152 / 1176, **14.3 s** (queued behind B2) | 1152 / 1176, 3.1 s |
| M2, main agent combines results | **512** / 1179, **14.6 s** | 1152 / 1179, 4.6 s | 1152 / 1179, 4.4 s |
| Prompt tokens computed, all agent requests | 4351 | 4351 | 3711 (−15%) |
| All requests done | 126.2 s | 127.0 s | 117.1 s (−7%) |

![Qwen3.6 agent lifecycle](./images/lifecycle_qwen36.png)

### Qwen3.5-4B

| Request | No hints | Hints at submission | Hints + lifecycle calls |
|---|---|---|---|
| B2 | 1152 / 1173, 1.8 s | **512** / 1173, **8.0 s** | 1152 / 1173, 1.8 s |
| C2 | 1152 / 1176, 1.8 s | 1152 / 1176, **8.7 s** | 1152 / 1176, 1.8 s |
| M2 | **512** / 1179, **8.8 s** | 1152 / 1179, 2.6 s | 1152 / 1179, 2.6 s |
| Prompt tokens computed, all agent requests | 4351 | 4351 | 3711 (−15%) |
| All requests done | 79.1 s | 81.7 s | 74.1 s (−6%) |

![Qwen3.5-4B agent lifecycle](./images/lifecycle_qwen35_4b.png)

### What the results show

- **Without hints**, the main agent's context, the oldest one, is overwritten, and M2 recomputes most of it.
- **Hints at submission** protect the main agent, whose priority is above the sub-agents'. They can't protect B: A's
  finished context still has its tool-wait hint and, used most recently, wins over B's and C's older contexts.
- **Releasing A when it's done** sends A's own blocks to the front of the queue. B, C and the main agent keep their
  contexts, and the shared system prompt stays protected by B's and C's holds.
- On hybrid models a context is restored up to its last saved state (here a multiple of 128 tokens), so 1152 of 1173
  tokens is a full restore.

## Benchmark script

```sh
python lifecycle_benchmark.py --model <model dir> --out lifecycle.json --plot lifecycle.png
```

Options: `--private-tokens` (size of each agent's own material), `--free-blocks` (cache slack), `--multiplier` (saved
state spacing for hybrid models), `--runs lru submit lifecycle`.
