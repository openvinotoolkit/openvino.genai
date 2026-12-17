# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Agent lifecycle benchmark for prefix-cache retention (GenerationConfig.cache_retention and
ContinuousBatchingPipeline.get_prefix_cache()).

A main agent M spawns sub-agents A, B and C that share M's system prompt and tools. A finishes first while B and C
still wait for their tools; unrelated batch jobs then fill the KV cache. The script sizes the cache from the prompt
lengths so that:

  phase "pressure 1" must evict exactly as many blocks as A's private context holds;
  phase "pressure 2" must evict everything except M's context and the shared system prompt.

Timeline (one pipeline, the same request stream for every run):

  M1          main agent turn 1, spawns A, B, C
  A1 B1 C1    sub-agents step 1, each ends in a tool call
  A2          A resumes and finishes                          -> lifecycle run: release(A)
  pressure 1  batch jobs
  B2 C2       B and C resume and finish                       -> lifecycle run: release(B), release(C)
  pressure 2  batch jobs
  M2          main agent fan-in with the results of A, B, C   -> lifecycle run: update(M, 10)

Runs:

  lru        no hints
  submit     hints at submission only: M {30}, sub-agent steps {20} (the caller doesn't know which step is the last),
             batch jobs {-1}
  lifecycle  the same hints plus PrefixCache.release_retention() when an agent is done and
             PrefixCache.update_retention() after the fan-in

Per agent request it records the prompt length, the tokens restored from the prefix cache, the most an ideal cache
could restore (longest common prefix with a context processed before) and the time from submission to the first
token. Writes JSON and, with --plot, a PNG.
"""

import argparse
import datetime
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import openvino_genai as ov_genai
from transformers import AutoTokenizer

from fanout_benchmark import make_system, make_tools

KV_BLOCK_SIZE = 32  # CPU KV cache block size
TTL = datetime.timedelta(minutes=30)  # longer than a run: hints don't expire during the benchmark

MAIN_TASK = "Fix the failing tests of the scheduler module. Split the work between three sub-agents and summarize."
SUB_TASKS = {
    "A": "Find why test_cache_eviction fails on Windows and propose a fix.",
    "B": "Add a regression test for an empty prompt in the text generation pipeline.",
    "C": "Check whether the README build instructions still work with CMake 3.30.",
}
TOOL_CALLS = {
    "A": '<tool_call>\n{"name": "run_tests", "arguments": {"command": "pytest tests/test_cache_eviction.py"}}\n</tool_call>',
    "B": '<tool_call>\n{"name": "read_file", "arguments": {"path": "tests/test_text_generation.py"}}\n</tool_call>',
    "C": '<tool_call>\n{"name": "read_file", "arguments": {"path": "README.md"}}\n</tool_call>',
}
TOOL_RESULTS = {
    "A": "FAILED test_cache_eviction.py::test_lru_order - AssertionError: expected block 3, got block 1 (Windows only).",
    "B": "File tests/test_text_generation.py: 214 lines, 18 tests; no test covers an empty prompt.",
    "C": "README.md: 'cmake -S . -B build && cmake --build build -j' with CMake >= 3.23.",
}
MAIN_DELEGATION = "I will delegate the work to three sub-agents.\n" + "\n".join(
    f'<tool_call>\n{{"name": "spawn_agent", "arguments": {{"task": "{task}"}}}}\n</tool_call>'
    for task in SUB_TASKS.values()
)


# Retention hint (priority, scope) of each request in the "submit" and "lifecycle" runs; the "lru" run sends none.
# Sub-agent steps all get the tool-wait hint: at submission the caller doesn't know which step is the last.
REQUEST_HINTS = {
    "M1": (30, "M"),
    "A1": (20, "A"),
    "B1": (20, "B"),
    "C1": (20, "C"),
    "A2": (20, "A"),
    "B2": (20, "B"),
    "C2": (20, "C"),
    "M2": (30, "M"),
    "pressure 1": (-1, ""),
    "pressure 2": (-1, ""),
}
# PrefixCache calls of the "lifecycle" run, made after the request.
LIFECYCLE_AFTER = {"A2": ["release(A)"], "C2": ["release(B)", "release(C)"], "M2": ["update(M, 10)"]}


@dataclass
class RequestRecord:
    label: str
    prompt_len: int
    hit: int
    ideal: int
    first_token_s: float


@dataclass
class RunRecord:
    label: str
    wall_s: float
    requests: list[RequestRecord] = field(default_factory=list)
    lifecycle_calls: list[str] = field(default_factory=list)  # "release(A) -> 12 blocks"

    @property
    def computed(self) -> int:
        return sum(r.prompt_len - r.hit for r in self.requests)


class Workload:
    """Prompts of the scenario and the cache size derived from their lengths."""

    def __init__(
        self, model_dir: Path, rules: int, tools: int, max_new_tokens: int, free_blocks: int, private_tokens: int
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.max_new_tokens = max_new_tokens
        system = {"role": "system", "content": make_system(rules)}
        # Each agent works on its own material (a file, a specification), so its context has a private part.
        main_task = MAIN_TASK + "\n\nSpecification:\n" + self.attachment("spec", private_tokens)
        sub_tasks = {
            agent: task + "\n\nFile:\n" + self.attachment(agent, private_tokens) for agent, task in SUB_TASKS.items()
        }
        self.tools = make_tools(tools)

        def render(messages):
            return self.tokenizer.apply_chat_template(
                messages, tools=self.tools, add_generation_prompt=True, tokenize=False
            )

        def step_2(task, tool_call, tool_result):
            return [
                system,
                {"role": "user", "content": task},
                {"role": "assistant", "content": tool_call},
                {"role": "tool", "content": tool_result},
            ]

        self.prompts = {"M1": render([system, {"role": "user", "content": main_task}])}
        for agent, task in sub_tasks.items():
            self.prompts[f"{agent}1"] = render([system, {"role": "user", "content": task}])
            self.prompts[f"{agent}2"] = render(step_2(task, TOOL_CALLS[agent], TOOL_RESULTS[agent]))
        fan_in = [system, {"role": "user", "content": main_task}, {"role": "assistant", "content": MAIN_DELEGATION}]
        fan_in += [{"role": "tool", "content": f"Sub-agent {agent}: {TOOL_RESULTS[agent]}"} for agent in SUB_TASKS]
        self.prompts["M2"] = render(fan_in)
        self.ids = {label: self.encode(prompt) for label, prompt in self.prompts.items()}

        # Blocks the scenario's contexts hold, from the prompt lengths.
        agent_prompts = [self.ids[label] for label in ("M1", "A1", "B1", "C1")]
        shared = min(self._common_prefix(agent_prompts[0], other) for other in agent_prompts[1:])
        self.shared_prefix = shared
        shared_blocks = shared // KV_BLOCK_SIZE
        private = {label: self.context_blocks(label) - shared_blocks for label in ("M1", "A2", "B1", "C1")}
        # Pressure 1 needs exactly A's private blocks beyond the free ones; pressure 2 all but M and the shared prefix.
        self.num_kv_blocks = shared_blocks + sum(private.values()) + free_blocks + 2  # + warm-up request
        self.pressure_1_blocks = free_blocks + private["A2"]
        self.pressure_2_blocks = self.num_kv_blocks - shared_blocks - private["M1"] - 2
        self.prompts["pressure 1"] = self.background(1, self.pressure_1_blocks)
        self.prompts["pressure 2"] = self.background(2, self.pressure_2_blocks)

    def attachment(self, name: str, tokens: int) -> str:
        """Code-like text of about @p tokens tokens, different for each @p name."""
        lines = [
            f"def {name.lower()}_handler_{i}(request, cache, limit={i % 17}):  # step {i} of the {name} module"
            for i in range(tokens)
        ]
        return self.tokenizer.decode(self.encode("\n".join(lines))[:tokens])

    def encode(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False).input_ids

    def context_blocks(self, label: str) -> int:
        # The last generated token is never processed.
        return math.ceil((len(self.ids[label]) + self.max_new_tokens - 1) / KV_BLOCK_SIZE)

    def background(self, seed: int, blocks: int) -> str:
        """An unrelated batch job whose context fills exactly @p blocks KV blocks."""
        length = blocks * KV_BLOCK_SIZE - self.max_new_tokens + 1
        lines = [
            f"Job {seed} record {i}: node {7 * i % 64} reported {3 * i % 40} errors and {i % 9} warnings."
            for i in range(length)
        ]
        ids = self.encode("Summarize these monitoring records.\n" + "\n".join(lines))[:length]
        text = self.tokenizer.decode(ids)
        self.ids[f"pressure {seed}"] = self.encode(text)
        return text

    @staticmethod
    def _common_prefix(a: list[int], b: list[int]) -> int:
        return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def run(args, workload: Workload, label: str) -> RunRecord:
    scheduler_config = ov_genai.SchedulerConfig()
    scheduler_config.enable_prefix_caching = True
    scheduler_config.dynamic_split_fuse = True
    scheduler_config.max_num_batched_tokens = args.max_num_batched_tokens
    scheduler_config.num_kv_blocks = workload.num_kv_blocks
    scheduler_config.num_linear_attention_blocks = args.num_la_blocks
    scheduler_config.cache_interval_multiplier = args.multiplier
    pipe = ov_genai.ContinuousBatchingPipeline(str(args.model), scheduler_config, args.device)
    pipe.generate(["Warm-up."], [ov_genai.GenerationConfig(max_new_tokens=1, apply_chat_template=False)])
    prefix_cache = pipe.get_prefix_cache()
    hints = label != "lru"
    record = RunRecord(label, 0.0)
    processed: list[list[int]] = []
    next_id = 0

    def config(priority: int | None, scope: str = "") -> ov_genai.GenerationConfig:
        generation_config = ov_genai.GenerationConfig(
            max_new_tokens=workload.max_new_tokens, ignore_eos=True, do_sample=False, apply_chat_template=False
        )
        if hints and priority is not None:
            generation_config.cache_retention = ov_genai.CacheRetentionConfig(priority=priority, ttl=TTL, scope=scope)
        return generation_config

    def phase(request_labels: list[str]):
        """Runs requests together until they finish, each with its hint from REQUEST_HINTS."""
        nonlocal next_id
        handles = []
        submitted = time.perf_counter()
        for request_label in request_labels:
            handles.append(
                (
                    request_label,
                    pipe.add_request(next_id, workload.prompts[request_label], config(*REQUEST_HINTS[request_label])),
                )
            )
            next_id += 1
        first_token = {}
        while pipe.has_non_finished_requests():
            pipe.step()
            for request_label, handle in handles:
                if request_label not in first_token and handle.can_read():
                    first_token[request_label] = time.perf_counter() - submitted
        for request_label, handle in handles:
            ids = workload.ids[request_label]
            generated = list(handle.read_all()[0].generated_ids)
            if not request_label.startswith("pressure"):
                ideal = max(
                    (min(Workload._common_prefix(ids, context), len(ids) - 1) for context in processed), default=0
                )
                record.requests.append(
                    RequestRecord(
                        request_label,
                        len(ids),
                        handle.get_perf_metrics().get_num_prefix_cache_hit_tokens(),
                        ideal,
                        first_token[request_label],
                    )
                )
            processed.append(ids + generated[:-1])

    def lifecycle(call: str, scope: str, retention: ov_genai.CacheRetentionConfig | None = None):
        if label != "lifecycle":
            return
        if retention is None:
            result = prefix_cache.release_retention(scope)
        else:
            result = prefix_cache.update_retention(retention)
        record.lifecycle_calls.append(f"{call} -> {result.num_blocks} blocks")

    start = time.perf_counter()
    phase(["M1"])
    phase(["A1", "B1", "C1"])
    phase(["A2"])
    lifecycle("release(A)", "A")
    phase(["pressure 1"])
    phase(["B2", "C2"])
    lifecycle("release(B)", "B")
    lifecycle("release(C)", "C")
    phase(["pressure 2"])
    phase(["M2"])
    lifecycle("update(M, 10)", "M", ov_genai.CacheRetentionConfig(priority=10, ttl=TTL, scope="M"))
    record.wall_s = time.perf_counter() - start
    del pipe
    return record


def print_summary(runs: list[RunRecord]) -> None:
    labels = [r.label for r in runs[0].requests]
    print(f"\n{'request':<9}" + "".join(f"{r.label:>22}" for r in runs))
    for i, request_label in enumerate(labels):
        cells = []
        for r in runs:
            req = r.requests[i]
            cells.append(f"{req.hit:>5}/{req.ideal:<5} {req.first_token_s:6.1f} s")
        print(f"{request_label:<9}" + "".join(f"{cell:>22}" for cell in cells))
    print(f"{'computed':<9}" + "".join(f"{r.computed:>22}" for r in runs))
    print(f"{'total':<9}" + "".join(f"{r.wall_s:>20.1f} s" for r in runs))
    print("(cells: restored / ideal prompt tokens, time to first token)")
    for r in runs:
        if r.lifecycle_calls:
            print(f"{r.label}: " + ", ".join(r.lifecycle_calls))


def plot(result: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    runs = result["runs"]
    labels = [r["label"] for r in runs[0]["requests"]]
    rows = list(range(len(labels)))[::-1]
    reference_wall = runs[0]["wall_s"]
    reference_computed = sum(q["prompt_len"] - q["hit"] for q in runs[0]["requests"])
    max_time = max(q["first_token_s"] for r in runs for q in r["requests"]) * 1.15
    max_prompt = max(q["prompt_len"] for r in runs for q in r["requests"])
    descriptions = {
        "lru": "LRU only, no hints",
        "submit": "Hints at submission only",
        "lifecycle": "Hints + release when an agent is done, update after fan-in",
    }
    fig, axes = plt.subplots(len(runs), 2, figsize=(15, 1.2 + 2.9 * len(runs)), squeeze=False, layout="constrained")
    for (ax_time, ax_prompt), r in zip(axes, runs):
        computed = sum(q["prompt_len"] - q["hit"] for q in r["requests"])

        def change(value, reference):
            return "" if value == reference else f" ({(value - reference) / reference:+.0%})"

        ax_time.set_title(
            f"{descriptions.get(r['label'], r['label'])}\nall requests done after {r['wall_s']:.1f} s"
            f"{change(r['wall_s'], reference_wall)}",
            loc="left",
            fontsize=10,
        )
        ax_prompt.set_title(
            f"agent prompt tokens computed {computed}{change(computed, reference_computed)}"
            + (f"\n{', '.join(r['lifecycle_calls'])}" if r["lifecycle_calls"] else ""),
            loc="left",
            fontsize=10,
        )
        for y, q in zip(rows, r["requests"]):
            ax_time.barh(y, q["first_token_s"], color="tab:blue", height=0.6)
            ax_time.text(
                q["first_token_s"] + max_time * 0.01, y, f"{q['first_token_s']:.1f} s", va="center", fontsize=8
            )
            ax_prompt.barh(y, q["hit"], color="tab:green", height=0.6)
            ax_prompt.barh(y, q["prompt_len"] - q["hit"], left=q["hit"], color="tab:orange", height=0.6)
            ax_prompt.plot([q["ideal"]] * 2, [y - 0.35, y + 0.35], color="black", linewidth=1.5)
            note = f"{q['hit']} / {q['ideal']}"
            if r["label"] != "lru":
                priority, scope = REQUEST_HINTS[q["label"]]
                note += f"   hint {priority:+d} scope {scope}"
            if r["label"] == "lifecycle" and q["label"] in LIFECYCLE_AFTER:
                note += "   then " + ", ".join(LIFECYCLE_AFTER[q["label"]])
            ax_prompt.text(q["prompt_len"] + max_prompt * 0.01, y, note, va="center", fontsize=8)
        ax_time.set_xlim(0, max_time)
        ax_prompt.axvline(result["shared_prefix"], color="black", linestyle="--", linewidth=1)
        ax_prompt.set_xlim(0, max_prompt * 1.75)
        for ax in (ax_time, ax_prompt):
            ax.set_yticks(rows)
            ax.set_yticklabels(labels)
    axes[-1][0].set_xlabel("time from submission to first token, s")
    axes[-1][1].set_xlabel("prompt tokens")
    fig.legend(
        handles=[
            Patch(color="tab:blue", label="submitted, no token yet"),
            Patch(color="tab:green", label="restored from the prefix cache"),
            Patch(color="tab:orange", label="computed"),
            Line2D([], [], color="black", label="most an ideal cache could restore"),
            Line2D(
                [],
                [],
                color="black",
                linestyle="--",
                label=f"end of the system prompt + tools shared by all agents ({result['shared_prefix']} tokens)",
            ),
        ],
        loc="outside lower center",
        ncol=3,
        fontsize=9,
        frameon=False,
    )
    fig.suptitle(
        f"{Path(result['model']).name}: main agent M spawns sub-agents A, B, C; KV cache of "
        f"{result['num_kv_blocks']} blocks; batch jobs (hint -1) fill it after A2 and after C2",
        fontsize=12,
    )
    fig.savefig(path, dpi=110)
    print(f"Chart: {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--device", default="CPU")
    ap.add_argument("--rules", type=int, default=8, help="numbered rules in the shared system prompt")
    ap.add_argument("--tools", type=int, default=3, help="number of shared tool schemas")
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--max-num-batched-tokens", type=int, default=256)
    ap.add_argument("--free-blocks", type=int, default=8, help="KV blocks beyond the agents' contexts")
    ap.add_argument("--private-tokens", type=int, default=512, help="tokens of each agent's own file or specification")
    ap.add_argument("--num-la-blocks", type=int, default=128, help="num_linear_attention_blocks (hybrid models)")
    ap.add_argument("--multiplier", type=int, default=4, help="cache_interval_multiplier (hybrid models)")
    ap.add_argument("--runs", nargs="*", default=["lru", "submit", "lifecycle"])
    ap.add_argument("--pause", type=float, default=3, help="seconds of idle CPU before each run")
    ap.add_argument("--out", type=Path, default=Path("lifecycle.json"))
    ap.add_argument("--plot", type=Path, help="write a PNG chart")
    ap.add_argument("--plot-from", type=Path, help="only draw the chart of an earlier --out JSON")
    args = ap.parse_args()

    if args.plot_from:
        plot(json.loads(args.plot_from.read_text()), args.plot)
        return

    workload = Workload(args.model, args.rules, args.tools, args.max_new_tokens, args.free_blocks, args.private_tokens)
    print(
        f"Shared prefix {workload.shared_prefix} tokens; KV cache {workload.num_kv_blocks} blocks; "
        f"pressure 1 {workload.pressure_1_blocks} blocks, pressure 2 {workload.pressure_2_blocks} blocks"
    )
    print("Prompt lengths: " + ", ".join(f"{label} {len(ids)}" for label, ids in workload.ids.items()))

    runs = []
    for label in args.runs:
        print(f"Running {label} after a {args.pause:.0f} s pause ...", flush=True)
        time.sleep(args.pause)
        runs.append(run(args, workload, label))
    print_summary(runs)

    result = {
        "model": str(args.model),
        "device": args.device,
        "num_kv_blocks": workload.num_kv_blocks,
        "shared_prefix": workload.shared_prefix,
        "args": {k: str(v) for k, v in vars(args).items()},
        "runs": [{**asdict(r), "computed": r.computed} for r in runs],
    }
    args.out.write_text(json.dumps(result, indent=1))
    if args.plot:
        plot(result, args.plot)


if __name__ == "__main__":
    main()
