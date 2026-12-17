# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Agent fan-out benchmark for SchedulerConfig.share_in_flight_prefix.

N sub-agents start at the same time with the same system prompt and tool schemas and a different task, on an empty
prefix cache. Each configuration runs in a fresh ContinuousBatchingPipeline:

  off      prefix caching on, share_in_flight_prefix off
  default  share_in_flight_prefix on, cache_interval_multiplier left to the model default
  m<N>     share_in_flight_prefix on, cache_interval_multiplier = N (--multipliers)

Per agent it records the prompt length, the prompt tokens restored from the prefix cache, the time from submission to
the first token and the generated ids (compared with the "off" run). Writes JSON and, with --plot, a PNG drawn by
plot_fanout.py. Each configuration starts after --pause seconds, so the CPU starts idle and every run gets the same
turbo budget.
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import openvino_genai as ov_genai
from transformers import AutoTokenizer

# Realistic agent prompts: with random word lists the first generated tokens are near-ties, and any change of
# batching or chunking flips them, which hides whether sharing changes the output.
SYSTEM_INTRO = (
    "You are a sub-agent of a software engineering assistant. The main agent gives you one task in a repository "
    "and you solve it with the tools below. Follow these rules in every step."
)
RULES = [
    "Read the relevant files before you change anything, and quote the lines you rely on.",
    "Keep changes small and limited to the task; do not refactor unrelated code.",
    "Run the tests that cover the changed code and report the exact command and its result.",
    "Never invent file names, function names, test results or command output.",
    "If a tool call fails, explain the error and try a different approach before giving up.",
    "Write commit messages in the imperative mood with a short summary line.",
    "Prefer the existing helpers of the repository over new ones.",
    "Report what you changed, why, and what is still open, in at most five bullet points.",
    "Ask the main agent when the task is ambiguous instead of guessing.",
    "Do not modify generated files, lock files or vendored dependencies.",
    "Keep the public API compatible unless the task asks to change it.",
    "Add a regression test for every bug you fix.",
]
TOOLS = [
    (
        "read_file",
        "Read a file of the repository and return its content with line numbers.",
        "path",
        "Path of the file relative to the repository root.",
    ),
    (
        "search_code",
        "Search the repository for a regular expression and return the matching lines.",
        "pattern",
        "Regular expression to search for.",
    ),
    (
        "run_tests",
        "Run a test command in the repository and return its output and exit code.",
        "command",
        "Test command to run, for example a pytest selector.",
    ),
    ("edit_file", "Replace an exact text fragment of a file with new text.", "path", "Path of the file to edit."),
    (
        "list_directory",
        "List the files and directories under a path of the repository.",
        "path",
        "Directory path relative to the repository root.",
    ),
    ("git_diff", "Show the uncommitted changes of the repository.", "path", "Optional path to limit the diff to."),
    (
        "run_linter",
        "Run the repository linters on the given files and return the findings.",
        "path",
        "File or directory to lint.",
    ),
    ("open_issue", "Read an issue of the project tracker with its comments.", "number", "Issue number."),
]
TASKS = [
    "Find why the cache eviction test fails on Windows and fix it.",
    "Add a docstring to every public function in the tokenizer module.",
    "Rename the option max_tokens to max_new_tokens in the sample scripts.",
    "Explain how requests are scheduled when the batch is full.",
    "Remove the unused imports from the Python bindings.",
    "Add a unit test for an empty prompt in the text generation pipeline.",
    "Check whether the README build instructions still work with CMake 3.30.",
    "Summarize the open issues labeled as performance regressions.",
]


def make_system(n_rules: int) -> str:
    rules = [f"Rule {i + 1}: {RULES[i % len(RULES)]}" for i in range(n_rules)]
    return SYSTEM_INTRO + "\n" + "\n".join(rules)


def make_tools(n_tools: int) -> list[dict]:
    tools = []
    for i in range(n_tools):
        name, description, argument, argument_description = TOOLS[i % len(TOOLS)]
        suffix = "" if i < len(TOOLS) else f"_{i // len(TOOLS)}"
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name + suffix,
                    "description": description,
                    "parameters": {
                        "type": "object",
                        "properties": {argument: {"type": "string", "description": argument_description}},
                        "required": [argument],
                    },
                },
            }
        )
    return tools


@dataclass
class AgentRecord:
    agent: int
    prompt_len: int
    hit: int
    first_token_s: float
    ttft_ms: float
    generated: list[int] = field(default_factory=list)
    first_mismatch: int = -1  # index of the first generated token that differs from the "off" run, -1 if equal


@dataclass
class RunRecord:
    label: str
    share_in_flight_prefix: bool
    cache_interval_multiplier: int | None
    wall_s: float
    steps: int
    agents: list[AgentRecord]
    step_durations_s: list[float] = field(default_factory=list)

    @property
    def computed(self) -> int:
        return sum(a.prompt_len - a.hit for a in self.agents)

    @property
    def reused(self) -> int:
        return sum(a.hit for a in self.agents)


def scheduler_config(args, share: bool, multiplier: int | None) -> ov_genai.SchedulerConfig:
    config = ov_genai.SchedulerConfig()
    config.enable_prefix_caching = True
    config.share_in_flight_prefix = share
    config.dynamic_split_fuse = True
    config.max_num_batched_tokens = args.max_num_batched_tokens
    config.max_num_seqs = max(16, args.agents)
    config.num_kv_blocks = args.num_kv_blocks
    if args.num_la_blocks:
        config.num_linear_attention_blocks = args.num_la_blocks
    if multiplier is not None:
        config.cache_interval_multiplier = multiplier
    return config


def run(args, prompts: list[str], prompt_lens: list[int], label: str, share: bool, multiplier: int | None) -> RunRecord:
    pipe = ov_genai.ContinuousBatchingPipeline(str(args.model), scheduler_config(args, share, multiplier), args.device)
    # Warm-up with an unrelated prompt, so compilation and first-inference costs are not timed.
    warmup = ov_genai.GenerationConfig(max_new_tokens=2, apply_chat_template=False)
    pipe.generate(["Warm-up request unrelated to the agents."], [warmup])

    generation_config = ov_genai.GenerationConfig(
        max_new_tokens=args.max_new_tokens, ignore_eos=True, do_sample=False, apply_chat_template=False
    )
    start = time.perf_counter()
    handles = [pipe.add_request(1000 + i, prompt, generation_config) for i, prompt in enumerate(prompts)]
    first_token = [None] * len(handles)
    steps = 0
    step_durations = []
    while pipe.has_non_finished_requests():
        step_start = time.perf_counter()
        pipe.step()
        step_durations.append(time.perf_counter() - step_start)
        steps += 1
        now = time.perf_counter() - start
        for i, handle in enumerate(handles):
            if first_token[i] is None and handle.can_read():
                first_token[i] = now
    wall = time.perf_counter() - start

    agents = []
    for i, handle in enumerate(handles):
        metrics = handle.get_perf_metrics()
        agents.append(
            AgentRecord(
                agent=i,
                prompt_len=prompt_lens[i],
                hit=metrics.get_num_prefix_cache_hit_tokens(),
                first_token_s=first_token[i],
                ttft_ms=metrics.get_ttft().mean,
                generated=list(handle.read_all()[0].generated_ids),
            )
        )
    del pipe
    return RunRecord(label, share, multiplier, wall, steps, agents, step_durations)


def compare_with_reference(runs: list[RunRecord]) -> None:
    reference = runs[0]
    for run_record in runs[1:]:
        for agent, ref in zip(run_record.agents, reference.agents):
            agent.first_mismatch = next(
                (i for i, (a, b) in enumerate(zip(ref.generated, agent.generated)) if a != b), -1
            )


def print_summary(runs: list[RunRecord], shared_prefix: int) -> None:
    print(f"\nShared prefix: {shared_prefix} tokens, agents: {len(runs[0].agents)}")
    header = f"{'run':<10}{'computed':>10}{'reused':>10}{'TTFT mean s':>13}{'TTFT max s':>12}{'wall s':>9}{'equal':>8}"
    print(header)
    for r in runs:
        ttfts = [a.first_token_s for a in r.agents]
        equal = sum(a.first_mismatch == -1 for a in r.agents)
        print(
            f"{r.label:<10}{r.computed:>10}{r.reused:>10}{np.mean(ttfts):>13.2f}{max(ttfts):>12.2f}"
            f"{r.wall_s:>9.2f}{equal:>5}/{len(r.agents)}"
        )
    print("\nPer agent: prompt tokens reused / time to first token (s)")
    for r in runs:
        print(f"{r.label:<10}" + "  ".join(f"{a.hit:>5}/{a.first_token_s:5.2f}" for a in r.agents))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--device", default="CPU")
    ap.add_argument("--agents", type=int, default=4)
    ap.add_argument("--rules", type=int, default=60, help="numbered rules in the shared system prompt")
    ap.add_argument("--tools", type=int, default=8, help="number of shared tool schemas")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--max-num-batched-tokens", type=int, default=256)
    ap.add_argument("--num-kv-blocks", type=int, default=2048)
    ap.add_argument("--num-la-blocks", type=int, default=0, help="num_linear_attention_blocks, 0 = derived")
    ap.add_argument("--multipliers", type=int, nargs="*", default=[16], help="cache_interval_multiplier runs")
    ap.add_argument("--skip-default", action="store_true", help="skip the run with the default multiplier")
    ap.add_argument("--pause", type=float, default=3, help="seconds of idle CPU before each configuration")
    ap.add_argument("--repeat", type=int, default=1, help="run the whole sequence of configurations this many times")
    ap.add_argument("--out", type=Path, default=Path("fanout.json"))
    ap.add_argument("--plot", type=Path, help="write a PNG chart")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tools = make_tools(args.tools)
    system = {"role": "system", "content": make_system(args.rules)}
    prompts = [
        tokenizer.apply_chat_template(
            [system, {"role": "user", "content": TASKS[i % len(TASKS)]}],
            tools=tools,
            add_generation_prompt=True,
            tokenize=False,
        )
        for i in range(args.agents)
    ]
    ids = [tokenizer(p, add_special_tokens=False).input_ids for p in prompts]
    shared_prefix = min(len(x) for x in ids)
    for x in ids[1:]:
        shared_prefix = min(shared_prefix, next((i for i, (a, b) in enumerate(zip(ids[0], x)) if a != b), len(x)))
    prompt_lens = [len(x) for x in ids]
    print(f"Prompt lengths: {prompt_lens}, shared prefix: {shared_prefix} tokens")

    plan = [("off", False, None)]
    if not args.skip_default:
        plan.append(("default", True, None))
    plan += [(f"m{m}", True, m) for m in args.multipliers]
    if args.repeat > 1:
        plan = [(f"{label}#{i + 1}", share, m) for i in range(args.repeat) for label, share, m in plan]
    runs = []
    for label, share, multiplier in plan:
        print(f"Running {label} after a {args.pause:.0f} s pause ...", flush=True)
        time.sleep(args.pause)
        runs.append(run(args, prompts, prompt_lens, label, share, multiplier))
    compare_with_reference(runs)
    print_summary(runs, shared_prefix)

    result = {
        "model": str(args.model),
        "device": args.device,
        "shared_prefix": shared_prefix,
        "args": {k: str(v) for k, v in vars(args).items()},
        "runs": [{**asdict(r), "computed": r.computed, "reused": r.reused} for r in runs],
    }
    args.out.write_text(json.dumps(result, indent=1))
    if args.plot:
        from plot_fanout import draw

        draw(result, args.plot)


if __name__ == "__main__":
    main()
